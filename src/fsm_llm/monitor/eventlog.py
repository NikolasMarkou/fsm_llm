"""Read-only browse of a durable ``EventLog`` for the dashboard: the logs, one log's
timeline, and the runs they hold.

Only the public readers are used (``conversation_ids``, ``query``, ``read``,
``usage_from_events``, and for the runs ``run_marks`` and ``fold_stack``): nothing
here appends, forks, resumes or prunes, and a log the host owns is never locked. A shown event is its envelope (``seq``,
``ts``, ``type``, ``frame``) plus the fields ``SHAPE_FIELDS`` allows for its
type (ids, names, counts, outcomes, codes): never a ``*_ref``, a blob, a
prompt, a reply or user text, whatever the privacy level of the log. A log
file that is a symbolic link is skipped (the reader would follow it).

A page costs one ``lstat`` of its own log and a cached usage fold: an
unchanged file (same path, ``st_mtime_ns`` and ``st_size``) is folded once,
and at most ``MAX_EVENTLOG_USAGE_CACHE`` folds are kept. A log with a damaged
line is shown up to it (``skipped`` 1, ``corrupt_after_seq``).
"""

from __future__ import annotations

import copy
import os
import stat
import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from fsm_llm.core.codes import Reason
from fsm_llm.engine.api.team_memory import load_team_memory
from fsm_llm.memory import BUFFER_METADATA
from fsm_llm.runtime import EventLog, EventType
from fsm_llm.runtime.checkpoint import run_marks, undelivered_notices
from fsm_llm.runtime.constants import LOG_DIR, USAGE_UNATTRIBUTED_ROLE
from fsm_llm.runtime.events import EventPayloadError, LogCorruptError
from fsm_llm.runtime.privacy import shape_only
from fsm_llm.runtime.stores.jsonl import LOG_SUFFIX, check_conversation_id
from fsm_llm.runtime.stores.stack import StackProjection, fold_stack
from fsm_llm.runtime.usage import usage_by_role, usage_from_events

from .collector import redact_context
from .constants import (
    MAX_EVENTLOG_CONVERSATIONS,
    MAX_EVENTLOG_EVENTS,
    MAX_EVENTLOG_USAGE_CACHE,
)

# DECISION plan-2026-11-19T025425-51fde95b/D-056
# The usage fold is cached by (root, id) and validated by the file's mtime and size,
# and a damaged line ends the reading there (``skipped``, ``corrupt_after_seq``).
# Do NOT fold the whole log on every page, do NOT list or ``lstat`` the directory
# per request, and do NOT write a lenient reader of the log format here (the
# runtime's ``seq`` rule refuses every line after a bad one).
# (log root, conversation id) -> ((st_mtime_ns, st_size), usage dict, corrupt_after_seq)
_USAGE_CACHE: OrderedDict[
    tuple[str, str], tuple[tuple[int, int], dict[str, Any], int | None]
] = OrderedDict()
_USAGE_LOCK = threading.Lock()
# (log root, conversation id) -> ((st_mtime_ns, st_size), the run of that log or None)
_RUN_CACHE: OrderedDict[
    tuple[str, str], tuple[tuple[int, int], dict[str, Any] | None]
] = OrderedDict()


def _is_regular(path: Path) -> bool:
    """Whether *path* is a regular file (a link is skipped, never followed)."""
    try:
        return stat.S_ISREG(os.lstat(path).st_mode)
    except OSError:
        return False


def list_logs(log: EventLog) -> list[str]:
    """The ids of the first ``MAX_EVENTLOG_CONVERSATIONS`` regular logs, sorted
    (the scan stops there: the rest of the directory is not ``lstat``ed)."""
    found: list[str] = []
    for conversation_id in log.conversation_ids():
        if _is_regular(Path(log.root) / LOG_DIR / f"{conversation_id}{LOG_SUFFIX}"):
            found.append(conversation_id)
            if len(found) == MAX_EVENTLOG_CONVERSATIONS:
                break
    return found


def _fold(log: EventLog, conversation_id: str) -> tuple[dict[str, Any], int | None]:
    """``(usage, corrupt_after_seq)`` of the readable prefix of one log: the fold
    stops at the first line the runtime refuses and says the last good ``seq``."""
    last, damaged = 0, False

    def events() -> Iterator[dict[str, Any]]:
        nonlocal last, damaged
        try:
            for event in log.read(conversation_id):
                last = event["seq"]
                yield event
        except LogCorruptError:
            damaged = True

    usage = usage_from_events(events())
    # DECISION plan-2026-12-04T145454-32019baf/D-030
    # `by_role` is filled HERE, from the labels of the log (C-02): the meters
    # carry no role, so nothing else can fill it. It is set only when a call carries a role label,
    # so a role-free log answers what it always did. Do NOT sum it from `usage_from_events` or
    # `add_usage` (neither knows a role) and do NOT show an always-empty line.
    # a second read of the log (the cache of `_usage` pays for it); the split shows only when a
    # call carries a role label, so a role-free log answers what it always did
    by_role = usage_by_role(events())
    if by_role.keys() - {USAGE_UNATTRIBUTED_ROLE}:
        usage = usage.model_copy(update={"by_role": by_role})
    return usage.model_dump(), (last if damaged else None)


def _usage(
    log: EventLog, conversation_id: str, seen: os.stat_result
) -> tuple[dict[str, Any], int | None]:
    """``_fold`` cached by ``(root, id)`` and validated by the file's mtime and
    size, so an unchanged log is folded once and a grown one again.
    """
    key = (str(log.root), conversation_id)
    stamp = (seen.st_mtime_ns, seen.st_size)
    with _USAGE_LOCK:
        hit = _USAGE_CACHE.get(key)
        if hit is not None and hit[0] == stamp:
            _USAGE_CACHE.move_to_end(key)
            return copy.deepcopy(hit[1]), hit[2]
    usage, corrupt_after = _fold(log, conversation_id)
    with _USAGE_LOCK:
        _USAGE_CACHE[key] = (stamp, usage, corrupt_after)
        _USAGE_CACHE.move_to_end(key)
        while len(_USAGE_CACHE) > MAX_EVENTLOG_USAGE_CACHE:
            _USAGE_CACHE.popitem(last=False)
    return copy.deepcopy(usage), corrupt_after


def _shown(event: dict[str, Any]) -> dict[str, Any]:
    try:
        fields = shape_only(EventType.from_string(str(event.get("type"))), event)
    except ValueError:  # a type this version does not know: envelope only
        fields = {}
    envelope = {k: event.get(k) for k in ("seq", "ts", "type", "frame")}
    return redact_context({**envelope, **fields})  # type: ignore[no-any-return]


def timeline(
    log: EventLog, conversation_id: str, *, since_seq: int = 0, limit: int = 200
) -> dict[str, Any]:
    """``{conversation_id, events, next_seq, usage, skipped, corrupt_after_seq}``.

    At most ``MAX_EVENTLOG_EVENTS`` events after ``since_seq`` (``next_seq`` is
    the last ``seq`` shown when an event follows it, else None). ``usage`` is the
    fold of the whole readable log (``runtime.usage``, cached), shown beside the
    meter, never added to it; it carries ``by_role`` (``usage_by_role``) only when a call of
    the log has a role label. A damaged line stops the reading there: ``skipped``
    is 1 and ``corrupt_after_seq`` the last readable ``seq`` (else 0 and None).
    Raises ``FileNotFoundError`` (404) for an id the runtime refuses or with no
    regular log file; the id is checked by ``check_conversation_id`` before the
    one ``lstat`` of its own path, so no path is built from unchecked text.
    """
    try:
        check_conversation_id(conversation_id)
    except EventPayloadError:
        raise FileNotFoundError(conversation_id) from None
    path = Path(log.root) / LOG_DIR / f"{conversation_id}{LOG_SUFFIX}"
    try:
        seen = os.lstat(path)
    except OSError:
        raise FileNotFoundError(conversation_id) from None
    if not stat.S_ISREG(seen.st_mode):
        raise FileNotFoundError(conversation_id)
    limit = max(1, min(limit, MAX_EVENTLOG_EVENTS))
    events: list[dict[str, Any]] = []
    more = False
    try:
        # One event past the page says whether a next page exists: `len == limit` alone
        # would offer "Load more" for a log that ends exactly at the page.
        for event in log.query(conversation_id, since_seq=since_seq, limit=limit + 1):
            if len(events) == limit:
                more = True
                break
            events.append(_shown(event))
    except LogCorruptError:
        pass  # the page ends at the damage; _usage says where
    usage, corrupt_after = _usage(log, conversation_id, seen)
    return {
        "conversation_id": conversation_id,
        "events": events,
        "next_seq": events[-1]["seq"] if more else None,
        "usage": usage,
        "skipped": 0 if corrupt_after is None else 1,
        "corrupt_after_seq": corrupt_after,
    }


def runs(log: EventLog) -> dict[str, Any]:
    """``{runs, truncated}``: the runs among the listed logs, open ones first.

    Interface contract: one row per log that holds a ``run/start``, of the first
    ``MAX_EVENTLOG_CONVERSATIONS`` regular logs (``truncated`` when that bound was
    reached). A row is ``{handle, executable, status, reason, waiting, state,
    parent, children, members, memory, notices, damaged}``: ``status`` is ``open``
    or the status of the ``run/end``; ``waiting`` is ``awaiting_notice`` or
    ``awaiting_approval`` for an open run whose top frame waits on a record of
    its own, ``needs_user_input`` for one marked so, else None; ``parent`` and
    ``children`` link spawned runs; ``members`` are the roster NAMES (the ``as``
    of the run's spawn records and, for the root of a team tree, the roster of
    its ``team-<root>`` stream); ``memory`` is the buffer and key NAMES of that
    stream's memory without its hidden buffers, empty for a run that is not the
    root of a team tree; ``notices`` counts sent and delivered per name and
    source. Names, ids, codes and counts only: no value, payload, prompt or
    reply. A log that cannot be read is left out or shown up to its damage.
    """
    ids = list_logs(log)
    rows: list[dict[str, Any]] = []
    for conversation_id in ids:
        row = _run_of(log, conversation_id)
        if row is not None:
            if row["parent"] is None:  # outside the cache: the stream is another file
                _add_team(log, row)
            rows.append(row)
    children: dict[str, list[str]] = {}
    for row in rows:
        if row["parent"] is not None:
            children.setdefault(row["parent"], []).append(row["handle"])
    for row in rows:
        row["children"] = children.get(row["handle"], [])
    rows.sort(key=lambda row: (row["status"] != "open", row["handle"]))
    return {"runs": rows, "truncated": len(ids) == MAX_EVENTLOG_CONVERSATIONS}


def _run_of(log: EventLog, conversation_id: str) -> dict[str, Any] | None:
    """``_read_run`` cached by ``(root, id)`` and validated by the file's mtime and size."""
    path = Path(log.root) / LOG_DIR / f"{conversation_id}{LOG_SUFFIX}"
    try:
        seen = os.lstat(path)
    except OSError:
        return None
    key = (str(log.root), conversation_id)
    stamp = (seen.st_mtime_ns, seen.st_size)
    with _USAGE_LOCK:
        hit = _RUN_CACHE.get(key)
        if hit is not None and hit[0] == stamp:
            _RUN_CACHE.move_to_end(key)
            return copy.deepcopy(hit[1])
    row = _read_run(log, conversation_id)
    with _USAGE_LOCK:
        _RUN_CACHE[key] = (stamp, row)
        _RUN_CACHE.move_to_end(key)
        while len(_RUN_CACHE) > MAX_EVENTLOG_CONVERSATIONS:
            _RUN_CACHE.popitem(last=False)
    return copy.deepcopy(row)


def _read_run(log: EventLog, conversation_id: str) -> dict[str, Any] | None:
    events: list[dict[str, Any]] = []
    damaged = False
    try:
        events.extend(log.read(conversation_id))
    except LogCorruptError:
        damaged = True
    start, end = run_marks(events)
    if start is None:
        return None
    parent = start.get("parent") if start.get("source") == "run" else None
    try:
        stack = fold_stack(events, log.get_json)
    except Exception:  # a shape log, or a blob that is gone or unreadable: names only
        stack = None
    waiting: str | None = None
    state: str | None = None
    if stack is not None:
        projection = stack.frames[-1].state if stack.frames else stack.root
        state = projection.current_state
        if end is None:
            waiting = _waits_on(projection.context_data, state)
    if end is None and waiting is None and _marked_for_user(events):
        waiting = Reason.NEEDS_USER_INPUT.value
    return {
        "handle": conversation_id,
        "executable": _name(start.get("target")),
        "status": "open" if end is None else _name(end.get("status")),
        "reason": None if end is None else _name(end.get("reason")),
        "waiting": waiting,
        "state": _name(state),
        "parent": parent if isinstance(parent, str) else None,
        "children": [],
        "members": _spawned_members(stack),
        "memory": {},
        "notices": _notices_of(events),
        "damaged": damaged,
    }


def _name(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _waits_on(context: dict[str, Any], state: str | None) -> str | None:
    """Why a frame waits, read from the form records of its own state (codes only)."""
    for record in context.values():
        if (
            not isinstance(record, dict)
            or record.get("status") != "running"
            or record.get("state") != state
        ):
            continue
        mode = record.get("mode")
        if mode == "primitive":
            if record.get("awaiting") == "approval":
                return Reason.AWAITING_APPROVAL.value
        elif mode == "wait" or (mode == "parallel" and record.get("handles")):
            return Reason.AWAITING_NOTICE.value
    return None


def _marked_for_user(events: list[dict[str, Any]]) -> bool:
    """True when the last leg was marked as waiting for a user message and no turn began since."""
    waiting = False
    for event in events:
        kind = event.get("type")
        if kind == EventType.DECISION.value and event.get("kind") == (
            Reason.NEEDS_USER_INPUT.value
        ):
            waiting = True
        elif kind == EventType.TURN_START.value:
            waiting = False
    return waiting


def _notices_of(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    open_sends = {event.get("seq") for event in undelivered_notices(events)}
    counts: dict[tuple[str, str], list[int]] = {}
    for event in events:
        if event.get("type") != EventType.NOTICE_SEND.value:
            continue
        key = (str(event.get("notice")), str(event.get("source")))
        seen = counts.setdefault(key, [0, 0])
        seen[0] += 1
        seen[1] += event.get("seq") not in open_sends
    return [
        {"notice": name, "source": source, "sent": sent, "delivered": delivered}
        for (name, source), (sent, delivered) in sorted(counts.items())
    ]


def _spawned_members(stack: StackProjection | None) -> list[str]:
    """The ``member`` names of the spawn records of the root frame of a run."""
    if stack is None:
        return []
    return sorted(
        {
            record["member"]
            for record in stack.root.context_data.values()
            if isinstance(record, dict)
            and record.get("mode") == "spawn"
            and isinstance(record.get("member"), str)
        }
    )


def _add_team(log: EventLog, row: dict[str, Any]) -> None:
    """Add to the *row* of a root run the names of its tree's team memory, if it has one.

    A ``Runner(team=True)`` keeps the roster and the memory of a tree in the stream
    ``team-<root>``. Names leave and nothing else: a roster key whose value is a text, and
    the key names of the buffers that are not hidden, through ``redact_context`` (a
    secret-looking name is dropped). A stream that is a link or cannot be read adds nothing.
    """
    stream = Path(log.root) / LOG_DIR / f"team-{row['handle']}{LOG_SUFFIX}"
    if not _is_regular(stream):
        return
    try:
        team = load_team_memory(log, row["handle"])
    except Exception:
        return
    roster = (
        team.get_buffer(BUFFER_METADATA) if team.has_buffer(BUFFER_METADATA) else {}
    )
    members = {
        key
        for key, value in roster.items()
        if isinstance(value, str) and key not in _NOT_MEMBERS
    }
    row["members"] = sorted(members.union(row["members"]))
    for buffer in team.list_buffers():
        if buffer in team.hidden_buffers:
            continue
        keys = redact_context(dict.fromkeys(map(str, team.get_buffer(buffer)), ""))
        if keys:
            row["memory"][str(buffer)] = sorted(keys)


#: Keys of the hidden buffer that are bookkeeping of a team template, not members.
_NOT_MEMBERS = frozenset({"current_agent", "handoff_count"})
