"""Usage as a projection of the event log (roadmap row 1.13, plan 5a6a1f80, step 9).

The meter of an interface (``fsm_llm.llm.usage``) and the events of a log are two records of the
same calls. They fold through ONE function and ONE record shape (``UsageRecord``, ``fold``), so
a count means the same thing in both. A reader picks ONE source: the ledger and the events are
never added (one outcome event exists per call, so a sum would count twice). Cost is not here
(row 2.1 owns a price source); tokens, calls and errors are.

Interface contract (callers: ``engine.api.calls`` (settle) for the outage reader, tests for the rest):
    - ``usage_from_events(events) -> LLMUsage``: folds the ``llm/response`` and ``provider/error``
      events of any iterable (``log.read(id)``, ``log.query(...)``); other events are skipped
      and a ``llm/request`` is never counted. An event is one call: a response is an answered
      call whose three inline token integers (all present) are its usage, any other response
      (an engine-logged reply, a stream, ``unrecorded: true``) counts as ``usage_missing``, an
      error is a call that raised. The kind is ``usage_kind(call_type, stream)``. Never reads a
      blob and never raises on an event it can read. One documented difference from the meter:
      a stream that raises while it is read is one error here, where the meter (which counts at
      the send) saw an answered call.
    - ``usage_by_purpose(events) -> dict[str, LLMCallCounts]``: the same fold of the same events
      keyed by ``purpose`` (a ``Purpose`` value) instead of by kind, tokens only (cost is row
      2.1). An event written before the field existed, or with a value outside ``Purpose``,
      takes the purpose its ``call_type`` implies. One source per reader, as above: the sums
      equal ``usage_from_events`` of the same events.
    - ``usage_by_role(events) -> dict[str, LLMCallCounts]``: the same fold keyed by the ``role``
      label of the ``llm/request`` a response or error answers (``request_seq`` names it), so
      the events given must include the requests (``log.read(id)`` does; a ``log.query`` that
      leaves them out folds everything as unattributed). One tree per call: ``seq`` is per
      tree. A call with no label, an outcome whose request is not in *events* and a label that
      is not a role name (``is_role_name``) fall in ``USAGE_UNATTRIBUTED_ROLE`` (``"-"``);
      every event lands in exactly one bucket, so the sums equal ``usage_from_events``. The
      label is a record of the role scope (``llm.purpose.role_scope``) and decides nothing.
    - ``log_position(log, root_id) -> int``: the last ``seq`` of the tree (0 for none).
    - ``provider_errors_since(log, root_id, frame, after_seq) -> int``: the ``provider/error``
      events of that frame with ``seq > after_seq``. ``seq`` is the order, never a time.
    - ``watch_provider_errors(interface, log, root_id, frame, *, more=None) -> Callable[[], int]``:
      takes a position NOW and returns a reader of the provider errors made since. The sources,
      in order, each tried at read time and the next used when one raises: the event log (when
      *log* is given: the errors of *frame* after the position, whatever interface made the
      call), the ledger of *interface* (a position that survives ``reset_usage()``), the
      ``usage().errors`` count of an interface that has its own ``usage()`` (read before and
      after, as the synthesis runner, since deleted, always did), and 0. An interface with no
      meter and no log reads 0 (documented limit). *more* is a zero-argument callable that
      returns the OTHER interfaces a frame may call (the role connections of the host's
      catalog, plan 32019baf step 13): it is called at the position and again at each read, and
      the meter source sums *interface* and every distinct (by ``id``) interface it returns,
      each by its own ledger or own ``usage()``. An interface that first appears after the
      position counts from zero, so a connection built lazily in the middle of the run is not
      lost. A *more* that raises contributes nothing, and so does one interface whose meter raises at
      read time: each meter is read on its own, so the errors of the conversation's own interface
      are still counted (plan 32019baf, fix round 1, B-06).
    - ``watch_frame_signals(log, root_id, frame) -> Callable[[], FrameSignals]``: the same
      position, and a reader of the ``FrameSignals`` of *frame* since it (one scan per call, see
      ``runtime.signals``). No log, or a failing read: empty signals (absence proves nothing).

Imports ``llm`` and ``runtime`` modules only.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import Any

from fsm_llm.core.codes import Purpose
from fsm_llm.core.definitions import LLMCallCounts, LLMUsage
from fsm_llm.core.definitions.role import is_role_name
from fsm_llm.llm.purpose import purpose_of
from fsm_llm.llm.usage import (
    UsageRecord,
    fold,
    ledger_mark,
    ledger_since,
    usage_kind,
)
from fsm_llm.runtime.constants import USAGE_TOKEN_FIELDS, USAGE_UNATTRIBUTED_ROLE
from fsm_llm.runtime.events import EventType
from fsm_llm.runtime.log import EventLog
from fsm_llm.runtime.signals import FrameSignals, frame_signals

_REQUEST = EventType.LLM_REQUEST.value
_RESPONSE = EventType.LLM_RESPONSE.value
_ERROR = EventType.PROVIDER_ERROR.value


def _tokens_of(event: Mapping[str, Any]) -> tuple[int, int, int] | None:
    """The three inline token integers of a response, or ``None`` unless all are present."""
    values = tuple(event.get(name) for name in USAGE_TOKEN_FIELDS)
    if all(type(v) is int and v >= 0 for v in values):
        return values  # type: ignore[return-value]
    return None


def _purpose_key(event: Mapping[str, Any], call_type: str) -> str:
    """The ``purpose`` of an event, or the one its call type implies (old log, foreign value)."""
    try:
        return Purpose.from_string(event.get("purpose")).value  # type: ignore[arg-type]
    except ValueError:
        return purpose_of(call_type).value


def _role_label(event: Mapping[str, Any]) -> str | None:
    """The ``role`` of a ``llm/request`` event when it is a role name, else ``None``."""
    role = event.get("role")
    return role if is_role_name(role) else None


def _records(
    events: Iterable[Mapping[str, Any]],
    *,
    by_purpose: bool = False,
    by_role: bool = False,
) -> Iterator[UsageRecord]:
    roles: dict[int, str] = {}  # request seq -> role, for the requests that carry one
    for event in events:
        kind = event.get("type")
        if kind == _REQUEST:
            label, seq = _role_label(event), event.get("seq")
            if by_role and label is not None and type(seq) is int:
                roles[seq] = label
            continue
        if kind != _RESPONSE and kind != _ERROR:
            continue
        call_type = event.get("call_type")
        call_type = call_type if isinstance(call_type, str) else ""
        if by_role:
            key = roles.pop(event.get("request_seq"), USAGE_UNATTRIBUTED_ROLE)  # type: ignore[arg-type]
        elif by_purpose:
            key = _purpose_key(event, call_type)
        else:
            key = usage_kind(call_type, event.get("stream") is True)
        yield UsageRecord(
            key,
            kind == _RESPONSE,
            _tokens_of(event) if kind == _RESPONSE else None,
        )


def usage_from_events(events: Iterable[Mapping[str, Any]]) -> LLMUsage:
    """The usage the ``llm/response`` and ``provider/error`` events of *events* describe."""
    return fold(_records(events))


def usage_by_purpose(events: Iterable[Mapping[str, Any]]) -> dict[str, LLMCallCounts]:
    """The calls, errors and tokens of *events* per purpose (see the module docstring)."""
    return dict(fold(_records(events, by_purpose=True)).by_kind)


def usage_by_role(events: Iterable[Mapping[str, Any]]) -> dict[str, LLMCallCounts]:
    """The calls, errors and tokens of *events* per role label (see the module docstring)."""
    return dict(fold(_records(events, by_role=True)).by_kind)


def log_position(log: EventLog, root_id: str) -> int:
    """The last ``seq`` of the tree *root_id* (0 for an empty or missing log)."""
    last = 0
    for event in log.read(root_id):
        last = event["seq"]
    return last


def provider_errors_since(
    log: EventLog, root_id: str, frame: int, after_seq: int
) -> int:
    """How many ``provider/error`` events *frame* of the tree wrote after ``seq`` *after_seq*."""
    return sum(
        1
        for _ in log.query(
            root_id, types=[EventType.PROVIDER_ERROR], frame=frame, since_seq=after_seq
        )
    )


def _own_errors(interface: object) -> int:
    """The ``errors`` of an interface's own ``usage()`` (any failure is the caller's to catch)."""
    return int(interface.usage().errors)  # type: ignore[attr-defined]


def _meter_reader(
    interface: object, *, fresh: bool = False
) -> Callable[[], int] | None:
    """A reader of the errors *interface* counts from now (or from zero when *fresh*), by its
    ledger, else by its own ``usage()``; ``None`` when it has no meter that can be read."""
    try:
        mark = ledger_mark(interface)
        if mark is not None:
            start = {} if fresh else mark
            return lambda: ledger_since(interface, start).errors
        before = _own_errors(
            interface
        )  # raises for an interface with no usable usage()
        base = 0 if fresh else before
        return lambda: max(_own_errors(interface) - base, 0)
    except Exception:
        return None


def watch_provider_errors(
    interface: object,
    log: EventLog | None,
    root_id: str,
    frame: int,
    *,
    more: Callable[[], Iterable[object]] | None = None,
) -> Callable[[], int]:
    """A reader of the provider errors made since now (see the module docstring)."""
    readers: list[Callable[[], int]] = []
    if log is not None:
        try:
            after = log_position(log, root_id)
            readers.append(lambda: provider_errors_since(log, root_id, frame, after))
        except Exception:
            pass  # a source that cannot start is skipped; the next one answers

    def interfaces() -> list[object]:
        found: dict[int, object] = {id(interface): interface}
        if more is not None:
            try:
                for other in more():
                    found.setdefault(id(other), other)
            except Exception:
                pass  # a catalog that cannot be listed adds nothing
        return list(found.values())

    meters: dict[int, Callable[[], int] | None] = {}
    for one in interfaces():
        meters[id(one)] = _meter_reader(one)
    if any(read is not None for read in meters.values()) or more is not None:

        def metered() -> int:
            total = 0
            for one in interfaces():
                if (
                    id(one) not in meters
                ):  # first seen after the position: counts from zero
                    meters[id(one)] = _meter_reader(one, fresh=True)
                read = meters[id(one)]
                if read is None:
                    continue
                # DECISION plan-2026-12-04T145454-32019baf/D-030
                # each meter is read in its OWN try (B-06). A role catalog adds interfaces
                # to the watch, and one broken `usage()` must add 0, not lose the errors of the others or drop
                # the whole count to the next reader. Do NOT wrap the loop in one try.
                try:
                    total += read()
                except Exception:
                    pass  # one meter that cannot be read adds 0; the others still count
            return total

        readers.append(metered)

    def errors() -> int:
        for read in readers:
            try:
                return read()
            except Exception:
                continue  # fall back one level
        return 0

    return errors


_SIGNAL_TYPES = (
    EventType.TURN_START,
    EventType.TURN_END,
    EventType.PROVIDER_ERROR,
    EventType.EXECUTOR_RESULT,
    EventType.EXTRACTION_MISS,
    EventType.INTENT_OUT_OF_SCOPE,
    EventType.LLM_RESPONSE,
)


def watch_frame_signals(
    log: EventLog | None, root_id: str, frame: int
) -> Callable[[], FrameSignals]:
    """A reader of the signals of *frame* since now (see the module docstring)."""
    if log is None:
        return FrameSignals
    try:
        after = log_position(log, root_id)
    except Exception:
        return FrameSignals

    def signals() -> FrameSignals:
        try:
            events = log.query(
                root_id, types=_SIGNAL_TYPES, frame=frame, since_seq=after
            )
            return frame_signals(events, frame)
        except Exception:
            return FrameSignals()

    return signals
