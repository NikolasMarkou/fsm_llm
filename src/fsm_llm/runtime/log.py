"""The event log: one append-only run of lines per conversation tree, plus the shared blobs.

``EventLog`` keeps one writer per conversation id and adds the envelope, the checkpoint
rule, the privacy level, the redaction hook, reads and blobs. With a root the lines are
JSONL files and the blobs are files (``stores/jsonl.py``, ``blobs.py``); with none both live
in memory (``stores/memory.py``). The leaf lock ``_guard`` IS held while a writer is built
(the file lock, the open and the torn-tail scan) and while an idle one is closed, so the
first append of a large log makes the first append of another conversation on the same
``EventLog`` wait for that scan.
"""

from __future__ import annotations

import datetime
import json
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from fsm_llm.logging import logger
from fsm_llm.runtime.blobs import BlobStore, blob_ref
from fsm_llm.runtime.checkpoint import is_checkpoint, unresolved_tool_calls
from fsm_llm.runtime.constants import (
    DEFAULT_MAX_OPEN_WRITERS,
    ENVELOPE_KEYS,
    LEVEL_KEY,
    LOG_DIR,
    MAX_PAYLOAD_DEPTH,
)
from fsm_llm.runtime.events import (
    EventLogError,
    EventPayloadError,
    EventType,
    LogCorruptError,
    LogLockedError,
    LogReleasedError,
    LogWriteError,
    canonical_json,
    check_depth,
    to_jsonable,
)
from fsm_llm.runtime.lanes import Lanes, on_lane_thread, settle
from fsm_llm.runtime.privacy import (
    PrivacyLevel,
    RedactionHook,
    RedactionKind,
    run_redaction,
    shape_only,
)
from fsm_llm.runtime.retention import PruneReport, prune_root
from fsm_llm.runtime.stores.jsonl import (
    LOG_SUFFIX,
    JsonlStore,
    JsonlWriter,
    check_conversation_id,
)
from fsm_llm.runtime.stores.memory import MemoryStore, MemoryWriter
from fsm_llm.runtime.tool_events import ToolEventsMixin

_T = TypeVar("_T")

#: Envelope keys the caller never supplies as a field: the log assigns them (the level marker
#: too: a producer cannot say its own event is a ``values`` one).
_RESERVED_FIELDS = frozenset(ENVELOPE_KEYS) | {LEVEL_KEY}


@contextmanager
def warn_on_failure(kind: EventType | str) -> Iterator[None]:
    """Run a write that comes AFTER the thing it records; an ``Exception`` is a WARNING.

    The outcome already happened and must not be hidden by the log. The warning names the
    exception type only, never its message. A ``BaseException`` that is not an ``Exception``
    (an interrupt, ``SystemExit``) propagates.
    """
    try:
        yield
    except Exception as exc:
        name = EventType.from_string(kind).value
        logger.warning(f"event log: {name} not written ({type(exc).__name__})")


def _timestamp() -> str:
    """The informational ``ts``: ISO 8601 UTC with milliseconds and ``Z``.

    Read through the module-level ``time`` so a test can bind a clock. Never the order of
    anything (``seq`` is); an unreadable clock value becomes the epoch.
    """
    try:
        moment = datetime.datetime.fromtimestamp(time.time(), tz=datetime.UTC)
    except (OverflowError, OSError, ValueError):
        moment = datetime.datetime.fromtimestamp(0, tz=datetime.UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


class EventLog(ToolEventsMixin):
    """The event log of one directory (``<root>/logs/`` and ``<root>/blobs/``), or of memory.

    With no *root* the lines and blobs live in memory and are lost with the process:
    nothing is opened, locked or fsynced, ``drop(conversation_id)`` forgets one tree and
    ``prune`` is refused. No I/O until first use. Usable as a context manager; ``close()``
    is idempotent. A *conversation_id* here is always the ROOT id of its tree.

    privacy: ``"values"`` (the default) stores prompts, replies and states as blobs.
        ``"shape"`` writes only the per-type fields of ``privacy.SHAPE_FIELDS``, no blob and
        no ``*_ref``, and marks every event ``lvl``: ``put_json`` and ``put_blob`` refuse
        and a fold of such a log raises ``LogPrivacyError``.
    redact: a hook ``(kind, value) -> value``. It runs inside ``put_json`` and on the inline
        arguments of a tool call, after the built-in filters. Any failure of it is
        ``EventPayloadError`` and the checkpoint it guards fails.
    history: ``False`` (a log in memory only, ``ValueError`` with a root) keeps the lines
        of a conversation but only the blobs its latest finished turn still needs: it can
        be resumed, detached and forked at that turn, never at an earlier one.
    max_open_writers: at most that many idle writers stay open (two file descriptors and
        the advisory lock each). The least recently used idle one is closed when another is
        needed and a later append of its id re-opens the same file. ``None`` is unbounded
        and keeps every lock, ``0`` closes a writer the moment its append ends.

    A closed idle writer holds no lock, so another process can write, resume or prune that
    conversation. In this log the id stays live (``open_existing`` refuses it, ``prune``
    skips it) until ``release(conversation_id)``, which ``API`` calls when a root
    conversation ends, or ``close()``.

    A failed write poisons the writer of that id: every later append of the tree raises
    ``LogWriteError`` until ``release(conversation_id)`` or ``close()``.
    """

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        privacy: PrivacyLevel | str = PrivacyLevel.VALUES,
        redact: RedactionHook | None = None,
        history: bool = True,
        max_open_writers: int | None = DEFAULT_MAX_OPEN_WRITERS,
    ) -> None:
        self._privacy = PrivacyLevel.from_string(privacy)
        if max_open_writers is not None and (
            type(max_open_writers) is not int or max_open_writers < 0
        ):
            raise ValueError(
                "max_open_writers is None or a whole number of 0 or more, got "
                f"{max_open_writers!r:.40}"
            )
        self._max_open = max_open_writers
        if redact is not None and not callable(redact):
            raise TypeError(
                f"redact is a callable or None, got {type(redact).__name__}"
            )
        self._redact = redact
        self.root = None if root is None else Path(root)
        self._lines: JsonlStore | MemoryStore
        self._blobs: BlobStore | MemoryStore
        if self.root is None:
            self._lines = self._blobs = MemoryStore(history=history)
        elif not history:
            raise ValueError("history=False is for a log in memory: give no root")
        else:
            self._lines = JsonlStore(self.root / LOG_DIR)
            self._blobs = BlobStore(self.root)
        self._guard = threading.Lock()  # leaf lock: the table of writers only
        # least recent first
        self._writers: OrderedDict[str, JsonlWriter | MemoryWriter] = OrderedDict()
        self._pins: dict[str, int] = {}  # appends in flight per id: never evicted
        # appended to or opened, not released: the owner rule; the value is the resume point
        # (last seq, device, inode) recorded when its writer was evicted, None while it is open
        self._live: dict[str, tuple[int, int, int] | None] = {}
        self._closed = False
        self._lanes = Lanes()  # no thread starts until the first lane_call
        # the last deferred job of a tree still queued or running (`lane_after`)
        self._deferred: dict[str, Future[object]] = {}

    @property
    def privacy(self) -> PrivacyLevel:
        """The level this log writes at."""
        return self._privacy

    @property
    def keeps_history(self) -> bool:
        """False for a log that holds the blobs of each conversation's latest turn only."""
        return self._lines.history

    @property
    def stores_values(self) -> bool:
        """True at level ``values``; a producer builds no blob when this is False."""
        return self._privacy is PrivacyLevel.VALUES

    # A writer is evicted only when unpinned and not poisoned, and is closed inside `_guard`; after that `_live` is the owner rule and a re-open never recreates a log.
    @contextmanager
    def _lease(
        self, conversation_id: str, *, held: bool = False
    ) -> Iterator[JsonlWriter | MemoryWriter]:
        """Yield the writer of *conversation_id*, pinned (never evicted) until the block ends;
        with *held*, an id this log no longer holds raises ``LogReleasedError``."""
        check_conversation_id(conversation_id)
        with self._guard:
            writer = self._writers.get(conversation_id)
            reopen = writer is None and conversation_id in self._live
            if self._closed and writer is None and not reopen:
                # a queued job meets its own writer, or re-opens a live evicted one
                raise LogWriteError("the event log is closed")
            # after "closed": a closed log is not a release (a host that closed it hears so)
            if held and writer is None and not reopen:
                raise LogReleasedError(f"conversation {conversation_id} was released")
            if writer is None:
                self._trim(1)  # room first, so the descriptors never pass the bound
                try:
                    writer = self._open(
                        conversation_id,
                        create=not reopen,
                        expect=self._live.get(conversation_id),
                    )
                except FileNotFoundError as exc:  # create=False only: the log is gone
                    raise LogCorruptError(
                        f"log {conversation_id}{LOG_SUFFIX} vanished while idle"
                    ) from exc
            else:
                self._writers.move_to_end(conversation_id)
            self._pins[conversation_id] = self._pins.get(conversation_id, 0) + 1
        try:
            yield writer
        finally:
            with self._guard:
                if self._pins[conversation_id] > 1:
                    self._pins[conversation_id] -= 1
                else:
                    del self._pins[conversation_id]
                self._trim(0)

    def _open(
        self,
        conversation_id: str,
        *,
        create: bool,
        expect: tuple[int, int, int] | None = None,
    ) -> JsonlWriter | MemoryWriter:
        """Build the writer of an id, table it and mark the id live (call under ``_guard``).

        *expect* is the resume point of a re-open, which reads only the tail of the log.
        """
        writer = self._lines.writer(conversation_id, create=create, expect=expect)
        self._writers[conversation_id] = writer
        self._live[conversation_id] = None
        return writer

    def _trim(self, room: int) -> None:
        """Close idle writers, least recently used first, to leave *room* free slots (``_guard``)."""
        if self._max_open is None:
            return
        excess = len(self._writers) - (self._max_open - room)
        if excess <= 0:
            return
        for conversation_id, writer in list(self._writers.items()):
            if excess <= 0:
                break
            if conversation_id not in self._pins and not writer.poisoned:
                del self._writers[conversation_id]
                self._live[conversation_id] = writer.resume_point
                writer.close()
                excess -= 1

    def open_writer_count(self) -> int:
        """The writers open now, two descriptors each (at most ``max_open_writers`` idle ones)."""
        with self._guard:
            return len(self._writers)

    async def lane_call(
        self, conversation_id: str, fn: Callable[..., _T], /, *args: Any
    ) -> _T:
        """Run one boundary write on the lane thread of the tree *conversation_id* (the ROOT id).

        Inline in sync mode and for a log in memory (no write there can block the loop),
        FIFO per tree; a cancelled await leaves the job running.
        """
        if self.root is None:
            return fn(*args)
        return await self._lanes.lane_call(conversation_id, fn, *args)

    def lane_after(
        self, conversation_id: str, fn: Callable[[], object], *, ordered: bool = False
    ) -> None:
        """Run *fn* behind the jobs already queued for the tree *conversation_id*, never waiting.

        With ``ordered=True`` (a deferred write) every ``append`` of the tree waits for the
        last such job, at most ``LANE_WAIT_SECONDS``, and is refused with ``LogWriteError``
        past that. A reader may not see the deferred event until the next drain. Inline when
        the lane of the tree never started and after ``close``.
        """
        job = self._lanes.after(conversation_id, fn)
        if job is not None and ordered:
            with self._guard:
                self._deferred[conversation_id] = job  # FIFO: the last ends last
            job.add_done_callback(partial(self._undefer, conversation_id))

    def _undefer(self, conversation_id: str, job: Future[object]) -> None:
        with self._guard:
            if self._deferred.get(conversation_id) is job:
                del self._deferred[conversation_id]

    # An inline write that follows a deferred job of its tree (`stack/pop`, `run/end` or an
    # `update_context` right after a deferred `stack/push`) must not land before it: the fold
    # reads a pop with no push as a phantom frame and a child record with no push as
    # `LogCorruptError`. One wait covers every inline writer (one dict read when nothing is
    # in flight); a lane thread never waits (its jobs are the ordered ones). Past
    # `LANE_WAIT_SECONDS` the write is REFUSED, never made out of order.
    def _await_deferred(self, conversation_id: str) -> None:
        job = self._deferred.get(conversation_id)
        if job is not None and not on_lane_thread() and not settle([job]):
            raise LogWriteError(
                "an earlier deferred write of this tree is still running"
            )

    def has_writer(self, conversation_id: str) -> bool:
        """True while *conversation_id* is live in this log: appended to or opened, not released.

        Its writer may be closed while it idles (``max_open_writers``); the id is still owned.
        """
        with self._guard:
            return conversation_id in self._live

    def open_existing(self, conversation_id: str) -> int:
        """Take the writer of an EXISTING log and return its last ``seq``.

        The writer is not pinned: under a small ``max_open_writers`` an append of another
        conversation can evict it and so drop the lock.

        Raises ``FileNotFoundError`` for an id with no log, ``LogLockedError`` when another
        process or ``EventLog`` holds the lock or the id is already live in THIS log,
        ``LogCorruptError`` for a damaged log and ``LogWriteError`` for a closed log.
        """
        check_conversation_id(conversation_id)
        # Take the writer lock here, before the caller reads the log; never fold first and lock after, and never create a file, lock or directory for an unknown id.
        with self._guard:
            if self._closed:
                raise LogWriteError("the event log is closed")
            if conversation_id in self._live:
                raise LogLockedError(
                    f"log {conversation_id}{LOG_SUFFIX} already has a live writer in this EventLog"
                )
            self._trim(1)
            return self._open(conversation_id, create=False).last_seq

    def _envelope(
        self, conversation_id: str, kind: Any, frame: Any, fields: Mapping[str, Any]
    ) -> dict[str, Any]:
        event_type = EventType.from_string(kind)
        if type(frame) is not int or frame < 0:
            raise EventPayloadError(f"frame is an int of 0 or more, got {frame!r:.40}")
        reserved = sorted(_RESERVED_FIELDS.intersection(fields))
        if reserved:
            raise EventPayloadError(f"the log assigns {reserved}; they are not fields")
        # Every event passes here, so the privacy level is applied here: never filter in the producers, keep a `*_ref` at `shape` or infer the level from a missing ref.
        payload = dict(fields) if self.stores_values else shape_only(event_type, fields)
        envelope = {
            **to_jsonable(payload),
            "ts": _timestamp(),
            "conversation_id": conversation_id,
            "frame": frame,
            "type": event_type.value,
        }
        if not self.stores_values:
            envelope[LEVEL_KEY] = self._privacy.value
        return envelope

    def append(
        self,
        conversation_id: str,
        type: EventType | str,
        *,
        frame: int = 0,
        checkpoint: bool | None = None,
        held: bool = False,
        **fields: Any,
    ) -> int:
        """Append one event and return its ``seq`` (1-based, contiguous per tree).

        *type* is an ``EventType`` or its wire string (``ValueError`` otherwise); *frame* is
        the stack index (root 0). *fields* pass through ``to_jsonable`` but NOT through the
        secret filter, and an envelope key among them is ``EventPayloadError``. *checkpoint*
        ``None`` takes ``is_checkpoint``; a checkpoint is fsynced before this returns. With
        *held*, an id this log no longer holds raises ``LogReleasedError`` and nothing is
        written or opened: the check and the append are one step against ``release``.

        Raises ``LogWriteError`` (the act this event guards must not run), ``LogLockedError``
        (another writer holds the id) and ``LogCorruptError`` (a damaged existing log).
        """
        self._await_deferred(conversation_id)
        event = self._envelope(conversation_id, type, frame, fields)
        with self._lease(conversation_id, held=held) as writer:  # checks the id
            if checkpoint is None:
                checkpoint = is_checkpoint(event["type"], event)
            return writer.append(event, checkpoint=checkpoint)

    def append_batch(
        self,
        conversation_id: str,
        events: Sequence[Mapping[str, Any]],
        *,
        frame: int = 0,
        checkpoint: bool | None = None,
    ) -> list[int]:
        """Append *events* in ONE write and return their contiguous ``seq`` numbers.

        Each event is a mapping with ``type``, an optional ``frame`` and fields. At most one
        fsync (when any is a checkpoint, or *checkpoint* is True). NOT crash atomic: after a
        kill a whole-line prefix of the batch may exist.
        """
        # nothing is created until something is written; a bad id still raises
        if not events:
            check_conversation_id(conversation_id)
            return []
        self._await_deferred(conversation_id)
        envelopes = []
        for item in events:
            if "type" not in item:
                raise EventPayloadError("a batch event needs a type")
            fields = {k: v for k, v in item.items() if k not in ("type", "frame")}
            envelopes.append(
                self._envelope(
                    conversation_id, item["type"], item.get("frame", frame), fields
                )
            )
        if checkpoint is None:
            checkpoint = any(is_checkpoint(e["type"], e) for e in envelopes)
        with self._lease(conversation_id) as writer:
            return writer.append_many(envelopes, checkpoint=checkpoint)

    def read(
        self, conversation_id: str, *, since_seq: int = 0
    ) -> Iterator[dict[str, Any]]:
        """Yield the committed events of one tree with ``seq > since_seq``, in ``seq`` order.

        A missing log yields nothing, a newline-less tail is ignored and a damaged log raises
        ``LogCorruptError``. Never repairs or writes; safe beside an open writer.
        """
        check_conversation_id(conversation_id)
        try:
            for event in self._lines.read(conversation_id):
                if event["seq"] > since_seq:
                    yield event
        except FileNotFoundError:
            return

    def query(
        self,
        conversation_id: str,
        *,
        types: Iterable[EventType | str] | None = None,
        frame: int | None = None,
        since_seq: int = 0,
        until_seq: int | None = None,
        limit: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield the events of one tree that match every given filter, in ``seq`` order.

        *types* (members or wire strings, ``ValueError`` for an unknown one), *frame*, the
        range ``since_seq < seq <= until_seq`` and at most *limit* events. Read-only and
        lazy: the scan stops at *until_seq* or *limit*. ``None`` means no filter.
        """
        wanted = (
            None
            if types is None
            else frozenset(EventType.from_string(t).value for t in types)
        )
        count = 0
        if limit is not None and limit <= 0:
            return
        for event in self.read(conversation_id, since_seq=since_seq):
            if until_seq is not None and event["seq"] > until_seq:
                return
            if wanted is not None and event["type"] not in wanted:
                continue
            if frame is not None and event["frame"] != frame:
                continue
            count += 1
            yield event
            if limit is not None and count >= limit:
                return

    def conversation_ids(self) -> list[str]:
        """Return the ids that have a log, sorted; foreign file names are ignored."""
        return self._lines.ids()

    def _refuse_values(self, what: str) -> None:
        if not self.stores_values:
            raise EventPayloadError(f"this log is at level shape and stores no {what}")

    def _redacted(self, kind: RedactionKind | str | None, value: Any) -> Any:
        """*value* through the hook when one is set (``kind`` is then required), else as it is."""
        if self._redact is None:
            return value
        if kind is None:
            raise EventPayloadError(
                "a redaction hook is set: name the kind of the value"
            )
        return run_redaction(self._redact, kind, value)

    def put_blob(self, data: bytes) -> str:
        """Store *data* in the blob store and return its ``sha256:`` reference.

        Refused (``EventPayloadError``) at level ``shape`` and while a redaction hook is set:
        bytes cannot be redacted, and a producer must reach blobs through ``put_json``.
        """
        self._refuse_values("blob")
        if self._redact is not None:
            raise EventPayloadError(
                "a redaction hook is set: store JSON, not raw bytes"
            )
        return self._blobs.put(data)

    def put_json(self, value: Any, *, kind: RedactionKind | str | None = None) -> str:
        """Store the canonical JSON of *value* (``EventPayloadError`` when too deep or not JSON).

        With a hook the stored value is what the hook returned for *kind* (a
        ``RedactionKind``, then required); at level ``shape`` it refuses.
        """
        self._refuse_values("blob")
        return self._blobs.put_json(self._redacted(kind, value))

    def digest_json(self, value: Any) -> str:
        """Return the reference ``put_json`` gives *value* with no hook, storing nothing.

        A ``shape`` log compares two of them in memory to tell a rolled-back turn from an
        abandoned one; the digest is never written.
        """
        return blob_ref(canonical_json(value, what="blob payload"))

    def get_blob(self, ref: str) -> bytes:
        """Return the bytes of *ref*, re-hashed (``LogCorruptError`` when missing or altered)."""
        return self._blobs.get(ref)

    def get_json(self, ref: str) -> Any:
        """Return the JSON value of blob *ref*; ``LogCorruptError`` if it is not JSON or too deep.

        ``RecursionError`` and ``MemoryError`` of the parser count as corruption.
        """
        data = self._blobs.get(ref)
        try:
            value = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError, MemoryError) as exc:
            raise LogCorruptError(
                f"blob {ref[:19]} is not valid JSON ({type(exc).__name__})"
            ) from None
        if not check_depth(value, MAX_PAYLOAD_DEPTH):
            raise LogCorruptError(
                f"blob {ref[:19]} nests deeper than {MAX_PAYLOAD_DEPTH} levels"
            )
        return value

    def unknown_tool_calls(self, conversation_id: str) -> list[dict[str, Any]]:
        """Return the tool calls of one tree that have no result, as ``unknown`` (never retried)."""
        return unresolved_tool_calls(self.read(conversation_id))

    def prune(
        self,
        *,
        max_age_seconds: float | None = None,
        max_logs: int | None = None,
        blob_grace_seconds: float = 3600.0,
        dry_run: bool = False,
    ) -> PruneReport:
        """Delete old logs, then the blobs no remaining log names; the default deletes nothing.

        A log is a candidate when its file mtime is *max_age_seconds* old or more than
        *max_logs* newer logs exist; one whose writer lock is held or that is live in this
        log is skipped (``logs_busy``). Then blobs that nothing remaining names and that are
        older than *blob_grace_seconds* go. *dry_run* deletes nothing but still takes and
        gives back the writer lock of each candidate. Meant for a root with NO active writer
        on the same blobs: a blob put again between the last check and the delete is lost.
        ``ValueError`` for a negative limit, ``EventLogError`` for a log in memory.
        """
        if self.root is None:
            raise EventLogError(
                "prune ages the files of a directory log: build the log with a "
                "directory (EventLog(root)), or drop(conversation_id) on this one"
            )
        with self._guard:
            live = frozenset(self._live)  # an idle live conversation has a free lock
        return prune_root(
            self.root,
            max_age_seconds=max_age_seconds,
            max_logs=max_logs,
            blob_grace_seconds=blob_grace_seconds,
            dry_run=dry_run,
            skip_ids=live,
        )

    def release(self, conversation_id: str) -> None:
        """Close and forget the writer of one id (a finished tree); a later append reopens it.

        Also the recovery of a poisoned writer. The release runs behind the lane jobs
        already queued for the tree and the caller waits for it (at most
        ``LANE_WAIT_SECONDS``), so the id holds no writer, file or lock when this returns.
        """
        release = partial(self._release_now, conversation_id)
        settle([self._lanes.after(conversation_id, release)])

    def drop(self, conversation_id: str) -> None:
        """Release one id of a log in memory and forget its lines and the blobs only they
        named. ``EventLogError`` for a directory log: its files go through ``prune``."""
        if not isinstance(self._lines, MemoryStore):
            raise EventLogError(
                "drop forgets a conversation of a log in memory (EventLog()); the "
                "files of a directory log go through prune(max_age_seconds=...)"
            )
        self.release(conversation_id)
        self._lines.drop(conversation_id)

    def _release_now(self, conversation_id: str) -> None:
        with self._guard:
            writer = self._writers.pop(conversation_id, None)
            self._live.pop(conversation_id, None)
        if writer is not None:
            writer.close()

    def close(self) -> None:
        """Close every writer and refuse later appends. Idempotent; the files stay.

        Each lane closes ITS writers behind the jobs already queued, so every queued job
        meets the writer it was queued against; ``close`` waits as ``release`` does.
        """
        with self._guard:
            if self._closed:
                return
            self._closed = True
        settle(self._lanes.shutdown(self._close_lane))

    def _close_lane(self, lane: int) -> None:
        """Pop and close the writers of one lane, as they stand when the job runs."""
        with self._guard:
            ids = [cid for cid in self._live if self._lanes.lane_of(cid) == lane]
            writers = [w for cid in ids if (w := self._writers.pop(cid, None))]
            for cid in ids:
                del self._live[cid]
        for writer in writers:
            writer.close()

    def __enter__(self) -> EventLog:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
