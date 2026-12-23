"""The in-memory store of the event log: the lines and the blobs of a log with no directory.

``MemoryStore`` is the twin of ``JsonlStore`` and of ``BlobStore`` in one object: the same
events and the same content addresses, kept in dicts and lost with the process. Nothing is
opened, locked or fsynced, an event is kept as the mapping the log built and encoded only
when it is read, and the byte caps of a file (one line, one blob) do not apply. A blob
lives while a line names it or a ``put`` of it still waits for its line.

With ``history=False`` a tree keeps its lines but only the blobs its latest finished turn
still needs (``_Needed``): what a fold of the log as it stands reads, and nothing older.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fsm_llm.runtime.blobs import blob_ref
from fsm_llm.runtime.constants import BLOB_REF_RE, LOG_FORMAT_VERSION
from fsm_llm.runtime.events import (
    EventPayloadError,
    EventType,
    LogCorruptError,
    canonical_json,
)
from fsm_llm.runtime.stores.session import ReplayFrame, event_ref
from fsm_llm.runtime.stores.stack import move_stack, stack_refs

_REF_PREFIX = "sha256:"
_TURN_END = EventType.TURN_END.value
#: The event that asks for a blob until the event that answers it: type, the field that names
#: the blob, the field that identifies the pair, and the answer with the field naming it.
_AWAITED = (
    (EventType.NOTICE_SEND, "payload_ref", "seq", EventType.NOTICE_DELIVER, "send_seq"),
    (EventType.TOOL_CALL, "arguments_ref", "call_id", EventType.TOOL_RESULT, "call_id"),
    (EventType.RUN_START, "record_ref", "handle", EventType.RUN_END, "handle"),
)
_ASKS = {ask.value: (ref, key) for ask, ref, key, _, _ in _AWAITED}
_ANSWERS = {answer.value: (ask.value, key) for ask, _, _, answer, key in _AWAITED}


def _refs(event: Mapping[str, Any]) -> Iterator[str]:
    """Yield every blob reference *event* names, at any depth, once per mention."""
    stack: list[Any] = list(event.values())
    while stack:
        node = stack.pop()
        if type(node) is str:
            if _REF_PREFIX in node:
                yield from BLOB_REF_RE.findall(node)
        elif type(node) is dict:
            stack.extend(node.values())
        elif type(node) is list:
            stack.extend(node)


class _Needed:
    """The blobs a fold of one tree would read, kept current event by event.

    The stack moves by the fold's own step (``stack.move_stack``); a notice not delivered,
    a tool call with no result and a run with no end keep the blob their first event named.
    """

    def __init__(self) -> None:
        self.frames: list[ReplayFrame] = []
        self.awaited: dict[tuple[str, Any], list[str]] = {}

    def feed(self, event: Mapping[str, Any]) -> None:
        """Take one appended event (``LogCorruptError`` for a stack the fold would refuse)."""
        kind = event["type"]
        if kind in _ASKS:
            name, key = _ASKS[kind]
            ref = event_ref(event, name)
            if ref is not None:
                self.awaited.setdefault((kind, event.get(key)), []).append(ref)
        elif kind in _ANSWERS:
            ask, key = _ANSWERS[kind]
            waiting = self.awaited.get((ask, event.get(key)))
            if waiting:
                del waiting[0]
        move_stack(self.frames, event)

    def refs(self) -> set[str]:
        """Every reference the tree needs as it stands."""
        refs = stack_refs(self.frames)
        for waiting in self.awaited.values():
            refs.update(waiting)
        return refs


@dataclass
class _Tree:
    """The lines of one conversation tree and what holds its blobs.

    ``lines[:released]`` no longer hold a blob: ``kept`` (what the latest finished turn
    needs) holds them instead. ``needed`` is ``None`` when every line holds for good.
    """

    lines: list[dict[str, Any]] = field(default_factory=list)
    released: int = 0
    kept: frozenset[str] = frozenset()
    needed: _Needed | None = None


class MemoryWriter:
    """The writer of one in-memory log: what ``EventLog`` asks of a ``JsonlWriter``."""

    poisoned = False  # an append is one list extend: it cannot fail half way

    def __init__(self, store: MemoryStore, tree: _Tree) -> None:
        self._store = store
        self._tree = tree

    @property
    def last_seq(self) -> int:
        """The ``seq`` of the last event (0 for an empty log)."""
        return len(self._tree.lines)

    @property
    def resume_point(self) -> tuple[int, int, int]:
        """``(last seq, 0, 0)``: there is no file to tell from another."""
        return (len(self._tree.lines), 0, 0)

    def append_many(
        self, events: Sequence[Mapping[str, Any]], *, checkpoint: bool = False
    ) -> list[int]:
        """Append *events* and return their ``seq`` numbers; *checkpoint* has nothing to sync."""
        return self._store.extend(self._tree, events)

    def append(self, event: Mapping[str, Any], *, checkpoint: bool = False) -> int:
        """Append *event* and return its ``seq``."""
        return self.append_many([event])[0]

    def close(self) -> None:
        """Nothing is held: the lines stay in the store until ``MemoryStore.drop``."""


class MemoryStore:
    """Lines per conversation tree and content-addressed blobs, in memory.

    Thread safe behind one leaf lock. A blob is deleted when the last line naming it is
    dropped or released, unless a ``put`` of it still waits for its line; a blob whose line
    was never written stays. *history* False releases, at each ``turn/end``, every line of
    the tree so far and keeps only the blobs ``_Needed`` names.
    """

    def __init__(self, *, history: bool = True) -> None:
        self.history = history
        self._guard = threading.Lock()
        self._trees: dict[str, _Tree] = {}
        self._blobs: dict[str, bytes] = {}
        self._named: dict[str, int] = {}  # blob reference -> the lines that hold it
        self._loose: dict[str, int] = {}  # blob reference -> puts no line named yet

    def writer(
        self,
        conversation_id: str,
        *,
        create: bool,
        expect: tuple[int, int, int] | None = None,
    ) -> MemoryWriter:
        """The writer of one id; ``FileNotFoundError`` for an unknown id unless *create*."""
        with self._guard:
            tree = self._trees.get(conversation_id)
            if tree is None:
                if not create:
                    raise FileNotFoundError(conversation_id)
                tree = _Tree(needed=None if self.history else _Needed())
                self._trees[conversation_id] = tree
        return MemoryWriter(self, tree)

    def extend(self, tree: _Tree, events: Sequence[Mapping[str, Any]]) -> list[int]:
        """Number and append *events* to *tree* as they are (the log built them for it)."""
        with self._guard:
            first = len(tree.lines) + 1
            lines = [
                {**event, "v": LOG_FORMAT_VERSION, "seq": seq}
                for seq, event in enumerate(events, first)
            ]
            tree.lines.extend(lines)
            self._hold(lines, 1)
            if tree.needed is not None:
                self._keep_latest(tree, tree.needed, lines)
        return list(range(first, first + len(events)))

    # A put holds its blob until a line names it: never delete on a zero count alone, or a drop deletes the blob another conversation just put again.
    def _hold(self, lines: Iterable[Mapping[str, Any]], step: int) -> None:
        """Add *step* (1 or -1) for every reference *lines* name (under ``_guard``)."""
        for line in lines:
            for ref in _refs(line):
                self._move(ref, step, named_by_line=True)

    def _move(self, ref: str, step: int, *, named_by_line: bool = False) -> None:
        held, loose = self._named.get(ref, 0) + step, self._loose.get(ref, 0)
        if held > 0:
            self._named[ref] = held
            # a line that names the blob answers one put that waited for it
            if named_by_line and step > 0:
                if loose > 1:
                    self._loose[ref] = loose - 1
                else:
                    self._loose.pop(ref, None)
        else:
            self._named.pop(ref, None)
            if not loose:
                self._blobs.pop(ref, None)

    # Without history a tree holds the blobs of its latest finished turn only: release the lines at each turn/end, never earlier (a fork of the turn that just ended reads them) and never by guessing what a fold reads.
    def _keep_latest(
        self, tree: _Tree, needed: _Needed, lines: Sequence[Mapping[str, Any]]
    ) -> None:
        """Feed *lines* to *needed*; at a ``turn/end`` release every line so far and hold
        what a fold still reads instead. A stack the fold would refuse stops the releasing
        of that tree for good: it then keeps everything it gets."""
        try:
            for line in lines:
                needed.feed(line)
        except Exception:
            tree.needed = None
            return
        if all(line["type"] != _TURN_END for line in lines):
            return
        kept = frozenset(needed.refs())
        for ref in kept:
            self._move(ref, 1)
        self._hold(tree.lines[tree.released :], -1)
        for ref in tree.kept:
            self._move(ref, -1)
        tree.released, tree.kept = len(tree.lines), kept

    def read(self, conversation_id: str) -> Iterator[dict[str, Any]]:
        """Yield the events of one id as they stand at the first ``next()``, each through
        the encoding of a log line, so a read gives what a directory log gives.

        ``FileNotFoundError`` there for an unknown id, as ``read_events`` for a missing file.
        """
        with self._guard:
            tree = self._trees.get(conversation_id)
            if tree is None:
                raise FileNotFoundError(conversation_id)
            lines = list(tree.lines)
        for line in lines:
            yield json.loads(canonical_json(line, what="event"))

    def ids(self) -> list[str]:
        """The ids that have lines, sorted."""
        with self._guard:
            return sorted(self._trees)

    def drop(self, conversation_id: str) -> None:
        """Forget the lines of one id and every blob only they held."""
        with self._guard:
            tree = self._trees.pop(conversation_id, None)
            if tree is not None:
                self._hold(tree.lines[tree.released :], -1)
                for ref in tree.kept:
                    self._move(ref, -1)

    def put(self, data: bytes) -> str:
        """Keep *data* and return its reference (``EventPayloadError`` unless bytes)."""
        if not isinstance(data, bytes):
            raise EventPayloadError(f"a blob is bytes, got {type(data).__name__}")
        ref = blob_ref(data)
        with self._guard:
            self._blobs[ref] = data
            self._loose[ref] = self._loose.get(ref, 0) + 1
        return ref

    def put_json(self, value: Any) -> str:
        """Keep the canonical JSON of *value* and return its reference."""
        return self.put(canonical_json(value, what="blob payload"))

    def get(self, ref: str) -> bytes:
        """The bytes of *ref*; ``EventPayloadError`` for no reference, ``LogCorruptError``
        for a blob that is not here."""
        if not isinstance(ref, str) or not BLOB_REF_RE.fullmatch(ref):
            raise EventPayloadError(f"not a blob reference: {ref!r:.80}")
        with self._guard:
            data = self._blobs.get(ref)
        if data is None:
            raise LogCorruptError(f"blob {ref[:19]} is missing")
        return data
