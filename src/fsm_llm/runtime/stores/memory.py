"""The in-memory store of the event log: the lines and the blobs of a log with no directory.

``MemoryStore`` is the twin of ``JsonlStore`` and of ``BlobStore`` in one object: the same
canonical JSON and the same content addresses, kept in two dicts and lost with the process.
Nothing is opened, locked or fsynced, and the byte caps of a file (one line, one blob) do
not apply. A blob lives while a line names it or a ``put`` of it still waits for its line.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from fsm_llm.runtime.blobs import blob_ref
from fsm_llm.runtime.constants import BLOB_REF_RE, LOG_FORMAT_VERSION
from fsm_llm.runtime.events import (
    EventPayloadError,
    LogCorruptError,
    canonical_json,
)

_REF_BYTES = re.compile(BLOB_REF_RE.pattern.encode("ascii"))


class MemoryWriter:
    """The writer of one in-memory log: what ``EventLog`` asks of a ``JsonlWriter``."""

    poisoned = False  # an append is one list extend: it cannot fail half way

    def __init__(self, store: MemoryStore, lines: list[bytes]) -> None:
        self._store = store
        self._lines = lines

    @property
    def last_seq(self) -> int:
        """The ``seq`` of the last event (0 for an empty log)."""
        return len(self._lines)

    @property
    def resume_point(self) -> tuple[int, int, int]:
        """``(last seq, 0, 0)``: there is no file to tell from another."""
        return (len(self._lines), 0, 0)

    def append_many(
        self, events: Sequence[Mapping[str, Any]], *, checkpoint: bool = False
    ) -> list[int]:
        """Append *events* and return their ``seq`` numbers; *checkpoint* has nothing to sync."""
        return self._store.extend(self._lines, events)

    def append(self, event: Mapping[str, Any], *, checkpoint: bool = False) -> int:
        """Append *event* and return its ``seq``."""
        return self.append_many([event])[0]

    def close(self) -> None:
        """Nothing is held: the lines stay in the store until ``MemoryStore.drop``."""


class MemoryStore:
    """Lines per conversation tree and content-addressed blobs, in memory.

    Thread safe behind one leaf lock. A blob is deleted when the last line naming it is
    dropped, unless a ``put`` of it still waits for its line; a blob whose line was never
    written stays.
    """

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._lines: dict[str, list[bytes]] = {}
        self._blobs: dict[str, bytes] = {}
        self._named: dict[str, int] = {}  # blob reference -> the lines that name it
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
            lines = self._lines.get(conversation_id)
            if lines is None:
                if not create:
                    raise FileNotFoundError(conversation_id)
                lines = self._lines[conversation_id] = []
        return MemoryWriter(self, lines)

    def extend(
        self, lines: list[bytes], events: Sequence[Mapping[str, Any]]
    ) -> list[int]:
        """Number, encode and append *events* to *lines*; a refused event appends nothing."""
        with self._guard:
            first = len(lines) + 1
            encoded = [
                canonical_json(
                    {**event, "v": LOG_FORMAT_VERSION, "seq": seq}, what="event"
                )
                for seq, event in enumerate(events, first)
            ]
            lines.extend(encoded)
            self._count(encoded, True)
        return list(range(first, first + len(events)))

    # A put holds its blob until a line names it: never delete on a zero count alone, or a drop deletes the blob another conversation just put again.
    def _count(self, lines: Iterable[bytes], added: bool) -> None:
        """Count the references *lines* name, as *added* or as dropped (under ``_guard``)."""
        for line in lines:
            for found in _REF_BYTES.findall(line):
                ref = found.decode("ascii")
                named, loose = self._named.get(ref, 0), self._loose.get(ref, 0)
                if added:
                    self._named[ref] = named + 1
                    if loose > 1:
                        self._loose[ref] = loose - 1
                    else:
                        self._loose.pop(ref, None)
                elif named > 1:
                    self._named[ref] = named - 1
                else:
                    self._named.pop(ref, None)
                    if not loose:
                        self._blobs.pop(ref, None)

    def read(self, conversation_id: str) -> Iterator[dict[str, Any]]:
        """Yield the events of one id as they stand at the first ``next()``.

        ``FileNotFoundError`` there for an unknown id, as ``read_events`` for a missing file.
        """
        with self._guard:
            lines = self._lines.get(conversation_id)
            if lines is None:
                raise FileNotFoundError(conversation_id)
            lines = list(lines)
        for line in lines:
            yield json.loads(line)

    def ids(self) -> list[str]:
        """The ids that have lines, sorted."""
        with self._guard:
            return sorted(self._lines)

    def drop(self, conversation_id: str) -> None:
        """Forget the lines of one id and every blob only they named."""
        with self._guard:
            self._count(self._lines.pop(conversation_id, ()), False)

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
