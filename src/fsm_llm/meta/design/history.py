"""
The version list of a draft: ``DraftVersion`` records and the ``DraftHistory`` that holds them.

No model call, no I/O. A version is an immutable record of one accepted draft (the document as
compiled, the spec text it came from, the requirements that produced it, the change text, where
it came from and what the checker said). The history is a list with a cursor: ``append`` adds a
version after the cursor (the redo branch is dropped), ``undo`` and ``redo`` move the cursor,
and at most ``HISTORY_CAP`` versions are kept (the oldest drop first).

Interface contract
------------------
``DraftHistory(cap=HISTORY_CAP, clock=time.time)``
  ``append(*, kind, artifact, spec=None, requirements=(), change="", source="build",
  warnings=(), is_valid=True) -> DraftVersion`` records a version and returns it; the number is
  one more than the number of the current version (1 for the first), so the numbers along the
  list are consecutive and a version dropped by the cap leaves the later ones numbered as they
  were. ``ValueError`` for an unknown kind or source, a non-dict artifact or a bad cap.
  ``current`` is the version at the cursor or ``None`` when empty. ``undo()`` and ``redo()``
  move the cursor and return the new current version, or ``None`` and no move when there is
  nothing to undo or redo. ``goto(number)`` moves the cursor to the version with that number
  (``None`` and no move for a number that is not kept, a bool or a non-int); it never changes
  the list, so the versions after the cursor stay for ``redo`` until the next ``append``.
  ``can_undo``, ``can_redo``, ``get(number)`` (``None`` when absent),
  ``entries()`` (the rows of a ``/versions`` view), ``render()`` (the same as text),
  ``versions`` (all versions, oldest first), ``len()`` and ``reset()``.
  ``revision`` is a whole number that grows by one at every change of the list or the cursor
  (``append``, a move of ``undo``, ``redo`` or ``goto``, ``reset``, ``restore``): two reads with the
  same revision saw the same history (the durable session writes its file when it moved).
  ``restore(versions, current_number)`` replaces the whole history with versions kept elsewhere (a
  design session file): ``ValueError`` and nothing changed unless they are ``DraftVersion`` records
  numbered consecutively upward, at most ``cap`` of them, and one has the number ``current_number``.

Documents are deep-copied on the way in and on the way out of a ``DraftVersion``, so a caller
that edits the dict it handed in, or the dict it read, never changes a stored version.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import FrozenInstanceError, dataclass
from itertools import pairwise
from typing import Any

from fsm_llm.text import safe_text

__all__ = [
    "HISTORY_CAP",
    "KINDS",
    "SOURCES",
    "DraftHistory",
    "DraftVersion",
    "VersionEntry",
]

# The most versions a history keeps (D-011 of plan 030aea07: the prompt of a long chat must not
# grow toward the 30000-character cap, and the spec already embodies the older changes).
HISTORY_CAP = 20
KINDS = ("fsm", "workflow", "agent")
SOURCES = ("build", "refine", "fix", "idea", "undo-parent", "load", "adopt")
_CHANGE_CHARS = 60


class DraftVersion:
    """One version of a draft. Immutable; ``artifact`` returns a fresh deep copy on every read.

    Fields: ``number``, ``kind`` (``fsm``, ``workflow`` or ``agent``), ``artifact`` (the
    document as compiled), ``spec`` (the model's compact spec text, ``None`` for a document
    that has none), ``requirements`` (a tuple of texts), ``change`` (the change text that made
    this version), ``source`` (one of ``SOURCES``), ``warnings`` (a tuple of texts),
    ``is_valid`` and ``created`` (seconds since the epoch).
    """

    __slots__ = (
        "_artifact",
        "change",
        "created",
        "is_valid",
        "kind",
        "number",
        "requirements",
        "source",
        "spec",
        "warnings",
    )
    number: int
    kind: str
    spec: str | None
    requirements: tuple[str, ...]
    change: str
    source: str
    warnings: tuple[str, ...]
    is_valid: bool
    created: float
    _artifact: dict[str, Any]

    def __init__(
        self,
        *,
        number: int,
        kind: str,
        artifact: Mapping[str, Any],
        spec: str | None = None,
        requirements: Iterable[str] = (),
        change: str = "",
        source: str = "build",
        warnings: Iterable[str] = (),
        is_valid: bool = True,
        created: float = 0.0,
    ) -> None:
        if isinstance(number, bool) or not isinstance(number, int) or number < 1:
            raise ValueError(f"number must be an int of at least 1, got {number!r}")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        if not isinstance(artifact, Mapping):
            raise ValueError("artifact must be a mapping (the document as a dict)")
        if spec is not None and not isinstance(spec, str):
            raise ValueError("spec must be a string or None")
        # One door for every field: object.__setattr__ because __setattr__ refuses.
        put = object.__setattr__
        put(self, "number", number)
        put(self, "kind", kind)
        put(self, "_artifact", copy.deepcopy(dict(artifact)))
        put(self, "spec", spec)
        put(self, "requirements", tuple(str(r) for r in requirements))
        put(self, "change", str(change))
        put(self, "source", source)
        put(self, "warnings", tuple(str(w) for w in warnings))
        put(self, "is_valid", bool(is_valid))
        put(self, "created", float(created))

    @property
    def artifact(self) -> dict[str, Any]:
        """A deep copy of the stored document."""
        return copy.deepcopy(self._artifact)

    def __setattr__(self, name: str, value: object) -> None:
        raise FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise FrozenInstanceError(f"cannot delete field {name!r}")

    def _key(self) -> tuple[Any, ...]:
        return (
            self.number,
            self.kind,
            json.dumps(self._artifact, sort_keys=True, default=str),
            self.spec,
            self.requirements,
            self.change,
            self.source,
            self.warnings,
            self.is_valid,
            self.created,
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, DraftVersion) and self._key() == other._key()

    def __hash__(self) -> int:
        return hash(self._key())

    def __repr__(self) -> str:
        return (
            f"DraftVersion(number={self.number}, kind={self.kind!r}, "
            f"source={self.source!r}, is_valid={self.is_valid})"
        )


@dataclass(frozen=True)
class VersionEntry:
    """One row of a ``/versions`` view. ``change`` is one safe line (control characters
    stripped, ``[ ] < >`` defanged, cut at 60 characters)."""

    number: int
    source: str
    change: str
    is_valid: bool
    is_current: bool
    created: float


class DraftHistory:
    """A capped, undoable list of ``DraftVersion``. See the module docstring for the contract."""

    def __init__(
        self, cap: int = HISTORY_CAP, clock: Callable[[], float] = time.time
    ) -> None:
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError(f"cap must be an int of at least 1, got {cap!r}")
        self._cap = cap
        self._clock = clock
        self._versions: list[DraftVersion] = []
        self._cursor = -1  # index of the current version, -1 when empty
        self._revision = 0

    @property
    def cap(self) -> int:
        return self._cap

    def __len__(self) -> int:
        return len(self._versions)

    @property
    def versions(self) -> tuple[DraftVersion, ...]:
        """Every kept version, oldest first (the redo branch included)."""
        return tuple(self._versions)

    @property
    def revision(self) -> int:
        """Grows at every change of the list or the cursor; see the module contract."""
        return self._revision

    @property
    def current(self) -> DraftVersion | None:
        return self._versions[self._cursor] if self._versions else None

    @property
    def can_undo(self) -> bool:
        return self._cursor > 0

    @property
    def can_redo(self) -> bool:
        return 0 <= self._cursor < len(self._versions) - 1

    def append(
        self,
        *,
        kind: str,
        artifact: Mapping[str, Any],
        spec: str | None = None,
        requirements: Iterable[str] = (),
        change: str = "",
        source: str = "build",
        warnings: Iterable[str] = (),
        is_valid: bool = True,
    ) -> DraftVersion:
        """Record a version after the current one and make it current. Everything after the
        cursor (the redo branch) is dropped; past the cap the oldest versions are dropped."""
        number = self._versions[self._cursor].number + 1 if self._versions else 1
        version = DraftVersion(
            number=number,
            kind=kind,
            artifact=artifact,
            spec=spec,
            requirements=requirements,
            change=change,
            source=source,
            warnings=warnings,
            is_valid=is_valid,
            created=self._clock(),
        )
        del self._versions[self._cursor + 1 :]
        self._versions.append(version)
        if len(self._versions) > self._cap:
            del self._versions[: len(self._versions) - self._cap]
        self._cursor = len(self._versions) - 1
        self._revision += 1
        return version

    def undo(self) -> DraftVersion | None:
        """Move to the previous version; ``None`` (and no move) when at the oldest."""
        if not self.can_undo:
            return None
        self._cursor -= 1
        self._revision += 1
        return self._versions[self._cursor]

    def redo(self) -> DraftVersion | None:
        """Move to the next version; ``None`` (and no move) when at the newest."""
        if not self.can_redo:
            return None
        self._cursor += 1
        self._revision += 1
        return self._versions[self._cursor]

    def goto(self, number: int) -> DraftVersion | None:
        """Move the cursor to version ``number``; ``None`` (and no move) when it is not kept."""
        if isinstance(number, bool) or not isinstance(number, int):
            return None
        for index, version in enumerate(self._versions):
            if version.number == number:
                self._cursor = index
                self._revision += 1
                return version
        return None

    def restore(self, versions: Iterable[DraftVersion], current_number: int) -> None:
        """Replace the history by ``versions`` with the cursor on ``current_number``."""
        kept = list(versions)
        if not kept or len(kept) > self._cap:
            raise ValueError(f"a history holds 1 to {self._cap} versions")
        if not all(isinstance(v, DraftVersion) for v in kept):
            raise ValueError("a history holds DraftVersion records")
        if any(b.number != a.number + 1 for a, b in pairwise(kept)):
            raise ValueError("the version numbers must be consecutive")
        at = [i for i, v in enumerate(kept) if v.number == current_number]
        if not at:
            raise ValueError(f"no version is numbered {current_number!r}")
        self._versions = kept
        self._cursor = at[0]
        self._revision += 1

    def get(self, number: int) -> DraftVersion | None:
        for version in self._versions:
            if version.number == number:
                return version
        return None

    def entries(self) -> tuple[VersionEntry, ...]:
        """The rows of a ``/versions`` view, oldest first, one per kept version."""
        return tuple(
            VersionEntry(
                number=v.number,
                source=v.source,
                change=safe_text(v.change, _CHANGE_CHARS),
                is_valid=v.is_valid,
                is_current=i == self._cursor,
                created=v.created,
            )
            for i, v in enumerate(self._versions)
        )

    def render(self) -> str:
        """The ``/versions`` view as text: one line per version, ``*`` marks the current one."""
        if not self._versions:
            return "No versions yet."
        lines = []
        for e in self.entries():
            mark = "*" if e.is_current else " "
            state = "valid" if e.is_valid else "invalid"
            tail = f"  {e.change}" if e.change else ""
            lines.append(f"{mark} {e.number:>2}  {e.source:<11} {state:<7}{tail}")
        return "\n".join(lines)

    def reset(self) -> None:
        """Forget every version."""
        self._versions.clear()
        self._cursor = -1
        self._revision += 1
