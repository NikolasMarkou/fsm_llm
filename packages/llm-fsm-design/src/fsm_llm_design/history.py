"""
The version list of a draft: ``DraftVersion`` records and the ``DraftHistory`` that holds them.

No model call, no I/O. The history is a list with a cursor: ``append`` adds a version after the
cursor (the redo branch is dropped) and at most ``HISTORY_CAP`` versions are kept (the oldest
drop first). A new version is numbered one more than the current one, so a version dropped by
the cap leaves the later ones numbered as they were. Documents are deep-copied on the way in
and on the way out of a ``DraftVersion``, so a caller never changes a stored version.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

from fsm_llm.text import safe_text

from .checks import KINDS

__all__ = [
    "HISTORY_CAP",
    "SOURCES",
    "DraftHistory",
    "DraftVersion",
    "VersionEntry",
]

# The most versions a history keeps (a long chat must stay bounded, and the spec already
# embodies the older changes).
HISTORY_CAP = 20
# "idea" is written by no command any more; an older session file may hold it
SOURCES = ("build", "refine", "fix", "idea", "load", "adopt")
_CHANGE_CHARS = 60


@dataclass(frozen=True, kw_only=True)
class DraftVersion:
    """One version of a draft. Immutable; ``artifact`` returns a fresh deep copy on every read.

    ``document`` is the document as compiled (read it through ``artifact``), ``spec`` the
    model's compact spec text (``None`` for a document that has none), ``change`` the change
    text that made this version, ``source`` one of ``SOURCES`` and ``created`` seconds since
    the epoch.
    """

    number: int
    kind: str
    document: Mapping[str, Any] = field(repr=False, hash=False)
    spec: str | None = field(default=None, repr=False)
    requirements: Iterable[str] = ()
    change: str = ""
    source: str = "build"
    warnings: Iterable[str] = ()
    is_valid: bool = True
    created: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {self.source!r}")
        if not isinstance(self.document, Mapping):
            raise ValueError("document must be a mapping (the document as a dict)")
        object.__setattr__(self, "document", copy.deepcopy(dict(self.document)))
        object.__setattr__(self, "requirements", tuple(self.requirements))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    @property
    def artifact(self) -> dict[str, Any]:
        """A deep copy of the stored document."""
        return copy.deepcopy(dict(self.document))


@dataclass(frozen=True)
class VersionEntry:
    """One row of a ``/versions`` view. ``change`` is one safe line (``safe_text``, cut at
    ``_CHANGE_CHARS``)."""

    number: int
    source: str
    change: str
    is_valid: bool
    is_current: bool
    created: float


class DraftHistory:
    """A capped, undoable list of ``DraftVersion``.

    A move of the cursor never changes the list, so the versions after the cursor stay for
    ``redo`` until the next ``append``. ``ValueError`` for a bad cap and, from ``append``, for
    an unknown kind or source or an artifact that is no mapping.
    """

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
        """Grows by one at every change of the list or the cursor: two reads with the same
        revision saw the same history."""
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
            document=artifact,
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
        """Move the cursor to version ``number``; ``None`` (and no move) when it is not kept or
        is a bool or a non-int."""
        if isinstance(number, bool) or not isinstance(number, int):
            return None
        for index, version in enumerate(self._versions):
            if version.number == number:
                self._cursor = index
                self._revision += 1
                return version
        return None

    def restore(self, versions: Iterable[DraftVersion], current_number: int) -> None:
        """Replace the history by ``versions`` with the cursor on ``current_number``.

        ``ValueError`` and nothing changed unless they are ``DraftVersion`` records numbered
        consecutively upward, at most ``cap`` of them, and one has the number
        ``current_number``.
        """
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
