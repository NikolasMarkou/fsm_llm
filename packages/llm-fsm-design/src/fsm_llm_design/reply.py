"""What a design session says back: ``DesignReply`` and ``DesignSnapshot``.

Plain data. ``DesignSnapshot.as_dict()`` is the ``design`` object the monitor page reads: a key
added there is a wire contract change, and so is a ``ReplyKind`` value. The kinds: ``collect``
(a turn before the first build), ``build`` (the first accepted build), ``edit`` (an accepted
change, a new version), ``no_change`` (the change gave the draft as it was), ``not_applied``
(the change did not go through; the draft stands), ``command`` (a command that did what it was
asked) and ``refused`` (one that could not).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

__all__ = ["DesignReply", "DesignSnapshot", "ReplyKind"]


class ReplyKind(str, Enum):
    """What a ``DesignReply`` is; the wire strings are the values."""

    COLLECT = "collect"
    BUILD = "build"
    EDIT = "edit"
    NO_CHANGE = "no_change"
    NOT_APPLIED = "not_applied"
    COMMAND = "command"
    REFUSED = "refused"

    @classmethod
    def from_string(cls, value: str) -> ReplyKind:
        """The member whose value is ``value`` (exact match); ``ValueError`` for anything else."""
        try:
            return cls(value)
        except ValueError:
            raise ValueError(
                f"unknown reply kind {value!r}; expected one of "
                f"{', '.join(m.value for m in cls)}"
            ) from None


@dataclass(frozen=True)
class DesignSnapshot:
    """The state of a design session as the page shows it.

    Before the first build ``active`` is false. ``diff`` is set only when the call that made
    the snapshot compared two versions; ``run`` is the report of the last try while the
    version it ran is current; ``progress`` is always ``None`` here (the route reads the
    holder).
    """

    active: bool = False
    kind: str | None = None
    loaded_name: str | None = None
    session_name: str | None = None
    editable: bool = False
    editable_reason: str = ""
    model_label: str = ""
    banner: str = ""
    versions: list[dict[str, Any]] = field(default_factory=list)
    can_undo: bool = False
    can_redo: bool = False
    suggestions: list[dict[str, Any]] = field(default_factory=list)
    check: dict[str, Any] | None = None
    diff: dict[str, Any] | None = None
    run: dict[str, Any] | None = None
    progress: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        """A deep copy of the snapshot as the ``design`` object of the wire contract."""
        return copy.deepcopy(
            {
                "active": self.active,
                "kind": self.kind,
                "loaded_name": self.loaded_name,
                "session_name": self.session_name,
                "editable": self.editable,
                "editable_reason": self.editable_reason,
                "model_label": self.model_label,
                "banner": self.banner,
                "versions": self.versions,
                "can_undo": self.can_undo,
                "can_redo": self.can_redo,
                "suggestions": self.suggestions,
                "check": self.check,
                "diff": self.diff,
                "run": self.run,
                "progress": self.progress,
            }
        )


@dataclass(frozen=True)
class DesignReply:
    """One answer of the session.

    ``design`` is the snapshot taken after the call (a copy) and ``version`` the current
    version number, ``None`` before the first build. ``reason`` is a short code for a caller
    to branch on, ``""`` unless set: of ``save``, ``invalid`` (check errors), ``changed``
    (the library entry changed since this session loaded or saved it) or ``exists`` (a name
    this session does not own); of a fix of a test run, ``bound`` (the try's own time bound).
    """

    text: str
    kind: ReplyKind
    design: dict[str, Any]
    version: int | None = None
    reason: str = ""
