"""
What a design session says back: ``DesignReply`` and ``DesignSnapshot`` (plan 030aea07, step 10).

Plain data, no model call, no I/O. A ``DesignReply`` is the text one call of the session
answers with, its ``ReplyKind`` and the ``design`` object the monitor page reads (the
``DesignSnapshot`` of the moment, as a JSON-ready dict). ``DesignSnapshot.as_dict`` is the
wire shape of ``findings/design-contract.md`` of the plan: the page and the server build to
that file, so a key added here is a contract change.

Interface contract
------------------
``ReplyKind``
  a closed ``str`` Enum, the wire strings are the values: ``collect`` (a turn before the first
  build), ``build`` (the first accepted build, version 1), ``edit`` (an accepted change, a new
  version), ``no_change`` (the change gave the draft it already was; no version), ``not_applied``
  (the change did not go through: refused, invalid, an outage, an unreadable draft; the draft
  stands), ``command`` (a command that did what it was asked) and ``refused`` (a command that
  could not: nothing to undo, no such version). ``from_string`` refuses an unknown value.
``DesignReply(text, kind, design, version=None, reason="")``
  frozen. ``text`` is plain text for a person; ``design`` is ``DesignSnapshot.as_dict()`` taken
  after the call (a copy: changing it changes nothing); ``version`` is the number of the current
  version after the call, ``None`` before the first build; ``reason`` is a short code a caller can
  branch on when the text alone would not do (``save`` only: ``invalid`` for a draft with check
  errors, ``changed`` for a library entry changed since this session loaded or saved it, ``exists``
  for a name this session does not own), else ``""``.
``DesignSnapshot``
  frozen; ``as_dict()`` returns a deep copy with exactly the keys ``active``, ``kind``,
  ``loaded_name``, ``session_name`` (the name the session is kept under, ``None`` when it is not kept;
  step 22), ``editable``, ``editable_reason``, ``model_label``, ``banner``, ``versions``,
  ``can_undo``, ``can_redo``, ``suggestions``, ``ideas``, ``ideas_note``, ``check``, ``diff``, ``run`` and ``progress``.
  Before the first build ``active`` is false, ``kind`` and ``check`` are ``None`` and the lists are
  empty. ``diff`` is ``None`` unless the call that made the snapshot compared two versions; ``run``
  is the report of the last try while the version it ran is the current one (so any snapshot after a
  try holds it, not only the reply of the try itself); ``progress`` is always ``None`` here (the
  route reads the holder).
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
    """The state of a design session as the page shows it; see the module contract."""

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
    ideas: list[dict[str, Any]] = field(default_factory=list)
    ideas_note: str = ""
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
                "ideas": self.ideas,
                "ideas_note": self.ideas_note,
                "check": self.check,
                "diff": self.diff,
                "run": self.run,
                "progress": self.progress,
            }
        )


@dataclass(frozen=True)
class DesignReply:
    """One answer of the session; see the module contract."""

    text: str
    kind: ReplyKind
    design: dict[str, Any]
    version: int | None = None
    reason: str = ""
