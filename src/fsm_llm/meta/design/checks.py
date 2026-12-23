"""
The one place a draft is judged: ``check_draft(kind, document, ...) -> DraftCheck``.

No model call. An FSM goes through ``check_fsm``; a workflow or agent goes through
``check_executable`` at origin ``model`` with exactly the allow-list and bases a library save
uses (``save_policy``), so a draft the session calls valid is a draft a save accepts.
``plain`` is the one defang of this package: every echo of document text goes through it.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.core.verify.check import (
    CheckFinding,
    CheckReport,
    check_executable,
    check_fsm,
    with_fix,
)
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.meta.builders.executables import (
    agent_bases,
    bases_lookup,
    default_registry,
    workflow_targets,
)
from fsm_llm.text import capped_lines, safe_text

__all__ = [
    "KINDS",
    "MAX_RENDER_CHARS",
    "DraftCheck",
    "DraftFinding",
    "check_draft",
    "plain",
    "save_policy",
]

KINDS = ("fsm", "workflow", "agent")
MAX_RENDER_CHARS = 2000
_WHERE_CHARS = 60
_TEXT_CHARS = 300
_RESERVE = 40  # room kept for the "and K more" line


def plain(value: object, cap: int = _TEXT_CHARS) -> str:
    """``value`` as one safe line (``safe_text`` with backticks defanged too), cut at ``cap``;
    ``""`` for a non-string."""
    return safe_text(value, cap).replace("`", "'") if isinstance(value, str) else ""


@functools.lru_cache(maxsize=256)
def _repairable(code: str) -> bool:
    """Whether the checker asks a model to repair a finding of ``code``: read from the checker
    itself (``CheckReport.needs_repair``), so the set is never copied here."""
    probe = CheckFinding("warning", code, "", "")
    return CheckReport("", (probe,)).needs_repair


@dataclass(frozen=True)
class DraftFinding:
    """One defect of a draft. Every text is already defanged and capped.

    ``where`` is the state id (``""`` for the document), ``fix`` the repair hint (``""`` when it
    has none) and ``repairable`` false for a note that is shown and never asked of the model.
    """

    severity: str
    code: str
    where: str
    message: str
    fix: str
    repairable: bool

    def line(self) -> str:
        """The finding as one line: ``message`` and, when there is one, ``(fix)``."""
        return f"{self.message} ({self.fix})" if self.fix else self.message

    def as_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "where": self.where,
            "message": self.message,
            "fix": self.fix,
            "repairable": self.repairable,
        }


def where_of(state: str) -> str:
    """A state id as a suggestion names it (``Suggestion.where``): defanged and cut at
    ``_WHERE_CHARS``. A reader that matches a ``CheckFinding`` to a suggestion keys it by this."""
    return plain(state, _WHERE_CHARS)


def _finding(f: CheckFinding) -> DraftFinding:
    fix = f.fix
    if not fix:  # a core message that names the defect and not the fix (``with_fix``)
        fixed = with_fix(f.message)
        if fixed != f.message:
            fix = fixed[len(f.message) + 2 : -1]
    return DraftFinding(
        severity=f.severity,
        code=plain(f.code, 40),
        where=where_of(f.state),
        message=plain(f.message),
        fix=plain(fix),
        repairable=_repairable(f.code),
    )


@dataclass(frozen=True)
class DraftCheck:
    """The verdict on one draft: ``report`` is the ``CheckReport``, read through views whose
    text is defanged. ``is_valid`` means no error (what a build calls valid); ``needs_repair``
    an error or a warning worth a model round."""

    kind: str
    report: CheckReport

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")

    @property
    def is_valid(self) -> bool:
        return self.report.is_valid

    @property
    def needs_repair(self) -> bool:
        return self.report.needs_repair

    @property
    def findings(self) -> tuple[DraftFinding, ...]:
        return tuple(_finding(f) for f in self.report.findings)

    @property
    def errors(self) -> tuple[DraftFinding, ...]:
        return tuple(f for f in self.findings if f.severity == "error")

    @property
    def warnings(self) -> tuple[DraftFinding, ...]:
        return tuple(f for f in self.findings if f.severity == "warning")

    @property
    def info(self) -> tuple[str, ...]:
        return tuple(plain(line) for line in self.report.info)

    def render(self, cap: int = MAX_RENDER_CHARS) -> str:
        """The verdict as plain text: a status line, then one line per error and warning
        (``code (where): message``), cut at ``cap`` characters with an ``and K more`` line."""
        status = "valid" if self.is_valid else "not valid"
        found = [*self.errors, *self.warnings]
        head = (
            f"The {self.kind} is {status}: {len(self.errors)} error(s), "
            f"{len(self.warnings)} warning(s)."
        )
        rows = [
            f"- {f.severity} {f.code}{f' ({f.where})' if f.where else ''}: {f.line()}"
            for f in found
        ]
        lines = [head, *capped_lines(rows, cap, _RESERVE, used=len(head) + 1)]
        return "\n".join(lines)[:cap]

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready: ``kind``, ``is_valid``, ``needs_repair``, ``errors`` and ``warnings`` (the
        ``DraftFinding.as_dict`` rows) and ``info``."""
        return {
            "kind": self.kind,
            "is_valid": self.is_valid,
            "needs_repair": self.needs_repair,
            "errors": [f.as_dict() for f in self.errors],
            "warnings": [f.as_dict() for f in self.warnings],
            "info": list(self.info),
        }


def save_policy(
    kind: str,
    registry: ExecutableRegistry | None = None,
    only: Iterable[str] = (),
) -> dict[str, Any]:
    """The ``allow`` and ``bases`` keywords of a save of ``kind``.

    A workflow may name the targets the build was offered (``workflow_targets``, narrowed by
    ``only``), an agent extends the bases (``agent_bases``); callables and tools are never allowed.
    ``{}`` for an FSM. ``ValueError`` for an unknown kind or an ``only`` id that does not qualify.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "fsm":
        return {}
    registry = default_registry() if registry is None else registry
    targets = (
        workflow_targets(registry, only)
        if kind == "workflow"
        else agent_bases(registry)
    )
    return {
        "allow": {
            "executables": [t.id for t in targets],
            "callables": [],
            "tools": [],
        },
        "bases": bases_lookup(registry),
    }


def check_draft(
    kind: str,
    document: Any,
    *,
    registry: ExecutableRegistry | None = None,
    only: Iterable[str] = (),
    roles: RoleFacts | None = None,
) -> DraftCheck:
    """Judge ``document`` as a draft of ``kind``.

    ``document`` is anything (a non-document is a finding, never a raise) and is never changed.
    ``registry`` and ``only`` are those of ``save_policy``; ``roles`` is the operator's facts
    (an FSM only; ``None`` judges nothing about the host). ``ValueError`` for an unknown kind
    or an ``only`` id that does not qualify.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "fsm":
        return DraftCheck(kind, check_fsm(document, catalog=roles))
    policy: Mapping[str, Any] = save_policy(kind, registry, only)
    return DraftCheck(kind, check_executable(document, origin="model", **policy))
