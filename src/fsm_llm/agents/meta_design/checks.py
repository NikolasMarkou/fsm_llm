"""
The one place a draft is judged: ``check_draft(kind, document, ...) -> DraftCheck``.

No model call, no I/O beyond what the registry already loaded. An FSM goes through
``check_fsm``; a workflow or agent document goes through ``check_executable`` at origin
``model`` with exactly the allow-list, bases, resolver and adapter a library save uses
(``fsm-llm-meta --library``, ``meta_cli._save``), so a draft the session calls valid is a draft
a save accepts, and a draft naming an executable that is not allowed is refused here with the
words the save would refuse it with.

Interface contract
------------------
``check_draft(kind, document, *, registry=None, only=(), adapter=None) -> DraftCheck``
  ``kind`` is ``fsm``, ``workflow`` or ``agent`` (``ValueError`` otherwise). ``document`` is
  anything (a non-document is a finding, never a raise) and is never changed. ``registry`` is the
  ``ExecutableRegistry`` the build used (the built-ins, plus a ``--executables`` directory); ``None``
  loads the built-ins. ``only`` is the ``--allow-executable`` list of a workflow save (ignored for an
  FSM and an agent, as the save ignores it); an id that does not qualify is a ``ValueError``, as in
  the save. ``adapter`` is the registry's structure check of a loaded envelope; ``None`` is what
  a save passes (``engine.executables.namespaces.adapter_problems``); pass ``lambda envelope: ()``
  to switch it off.
``save_policy(kind, registry=None, only=(), adapter=None) -> dict``
  the keywords ``allow``, ``bases``, ``resolver`` and ``adapter`` a save hands
  ``save_executable`` (empty for an FSM). One construction, so the checker and the save cannot
  disagree about what is allowed.
``DraftCheck``
  ``kind``, ``report`` (the ``CheckReport``), ``is_valid`` (no error: what a build calls valid),
  ``needs_repair`` (an error or a warning worth a model round), ``findings``, ``errors`` and
  ``warnings`` (tuples of ``DraftFinding``), ``info`` (the validator's lines, defanged),
  ``render(cap=MAX_RENDER_CHARS)`` (a short plain text) and ``as_dict()`` (JSON-ready, for the
  monitor).
``DraftFinding(severity, code, where, message, fix, repairable)``
  one defect with its text already control-stripped, defanged and capped: ``where`` is the state id
  (``""`` for the document), ``fix`` the repair hint of the finding (``""`` when it has none) and
  ``repairable`` false for a note that is shown and never asked of the model.
``plain(value, cap)``
  the one defang of this package: control-stripped, ``[ ] < >`` and backticks defanged, one line,
  cut at ``cap``. Text of a document is untrusted, so every echo goes through it.
``escape_markers(text, markers) -> str``
  ``text`` with a backslash before every line that equals one of ``markers`` (after stripping), so
  data shown to a model between marker lines can never spell one of them on a line of its own.
  Pure; the one fence rule of the ideas call and the ask call.

``check_fsm`` and ``check_executable`` never raise; neither does anything here but the two
``ValueError`` cases above.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.agents.meta_builders.executables import (
    agent_bases,
    bases_lookup,
    default_registry,
    workflow_targets,
)
from fsm_llm.core.verify.check import (
    CheckFinding,
    CheckReport,
    check_executable,
    check_fsm,
    with_fix,
)
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.namespaces import adapter_problems, namespace_resolver
from fsm_llm.text import safe_text

__all__ = [
    "KINDS",
    "MAX_RENDER_CHARS",
    "DraftCheck",
    "DraftFinding",
    "check_draft",
    "escape_markers",
    "plain",
    "save_policy",
]

KINDS = ("fsm", "workflow", "agent")
MAX_RENDER_CHARS = 2000
_WHERE_CHARS = 60
_TEXT_CHARS = 300
_RESERVE = 40  # room kept for the "and K more" line


def plain(value: object, cap: int = _TEXT_CHARS) -> str:
    """``value`` as one safe line (see the module contract); ``""`` for a non-string."""
    return safe_text(value, cap).replace("`", "'") if isinstance(value, str) else ""


def escape_markers(text: str, markers: Iterable[str]) -> str:
    """``text`` with every line that equals a marker escaped; see the module contract."""
    spelled = frozenset(markers)
    return "\n".join(
        f"\\{line}" if line.strip() in spelled else line for line in text.splitlines()
    )


@functools.lru_cache(maxsize=256)
def _repairable(code: str) -> bool:
    """Whether the checker asks a model to repair a finding of ``code``: read from the checker
    itself (``CheckReport.needs_repair``), so the set is never copied here."""
    probe = CheckFinding("warning", code, "", "")
    return CheckReport("", (probe,)).needs_repair


@dataclass(frozen=True)
class DraftFinding:
    """One defect of a draft; see the module contract. Every text is already defanged."""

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
    """The verdict on one draft; see the module contract."""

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
        lines = [
            f"The {self.kind} is {status}: {len(self.errors)} error(s), "
            f"{len(self.warnings)} warning(s)."
        ]
        used = len(lines[0]) + 1
        for i, f in enumerate(found):
            where = f" ({f.where})" if f.where else ""
            line = f"- {f.severity} {f.code}{where}: {f.line()}"
            if used + len(line) + 1 > cap - _RESERVE:
                lines.append(f"and {len(found) - i} more")
                break
            lines.append(line)
            used += len(line) + 1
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
    adapter: Callable[[Any], Iterable[str]] | None = None,
) -> dict[str, Any]:
    """The ``allow``, ``bases``, ``resolver`` and ``adapter`` keywords of a save of ``kind``.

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
        "resolver": namespace_resolver(),
        "adapter": adapter_problems if adapter is None else adapter,
    }


def check_draft(
    kind: str,
    document: Any,
    *,
    registry: ExecutableRegistry | None = None,
    only: Iterable[str] = (),
    adapter: Callable[[Any], Iterable[str]] | None = None,
    roles: RoleFacts | None = None,
) -> DraftCheck:
    """Judge ``document`` as a draft of ``kind``; see the module contract. ``roles`` is the
    operator's names-only facts (an FSM only; ``None`` judges nothing about the host)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "fsm":
        return DraftCheck(kind, check_fsm(document, catalog=roles))
    policy: Mapping[str, Any] = save_policy(kind, registry, only, adapter)
    return DraftCheck(kind, check_executable(document, origin="model", **policy))
