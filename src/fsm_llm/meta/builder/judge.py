"""The judge of one build reply and the repair text of its verdict.

``judge_reply`` assembles a reply (``assembly.assemble_reply``) and checks what it assembled;
``repair_text`` is what a repair round tells the model about a verdict that did not stand. Both
are plain functions of their arguments: the meta FSM's handler (``handlers.py``) maps a verdict to
context keys, and the op lane of ``fsm_llm.meta.design`` reads it directly.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from fsm_llm.core.verify.check import check_fsm, with_fix
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.meta.builders.executables import Draft, Target
from fsm_llm.meta.constants import MetaBuildOutcome
from fsm_llm.meta.definitions import ArtifactType

from .assembly import assemble_reply


@dataclass(frozen=True)
class Verdict:
    """What one build reply came to: ``outcome`` is a ``MetaBuildOutcome``, ``errors`` the lines
    that fault it, ``warnings`` the draft's own and then the check's, ``draft`` what was assembled
    (``None`` for a verdict made without an assembly)."""

    outcome: str
    errors: list[str]
    warnings: list[str]
    draft: Draft | None

    @property
    def artifact(self) -> dict[str, Any] | None:
        """The assembled document, ``None`` for a verdict made without an assembly."""
        return None if self.draft is None else self.draft.document


def judge_reply(
    artifact_type: ArtifactType,
    text: str,
    *,
    targets: Iterable[Target] = (),
    lookup: Callable[[], Callable[[str], Any]] | None = None,
    roles: RoleFacts | None = None,
    repair_open: bool = False,
) -> Verdict:
    """Assemble and judge the build reply ``text``.

    The reply is untrusted: a JSON-schema echo or a wrong-typed field is a ``malformed``
    verdict whose errors name the problem. ``targets`` and ``lookup`` give the allow-list and
    the base patterns of a workflow or agent (``lookup`` is called for an agent only).
    ``roles`` is the operator's facts (``None``: a reply's roles are ignored): the SAME facts
    go to the assembly and to ``check_fsm(catalog=)``, as at every other check of the build.
    ``repair_open`` lets a warning worth a round end as ``repair``.
    """
    outcome, errors, draft = assemble_reply(
        artifact_type,
        text,
        roles,
        targets,
        lookup() if lookup and artifact_type == ArtifactType.AGENT else None,
    )
    errors = [*errors, *draft.errors]
    warnings: list[str] = []
    if artifact_type == ArtifactType.FSM and outcome != MetaBuildOutcome.MALFORMED:
        # The real check (loader, validator, data flow, liveness, hollow and silent
        # states) over the assembled FSM. Its errors join the verdict only when the
        # assembly found none: the builder's own load already named a loader failure, and
        # an edge it dropped makes the flow findings a cascade. Its warnings never
        # invalidate a build. `check_fsm` never raises, as the judging handler must not.
        # DECISION plan-2026-11-28T175224-276ef57a/D-004: `check_fsm` is the one verdict
        # (loop, save, validate route). Do NOT run the flow analyses or `FSMValidator`
        # beside it here, and do NOT turn a warning into an invalid build.
        report = check_fsm(draft.document, catalog=roles)
        warnings = report.warnings
        if outcome == MetaBuildOutcome.VALID and not report.is_valid:
            outcome, errors = MetaBuildOutcome.INVALID, [*errors, *report.errors]
        elif outcome == MetaBuildOutcome.VALID and report.needs_repair and repair_open:
            # A warning is worth a round only while the driver has one to spend:
            # REPAIR takes the same failure edge as INVALID (D-016 of plan 276ef57a).
            outcome = MetaBuildOutcome.REPAIR
    return Verdict(outcome, errors, [*draft.progress.warnings, *warnings], draft)


def repair_text(
    outcome: Any,
    artifact_type: Any,
    errors: Iterable[str],
    artifact: Any,
    roles: RoleFacts | None = None,
) -> str:
    """The findings of a judged build, one per line, for ``prompts.repair_turn``.

    The assembly's own errors when it found any (the checks would only add the cascade of
    a dropped item, as the judge does), else the check's lines of the assembled FSM. A
    workflow or agent has only errors: the judge's verdict already holds the check of the
    document (``validate_complete``), so its lines are the report. ``roles`` is the operator's
    facts: the SAME ones the judge passed to ``check_fsm(catalog=)``, or the lines the model is
    told to fix would disagree with the verdict. The arguments are the fields of a ``Verdict``
    or the values a context holds for one, so none is trusted to be present.
    """
    lines = list(dict.fromkeys(errors))
    if (
        outcome == MetaBuildOutcome.MALFORMED
        or not isinstance(artifact, dict)
        or artifact_type != "fsm"
    ):
        return "\n".join(map(with_fix, lines))
    report = check_fsm(artifact, catalog=roles)
    own = [e for e in lines if e not in {*report.errors, *report.warnings}]
    return "\n".join(map(with_fix, own)) if own else report.repair_text()
