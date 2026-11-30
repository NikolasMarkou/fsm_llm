"""``WorkflowArtifactBuilder``: incrementally builds a workflow EXECUTABLE (plan 276ef57a,
D-039; before it the artifact was a spec nothing loaded).

The builder holds the compact spec (steps with an ``id``, the executable they ``run`` and what they
``read``); ``to_dict()`` is the compiled document (``executables.compile_workflow``) and
``validate_complete()`` is the real check of it (``check_document``: V1 to V7 and the data-flow rule).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, ClassVar

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.core.fsm_library import LibraryError, safe_name
from fsm_llm.core.verify.check import CheckReport
from fsm_llm.text import safe_text

from .base import ArtifactBuilder
from .executables import CLOSING_STEP, Target, check_document, compile_workflow


def _step_name(text: str) -> str:
    """``text`` as a step id (``safe_name``), or the stripped text when it has no such form."""
    text = text.strip()
    if text == "input":
        return text
    try:
        return safe_name(text)
    except LibraryError:
        return text


def _is_name(text: str) -> bool:
    try:
        return safe_name(text) == text
    except LibraryError:
        return False


class WorkflowArtifactBuilder(ArtifactBuilder):
    """Incrementally builds a workflow document over an allow-list of ``targets``."""

    def __init__(self, targets: Iterable[Target] = ()) -> None:
        """``targets``: the executables a step may run (an operator's allow-list); none means no
        step can pass the check."""
        super().__init__()
        self.targets = {t.id: t for t in targets}
        self.name: str | None = None
        self.description: str | None = None
        self.steps: list[dict[str, Any]] = []

    @property
    def artifact_type(self) -> ArtifactType:
        return ArtifactType.WORKFLOW

    # -- Mutation methods ---------------------------------------------------

    def set_overview(self, name: str, description: str) -> WorkflowArtifactBuilder:
        """Set the workflow name and description."""
        self.name = name.strip()
        self.description = description.strip()
        return self

    def add_step(
        self, step_id: str, run: str, reads: str | Sequence[str] = "input"
    ) -> WorkflowArtifactBuilder:
        """Add a step that runs the executable ``run`` on ``reads``: ``input`` and/or earlier step ids.

        ``reads`` is a list (a string is split at commas); each source becomes one labelled part of
        the step's one input, in the order given, repeats dropped, none meaning ``input``. Steps run in
        the order added. A step id has the ``safe_name`` grammar (letters, digits, ``-`` and ``_``,
        1 to 64, lower-cased, spaces become ``-``), the same for a source. Raises ``BuilderError``
        for an empty, repeated or ungrammatical id, the id of the closing step, an empty ``run`` or
        a source that is neither ``input`` nor an earlier step.
        """
        # DECISION plan-2026-11-28T175224-276ef57a/D-077
        # A step id reaches the label `Result of step <id>` of a LATER step's input (D-071), so it
        # is a validated identifier, never model text: the `safe_name` grammar, here and nowhere
        # else (a bracket, an angle or a sentence in an id was only defanged and capped before).
        # Do NOT accept free text as an id, do NOT normalize some ids and not others (a source is
        # read through the same rule), and do NOT label a step with the model's words.
        raw, run = step_id.strip(), run.strip()
        sources = reads.split(",") if isinstance(reads, str) else reads
        reads = [_step_name(r) for r in sources if r.strip()]
        reads = list(dict.fromkeys(reads)) or ["input"]
        earlier = [s["id"] for s in self.steps]
        if not raw:
            raise BuilderError("Step id cannot be empty", action="add_step")
        step_id = _step_name(raw)
        if not _is_name(step_id):
            raise BuilderError(
                f"Step id '{safe_text(raw, 40)}' is not an identifier: use 1 to 64 letters, "
                "digits, '-' or '_', starting with a letter or a digit",
                action="add_step",
            )
        if step_id in earlier or step_id == CLOSING_STEP:
            raise BuilderError(
                f"Step id '{step_id}' is "
                + (
                    "reserved for the closing step"
                    if step_id == CLOSING_STEP
                    else "used twice"
                )
                + "; give each step its own id",
                action="add_step",
            )
        if not run:
            raise BuilderError(
                f"Step '{step_id}' names no executable in 'run'", action="add_step"
            )
        for source in reads:
            if source != "input" and source not in earlier:
                raise BuilderError(
                    f"Step '{step_id}' reads '{source}', which is not 'input' or an earlier "
                    f"step id ({', '.join(earlier) or 'no step yet'})",
                    action="add_step",
                )
        self.steps.append({"id": step_id, "run": run, "reads": reads})
        return self

    def remove_step(self, step_id: str) -> WorkflowArtifactBuilder:
        """Remove a step and every step after it that reads it (it would read nothing). A missing
        item is a no-op; returns self."""
        gone = {step_id}
        kept: list[dict[str, Any]] = []
        for step in self.steps:
            if step["id"] in gone or set(step["reads"]) & gone:
                gone.add(step["id"])
            else:
                kept.append(step)
        self.steps = kept
        return self

    # -- Serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Produce the workflow document."""
        return compile_workflow(
            self.name or "Unnamed Workflow",
            self.description or "",
            self.steps,
            {t.id: t.takes for t in self.targets.values()},
        )

    def _report(self) -> CheckReport:
        return check_document(self.to_dict(), self.targets)

    # -- Validation ---------------------------------------------------------

    def validate_partial(self) -> list[str]:
        warnings: list[str] = []
        if not self.name:
            warnings.append("Workflow name not set")
        if not self.steps:
            warnings.append("No steps defined yet")
        else:
            warnings.extend(self._report().warnings)
        return warnings

    def validate_complete(self) -> list[str]:
        """Return the errors of the check of the compiled document; an empty list means it loads."""
        errors: list[str] = []
        if not self.name:
            errors.append("Workflow name is required")
        if not self.steps:
            errors.append("At least one step is required")
        return errors or self._report().errors

    def get_missing_fields(self) -> list[str]:
        missing: list[str] = []
        if not self.name:
            missing.append("Workflow name")
        if not self.steps:
            missing.append("At least one step")
        return missing

    _TOTAL_REQUIRED: ClassVar[int] = 2  # a name, a step

    def _lines(self, width: int | None = None) -> list[str]:
        return [
            f"  - {s['id']}: runs {s['run'][:width]}, reads {', '.join(s['reads'])}"
            for s in self.steps
        ]

    def _get_minimal_summary(self) -> str:
        chain = " -> ".join(s["id"] for s in self.steps) or "none yet"
        return "\n".join(
            [
                "=== Workflow Builder Status ===",
                f"Name: {self.name or '(not set)'}",
                f"Steps ({len(self.steps)}): {chain}",
                *self._missing_line(),
            ]
        )

    def _get_standard_summary(self) -> str:
        return "\n".join(
            [
                "=== Workflow Builder Status ===",
                f"Name: {self.name or '(not set)'}",
                f"Steps ({len(self.steps)}):",
                *self._lines(MetaDefaults.SUMMARY_LINE_WIDTH),
                *self._missing_line(),
            ]
        )

    def _get_full_summary(self) -> str:
        return "\n".join(
            [
                "=== Workflow Builder Status ===",
                f"Name: {self.name or '(not set)'}",
                f"Description: {self.description or '(not set)'}",
                f"Steps ({len(self.steps)}, run in this order):",
                *self._lines(),
                *self._still_missing_lines(),
            ]
        )
