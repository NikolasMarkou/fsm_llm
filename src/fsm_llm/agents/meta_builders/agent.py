"""``AgentArtifactBuilder``: incrementally builds an agent PRESET (plan 276ef57a, iteration 2, step 14).

An agent here is a ``pattern`` document that extends an allowed base pattern with a task template and
option defaults: a prompt over a fixed pattern, never a tool-using agent (a tool is Python code nobody
supplies to a built file, and the built document names no model). The builder holds the compact spec;
``to_dict()`` is the compiled document (``executables.compile_agent``) and ``validate_complete()`` is
the real check of it (``check_document``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any, ClassVar

from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.core.verify.check import CheckReport

from .base import ArtifactBuilder
from .executables import REQUEST_PLACEHOLDER, Target, check_document, compile_agent


class AgentArtifactBuilder(ArtifactBuilder):
    """Incrementally builds an agent preset over an allow-list of base patterns."""

    def __init__(
        self,
        bases: Iterable[Target] = (),
        lookup: Callable[[str], Any] | None = None,
    ) -> None:
        """``bases``: the patterns the agent may extend; ``lookup``: their envelopes
        (``executables.bases_lookup``), without which no preset can load."""
        super().__init__()
        self.bases = {t.id: t for t in bases}
        self.lookup = lookup
        self.name: str | None = None
        self.description: str | None = None
        self.extends: str | None = None
        self.task_template: str | None = None
        self.options: dict[str, Any] = {}

    @property
    def artifact_type(self) -> ArtifactType:
        return ArtifactType.AGENT

    # -- Mutation methods ---------------------------------------------------

    def set_overview(self, name: str, description: str) -> AgentArtifactBuilder:
        """Set the agent name and description."""
        self.name = name.strip()
        self.description = description.strip()
        return self

    def set_base(self, extends: str) -> AgentArtifactBuilder:
        """Set the pattern the agent extends. Raises ``BuilderError`` for an empty id or one that is
        not one of the allowed bases."""
        extends = extends.strip()
        if not extends or (self.bases and extends not in self.bases):
            raise BuilderError(
                f"Unknown pattern '{extends}'. Valid: {', '.join(sorted(self.bases))}",
                action="set_base",
            )
        self.extends = extends
        return self

    def set_task(self, task_template: str) -> AgentArtifactBuilder:
        """Set the task text the agent is given; ``{{request}}`` marks where the user's text goes."""
        self.task_template = task_template.strip()
        return self

    def set_option(self, name: str, value: Any) -> AgentArtifactBuilder:
        """Set the default of one option of the base (the check refuses one the base lacks)."""
        if not name.strip():
            raise BuilderError("Option name cannot be empty", action="set_option")
        self.options[name.strip()] = value
        return self

    def remove_option(self, name: str) -> AgentArtifactBuilder:
        """Remove an option default. A missing item is a no-op; returns self."""
        self.options.pop(name, None)
        return self

    # -- Serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Produce the agent preset document."""
        return compile_agent(
            self.name or "Unnamed Agent",
            self.description or "",
            self.extends or "",
            self.task_template or "",
            self.options,
        )

    def _report(self) -> CheckReport:
        return check_document(self.to_dict(), self.bases, self.lookup)

    # -- Validation ---------------------------------------------------------

    def validate_partial(self) -> list[str]:
        # The base pattern's own flow warnings are not the preset's to fix: none is repeated here.
        return [] if self.extends else ["Pattern not set"]

    def validate_complete(self) -> list[str]:
        """Return the errors of the check of the compiled document; an empty list means it loads."""
        errors: list[str] = []
        if not self.name:
            errors.append("Agent name is required")
        if not self.extends:
            errors.append("The pattern to extend is required")
        if not self.task_template:
            errors.append("The task text is required")
        elif f"{{{{{REQUEST_PLACEHOLDER}}}}}" not in self.task_template:
            errors.append(
                f"The task text must contain {{{{{REQUEST_PLACEHOLDER}}}}} where the user's "
                "text goes"
            )
        return errors or self._report().errors

    def get_missing_fields(self) -> list[str]:
        missing: list[str] = []
        if not self.name:
            missing.append("Agent name")
        if not self.extends:
            missing.append("Pattern")
        if not self.task_template:
            missing.append("Task text")
        return missing

    _TOTAL_REQUIRED: ClassVar[int] = 3  # a name, a pattern, a task text

    def _get_minimal_summary(self) -> str:
        return "\n".join(
            [
                "=== Agent Builder Status ===",
                f"Name: {self.name or '(not set)'} | Pattern: {self.extends or '(not set)'}",
                *self._missing_line(),
            ]
        )

    def _get_standard_summary(self) -> str:
        return "\n".join(
            [
                "=== Agent Builder Status ===",
                f"Name: {self.name or '(not set)'}",
                f"Pattern: {self.extends or '(not set)'}",
                f"Options: {self.options or 'none'}",
                *self._missing_line(),
            ]
        )

    def _get_full_summary(self) -> str:
        return "\n".join(
            [
                "=== Agent Builder Status ===",
                f"Name: {self.name or '(not set)'}",
                f"Description: {self.description or '(not set)'}",
                f"Pattern: {self.extends or '(not set)'}",
                f"Options: {self.options or 'none'}",
                f"Task text: {self.task_template or '(not set)'}",
                *self._still_missing_lines(),
            ]
        )
