"""The core ``API`` of the meta-builder agent and its two primitives (``PrimitivesMixin``).

``_create_api`` builds the ``API`` over the meta document with the two tools its ``call`` states
apply: ``meta_build_request`` (the transcript of a build) and ``meta_build_judge`` (the verdict
of a reply, the repair turn and the build that stands).
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from fsm_llm import API
from fsm_llm.core.definitions.results import llm_reply
from fsm_llm.engine.api.helpers import llm_settings_for
from fsm_llm.engine.executables import bases_lookup, default_registry
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.logging import logger
from fsm_llm.meta.builders.executables import Target, agent_bases, workflow_targets
from fsm_llm.meta.constants import MetaBuildOutcome, MetaLogMessages
from fsm_llm.meta.definition import build_meta_builder_fsm
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.prompts import (
    build_artifact_prompt,
    build_review_presentation,
    repair_turn,
)
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolDefinition, ToolRegistry

from .judge import judge_reply, repair_text
from .names import _K
from .surface import _MetaBuilderSurface

# The clock of a build's seconds (a module name so a test can replace it).
_clock = time.monotonic
_WORSE = (MetaBuildOutcome.INVALID, MetaBuildOutcome.MALFORMED)
_TEXT, _LIST, _OBJECT = ({"type": t} for t in ("string", "array", "object"))


def _spec_text(text: str) -> str:
    """The JSON object of a build reply as indented text (the model's own spec), ``""`` for none."""
    spec = extract_json_from_text(text)
    return json.dumps(spec, indent=2, ensure_ascii=False) if spec else ""


class PrimitivesMixin(_MetaBuilderSurface):
    """The core ``API`` over the meta document and the primitives that write the build request
    and judge the build reply."""

    def _create_api(self) -> API:
        """The core ``API`` over the meta document, with the two build tools."""
        # An injected interface owns its timeout: core refuses connection
        # settings beside it, so the config timeout applies only to the
        # interface core builds.
        api_kwargs: dict[str, Any] = (
            dict(self._api_kwargs)
            if self._api_kwargs.get("llm_interface") is not None
            else {"timeout": self.meta_config.timeout_seconds, **self._api_kwargs}
        )
        tools = ToolRegistry()
        for name, body, description, properties in (
            (
                "meta_build_request",
                self._build_request,
                "Write the transcript of a build request.",
                {"artifact_type": _TEXT, "requirements": _LIST},
            ),
            (
                "meta_build_judge",
                self._judge_build,
                "Assemble and check a build reply; on a fault, add the repair turn.",
                {
                    "artifact_type": _TEXT,
                    "reply": _OBJECT,
                    "messages": _LIST,
                    "started": {"type": "number"},
                    "repair_open": {"type": "boolean"},
                    "standing": _OBJECT,
                },
            ),
        ):
            tools.register(
                ToolDefinition(
                    name=name,
                    description=description,
                    parameter_schema={
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                    },
                    execute_fn=body,
                    annotations=READ_ONLY_ANNOTATIONS,
                )
            )
        return API.from_definition(
            build_meta_builder_fsm(),
            tools=tools,
            **llm_settings_for(
                api_kwargs,
                model=self.meta_config.model,
                temperature=self.meta_config.temperature,
                max_tokens=self.meta_config.max_tokens,
            ),
            **api_kwargs,
        )

    def _targets_for(self, artifact_type: ArtifactType) -> tuple[Target, ...]:
        """The executables a build of ``artifact_type`` may name: the workflow step targets or the
        agent base patterns of the registry (the built-ins when the agent was given none), none for
        an FSM. Loads the built-in sources on the first call that needs them."""
        if artifact_type == ArtifactType.FSM:
            return ()
        if self._registry is None:
            self._registry = default_registry()
        if artifact_type == ArtifactType.WORKFLOW:
            return workflow_targets(self._registry, self._only)
        return agent_bases(self._registry)

    def _lookup(self) -> Callable[[str], Any]:
        """``bases=`` of the check of an agent preset: the pattern envelopes of the registry."""
        if self._registry is None:
            self._registry = default_registry()
        return bases_lookup(self._registry)

    def _build_request(
        self, artifact_type: str, requirements: list[str]
    ) -> dict[str, Any]:
        """The tool ``meta_build_request`` of the ``request`` state: the build prompt as a
        one-message transcript, and the clock reading the build's seconds are counted from.

        ``roles=None`` adds no byte to the prompt; facts add the role rules of an FSM build.
        """
        kind = ArtifactType(artifact_type)
        logger.info(MetaLogMessages.BUILD_STARTED.format(artifact_type=kind.value))
        prompt = build_artifact_prompt(
            kind, "\n".join(requirements), self._targets_for(kind), self._roles
        )
        return {
            "messages": [{"role": "user", "content": prompt}],
            "started": _clock(),
        }

    def _judge_build(
        self,
        artifact_type: str,
        reply: dict[str, Any],
        messages: list[Any],
        started: float,
        repair_open: bool,
        standing: dict[str, Any],
    ) -> dict[str, Any]:
        """The tool ``meta_build_judge`` of the ``judge`` state: judge the reply
        (``judge.judge_reply``) and give the outputs of the build that stands, by context key.

        ``verdict`` is the outcome of this reply and routes the document. The outputs are this
        reply's, or ``standing`` (the outputs in context) when this reply is invalid and a
        build accepted with warnings stands. While ``repair_open``, a reply that is not valid
        adds its repair turn to ``messages``. A return is never ``None``: a build that is not
        valid has the review text ``""``.
        """
        # The reply is untrusted data: every output is assembled on a fresh builder, nothing of it is an instruction, and no builder, type or flag is kept on the agent.
        kind = ArtifactType(artifact_type)
        text = llm_reply(reply).get("text")
        text = text if isinstance(text, str) else ""
        verdict = judge_reply(
            kind,
            text,
            targets=self._targets_for(kind),
            lookup=self._lookup,
            roles=self._roles,
            repair_open=repair_open,
        )
        draft = verdict.draft
        assert draft is not None  # judge_reply always assembles
        valid = verdict.outcome == MetaBuildOutcome.VALID
        outputs: dict[str, Any] = {
            _K.BUILD_OUTCOME: verdict.outcome,
            _K.ARTIFACT: draft.document,
            _K.BUILD_SPEC: _spec_text(text),
            _K.VALIDATION_ERRORS: verdict.errors,
            _K.REVIEW_PRESENTATION: (
                build_review_presentation(draft, kind) if valid else ""
            ),
            _K.BUILD_PROGRESS: {
                "percentage": draft.progress.percentage,
                "completed": draft.progress.completed,
                "total_required": draft.progress.total_required,
                "missing": draft.progress.missing,
                "warnings": verdict.warnings,
            },
            _K.BUILD_SUMMARY: draft.summary,
        }
        kept = standing.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.REPAIR
        if verdict.outcome in _WORSE and kept:
            logger.warning("A repair round broke the build: the earlier one stands")
            outputs = {key: standing[key] for key in outputs}
        outputs[_K.BUILD_PROGRESS] = {
            **outputs[_K.BUILD_PROGRESS],
            "repair_rounds_used": len(messages) // 2,
            "repair_seconds": round(_clock() - started, 1),
        }
        if repair_open and not valid:
            findings = repair_text(
                verdict.outcome, kind.value, verdict.errors, draft.document, self._roles
            )
            messages = [*messages, *repair_turn(text, findings)]
        return {"verdict": verdict.outcome, "messages": messages, **outputs}
