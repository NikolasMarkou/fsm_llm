"""``AgentVerdict``: the verdict of a finished ``Agent`` run.

A mixin of ``Agent``. Status and reason are the engine's reading of the document; this adds
the answer (by the rule a pattern's ``PatternSpec`` names in ``pattern_answers.RULES``), the
public outputs and the detail.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, cast

from pydantic import BaseModel

from fsm_llm import API
from fsm_llm.agents.constants import (
    RESULT_DROPPED_CONTEXT_KEYS,
    ContextKeys,
    StopReason,
)
from fsm_llm.agents.outcome import (
    RunTrace,
    build_trace,
    standard_answer,
    stop_reason_of,
)
from fsm_llm.agents.pattern_answers import RULES, Rules
from fsm_llm.agents.pattern_chain import raw_context
from fsm_llm.agents.pattern_specs import spec_of
from fsm_llm.agents.settings import AgentSettings
from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF
from fsm_llm.core.results import RunResult
from fsm_llm.engine.kinds.frames import FrameView
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.logging import logger

__all__ = ["AgentVerdict"]


class AgentVerdict:
    """The verdict methods of ``Agent``."""

    config: AgentSettings
    envelope: Any

    def _verdict(
        self,
        api: API | FrameView,
        result: RunResult,
        data: Mapping[str, Any],
        agent_type: str,
    ) -> RunResult:
        """The verdict on a run that reached its end.

        *result* is the engine's ``RunResult`` and *data* the public context.
        """
        conversation_id = result.handle or ""
        final_state = str(result.detail.get("final_state", ""))
        steps = int(result.detail.get("steps", 0))
        final_context = dict(data)
        status, reason = result.status, result.reason
        cut = {"reply": final_context.get(ContextKeys.ANSWER_TRUNCATED) is True}
        if conversation_id in api.list_active_conversations():
            cut |= raw_context(api, conversation_id).get(CONTEXT_KEY_CUT_OFF) or {}
        elif api.fsm_definition.states[final_state].transitions:
            # closed from outside: no final state was reached, so it is a forced stop, not an answer
            final_context[ContextKeys.FORCED_STOP_REASON] = StopReason.ENDED.value
            status, reason = Status.ABORTED, None
        replies = [result.answer] if result.answer else []
        answer = self._extract_answer(
            final_context, replies, list(self.envelope.body.agent_block.answer_keys)
        )
        facts = self._run_facts(final_context, steps)
        stop_reason = stop_reason_of(status, final_context, cut)
        if status is not Status.OK:
            logger.warning(
                f"Agent '{agent_type}' ended without success ({stop_reason.value}); "
                "shipping its last answer."
            )
        outputs = self._public_outputs(final_context)
        return result.model_copy(
            update={
                "status": status,
                "reason": reason,
                "answer": answer,
                "outputs": outputs,
                "detail": {
                    **result.detail,
                    "stop_reason": stop_reason.value,
                    **facts,
                },
            }
        )

    def _run_facts(self, context: dict[str, Any], steps: int) -> dict[str, Any]:
        """What a run did, for its ``detail``: the iterations, the tools and the trace."""
        trace = self._build_trace(context, steps)
        return {
            "iterations_used": trace.total_iterations,
            "tools_used": trace.tools_used,
            "trace": trace.dump(),
        }

    def _public_outputs(self, context: Mapping[str, Any]) -> dict[str, Any]:
        """The public context of a run (``RunResult.outputs``), as a new dict.

        The verifier of the verify variant gets the same view while the run is still
        open.
        """
        # The redo stash is dropped from the result here, never by an internal prefix (prompts need it).
        # `outputs` is the public context: internal-prefixed and secret-looking entries never leave the run (`fsm-llm-run` prints them); never re-inline a name test or drop this filter.
        return {
            k: v
            for k, v in context.items()
            if not has_internal_prefix(k)
            and k not in RESULT_DROPPED_CONTEXT_KEYS
            and not is_forbidden_context_entry(k, v)
        }

    @property
    def _rules(self) -> Rules:
        return RULES[spec_of(self.envelope).answer_rule]

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        """The answer by the pattern's rule, else ``standard_answer``."""
        if (rule := self._rules.answer) is not None:
            return rule(final_context, responses)
        return standard_answer(final_context, responses, extra_keys)

    def _build_trace(self, final_context: dict[str, Any], iteration: int) -> RunTrace:
        """The trace, taken after the pattern cleaned the run's final context."""
        if (clean := self._rules.clean) is not None:
            clean(final_context)
        return build_trace(final_context, iteration)

    def _try_parse_structured_output(
        self, answer: str, context: dict[str, Any] | None = None
    ) -> Any:
        """The answer as a ``config.output_schema`` instance, ``None`` if none fits.

        Sources, in order: the JSON in *answer*, context keys named like schema fields,
        JSON in the last tool observations. A ``native_fc`` run takes the answer alone: a
        context key must never stand in for what the model answered.
        """
        spec = spec_of(self.envelope)
        if spec.unparsed and getattr(self, "_options", {}).get(spec.unparsed):
            return None
        if spec.native:
            context = None
        # `AgentSettings.validate_output_schema` guarantees a non-None value is a
        # pydantic BaseModel subclass; the cast only narrows the type for mypy.
        schema = cast("type[BaseModel] | None", self.config.output_schema)
        if schema is None:
            return None

        # 1. The answer's own JSON, read BEFORE the context keys: a key named like a
        # schema field would otherwise build a valid object and hide the model's JSON.
        failure: str | None = None
        try:
            data = extract_json_from_text(answer)
            if data is None:
                data = json.loads(answer)
            if isinstance(data, dict):
                return schema(**data)
            failure = f"expected dict, got {type(data).__name__}"
        except Exception as e:
            failure = str(e)

        # 2. Context keys named like schema fields.
        # Log a diagnostic instead of swallowing the validation error: a structured_output of None otherwise gives no clue which fields failed.
        if context:
            fields = {
                k: context[k]
                for k in schema.model_fields
                if k in context and context[k] is not None
            }
            if fields:
                try:
                    return schema(**fields)
                except Exception as e:
                    logger.debug(
                        f"Structured output: context-key construction of "
                        f"{schema.__name__} failed ({e}); "
                        f"present keys={sorted(fields)}, "
                        f"schema keys={sorted(schema.model_fields)}. "
                        f"Falling back to the observations."
                    )

            # 3. Scan tool observations for JSON matching the schema
            observations = context.get("observations", [])
            if isinstance(observations, list):
                for obs in reversed(observations):
                    if not isinstance(obs, str):
                        continue
                    # Entries are formatted as "[Step n] Tool: ... | Result: ...";
                    # scan only the trailing result segment so embedded JSON is found.
                    segment = obs.rsplit("Result:", 1)[-1] if "Result:" in obs else obs
                    data = extract_json_from_text(segment)
                    if isinstance(data, dict):
                        try:
                            return schema(**data)
                        except Exception:
                            continue

        logger.warning(f"Structured output validation failed: {failure}")
        return None
