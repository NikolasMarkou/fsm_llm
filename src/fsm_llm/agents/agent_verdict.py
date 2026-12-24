"""``AgentVerdict``: the verdict of a finished ``Agent`` run.

A mixin of ``Agent``. It applies the one outcome rule of ``agents.outcome``, with the
answer and success rules a pattern's ``PatternSpec`` names in
``pattern_judges.RULES``.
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
    ErrorMessages,
    StopReason,
)
from fsm_llm.agents.outcome import (
    RunTrace,
    build_trace,
    run_outcome,
    standard_answer,
)
from fsm_llm.agents.pattern_chain import chain_cut_off, is_chain, raw_context
from fsm_llm.agents.pattern_graph import answer_marked_cut, carried_cut_off
from fsm_llm.agents.pattern_judges import RULES, Rules
from fsm_llm.agents.pattern_specs import spec_of
from fsm_llm.agents.recording import artifact_text
from fsm_llm.agents.settings import AgentSettings
from fsm_llm.agents.swarm_steps import swarm_end
from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.codes import status_of_stop_reason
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
        ended = not api.fsm_definition.states[final_state].transitions
        final_context = dict(data)
        if conversation_id not in api.list_active_conversations() and not ended:
            # closed from outside: no final state was reached, so it is a forced stop, not an answer
            final_context[ContextKeys.FORCED_STOP_REASON] = StopReason.ENDED.value
        # The last turn's cut-off record rides out in `final_context` and is judged once in `_run_outcome`; never turn it into a stop reason here or read an earlier turn's cut.
        elif cut := self._run_cut_off(api, conversation_id):
            final_context[CONTEXT_KEY_CUT_OFF] = cut
        run = self.envelope.body.agent_block
        answer_keys = list(run.answer_keys) or None
        replies = [result.answer] if result.answer else []
        answer = self._extract_answer(final_context, replies, answer_keys)
        trace = self._build_trace(final_context, steps)
        success_keys = list(run.success_keys) or None
        success, stop_reason = self._run_outcome_of(
            final_context,
            trace,
            answer_keys if success_keys is None else success_keys,
            list(run.evidence_keys) or None,
            judged=run.judged,
            answer_cut_off=self._answer_was_cut_off(final_context, answer_keys),
            answered=answer != ErrorMessages.NO_ANSWER,
        )
        if not success:
            logger.warning(
                f"Agent '{agent_type}' ended without success ({stop_reason.value}); "
                "shipping its last answer."
            )
        declared = swarm_end(self.envelope, api, final_state, data) if ended else None
        if declared is not None:
            stop_reason = StopReason.NO_RESULT
        status, reason = declared or status_of_stop_reason(stop_reason.value)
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
                    "iterations_used": trace.total_iterations,
                    "tools_used": trace.tools_used,
                    "trace": trace.dump(),
                },
            }
        )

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

    def _run_cut_off(
        self, api: API | FrameView, conversation_id: str
    ) -> dict[str, Any]:
        """The cut-off record the run is judged on.

        The last turn's, else the one a graph carried, else the marked cut of a vote; a
        chain with gates adds the turn that entered a gate.
        """
        if conversation_id not in api.list_active_conversations():
            return {}
        record = raw_context(api, conversation_id).get(CONTEXT_KEY_CUT_OFF)
        last = dict(record) if isinstance(record, dict) else {}
        if is_chain(self.envelope):
            return chain_cut_off(api, conversation_id, last)
        if last:
            return last
        carried = carried_cut_off(api, conversation_id)
        if not carried and answer_marked_cut(api, conversation_id):
            return {"fields": list(self.envelope.body.agent_block.answer_keys)}
        return carried

    @property
    def _rules(self) -> Rules:
        return RULES[spec_of(self.envelope).judge]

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

    def _answer_was_cut_off(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> bool:
        """True when the text that ships as the answer was cut off at ``max_tokens``.

        For an answer drawn from context keys only a cut of one of those fields counts.
        """
        # Decide truncation where the answer source is known; never flag "the last reply was cut" for a pattern whose answer is a context key.
        rules = self._rules
        if rules.cut_off_applies is not None and not rules.cut_off_applies(
            final_context
        ):
            return False
        record = final_context.get(CONTEXT_KEY_CUT_OFF)
        if not isinstance(record, dict) or not record:
            return False
        fields = record.get("fields") or []
        # `[]` from a rule means that nothing in this run's own turns is the answer
        if rules.source_keys is not None:
            source = rules.source_keys(final_context)
        else:
            source = next(
                (
                    [key]
                    for key in extra_answer_keys or []
                    if artifact_text(final_context.get(key)).strip()
                ),
                None,
            )
        if source is None:
            # a pattern that answers from executed work is judged on the reply alone, as its document is
            by_work = self.envelope.body.agent_block.evidence_keys
            return bool(record.get("reply") or (fields and not by_work))
        return any(key in fields for key in source)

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

    def _run_outcome_of(
        self,
        final_context: dict[str, Any],
        trace: RunTrace,
        extra_answer_keys: list[str] | None,
        execution_evidence_keys: list[str] | None,
        *,
        judged: bool,
        answer_cut_off: bool,
        answered: bool,
    ) -> tuple[bool, StopReason]:
        """``(success, stop_reason)`` by the pattern's rule, else by the one rule."""
        if (rule := self._rules.outcome) is not None:
            return rule(final_context, trace, answer_cut_off)
        return run_outcome(
            final_context,
            trace,
            extra_answer_keys,
            execution_evidence_keys,
            judged=judged,
            answer_cut_off=answer_cut_off,
            answered=answered,
        )
