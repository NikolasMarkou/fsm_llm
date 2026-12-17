"""``AgentVerdict``: the agent verdict of a finished ``Agent`` run (plan f2de25c6 step 4.1: a pure move out of
``agent.py``, which has to stay under its size ceiling).

Interface contract:

- ``AgentVerdict._verdict(api, result, data, agent_type) -> RunResult``: the one outcome rule of ``agents.outcome`` on a
  run that reached its end; ``result`` is the engine's ``RunResult``, ``data`` the public context. Never raises for a
  well-formed run.
- ``AgentVerdict._run_cut_off(api, conversation_id) -> dict``: the cut-off record the run is judged on.
- The class is a mixin of ``Agent`` and reads its ``envelope`` and ``config`` (the answer rules of ``prompt_chain``, ``adapt`` and ``native_fc`` are read by pattern id, moved here from the deleted ``pattern_judges.JudgedOutcome``, step 9.6).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm import API
from fsm_llm.agents.constants import (
    RESULT_DROPPED_CONTEXT_KEYS,
    ContextKeys,
    ErrorMessages,
    StopReason,
)
from fsm_llm.agents.outcome import OutcomeMixin, RunTrace
from fsm_llm.agents.pattern_chain import chain_cut_off, is_chain, raw_context
from fsm_llm.agents.pattern_graph import answer_marked_cut, carried_cut_off
from fsm_llm.agents.pattern_inputs import pattern_of
from fsm_llm.agents.pattern_judges import (
    adapt_answer,
    adapt_cut_off_applies,
    adapt_outcome,
    adapt_source_keys,
    chain_answer,
    chain_source_keys,
    native_answer,
    native_clean,
)
from fsm_llm.agents.swarm_steps import swarm_end
from fsm_llm.constants import is_forbidden_context_entry
from fsm_llm.core.codes import status_of_stop_reason
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF
from fsm_llm.core.results import RunResult
from fsm_llm.engine.kinds.frames import FrameView
from fsm_llm.logging import logger

__all__ = ["AgentVerdict"]


class AgentVerdict(OutcomeMixin):
    """The verdict methods of ``Agent`` (see the module docstring)."""

    def _verdict(
        self,
        api: API | FrameView,
        result: RunResult,
        data: Mapping[str, Any],
        agent_type: str,
    ) -> RunResult:
        """The agent verdict on a run that reached its end: the one outcome rule of ``agents.outcome``."""
        conversation_id = result.handle or ""
        final_state = str(result.detail.get("final_state", ""))
        steps = int(result.detail.get("steps", 0))
        ended = not api.fsm_definition.states[final_state].transitions
        final_context = dict(data)
        if conversation_id not in api.list_active_conversations() and not ended:
            # closed from outside: no final state was reached, so it is a forced stop, not an answer
            final_context[ContextKeys.FORCED_STOP_REASON] = StopReason.ENDED.value
        # DECISION plan-2026-11-06T093029-0068b055/D-025 (answer source: D-027; moved here from the deleted run
        # drivers, plan f2de25c6 step 7.2): the LAST turn's cut-off record rides out in `final_context` and is judged
        # ONCE, by `_answer_was_cut_off` inside `_run_outcome`, where the answer source is known. Do NOT turn it into a
        # stop reason here (an answer read from a context key is whole when only an unused reply was cut), do NOT
        # repeat this per pattern, and do NOT read an earlier turn's cut (the record is cleared every turn). See
        # decisions.md D-027.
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
        """The public context of a run (``RunResult.outputs``), a new dict; the verifier of the verify variant gets the
        same view while the run is still open."""
        # DECISION plan-2026-09-24T091842-c1d5bfbc/D-012 (moved here from the deleted run drivers, plan f2de25c6 step
        # 7.2): the redo stash leaves the result here, not in `_filter_context` (shared with adapt) and not via an
        # internal prefix (prompts need it).
        # DECISION plan-2026-12-09T152531-f2de25c6/D-052
        # `outputs` is the PUBLIC context (D-006): an internal-prefixed entry (`_filter_context`) and a
        # secret-looking one (`is_forbidden_context_entry`, the one rule: a credential a caller seeded under
        # its own name, `api_key` or `db_password`) never leave the run, because `fsm-llm-run` prints `outputs`
        # and a workflow step maps them into its context. `RunResult` has no rule of its own. Do NOT re-inline
        # a name test here and do NOT drop this filter to widen `outputs`.
        return {
            k: v
            for k, v in self._filter_context(dict(context)).items()
            if k not in RESULT_DROPPED_CONTEXT_KEYS
            and not is_forbidden_context_entry(k, v)
        }

    def _run_cut_off(
        self, api: API | FrameView, conversation_id: str
    ) -> dict[str, Any]:
        """The cut-off record the run is judged on: the last turn's, else the carried one of a
        graph (``pattern_graph.carry_cut_off``), else the marked cut of a vote (``answer_truncated``);
        a chain with gates adds the turn that entered a gate (``pattern_chain.chain_cut_off``)."""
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

    envelope: Any

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        pattern = pattern_of(self.envelope)
        if pattern == "prompt_chain":
            return chain_answer(super()._extract_answer, final_context, responses)
        if pattern == "adapt":
            return adapt_answer(final_context, responses)
        if pattern == "native_fc":
            return native_answer(final_context)
        return super()._extract_answer(final_context, responses, extra_keys)

    def _build_trace(self, final_context: dict[str, Any], iteration: int) -> RunTrace:
        """The base trace, taken after a ``native_fc`` run's final context is cleaned (``native_clean``)."""
        if pattern_of(self.envelope) == "native_fc":
            native_clean(final_context)
        return super()._build_trace(final_context, iteration)

    def _answer_source_keys(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> list[str] | None:
        pattern = pattern_of(self.envelope)
        if pattern == "prompt_chain":
            return chain_source_keys(final_context)
        if pattern == "adapt":
            return adapt_source_keys(final_context)
        return super()._answer_source_keys(final_context, extra_answer_keys)

    def _answer_was_cut_off(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> bool:
        if pattern_of(self.envelope) == "adapt" and not adapt_cut_off_applies(
            final_context
        ):
            return False
        return super()._answer_was_cut_off(final_context, extra_answer_keys)

    def _try_parse_structured_output(
        self, answer: str, context: dict[str, Any] | None = None
    ) -> Any:
        """The schema is for the run's answer; a subtask of ADaPT (``depth`` above 0) gives its to its parent.
        A ``native_fc`` run takes the answer alone: a context key named like a schema field (a caller's
        ``initial_context`` entry) must never stand in for what the model answered."""
        if pattern_of(self.envelope) == "adapt" and getattr(self, "_options", {}).get(
            "depth"
        ):
            return None
        if pattern_of(self.envelope) == "native_fc":
            return super()._try_parse_structured_output(answer)
        return super()._try_parse_structured_output(answer, context)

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
        """``(success, stop_reason)``: the rule of ``adapt`` for it, else the one rule of ``OutcomeMixin``."""
        if pattern_of(self.envelope) == "adapt":
            return adapt_outcome(final_context, trace, answer_cut_off)
        return OutcomeMixin._run_outcome(
            final_context,
            trace,
            extra_answer_keys,
            execution_evidence_keys,
            judged=judged,
            answer_cut_off=answer_cut_off,
            answered=answered,
        )
