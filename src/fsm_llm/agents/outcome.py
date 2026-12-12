"""The outcome rule, the loop vocabulary and the helpers of an agent run, which the agents
read.

``OutcomeMixin`` is the answer, the cut-off verdict, the forced-stop reason, the execution-evidence rule, the trace, the
context filter, the structured-output parse and the one success rule (``_run_outcome``) of a finished run;
``_answer_source_keys`` mirrors ``_extract_answer``: a pattern that overrides one overrides the other
(``agent_verdict.AgentVerdict``). ``forced_stop_skip`` and ``recorded_forced_reason`` are the forced-stop vocabulary
of the agent loops; the rest are the module-level helpers ``Agent`` and its mixins import by name:
``_with_instructions`` and ``_prompt_overflow_error`` (the ``instructions`` prefix and its overflow error),
``_output_response_format`` (the one ``response_format`` builder), ``run_owned_keys`` and ``pattern_run_output_keys``
(the keys no caller of a run may set), ``caller_prompt_keys`` (the caller keys a field prompt lists),
``reject_misplaced_kwargs`` (the misplaced-keyword refusal) and ``adopt_context`` (the adoption of a ``RunContext``).
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Collection, Mapping, Set
from dataclasses import dataclass, field
from typing import Any, cast

from pydantic import BaseModel, ValidationError

from fsm_llm.agents.constants import (
    CONFIG_OWNED_KWARGS,
    FORCED_STOP_REASONS,
    MISPLACED_AGENT_KWARGS,
    RUN_OUTPUT_KEYS,
    ContextKeys,
    ErrorMessages,
    StopReason,
    ToolRunStatus,
)
from fsm_llm.agents.recording import artifact_text
from fsm_llm.agents.settings import AgentSettings
from fsm_llm.constants import has_internal_prefix
from fsm_llm.core.definitions import CONTEXT_KEY_CUT_OFF, AgentError
from fsm_llm.engine.context import RunContext
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolCall

#: The value shown for each input key of a graph trace entry (the graph never records the value).
TRACE_INPUT_OMITTED = "<omitted>"


@dataclass
class RunTrace:
    """The tool calls and the iteration count of a finished run, as ``_build_trace`` reads them off ``agent_trace``.

    Interface contract (private to ``agents``; the record that replaced a pydantic trace model): ``tool_calls`` (one
    ``ToolCall`` per executed call, in order), ``total_iterations``, ``tools_used`` (the sorted distinct names) and
    ``dump()``, the JSON form ``RunResult.detail["trace"]`` carries (``{"tool_calls": [...], "total_iterations": n}``).
    The outcome rule reads the two fields only. Never raises.
    """

    tool_calls: list[ToolCall] = field(default_factory=list)
    total_iterations: int = 0

    @property
    def tools_used(self) -> list[str]:
        return sorted({tc.tool_name for tc in self.tool_calls})

    def dump(self) -> dict[str, Any]:
        return {
            "tool_calls": [tc.model_dump(mode="json") for tc in self.tool_calls],
            "total_iterations": self.total_iterations,
        }


class OutcomeMixin:
    """The answer, trace and verdict of a finished run."""

    config: AgentSettings

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        """Extract answer with a fallback chain.

        1. Try each key in *extra_keys* (e.g. ``DRAFT_OUTPUT``)
        2. Try responses in reverse order
        3. Return default message
        """
        # DECISION plan-2026-09-30T062855-07ad3f8c/D-046: no ``final_answer``
        # read here or in a pattern override. No pattern writes that key; the
        # only writer was a model bulk reply (React `think` under
        # use_classification=True), which then replaced the conclude reply and
        # its refused-action report. Do NOT add a context key the model can
        # fill ahead of the speaking state's reply. See decisions.md D-046.
        # Primary: pattern-specific answer keys (artifacts written by a
        # typed field of the pattern's own states)
        for key in extra_keys or []:
            val = artifact_text(final_context.get(key)).strip()
            if val:
                return val

        # Secondary: last non-empty response
        for response in reversed(responses):
            if response and response.strip():
                return response.strip()

        return ErrorMessages.NO_ANSWER

    @staticmethod
    def _has_execution_evidence(
        final_context: dict[str, Any],
        evidence_keys: list[str],
    ) -> bool:
        """True if any ``evidence_keys`` context value proves real execution.

        Generic over the three planner evidence shapes:
        - a non-empty dict (e.g. ReWOO ``evidence`` mapping) → real;
        - a list whose dict entries all carry a ``success`` flag (e.g.
          Orchestrator ``worker_results``) → real only if ≥1 entry succeeded
          (placeholder/failed-worker entries are NOT evidence);
        - any other non-empty list (e.g. plan_execute ``step_results``, which
          have no per-entry success flag) → real.
        """
        for key in evidence_keys:
            value = final_context.get(key)
            if not value:
                continue
            if isinstance(value, dict):
                return True
            if isinstance(value, list):
                dict_entries = [e for e in value if isinstance(e, dict)]
                if dict_entries and all("success" in e for e in dict_entries):
                    if any(e.get("success") for e in dict_entries):
                        return True
                    # all entries failed/placeholder → not evidence; keep looking
                else:
                    return True
        return False

    def _answer_source_keys(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> list[str] | None:
        """The context keys the run's answer text is read from, ``None`` for a reply.

        Interface contract (caller: ``_answer_was_cut_off``): the default
        mirrors ``_extract_answer``: the first of *extra_answer_keys* with
        non-empty text is the answer's one source (``[key]``); none has text
        and the answer is the last reply (``None``). A pattern that overrides
        ``_extract_answer`` overrides this too: a list names the keys (``[]``
        when nothing in this run's own turns is the answer: ADaPT's
        decomposition, whose sub-runs report their own cut-offs). Never raises.
        """
        for key in extra_answer_keys or []:
            if artifact_text(final_context.get(key)).strip():
                return [key]
        return None

    def _answer_was_cut_off(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> bool:
        """True when the text that ships as the answer was cut off at ``max_tokens``.

        Interface contract (callers: ``AgentVerdict._verdict``;
        the one place that turns core's cut-off record into a verdict):
        *final_context* carries ``CONTEXT_KEY_CUT_OFF`` when the last turn was
        cut (``AgentVerdict._run_cut_off``). Answer drawn from the replies
        (``_answer_source_keys`` is ``None``): any cut of the last turn counts
        (``reply``, or a field it extracted). Answer drawn from context keys:
        only a cut of one of THOSE fields counts; an unused reply that was cut
        beside a whole answer does not. Never raises.
        """
        # DECISION plan-2026-11-06T093029-0068b055/D-027: decide truncation
        # where the answer source is known. Do NOT flag "the last reply was
        # cut" for a pattern whose answer is a context key (EvalOpt,
        # MakerChecker, ADaPT, PromptChain): the whole answer then read as
        # success=False in 12.28. Do NOT copy this rule into a pattern: it
        # overrides `_answer_source_keys` only. See decisions.md D-027.
        record = final_context.get(CONTEXT_KEY_CUT_OFF)
        if not isinstance(record, dict) or not record:
            return False
        fields = record.get("fields") or []
        source = self._answer_source_keys(final_context, extra_answer_keys)
        if source is None:
            return bool(record.get("reply") or fields)
        return any(key in fields for key in source)

    @staticmethod
    def _completion_is_real(
        final_context: dict[str, Any],
        trace: RunTrace,
        extra_answer_keys: list[str] | None,
    ) -> bool:
        """True if the run produced a genuine result.

        A real completion has either a designated answer key (a
        pattern-specific ``extra_answer_key``) or at least one executed tool
        call. When BOTH are absent the ``answer``
        can only have come from the prose-fallback in ``_extract_answer``
        (a planner state's Pass-2 text leaking as the result) - that is a
        degenerate completion, not a success. Planner patterns are judged by
        execution evidence instead (``_run_outcome``).
        """
        has_answer_key = any(
            artifact_text(final_context.get(k)).strip()
            for k in (extra_answer_keys or [])
        )
        tools_executed = len(trace.tool_calls) > 0
        return has_answer_key or tools_executed

    @staticmethod
    def _forced_stop_reason(
        final_context: dict[str, Any], *, judged: bool = False
    ) -> StopReason | None:
        """The ``StopReason`` of a forced stop, or ``None`` if none was forced.

        Interface contract (callers: ``_run_outcome``, ``adapt_outcome``):
        a run was forced when ``max_iterations_reached is True`` (limiter,
        stall) or a forcing handler recorded a reason under
        ``ContextKeys.FORCED_STOP_REASON`` (forced pass at a revision limit).
        Returns that recorded reason when it is one of ``FORCED_STOP_REASONS``,
        else ``StopReason.MAX_ITERATIONS`` for a bare forced flag. With
        ``judged`` (EvalOpt, MakerChecker: a judge handler rules on every
        output that ships) only a recorded reason counts; the bare flag says
        the budget ran out, not that the verdict was overridden. Never raises.
        """
        recorded = recorded_forced_reason(final_context)
        if recorded is not None:
            return recorded
        if not judged and final_context.get(ContextKeys.MAX_ITERATIONS_REACHED) is True:
            return StopReason.MAX_ITERATIONS
        return None

    def _build_trace(
        self,
        final_context: dict[str, Any],
        iteration: int,
    ) -> RunTrace:
        """Build a RunTrace from the AGENT_TRACE context entries.

        Agents that don't use tools get an empty trace (just iteration count).
        """
        trace_data = final_context.get(ContextKeys.AGENT_TRACE, [])
        trace = RunTrace(
            tool_calls=[],
            total_iterations=final_context.get(ContextKeys.ITERATION_COUNT, iteration),
        )

        for step in trace_data:
            if isinstance(step, dict) and "action" in step:
                # A pattern that names the tool itself (REWOO) wins over the
                # `name(args)` label, which cuts a name holding "(".
                tool_name = (
                    step.get("tool_name") or step.get("action", "").split("(")[0]
                )
                if tool_name and tool_name != ContextKeys.NO_TOOL:
                    tool_input = step.get("tool_input", {})
                    if not isinstance(tool_input, dict):
                        tool_input = {"input": tool_input}
                    keys = step.get("tool_input_keys")
                    if "tool_input" not in step and isinstance(keys, list):
                        # a GRAPH entry (plan b6b24aef D-001, D-006) never records an input VALUE: it
                        # names the keys the call passed, shown here as a fixed mark per key
                        tool_input = dict.fromkeys(
                            (k for k in keys if isinstance(k, str)), TRACE_INPUT_OMITTED
                        )
                    trace.tool_calls.append(
                        ToolCall(
                            tool_name=tool_name,
                            parameters=tool_input,
                            reasoning=step.get("thought", ""),
                        )
                    )

        return trace

    # DECISION plan-2026-07-20T040150-876e7164/D-003 [STALE]
    # This filter's output feeds `RunResult.outputs`, which is returned
    # straight to the agent's caller. Do NOT re-inline `k.startswith("_")` here:
    # that check is case-SENSITIVE and only sees the literal `_` prefix, so
    # `system_password`, `internal_token` and `__dunder` all leaked through it
    # (F-13, measured). `has_internal_prefix` is the single canonical predicate
    # over INTERNAL_KEY_PREFIXES and case-folds. See decisions.md D-003.
    @staticmethod
    def _filter_context(context: dict[str, Any]) -> dict[str, Any]:
        """Remove internal-prefixed keys from context.

        Top-level only: nested dict values are not recursed into (that is a
        separate contract, see `fsm_llm.context.clean_context_keys`).
        """
        return {k: v for k, v in context.items() if not has_internal_prefix(k)}

    def _try_parse_structured_output(
        self, answer: str, context: dict[str, Any] | None = None
    ) -> Any:
        """Validate the run's output against ``config.output_schema`` if set.

        Interface contract: returns a Pydantic model instance, or ``None``
        when no schema is configured or no source validates. Sources, in
        order: the JSON in *answer* (the model's own output), context keys
        named like schema fields, JSON in the last tool observations.
        """
        # `output_schema` is declared `type | None` but `AgentSettings.validate_output_schema`
        # (settings.py) guarantees any non-None value is a Pydantic BaseModel subclass,
        # so `.model_fields` is always present at runtime. Cast narrows for mypy (683,693).
        # Annotation-only - no runtime change.
        schema = cast("type[BaseModel] | None", self.config.output_schema)
        if schema is None:
            return None

        # 1. The answer's own JSON.
        # DECISION plan-2026-11-05T185903-5980fbb7/D-004: this comes BEFORE the
        # context keys. A key that shares a schema field's name (a caller's
        # initial_context hint, `task`, a handler key) used to build a valid
        # object from defaults, so the model's JSON was never read and the hint
        # shipped as structured_output under success=True. Do NOT put the
        # context-key step first again. See decisions.md D-004.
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
        # DECISION plan_2026-05-30_26c9510a/D-001 [STALE]: emit a diagnostic instead of
        # silently swallowing the validation error - a structured_output of None
        # otherwise gives no clue which fields were missing/invalid.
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

    @staticmethod
    def _run_outcome(
        final_context: dict[str, Any],
        trace: RunTrace,
        extra_answer_keys: list[str] | None,
        execution_evidence_keys: list[str] | None = None,
        judged: bool = False,
        answer_cut_off: bool = False,
        answered: bool = True,
    ) -> tuple[bool, StopReason]:
        """The one success rule for every pattern whose result comes from an FSM run.

        Returns ``(success, stop_reason)``. The first rule that applies wins. Never raises.

        1. A forced stop (``_forced_stop_reason``, with ``judged``): failure with that reason.
        2. ``answer_cut_off`` (the caller's ``_answer_was_cut_off``): ``truncated``. A judged
           pattern's bare limiter flag is not a forced stop, so it does not hide a cut.
        3. A handler recorded ``StopReason.NO_RESULT`` under ``forced_stop_reason`` (the run
           ended without a result its own rule accepts: native_fc, plan_execute): ``no_result``.
        4. Planner mode (``execution_evidence_keys``): ``evidence`` (success) when ``answered``
           and the context holds execution evidence, else ``no_result``. Evidence of steps with
           no answer is not a result.
        5. Otherwise ``answered`` (success) when ``_completion_is_real`` (an answer key or an
           executed tool call), else ``no_result``.
        """
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-011: a forced stop, forced
        # pass or stall reports success=False with its reason, and the caller
        # still ships the last answer. Do NOT raise here (c1d5bfbc D-022: a
        # forced budget stop ships its output), and do NOT let the answer key
        # or a tool call override the forced flag (a forced EvalOpt/MakerChecker
        # pass always has an answer key, which is how it read as success=True).
        # Do NOT compute success per pattern: this is the one rule.
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-051: `judged` patterns
        # (EvalOpt, MakerChecker) report forced only on the judge handler's
        # recorded override. Do NOT read their bare limiter flag here: a
        # genuine pass on the limiter's round read as forced_pass.
        # A run whose answer no verification retry made acceptable records `verification_failed` (the terminal state
        # `failed_verification` of the verify variant). Like `no_result` below it is no forced stop (no warning, no
        # limiter reads it), but it outranks one: the answer was judged and shipped rejected, whatever budget was left.
        if (
            final_context.get(ContextKeys.FORCED_STOP_REASON)
            == StopReason.VERIFICATION_FAILED
        ):
            return False, StopReason.VERIFICATION_FAILED
        forced = OutcomeMixin._forced_stop_reason(final_context, judged=judged)
        if forced is not None:
            return False, forced
        if answer_cut_off:
            return False, StopReason.TRUNCATED
        # DECISION plan-2026-10-01T093600-944e2692/D-028: a pattern whose
        # success rule is stricter than "an answer key or a tool call" (native
        # function calling: the loop reached a tool-call-free final turn with
        # a non-empty answer, bf7ffe24/D-005) states its verdict through a
        # handler-recorded `no_result`, read HERE. Do NOT compute success in
        # the pattern, add a per-pattern keyword or put NO_RESULT in
        # FORCED_STOP_REASONS (it is not a forced stop: no warning, no limiter
        # reads it). The key is handler-only and a run output, so a model or
        # caller cannot write it. See decisions.md D-028.
        if final_context.get(ContextKeys.FORCED_STOP_REASON) == StopReason.NO_RESULT:
            return False, StopReason.NO_RESULT
        # DECISION plan_2026-05-31_cb91a9d5/D-001 [STALE]: when
        # ``execution_evidence_keys`` is supplied (planner patterns:
        # orchestrator/rewoo/plan_execute), the answer-key/tool-call test is NOT
        # sufficient. A planner can reach a synthesis state that writes an answer
        # (and record a ``delegate`` control action that _build_trace turns into
        # a fake ToolCall) while having executed ZERO real work, so success
        # requires genuine EXECUTION EVIDENCE (a successful worker / non-empty
        # tool evidence / executed steps). Do NOT run ``_completion_is_real``
        # for a planner: filler must report success=False.
        if execution_evidence_keys:
            if answered and OutcomeMixin._has_execution_evidence(
                final_context, execution_evidence_keys
            ):
                return True, StopReason.EVIDENCE
            return False, StopReason.NO_RESULT
        if OutcomeMixin._completion_is_real(final_context, trace, extra_answer_keys):
            return True, StopReason.ANSWERED
        return False, StopReason.NO_RESULT


def forced_stop_skip(context: Mapping[str, Any]) -> dict[str, Any] | None:
    """The executor delta for a turn after a forced stop, else None.

    The tool executor of Plan-and-Execute's step: once ``max_iterations_reached is True`` (limiter, stall detector;
    seeded False, framework-only) no tool runs. The delta clears the selection
    and keeps ``should_terminate`` True, so the act -> conclude evidence guard
    routes the run to its answer. Never raises.
    """
    if context.get(ContextKeys.MAX_ITERATIONS_REACHED) is not True:
        return None
    logger.info("Iteration budget reached: the selected tool is not run")
    return {
        ContextKeys.TOOL_RESULT: "Iteration budget reached; no tool was run.",
        ContextKeys.TOOL_STATUS: ToolRunStatus.SKIPPED,
        ContextKeys.TOOL_NAME: None,
        ContextKeys.TOOL_INPUT: None,
        ContextKeys.SHOULD_TERMINATE: True,
    }


def recorded_forced_reason(context: Mapping[str, Any]) -> StopReason | None:
    """The ``FORCED_STOP_REASONS`` member a forcing handler recorded, else None.

    Interface contract (caller: ``OutcomeMixin._forced_stop_reason``): reads ``forced_stop_reason`` and returns
    it only when it is a string in ``FORCED_STOP_REASONS`` (returned as the
    member). Never raises.
    """
    reason = context.get(ContextKeys.FORCED_STOP_REASON)
    if isinstance(reason, str) and reason in FORCED_STOP_REASONS:
        return StopReason(reason)
    return None


def _with_instructions(
    fsm_def: dict[str, Any], instructions: str | None
) -> dict[str, Any]:
    """Return *fsm_def* with the ``instructions`` setting in every non-empty
    state and per-field instruction.

    Not reached: ``classification_extractions`` (the ``use_classification``
    think path), core's AMBIGUOUS transition classifier, ReasoningReact's
    reasoning-engine call, and any empty slot (see below).

    Interface contract (two call sites, ``Agent._arun_attempt`` and
    ``AgentRunContext._create_api``, which every ``API`` of an agent goes through):
        - ``None`` or blank *instructions* return *fsm_def* itself, unchanged.
        - Otherwise returns a copy (the caller's dict and its states are not
          mutated) where each state's non-empty ``response_instructions``
          (Pass 2), non-empty ``extraction_instructions`` (bulk Pass 1) and
          every ``field_extractions`` entry's ``extraction_instructions`` start
          with an ``Agent instructions:`` block. Empty instructions stay
          empty, so a silent state stays silent and no bulk call is added.
        - Never raises.

    # DECISION plan-2026-09-29T103145-06a5ec0a/D-047
    Do NOT put the instructions in the FSM ``persona`` (the plan's first
    choice): core shows ``persona`` only to Pass 2 (capped at
    ``MAX_PERSONA_LENGTH``, 4000 chars since D-048), never to the per-field
    calls where agents choose tools and answers. Do NOT fill
    an EMPTY instruction slot either: an empty ``response_instructions`` skips
    Pass 2 and an empty state ``extraction_instructions`` skips the bulk call.
    """
    text = (instructions or "").strip()
    if not text:
        return fsm_def
    block = f"Agent instructions: {text}\n\n"
    states: dict[str, Any] = {}
    for name, state in fsm_def.get("states", {}).items():
        state = dict(state)
        for key in ("response_instructions", "extraction_instructions"):
            if state.get(key):
                state[key] = block + state[key]
        if state.get("field_extractions"):
            state["field_extractions"] = [
                {**fe, "extraction_instructions": block + fe["extraction_instructions"]}
                if fe.get("extraction_instructions")
                else fe
                for fe in state["field_extractions"]
            ]
        states[name] = state
    return {**fsm_def, "states": states}


_INSTRUCTION_SLOTS = frozenset({"extraction_instructions", "response_instructions"})


def _prompt_overflow_error(
    exc: ValueError, instructions: str | None, tools: Any
) -> AgentError | None:
    """Translate core's FSM-load length error into an actionable ``AgentError``.

    Interface contract (two call sites, ``Agent._arun_attempt`` and
    ``AgentRunContext._create_api``, the places that load an agent FSM):
        - *exc* is the ``ValueError`` ``API.from_definition`` raised for a
          dict definition; its ``__cause__`` is core's pydantic
          ``ValidationError``.
        - Returns an ``AgentError`` naming the overflowing slot, core's limit
          (read from the error, never a copy of core's literal), the length of
          *instructions* and the number of *tools* (anything with ``len``, or
          ``None``), when the cause is a ``string_too_long`` error on an
          ``extraction_instructions``/``response_instructions`` slot.
        - Returns ``None`` for any other error (the caller re-raises it).
        - Never raises.
    """
    cause = exc.__cause__
    if not isinstance(cause, ValidationError):
        return None
    for err in cause.errors():
        loc = err.get("loc") or ()
        if (
            err.get("type") == "string_too_long"
            and loc
            and loc[-1] in _INSTRUCTION_SLOTS
        ):
            return AgentError(
                ErrorMessages.PROMPT_SLOT_OVERFLOW.format(
                    slot=".".join(str(part) for part in loc),
                    limit=(err.get("ctx") or {}).get("max_length", "?"),
                    instructions=len((instructions or "").strip()),
                    tools=len(tools) if hasattr(tools, "__len__") else 0,
                )
            )
    return None


def _output_response_format(schema: Any) -> dict[str, Any] | None:
    """Build the ``response_format`` envelope for a Pydantic *schema*.

    Interface contract (one call site, ``Agent._seed``; native_fc's
    repair turn reads the envelope it writes from context):

    Args:
        schema: the ``output_schema`` setting - a Pydantic ``BaseModel``
            subclass, ``None``, or any object (duck-typed on
            ``model_json_schema``).

    Returns:
        The ``{"type": "json_schema", ...}`` dict litellm/OpenAI accept as
        ``response_format``, or ``None`` when *schema* is ``None`` or does not
        expose ``model_json_schema``.  Never raises.
    """
    # DECISION plan-2026-07-21T191807-bf7ffe24/D-002 (call sites restated by
    # plan-2026-10-01T093600-944e2692/D-033)
    # This helper is the ONE builder of the `{"type": "json_schema", ...}`
    # envelope in this package. It has ONE call site, `Agent._seed`,
    # which writes the envelope under CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT; the
    # native_fc repair turn (a core llm state, D-009 of plan 944e2692)
    # reads it from there (`response_format_key`). The alternative -- native_fc
    # building its own envelope -- is a second builder of the same provider
    # contract, kept in lockstep by hand, which is drift this repo has paid for
    # once already.
    # Do NOT add a second caller by reflex: a call site that can set
    # `output_schema` and goes through `Agent` gets this for free
    # and should. Do NOT make it raise on a bad schema either -- the readers
    # treat `None` as "no constrained decoding available", and an exception here
    # would turn a missing capability into a failed run.
    # See decisions.md D-002 (plan bf7ffe24), D-033 (plan 944e2692).
    if schema is None or not hasattr(schema, "model_json_schema"):
        return None
    return {
        "type": "json_schema",
        "json_schema": {
            "name": schema.__name__,
            "schema": schema.model_json_schema(),
        },
    }


def run_owned_keys(*key_sets: Set[str]) -> frozenset[str]:
    """The keys no caller of an agent run may set: the ``owned`` argument of the input filter.

    Interface contract (callers: every agent site of ``filter_caller_inputs``):
    ``RUN_OUTPUT_KEYS`` (which include the driver-only approval grant,
    ``ContextKeys.DRIVER_APPROVAL``) together with *key_sets*, the receiving
    pattern's own run outputs (``pattern_run_output_keys``, or a graph's
    ``graph_run_output_keys``). Never raises.
    """
    return RUN_OUTPUT_KEYS.union(*key_sets)


def pattern_run_output_keys(agent: Any) -> frozenset[str]:
    """The run outputs *agent*'s pattern writes for itself, beyond ``RUN_OUTPUT_KEYS``.

    Interface contract (callers: ``SwarmAgent.run`` and the
    private primitives of ``pattern_primitives``
    for the member or agent they hand context to):

    Args:
        agent: An agent instance or class; anything without a
            ``_run_output_keys`` attribute counts as having none.

    Returns:
        The pattern's ``_run_output_keys`` class attribute as a frozenset
        (empty for the ReAct family and for non-agents). Never raises.
    """
    keys = getattr(agent, "_run_output_keys", None)
    if not isinstance(keys, (set, frozenset)):
        return frozenset()
    return frozenset(k for k in keys if isinstance(k, str))


def caller_prompt_keys(
    context: Mapping[str, Any] | None, exclude: Collection[str] = ()
) -> tuple[str, ...]:
    """The caller's context keys that a pattern's narrowed field prompts must list.

    A typed field config names the context keys its prompt shows (``context_keys``), so a
    caller hint such as ``suggested_tool`` would otherwise vanish from the prompt.

    Returns the string keys of *context* in order, without internal-prefixed keys,
    ``RUN_OUTPUT_KEYS``, ``agent_trace`` and *exclude* (the pattern's own run-output keys).
    Secret-looking entries are not filtered here: core's prompt filter drops them. Never
    raises.
    """
    return tuple(
        key
        for key in (context or {})
        if isinstance(key, str)
        and not has_internal_prefix(key)
        and key not in RUN_OUTPUT_KEYS
        and key != ContextKeys.AGENT_TRACE
        and key not in exclude
    )


# Every HumanInTheLoop constructor name (approval_policy, on_escalation, ...):
# given to an agent they mean "HITL wanted" and must never reach litellm with
# the gate silently absent (D-003, review item 4). Derived from the signature
# so a new HumanInTheLoop parameter is covered without a hand-kept list.
_HITL_CTOR_KWARGS: frozenset[str] = frozenset(
    name
    for name, param in inspect.signature(HumanInTheLoop.__init__).parameters.items()
    if name != "self"
    and param.kind
    not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
)


def reject_misplaced_kwargs(pattern: str, api_kwargs: Mapping[str, Any]) -> None:
    """Raise ``TypeError`` when *api_kwargs* holds a name that only lands there by mistake.

    Such a name is in ``MISPLACED_AGENT_KWARGS`` or is a ``HumanInTheLoop`` constructor
    parameter. Agent constructors call this; *pattern* is the class name used in the message.
    Every other keyword passes through (``API`` and provider settings).
    """
    # DECISION plan-2026-09-29T103145-06a5ec0a/D-003: a denylist, not a
    # whitelist. `hitl=`/`tools=` on a pattern without them used to be forwarded
    # to litellm with HITL silently ignored (SEC-02, PAT-12); `model=` crashed
    # later with "multiple values" (API-02). Do NOT reject unknown kwargs in
    # general: `seed`, `timeout`, `caching`, `handlers`, `llm_interface`, ... are
    # legitimate API/litellm passthrough. See decisions.md D-003.
    misplaced = sorted(
        k for k in api_kwargs if k in MISPLACED_AGENT_KWARGS or k in _HITL_CTOR_KWARGS
    )
    if misplaced:
        raise TypeError(
            f"{pattern} does not accept {misplaced}; this pattern cannot use "
            f"them and they would be forwarded to the LLM provider unchecked"
        )
    config_owned = sorted(k for k in api_kwargs if k in CONFIG_OWNED_KWARGS)
    if config_owned:
        raise TypeError(
            f"{pattern} does not accept {config_owned} as keyword arguments; "
            f"set them on MetaBuilderConfig instead, e.g. "
            f"{pattern}(config=MetaBuilderConfig({config_owned[0]}=...))"
        )


# DECISION plan-2026-11-26T022222-7efd5cb4/D-008 (moved here from the deleted base class, plan f2de25c6 step 7.2)
# `context=` gives an agent the interface, log, cancel token, shared budget and `max_seconds`
# of a `RunContext` and NOTHING else: never its `callables` (no `hitl` is inherited, no grant
# exists), never a `max_steps` (the ceiling is `max_iterations`). An explicit `llm_interface=`
# or `event_log=` wins; a factory is called once per agent. Do NOT read `context.callables`,
# touch `_approval_granted`, count steps here, or keep the hook closure on the agent.
def adopt_context(
    owner: Any, context: Any, api_kwargs: dict[str, Any]
) -> RunContext | None:
    """Put the interface and the log of a ``RunContext`` into *api_kwargs*; return the context.

    Interface contract (caller: ``Agent.__init__``; idempotent):
    ``None`` returns ``None``. ``TypeError`` for an *owner* whose class does not ``takes_context``
    or a value that is no ``RunContext``; ``ValueError`` for a context ``max_steps``. The interface
    (one ``resolve_llm()`` call) and the log fill ``llm_interface`` and ``event_log`` ONLY where
    the agent's own keyword is unset. The context's ``callables`` are never read (no grant).
    """
    if context is None:
        return None
    name = type(owner).__name__
    if not type(owner).takes_context:
        raise TypeError(f"{name} does not accept context=: it has no between-step seam")
    if not isinstance(context, RunContext):
        raise TypeError(
            f"{name}(context=) takes a RunContext, got {type(context).__name__}"
        )
    if context.max_steps is not None:
        raise ValueError(
            f"{name} takes no max_steps from a context: set max_iterations"
        )
    context.adopt_into(api_kwargs)
    return context
