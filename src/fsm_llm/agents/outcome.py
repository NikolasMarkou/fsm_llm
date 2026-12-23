"""The outcome rule of a finished agent run and the helpers of ``Agent`` and its mixins.

``OutcomeMixin._run_outcome`` is the one success rule. ``_answer_source_keys`` mirrors
``_extract_answer``: a pattern that overrides one overrides the other.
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
    """The tool calls and the iteration count of a finished run, from ``agent_trace``.

    ``dump()`` is the JSON form ``RunResult.detail["trace"]`` carries.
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
        """The first *extra_keys* entry with text, else the last non-empty reply.

        Returns ``ErrorMessages.NO_ANSWER`` when neither exists.
        """
        # No ``final_answer`` read here or in a pattern override: a context key the model can fill ahead of the speaking state's reply replaced the real reply.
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
        """True if any *evidence_keys* context value proves real execution.

        A list whose dict entries all carry a ``success`` flag counts only when one
        succeeded.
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
                    # all entries failed or are placeholders: not evidence, keep looking
                else:
                    return True
        return False

    def _answer_source_keys(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> list[str] | None:
        """The context keys the answer text is read from, ``None`` for a reply.

        Mirrors ``_extract_answer``. An override returns ``[]`` when nothing in this
        run's own turns is the answer.
        """
        for key in extra_answer_keys or []:
            if artifact_text(final_context.get(key)).strip():
                return [key]
        return None

    def _answer_was_cut_off(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> bool:
        """True when the text that ships as the answer was cut off at ``max_tokens``.

        For an answer drawn from context keys only a cut of one of those fields counts.
        """
        # Decide truncation where the answer source is known; never flag "the last reply was cut" for a pattern whose answer is a context key.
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
        """True if the run has an answer key with text or an executed tool call.

        With neither, the answer can only be reply prose of a planner state: no success.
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

        A recorded reason wins; a bare ``max_iterations_reached`` gives
        ``MAX_ITERATIONS``. With *judged* only a recorded reason counts.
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
        """Build a ``RunTrace`` from the ``agent_trace`` entries of *final_context*."""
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
                        # a GRAPH entry never records an input VALUE: it names the keys
                        # the call passed, shown here as a fixed mark per key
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

    # Filter with `has_internal_prefix`, never an inline `k.startswith("_")`: that check is case-sensitive and leaked `system_`/`internal_` keys to the caller.
    @staticmethod
    def _filter_context(context: dict[str, Any]) -> dict[str, Any]:
        """Remove internal-prefixed keys from *context*, top level only."""
        return {k: v for k, v in context.items() if not has_internal_prefix(k)}

    def _try_parse_structured_output(
        self, answer: str, context: dict[str, Any] | None = None
    ) -> Any:
        """The answer as a ``config.output_schema`` instance, ``None`` if none fits.

        Sources, in order: the JSON in *answer*, context keys named like schema fields,
        JSON in the last tool observations.
        """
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
        """The one success rule of every pattern: ``(success, stop_reason)``.

        The first that applies wins: a recorded ``verification_failed``; a forced stop;
        a cut answer (``truncated``); a recorded ``no_result``; in planner mode
        ``evidence`` when *answered* and the context holds execution evidence, else
        ``no_result``; otherwise ``answered`` when ``_completion_is_real``, else
        ``no_result``. Never raises.
        """
        # A forced stop, forced pass or stall reports success=False with its reason and still ships the answer: never raise here, and this is the one success rule.
        # `judged` patterns (EvalOpt, MakerChecker) report forced only on the judge's recorded override, never on their bare limiter flag.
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
        # A pattern with a stricter success rule states it through a recorded `no_result`, read HERE: never compute success in the pattern or put NO_RESULT in FORCED_STOP_REASONS.
        if final_context.get(ContextKeys.FORCED_STOP_REASON) == StopReason.NO_RESULT:
            return False, StopReason.NO_RESULT
        # Planner patterns need real EXECUTION EVIDENCE, not just an answer key or a tool call: a planner can write an answer having executed nothing.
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
    """The executor delta for a turn after a forced stop, else ``None``."""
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
    """The ``FORCED_STOP_REASONS`` member the run recorded, else ``None``."""
    reason = context.get(ContextKeys.FORCED_STOP_REASON)
    if isinstance(reason, str) and reason in FORCED_STOP_REASONS:
        return StopReason(reason)
    return None


def _with_instructions(
    fsm_def: dict[str, Any], instructions: str | None
) -> dict[str, Any]:
    """Return *fsm_def* with the ``instructions`` setting before every non-empty slot.

    Blank *instructions* return *fsm_def* itself; otherwise a copy.

    Do NOT put the instructions in the FSM ``persona`` (core shows it only to Pass 2)
    and do NOT fill an EMPTY slot (an empty slot skips its model call).
    """
    text = (instructions or "").strip()
    if not text:
        return fsm_def
    block = f"Agent instructions: {text}\n\n"
    states: dict[str, Any] = {}
    for name, state in fsm_def.get("states", {}).items():
        form = dict(state.get("conversation") or {})
        for key in ("response_instructions", "extraction_instructions"):
            if form.get(key):
                form[key] = block + form[key]
        if form.get("field_extractions"):
            form["field_extractions"] = [
                {**fe, "extraction_instructions": block + fe["extraction_instructions"]}
                if fe.get("extraction_instructions")
                else fe
                for fe in form["field_extractions"]
            ]
        states[name] = {**state, "conversation": form} if form else state
    return {**fsm_def, "states": states}


_INSTRUCTION_SLOTS = frozenset({"extraction_instructions", "response_instructions"})


def _prompt_overflow_error(
    exc: ValueError, instructions: str | None, tools: Any
) -> AgentError | None:
    """Translate core's FSM-load length error into an actionable ``AgentError``.

    ``None`` unless an instruction slot is too long (the caller re-raises *exc*).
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
    """The ``{"type": "json_schema", ...}`` ``response_format`` of a pydantic *schema*.

    ``None`` when *schema* is ``None`` or has no ``model_json_schema``.
    """
    # The ONE builder of the `{"type": "json_schema", ...}` envelope, with one call site (`Agent._seed`): add no second builder and never raise on a bad schema (`None` means no constrained decoding).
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
    """The keys no caller of a run may set: ``RUN_OUTPUT_KEYS`` plus *key_sets*."""
    return RUN_OUTPUT_KEYS.union(*key_sets)


def pattern_run_output_keys(agent: Any) -> frozenset[str]:
    """The ``_run_output_keys`` of *agent* as a frozenset, empty when it has none."""
    keys = getattr(agent, "_run_output_keys", None)
    if not isinstance(keys, (set, frozenset)):
        return frozenset()
    return frozenset(k for k in keys if isinstance(k, str))


def caller_prompt_keys(
    context: Mapping[str, Any] | None, exclude: Collection[str] = ()
) -> tuple[str, ...]:
    """The caller's context keys that a pattern's narrowed field prompts must list.

    The string keys of *context* in order, without internal-prefixed keys,
    ``RUN_OUTPUT_KEYS``, ``agent_trace`` and *exclude*. Secret-looking entries are not
    filtered here: core's prompt filter drops them.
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
# the gate silently absent. Derived from the signature so a new HumanInTheLoop
# parameter is covered without a hand-kept list.
_HITL_CTOR_KWARGS: frozenset[str] = frozenset(
    name
    for name, param in inspect.signature(HumanInTheLoop.__init__).parameters.items()
    if name != "self"
    and param.kind
    not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
)


def reject_misplaced_kwargs(pattern: str, api_kwargs: Mapping[str, Any]) -> None:
    """Raise ``TypeError`` for a keyword that only lands in *api_kwargs* by mistake."""
    # A denylist, not a whitelist: refuse only misplaced agent keywords, because unknown kwargs (`seed`, `timeout`, ...) are legitimate API/litellm passthrough.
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


# `context=` gives an agent the interface, log, cancel token, shared budget and `max_seconds` of a `RunContext` and NOTHING else: never its `callables`, a grant or a `max_steps`.
def adopt_context(
    owner: Any, context: Any, api_kwargs: dict[str, Any]
) -> RunContext | None:
    """Put the interface and the log of a ``RunContext`` into *api_kwargs*.

    Returns the context. ``TypeError`` for a value that is no ``RunContext``,
    ``ValueError`` for a context with ``max_steps``. An agent's own keyword wins.
    """
    if context is None:
        return None
    name = type(owner).__name__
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
