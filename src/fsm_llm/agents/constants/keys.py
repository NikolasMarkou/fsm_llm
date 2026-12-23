"""Key sets and constructor-kwarg sets the run seam, the builders and ``Agent`` read."""

from __future__ import annotations

from fsm_llm.core.definitions.limits import DEFAULT_PARALLEL_RESULT_KEY

from .core import ContextKeys

# Stash keys are prompt input, dropped from `RunResult.outputs` only; never internal-prefix them (the checker and refiner need the previous draft). Add new `previous_*` keys here.
RESULT_DROPPED_CONTEXT_KEYS: frozenset[str] = frozenset(
    {
        ContextKeys.PREVIOUS_DRAFT,
        ContextKeys.PREVIOUS_OUTPUT,
        ContextKeys.PREVIOUS_PLAN_STEPS,
        ContextKeys.REMEMBER_RESULT,
        ContextKeys.REWOO_TRACE,
        ContextKeys.SAMPLE_ENTRIES,
        ContextKeys.VERIFICATION,
        ContextKeys.VERIFY_RESULT,
        DEFAULT_PARALLEL_RESULT_KEY,
    }
)


# Keys a run writes for itself; caller context never supplies them. Never add the whole internal-prefix family: `_sensitive`-style policy inputs arrive through `initial_context`.
RUN_OUTPUT_KEYS: frozenset[str] = frozenset(
    {
        ContextKeys.OBSERVATION_COUNT,
        ContextKeys.OBSERVATIONS,
        ContextKeys.SHOULD_TERMINATE,
        ContextKeys.FINAL_ANSWER,
        ContextKeys.TOOL_NAME,
        ContextKeys.TOOL_INPUT,
        ContextKeys.TOOL_RESULT,
        ContextKeys.TOOL_STATUS,
        ContextKeys.TOOL_ERROR,
        ContextKeys.APPROVAL_REQUIRED,
        ContextKeys.APPROVAL_GRANTED,
        ContextKeys.REASONING,
        ContextKeys.DRIVER_APPROVAL,
        ContextKeys.APPROVALS_SPENT,
        ContextKeys.FORCED_STOP_REASON,
        ContextKeys.AGENT_FEEDBACK,
        ContextKeys.REFUSED_ACTIONS,
    }
)


# Keys only framework handlers write, listed in `handler_only_keys` so no extraction channel can plant them (a model flipped `success`); never drop one to let a state extract it.
FRAMEWORK_ONLY_KEYS: tuple[str, ...] = (
    ContextKeys.MAX_ITERATIONS_REACHED,
    ContextKeys.FORCED_STOP_REASON,
    ContextKeys.ITERATION_COUNT,
    ContextKeys.OBSERVATION_COUNT,
    ContextKeys.REFUSED_ACTIONS,
)


# Constructor kwargs that reach an agent's `api_kwargs` only by mistake; never turn this into a whitelist: litellm passthrough and API kwargs are open-ended.
MISPLACED_AGENT_KWARGS: frozenset[str] = frozenset(
    {"hitl", "tools", "approval_callback"}
)


CONFIG_OWNED_KWARGS: frozenset[str] = frozenset({"model", "temperature", "max_tokens"})


class ReasoningIntegrationKeys:
    """The names of the reasoning-agent integration."""

    REASONING_TOOL_NAME = "reason"
    #: The id of the executable the tool runs: a name only, `agents` imports no `reasoning`
    #: (a test holds it equal to `fsm_llm.reasoning.constants.SOLVE_ID`).
    SOLVE_EXECUTABLE_ID = "reasoning.solve"
