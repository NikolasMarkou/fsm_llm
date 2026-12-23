"""Native function-calling FSM: the shipped file ``patterns/native_fc.json``, run through ``pattern_fsm``.

The rules of the pattern that are no file data and that ``agents.agent.Agent`` reads (plan f2de25c6 step 4.2):

- ``NATIVE_SYSTEM_PROMPT``, ``check_system_policy(value)`` (``TypeError`` for a non-str, non-None value) and
  ``native_system_message(policy)``: the system message of every model turn.
- ``native_step_ceiling(max_iterations) -> (ceiling, formula)``: two core steps per model loop turn plus the
  post-loop turns.
- ``native_seed(context, task)``: the transcript the run starts with, as the one user turn; the same dict, edited.
- ``native_run_inputs(tools, force_final_tool, repair, policy) -> (options, variables)``: the options and the
  text variable of the file for one run (the tools are read now: a tool registered since construction is declared).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fsm_llm.agents.constants import ContextKeys, Defaults, NativeFCContextKeys
from fsm_llm.constants import CONTEXT_KEY_VISITS_INTERNAL

_K = NativeFCContextKeys
NATIVE_SYSTEM_PROMPT = (
    "You are a capable AI agent. Use the provided tools to gather information "
    "and complete the task. Call tools when you need external data; when you "
    "have enough information, reply with the final answer and no further tool "
    "calls."
)


def check_system_policy(value: str | None) -> str | None:
    """*value* when it is a ``str`` or ``None``, else ``TypeError`` (a function bound here by an old caller)."""
    # A caller of the old API bound a function here (`complete_fn`) and its repr was sent as the system policy; never accept a non-str value silently.
    if value is not None and not isinstance(value, str):
        raise TypeError(
            "system_policy must be a str or None, got "
            f"{type(value).__name__} (complete_fn was removed: inject "
            "llm_interface= instead)"
        )
    return value


def native_system_message(policy: str | None) -> str:
    """The system message of a run: the base prompt plus any *policy* (``NATIVE_SYSTEM_PROMPT`` unchanged when the
    policy is unset or blank: the no-policy path is byte-identical to before). Never raises for a str or None."""
    # Standing instructions are appended to the base prompt in the system message (measured: 4/5 against 0/5 in the user turn); never a replacement parameter, never constructor-only.
    if not policy:
        return NATIVE_SYSTEM_PROMPT
    return f"{NATIVE_SYSTEM_PROMPT}\n\n{policy}"


def native_step_ceiling(max_iterations: int) -> tuple[int, str]:
    """Two core steps per model loop turn plus the post-loop turns, and the formula that says so."""
    per_turn = Defaults.NATIVE_FC_STEPS_PER_TURN
    post_loop = Defaults.NATIVE_FC_POST_LOOP_STEPS
    return (
        per_turn * max_iterations + post_loop,
        f"{per_turn} x max_iterations {max_iterations} + {post_loop} post-loop steps",
    )


# The context carries no `agent_trace` until `conclude` sets it (with the key present the engine runs no arrival of a `call` state); never seed it.
def native_seed(context: dict[str, Any], task: str) -> dict[str, Any]:
    """*context* (the standard initial context) with the transcript, which is the task as the one user turn."""
    del context[ContextKeys.AGENT_TRACE]
    # The transcript is written from the task alone, as the one user turn; never keep a caller's (a planted transcript speaks for the model).
    context[_K.TRANSCRIPT] = [{"role": "user", "content": str(task)}]
    context[_K.TRACE] = []
    context.pop(CONTEXT_KEY_VISITS_INTERNAL, None)  # the turn count is the engine's
    return context


# Each model turn is an llm state run by core; each post-loop turn sends its own copy of the transcript plus its nudge, never appended to the shared transcript.
def native_fc_options(
    schemas: Sequence[dict[str, Any]], force_final_tool: str | None, repair: bool
) -> dict[str, Any]:
    """The options of the file for one run: the tools, the forced tool (only when it names one of
    them) and the two removal variants (``without_force_final``, ``without_repair``)."""
    # The file holds the full machine and two removal variants, `without_repair` first; never make them add-variants or reorder them (edge indexes and bytes would move).
    forced = [
        schema
        for schema in schemas
        if force_final_tool
        and schema.get("function", {}).get("name") == force_final_tool
    ]
    return {
        "tool_schemas": [dict(schema) for schema in schemas],
        "forced_tools": forced,
        "force_final_tool": force_final_tool if forced and force_final_tool else "",
        "without_force_final": not forced,
        "without_repair": not repair,
    }


def native_run_inputs(
    tool_schemas: Sequence[dict[str, Any]],
    force_final_tool: str | None,
    repair: bool,
    policy: str | None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """``(options, variables)`` of the file for one run (see the module text)."""
    options = native_fc_options(tool_schemas, force_final_tool, repair)
    return options, {
        "system_message": native_system_message(check_system_policy(policy))
    }


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# Past the model loop the run finishes even when the clock is spent (`seconds_exempt_states` carries it); never add a clock check or a loop in the agent, never drop that argument.
# This pattern is an FSM run by core and its model turns are llm states; never bring back a loop over model turns, a provider call, a request builder or an injectable completion function.
