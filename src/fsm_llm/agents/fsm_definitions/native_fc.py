"""Native function-calling FSM (``build_native_fc_fsm``): the shipped file ``patterns/native_fc.json``, instantiated.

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
    # DECISION plan-2026-10-01T093600-944e2692/D-033: the third
    # positional parameter was `complete_fn` before D-028; a caller of
    # the old API bound a function here and its repr was sent as the
    # system policy. Do NOT accept a non-str value silently.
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
    # DECISION plan-2026-07-21T191807-bf7ffe24/D-021
    # Standing instructions belong in the SYSTEM message, and this seam
    # exists because that placement was MEASURED to be the difference
    # between a 4B model doing the work and only talking about it. Live
    # `ollama_chat/qwen3.5:4b`, an EXECUTE role, n=5 per arm, bytes
    # stat'd on disk: the whole role prompt in the USER turn wrote 0/5;
    # the SAME text, unchanged and complete, with everything standing moved
    # into the system message wrote 4/5. Content ablations in between
    # (fixing the writes line: 0/5; deleting the rules block: 2/5) did not
    # reproduce it, so this is placement, not wording.
    # Do NOT "simplify" this into a `system_prompt` REPLACEMENT parameter:
    # the measured arm kept `_SYSTEM_PROMPT` and appended to it, and the
    # base prompt is what tells the model it may call tools at all.
    # Do NOT make it constructor-only either -- `roles.py` obtains this
    # agent through an injectable builder that cannot see the dispatch, so
    # a construction-time-only parameter would be unreachable exactly where
    # it was measured to matter. See decisions.md D-021.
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


# DECISION plan-2026-12-08T081741-86494fb1/D-009
# The run's context carries NO `agent_trace` until `conclude` sets it: with the key present the
# engine runs no arrival of a `call` state, so every tool turn and the end would cost one more
# core step than the handler loop did. Do NOT seed it. The trace lives under `native_trace`.
def native_seed(context: dict[str, Any], task: str) -> dict[str, Any]:
    """*context* (the standard initial context) with the transcript, which is the task as the one user turn."""
    del context[ContextKeys.AGENT_TRACE]
    # DECISION plan-2026-10-01T093600-944e2692/D-026: the transcript is written from the task
    # alone. Do NOT keep a caller's: a planted transcript speaks for the model. Do NOT seed the
    # task through the llm state's instructions either: the golden requests send it as the one
    # user turn. See decisions.md D-026.
    context[_K.TRANSCRIPT] = [{"role": "user", "content": str(task)}]
    context[_K.TRACE] = []
    context.pop(CONTEXT_KEY_VISITS_INTERNAL, None)  # the turn count is the engine's
    return context


def native_fc_options(
    schemas: Sequence[dict[str, Any]], force_final_tool: str | None, repair: bool
) -> dict[str, Any]:
    """The options of the file for one run: the tools, the forced tool (only when it names one of
    them) and the two removal variants (``without_force_final``, ``without_repair``)."""
    # DECISION plan-2026-11-24T043150-a555dcfe/D-021
    # The file holds the FULL machine and two REMOVAL variants, declared `without_repair` first
    # (each removes its highest edge index first, so no index depends on the other variant). Do NOT
    # turn them into add-variants: the patch language cannot insert a key in the middle of `states`
    # (an added state lands after `conclude` and the bytes move) and an edge index would depend on
    # which variant ran. Do NOT reorder the two variants or add an edge to the file without redoing
    # both index lists; `test_pattern_native_fc.py` holds every combination.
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


def build_native_fc_fsm(
    tool_schemas: Sequence[dict[str, Any]],
    *,
    instructions: str,
    force_final_tool: str | None = None,
    repair: bool = False,
) -> dict[str, Any]:
    """Build the native function-calling FSM (``Agent("native_fc")``).

    Contract: returns an FSM definition dict that loads as ``FSMDefinition``. Every state is
    silent (no Pass 2); every model call is a core llm state sending
    ``[system(instructions)] + transcript``. Its ``call`` states name the private primitives of
    ``native_fc_turns``, which only ``native_fc`` serves.
    ``ValueError`` for no tool schema.

    Args:
        tool_schemas: OpenAI function schemas (``ToolRegistry.get_json_schemas``), at least one.
        instructions: the system message of every model turn, sent as given.
        force_final_tool: a tool the run must end by calling. The ``force_final`` state is kept only
            when it names one of ``tool_schemas``; otherwise there is no forced turn.
        repair: keep the ``repair`` state (a structured turn whose response format is read from
            ``CONTEXT_KEY_OUTPUT_RESPONSE_FORMAT``).

    States (``NativeFCStates``): ``call_model`` (initial, the tools, ``tool_choice`` auto),
    ``run_tools``, ``force_final`` (optional: only the forced tool, a named ``tool_choice``) with
    ``run_forced``, ``repair`` (optional: structured, no tools) with ``check_repair``, and
    ``conclude`` (terminal). The edges and their priorities are in the file; the post-loop turns
    are flagged in ``native_fc_turns.py``.
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-009: native_fc is this FSM run by core; each model
    # turn is an llm state, never an LLM call in a handler or a loop in the agent. Do NOT
    # append the forced-tool or repair nudge to the shared transcript: each post-loop turn sends its
    # own copy (transcript + nudge) under its own messages key, so the repair turn never sees the
    # forced turn's nudge and the final answer is never appended (the golden requests pin both). Do
    # NOT decide here whether a post-loop turn is due: the turn flags it when the loop ends; this
    # wrapper only decides whether the state exists (an undeclared forced tool gets no state, so no
    # forced turn: the removal variants). See decisions.md D-009, D-026.
    if not tool_schemas:
        raise ValueError("build_native_fc_fsm needs at least one tool schema")
    # lazy: pattern_inputs imports the sibling `_loop`, so a module-level import would be a cycle
    from fsm_llm.agents.pattern_files import load_envelope
    from fsm_llm.agents.pattern_inputs import pattern_fsm

    return pattern_fsm(
        load_envelope("native_fc"),
        tools=None,
        options=native_fc_options(tool_schemas, force_final_tool, repair),
        variables={"system_message": instructions},
    )


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# DECISION plan-2026-10-01T093600-944e2692/D-032: past the model loop the
# run finishes even when the clock is spent, so a final answer in hand is
# never lost to the forced or repair turn (e1f63a9 checked the clock only
# before loop turns). Do NOT add a clock check, a deadline flag or a loop
# in the agent: the run loop's `seconds_exempt_states` carries it, and `Agent` hands it
# `NativeFCStates.SECONDS_EXEMPT` through `FsmInstance.arun` (`AgentRunContext._seconds_exempt`,
# plan f2de25c6 D-050; step 7.1 had dropped it, so a spent clock lost the forced and repair turns).
# Do NOT drop that argument again. See D-032.
#
# DECISION plan-2026-10-01T093600-944e2692/D-028: this pattern is an FSM run by core
# (through `agents.agent.Agent`); its model turns are llm states. Do NOT
# bring back a loop over model turns, a provider call, a request builder or an injectable
# completion function here: every request rule lives once in core's `llm` package (D-027)
# and the test seam is `llm_interface=`. See decisions.md D-009, D-028.
