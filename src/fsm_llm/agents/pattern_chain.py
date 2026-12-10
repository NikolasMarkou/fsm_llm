"""What the graph ``prompt_chain`` needs from the agent side.

``patterns/prompt_chain.json`` is a template: one speaking state per step, one silent ``call`` state
per GATED step (it applies the host's validation function, ``pattern_callables``) and ``output``.
The template holds every expression; this module gives it strings and integers only.

Interface contract (callers: ``pattern_inputs.pattern_fsm``, ``pattern_callables``,
``PatternAgent``, ``PromptChainAgent``):

- ``chain_options(chain) -> dict``: the options of the file for a list of ``ChainStep``: ``steps``
  (``{name, extraction_instructions, response_instructions, gated}``; a step is gated by its
  function) and ``max_iterations`` (the run's step budget, ``FSM_BUDGET_MULTIPLIER`` per step).
- ``chain_records(steps, text=...) -> dict``: the derived options ``chain_states`` (one record per
  step), ``chain_gates`` (one per gated step) and ``chain_output`` (one). State ids and next ids are
  computed here, in Python: ``+`` of the expression language yields floats and may build no id.
  ``text(index, part, value)`` maps the operator text of step ``index`` (default: the value itself,
  which is how the defaults of the file are written). ``InstantiationError`` for no step and for a
  step that is no ``{name, extraction_instructions, response_instructions, gated}`` object.
- ``chain_instance(steps) -> (derived, restore)``: the records with a placeholder for each operator
  text, and the function that puts the texts into the expanded FSM and loads it. ``restore(fsm) ->
  dict`` raises ``InstantiationError`` for texts the FSM definition refuses (too long, empty where a
  text is required).
- ``gate_tool_name(index) -> str``: the name of the gate tool of step ``index``.
- ``keep_gate_turn(api, conversation_id, *, raise_errors)`` (before every core step) and
  ``chain_cut_off(api, conversation_id, last) -> dict`` (after the run): see the functions.

Operator text (names, prompts) never passes through the expander: it is put in AFTER the expansion,
in one pass that never rescans an inserted text, so a ``{{marker}}`` or a ``{"$": ...}``-like prompt
stays the text it is.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fsm_llm.agents.constants import ContextKeys, Defaults, PromptChainStates
from fsm_llm.agents.definitions import ChainStep
from fsm_llm.agents.fsm_definitions._loop import _field
from fsm_llm.agents.prompts import build_chain_step_field_instructions
from fsm_llm.core.definitions import (
    CONTEXT_KEY_CUT_OFF,
    DEFAULT_CALL_RESULT_KEY,
    FSMDefinition,
)
from fsm_llm.core.definitions.executable import InstantiationError
from fsm_llm.handlers import HandlerExecutionError

__all__ = [
    "CHAIN_DERIVED_OPTIONS",
    "chain_cut_off",
    "chain_instance",
    "chain_options",
    "chain_records",
    "gate_tool_name",
    "keep_gate_turn",
]

#: The options of ``patterns/prompt_chain.json`` the agent derives from ``steps``.
CHAIN_DERIVED_OPTIONS = ("chain_states", "chain_gates", "chain_output")

#: The internal context key holding the cut-off record of the turn that entered a gate state.
_GATE_CUT_OFF = "_gate_cut_off"

#: The placeholder of an operator text (private-use characters around ``index.part``).
_PLACEHOLDER = re.compile("\ue000([0-9]+)\\.([a-z]+)\ue001")

_TEXT_PARTS = ("name", "extraction_instructions", "response_instructions")


def chain_options(chain: Sequence[ChainStep]) -> dict[str, Any]:
    """The options of ``patterns/prompt_chain.json`` for *chain* (see the module text)."""
    return {
        "steps": [
            {
                "name": step.name,
                "extraction_instructions": step.extraction_instructions,
                "response_instructions": step.response_instructions,
                "gated": step.validation_fn is not None,
            }
            for step in chain
        ],
        "max_iterations": len(chain) * Defaults.FSM_BUDGET_MULTIPLIER,
    }


def gate_tool_name(index: int) -> str:
    """The name of the gate tool (and the literal ``call`` target) of step *index*."""
    return f"chain_gate_{index}"


def _checked(steps: object) -> list[Mapping[str, Any]]:
    if not isinstance(steps, Sequence) or isinstance(steps, str) or not steps:
        raise InstantiationError("a chain needs a step")
    for step in steps:
        if not isinstance(step, Mapping) or not {*_TEXT_PARTS, "gated"} <= set(step):
            raise InstantiationError(
                "a chain step is {name, extraction_instructions, response_instructions, gated}"
            )
    return list(steps)


def chain_records(
    steps: object,
    text: Callable[[int, str, str], str] = lambda index, part, value: value,
) -> dict[str, list[dict[str, Any]]]:
    """The derived options of the file for *steps* (see the module text)."""
    chain = _checked(steps)
    count = len(chain)
    gated = [bool(step["gated"]) for step in chain]
    ids = [f"{PromptChainStates.STEP_PREFIX}{i}" for i in range(count)]
    ids.append(PromptChainStates.OUTPUT)
    names = [text(i, "name", step["name"]) for i, step in enumerate(chain)]
    states: list[dict[str, Any]] = []
    gates: list[dict[str, Any]] = []
    for i, step in enumerate(chain):
        respond = text(i, "response_instructions", step["response_instructions"])
        extract = text(i, "extraction_instructions", step["extraction_instructions"])
        after_gate = i > 0 and gated[i - 1]
        target = f"gate_{i}" if gated[i] else ids[i + 1]
        states.append(
            {
                "kind": "checked" if after_gate else ("plain" if i else "first"),
                "id": ids[i],
                "number": i,
                "label": f"Step {i + 1}: {names[i]}",
                "name": names[i],
                "response": respond,
                "field": _field(
                    ContextKeys.CHAIN_STEP_RESULT,
                    "any",
                    build_chain_step_field_instructions(i, names[i], respond, extract),
                    (ContextKeys.CHAIN_RESULTS,),
                ),
                "next": target,
                "proceed": f"Proceed to {'output' if i == count - 1 else names[i]}",
                "stop": f"Stop: the gate of {names[i - 1]} failed"
                if after_gate
                else "",
                # a state entered after a gate has a call record its prompts must not show
                "scoped": any(gated[:i]),
            }
        )
        if gated[i]:
            gates.append(
                {
                    "id": f"gate_{i}",
                    "label": f"Gate of step {i + 1}",
                    "target": gate_tool_name(i),
                    "next": ids[i + 1],
                }
            )
    output = {
        "gated": gated[-1],
        "count": count,
        # a gate of an EARLIER step that failed: its record made `chain_step_index` i + 1 and the
        # run left from the next state, one transition later
        "fails": [
            {"index": i + 1, "count": i + 2} for i in range(count - 1) if gated[i]
        ],
        "scoped": any(gated),
    }
    return {"chain_states": states, "chain_gates": gates, "chain_output": [output]}


def chain_instance(
    steps: object,
) -> tuple[dict[str, list[dict[str, Any]]], Callable[[dict[str, Any]], dict[str, Any]]]:
    """The records with placeholders and the function that restores the texts (see the module text)."""
    texts: dict[tuple[str, str], str] = {}

    def placeholder(index: int, part: str, value: str) -> str:
        key = part.replace("_", "")
        texts[(str(index), key)] = value
        return f"\ue000{index}.{key}\ue001"

    derived = chain_records(steps, placeholder)

    def fill(node: Any) -> Any:
        if isinstance(node, str):
            return _PLACEHOLDER.sub(lambda m: texts.get((m[1], m[2]), m[0]), node)
        if isinstance(node, Mapping):
            return {key: fill(value) for key, value in node.items()}
        if isinstance(node, list):
            return [fill(value) for value in node]
        return node

    def restore(fsm: dict[str, Any]) -> dict[str, Any]:
        filled: dict[str, Any] = fill(fsm)
        try:
            FSMDefinition(**filled)
        except (ValueError, TypeError) as error:
            # the type only: a step text must not reach an error (D-019 of plan a555dcfe)
            raise InstantiationError(
                f"the chain is not a valid FSM definition ({type(error).__name__})"
            ) from None
        return filled

    return derived, restore


def _raw(api: Any, conversation_id: str) -> dict[str, Any]:
    raw = api.fsm_manager.copy_raw_context_data(
        api.get_sub_conversation_id(conversation_id)
    )
    return raw or {}


def keep_gate_turn(api: Any, conversation_id: str, *, raise_errors: bool) -> None:
    """Before a core step: keep what the turn that entered a gate state recorded.

    A gate splits what was one turn (the step's extraction, then the next state's reply) into several,
    and the engine clears the cut-off record at the start of every turn, so the record of the entering
    turn is kept under an internal key until a step begins outside a gate state. A gate takes two core
    steps (one decides, one leaves): the second records nothing and must not erase it. With
    ``raise_errors`` (the host asked for ``handler_error_mode="raise"``) a gate whose function did not
    complete raises ``HandlerExecutionError``, which fails the run as the raising gate handler did.
    """
    state = api.fsm_definition.states.get(api.get_current_state(conversation_id))
    gate = state is not None and state.call is not None
    raw = _raw(api, conversation_id)
    held = raw.get(_GATE_CUT_OFF) or {}
    record = (raw.get(CONTEXT_KEY_CUT_OFF) or held) if gate else {}
    if record != held:
        api.update_context(conversation_id, {_GATE_CUT_OFF: dict(record)})
    if not (gate and raise_errors):
        return
    ended = raw.get(DEFAULT_CALL_RESULT_KEY) or {}
    if ended.get("state") == state.id and ended.get("status") in ("failed", "aborted"):
        raise HandlerExecutionError(
            state.call.target,
            RuntimeError(
                f"the validation function did not complete ({ended.get('reason')})"
            ),
        )


def chain_cut_off(
    api: Any, conversation_id: str, last: Mapping[str, Any]
) -> dict[str, Any]:
    """The cut-off record of the run: *last* (the last turn's) plus that of the gate-entering turn
    before it. Never raises for a conversation that is gone (then *last* alone)."""
    if conversation_id not in api.list_active_conversations():
        return dict(last)
    held = _raw(api, conversation_id).get(_GATE_CUT_OFF)
    if not isinstance(held, dict) or not held:
        return dict(last)
    merged = {**held, **last}
    if fields := [*held.get("fields", []), *last.get("fields", [])]:
        merged["fields"] = list(dict.fromkeys(fields))
    return merged


# Moved here with the class that carried it (plan f2de25c6 step 7.1, D-038): the rule binds the file, not a class.
# The rules of `patterns/prompt_chain.json` (a JSON file holds no comment, so they live here):
#
# DECISION plan-2026-09-29T103145-06a5ec0a/D-038: the verdict of step i is applied on ENTRY to the
# state after it, after the step's `chain_step_result` was recorded: a false verdict writes
# `forced_stop_reason` gate_failed and KEEPS `chain_step_result`, so that state's turn skips its
# extraction (skip-if-set) and its stop edge routes to `output`. Do NOT clear the result on a failed
# gate, do NOT route on `gate_passed` (the verdict value is the host's) and do NOT apply the record on
# an edge of the step itself.
#
# DECISION plan-2026-12-07T050529-791517ca/D-012: a gate that raises records NOTHING (no result, no
# index, no `gate_passed`, no clear) and the chain goes on: the next state reuses the result. This is
# the behaviour of the handler path, kept as it was; do NOT change it inside this document without a
# decision of its own. See decisions.md D-012.
#
# DECISION plan-2026-12-07T050529-791517ca/D-013: a gate tool is reached by the literal target of its
# own `call` state only, with named inputs, and every state entered after a gate has a
# `context_scope` so the call record (which names the tool) stays out of its prompts. Do NOT give a
# gate a whole-context input and do NOT let a model's value pick a target. See decisions.md D-013.
