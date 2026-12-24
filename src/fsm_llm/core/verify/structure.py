"""The key and kind rules of ``FSMValidator``, over a definition that loaded.

A rule takes ``(definition, raw, result)`` and adds warnings and INFO lines, never an error.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from fsm_llm.constants import TRANSITION_CLASSIFICATION_THRESHOLD_KEY
from fsm_llm.core.definitions import (
    SYNTHESIZE_ORIGIN,
    ClassificationExtractionConfig,
    FieldExtractionConfig,
    FSMDefinition,
    IntentDefinition,
    State,
    Transition,
    TransitionCondition,
    logic_referenced_keys,
)
from fsm_llm.core.state_kinds import (
    LLM,
    classified,
    extracted,
    kind_of,
    raw_conversation,
)

from .result import FSMValidationResult

#: The code of the warning "required keys declared and no edge gates on anything". ``check_fsm``
#: reports it as ``validator-warning`` and drops it where its own ``hollow-state`` says the same.
NO_GATING_EDGE = "no-gating-edge"


def _entries(node: Any, key: str) -> list[Any]:
    """The list a RAW *node* holds under *key*, else ``[]``."""
    value = node.get(key) if isinstance(node, dict) else None
    return value if isinstance(value, list) else []


def _condition_keys(state: State) -> set[str]:
    """Every context key the transition conditions of *state* gate on or read."""
    keys: set[str] = set()
    for transition in state.transitions:
        for condition in transition.conditions or ():
            keys.update(condition.requires_context_keys or ())
            keys |= logic_referenced_keys(condition.logic)
    return keys


def _required(state: State) -> list[str]:
    form = state.conversation
    return (form.required_context_keys if form is not None else None) or []


def _terminal_states(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """INFO: the terminal states. The loader refused a definition with an unreachable state."""
    terminal = ", ".join(
        s for s, state in definition.states.items() if not state.transitions
    )
    result.add_info(f"Terminal states: {terminal}")
    result.add_info(f"Reachable terminal states: {terminal}")


def _required_context_keys(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """Warn on a required context key that nothing gates on.

    Each ``required_context_keys`` entry must itself be named by some transition
    condition of the state, in its ``requires_context_keys`` or read by its
    ``logic``: a gate on another key does not count.
    """
    for state_id, state in definition.states.items():
        required_keys = _required(state)
        gated_keys = _condition_keys(state)
        ungated = [key for key in required_keys if key not in gated_keys]
        if not ungated:
            continue
        if not gated_keys:
            result._add(
                "warning",
                f"State '{state_id}' has required_context_keys {required_keys} "
                "but no transitions with conditions requiring these keys",
                code=NO_GATING_EDGE,
                state=state_id,
            )
        else:
            result._add(
                "warning",
                f"State '{state_id}' declares required_context_keys {ungated} "
                f"that no transition condition gates on "
                f"(conditions require {sorted(gated_keys)})",
                code="ungated-key",
            )


def _handler_only_keys(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """Report a ``handler_only_keys`` entry that may protect nothing.

    A security control whose failure mode is silence: a typo in the list is
    accepted and guards no key. A listed key that is a
    ``classification_extractions`` field name is a WARNING (the list does not
    cover the classification channel). A listed key no state references is an
    INFO line: a key only the host writes looks the same.
    """
    states = definition.states.values()
    by_classifier = {c.field_name for state in states for c in classified(state)}
    referenced = {
        key
        for state in states
        for key in (
            *_required(state),
            *(f.field_name for f in extracted(state)),
            *_condition_keys(state),
        )
    }
    for key in definition.handler_only_keys:
        if key in by_classifier:
            result.add_warning(
                f"handler_only_keys lists '{key}', a classification_extractions "
                "field name: classification writes are not covered by the list"
            )
        elif key not in referenced:
            result.add_info(
                f"handler_only_keys lists '{key}' and no state references it "
                "(expected for a key only the host writes; otherwise check "
                "for a typo)"
            )


def _kind_states(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """Warn on kind-specific designs that fail silently at run time.

    Each kind's own lint, and an extraction channel naming a key the model may not
    write, which the pipeline never extracts: a kind's result key (closed to
    every channel) or a ``handler_only_keys`` entry (classification may write
    one, so ``_handler_only_keys`` reports that channel).
    """
    result_keys: dict[str, str] = {}
    for state in definition.states.values():
        spec = kind_of(state)
        if (key := spec.result_key(state)) is not None:
            result_keys[key] = spec.writer_label
        for message in spec.lint(state, definition):
            result.add_warning(message)
        if state.origin == SYNTHESIZE_ORIGIN:
            result_keys.update(dict.fromkeys(state.set or (), "a synthesize state"))
    handler_only = set(definition.handler_only_keys)
    for state_id, state in definition.states.items():
        for channel, names in (
            ("field_extractions", [f.field_name for f in extracted(state)]),
            ("classification_extractions", [c.field_name for c in classified(state)]),
            ("required_context_keys", _required(state)),
        ):
            for key in names:
                if key in result_keys or (
                    key in handler_only and channel != "classification_extractions"
                ):
                    writer = result_keys.get(key, LLM.writer_label)
                    result.add_warning(
                        f"State '{state_id}' {channel} names '{key}', a key only "
                        f"the host or {writer} writes: it is never extracted"
                    )


def _unknown_keys(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """Warn on FSM-JSON keys that no model field declares.

    Walks the fixed-schema levels only (FSM, states, transitions, conditions,
    field and classification extractions, intents), never a free-form dict field.
    The loader silently drops a misspelled optional key, so this warning is the only
    signal the author gets.
    """

    def warn(node: Any, model: type[BaseModel], where: str) -> None:
        for key in node if isinstance(node, dict) else ():
            if key not in model.model_fields:
                result.add_warning(
                    f"Unknown key '{key}' in {where} (not a recognized "
                    f"{model.__name__} field); it will be ignored on load"
                )

    warn(raw, FSMDefinition, "FSM definition")
    for state_id, state in raw["states"].items():
        at = f"state '{state_id}'"
        warn(state, State, at)
        form = raw_conversation(state)
        for i, field in enumerate(_entries(form, "field_extractions")):
            warn(field, FieldExtractionConfig, f"{at} field_extractions #{i}")
        for i, entry in enumerate(_entries(form, "classification_extractions")):
            where = f"{at} classification_extractions #{i}"
            warn(entry, ClassificationExtractionConfig, where)
            for j, intent in enumerate(_entries(entry, "intents")):
                warn(intent, IntentDefinition, f"{where} intent #{j}")
        for i, transition in enumerate(_entries(state, "transitions")):
            where = f"{at} transition #{i}"
            warn(transition, Transition, where)
            for j, condition in enumerate(_entries(transition, "conditions")):
                warn(condition, TransitionCondition, f"{where} condition #{j}")


def _transition_classification_keys(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """Warn on a ``transition_classification`` key that names no target.

    Every key but the reserved threshold key must name a target state of one of
    the state's own transitions: the pipeline reads the config for the tied
    options only, so any other key is never used.
    """
    for state_id, state in definition.states.items():
        targets = {t.target_state for t in state.transitions}
        for key in state.transition_classification or ():
            if key != TRANSITION_CLASSIFICATION_THRESHOLD_KEY and key not in targets:
                result.add_warning(
                    f"State '{state_id}' transition_classification key "
                    f"'{key}' names no target of its transitions; it is "
                    "never used"
                )


#: The rules in the order their lines are reported.
STRUCTURE_RULES = (
    _terminal_states,
    _required_context_keys,
    _handler_only_keys,
    _kind_states,
    _unknown_keys,
    _transition_classification_keys,
)
