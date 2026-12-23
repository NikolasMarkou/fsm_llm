"""Structure, key and kind checks of ``FSMValidator`` (``StructureMixin``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, get_args

from pydantic import BaseModel

from fsm_llm.constants import (
    DEFAULT_COMPLETION_RESULT_KEY,
    TRANSITION_CLASSIFICATION_THRESHOLD_KEY,
)
from fsm_llm.core.definitions import (
    SYNTHESIZE_ORIGIN,
    ClassificationExtractionConfig,
    CompletionResponse,
    FieldExtractionConfig,
    FSMDefinition,
    IntentDefinition,
    State,
    Transition,
    TransitionCondition,
    dangling_transition_message,
    logic_referenced_keys,
    orphaned_states_message,
    unknown_initial_state_message,
)
from fsm_llm.core.definitions.schema import newer_fields
from fsm_llm.core.state_kinds import LLM, RawLintServices, raw_kinds

if TYPE_CHECKING:
    from .result import FSMValidationResult

#: The code of the warning "required keys declared and no edge gates on anything". ``check_fsm``
#: reports it as ``validator-warning`` and drops it where its own ``hollow-state`` says the same.
NO_GATING_EDGE = "no-gating-edge"

# The result kinds an llm state can produce, read off the one model
# that defines them: every kind with tools, all but ``calls`` without.
_RESULT_KINDS: tuple[str, ...] = get_args(
    CompletionResponse.model_fields["kind"].annotation
)


def _entries(value: Any) -> list[Any]:
    """``value`` when it is a list, else ``[]`` (a bad raw shape is stage 0's to report)."""
    return value if isinstance(value, list) else []


def _string_literals(node: Any) -> set[str]:
    """Every ``str`` leaf of a JsonLogic expression (keys excluded)."""
    # Never make this recursive again: a condition's data list is not depth-checked.
    found: set[str] = set()
    seen: set[int] = set()
    stack = [node]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            found.add(item)
        elif isinstance(item, (dict, list)) and id(item) not in seen:
            seen.add(id(item))
            stack.extend(item.values() if isinstance(item, dict) else item)
    return found


def _condition_keys(state: dict[str, Any]) -> set[str]:
    """Every context key the transition conditions of a well-typed raw state gate on or read."""
    # Read every optional list with `or []`, never `.get(k, [])`: a dumped FSM holds an explicit `None`.
    keys: set[str] = set()
    for transition in state.get("transitions") or []:
        for condition in transition.get("conditions") or []:
            keys.update(condition.get("requires_context_keys") or [])
            keys |= logic_referenced_keys(condition.get("logic"))
    return keys


class StructureMixin:
    """The structure and key checks of ``FSMValidator`` (stages 1 to 3 of ``validate``)."""

    if TYPE_CHECKING:
        # Provided by ``FSMValidator`` and ``GraphMixin`` (declared for mypy only).
        fsm_data: dict[str, Any]
        fsm_name: Any
        states: Any
        initial_state: Any
        result: FSMValidationResult
        _definition: FSMDefinition | None
        _initial_state_refused: bool
        _stated_defects: set[str]

        def _get_reachable_states(self) -> set[str]: ...

        def _get_terminal_states(self) -> set[str]: ...

    def _structure_is_well_typed(self) -> bool:
        """True when the raw dicts have the container types every later stage reads.

        ``initial_state`` a str, ``states`` a dict of dicts, each ``transitions`` a
        list of dicts whose ``target_state`` is a str, absent or None.
        """
        if not isinstance(self.initial_state, str) or not isinstance(self.states, dict):
            return False
        for state in self.states.values():
            if not isinstance(state, dict):
                return False
            transitions = state.get("transitions", [])
            if not isinstance(transitions, list):
                return False
            for transition in transitions:
                if not isinstance(transition, dict):
                    return False
                if not isinstance(transition.get("target_state"), str | None):
                    return False
        return True

    def _validate_fsm_structure(self):
        """The initial state exists, every transition target exists, no state is orphaned."""
        # Report a structural defect once (skip what a `Schema:` error already states), but never drop this stage when stage 0 failed.
        if not self.initial_state:
            if not self._initial_state_refused:
                self.result.add_error("No initial state defined")
            return
        elif self.initial_state not in self.states:
            self._add_structure_error(unknown_initial_state_message(self.initial_state))
            return

        # No "No states defined" branch on purpose: an empty `self.states` always takes the
        # arm above, whose message is the right one for an empty FSM.

        for state_id, state in self.states.items():
            transitions = state.get("transitions", [])
            for transition in transitions:
                target = transition.get("target_state", "")
                if not target:
                    self.result.add_error(
                        f"Missing target_state in transition from '{state_id}'"
                    )
                elif target not in self.states:
                    self._add_structure_error(
                        dangling_transition_message(state_id, target)
                    )

        reachable_states = self._get_reachable_states()
        orphaned_states = set(self.states.keys()) - reachable_states
        if orphaned_states:
            self._add_structure_error(orphaned_states_message(orphaned_states))

    def _add_structure_error(self, message: str) -> None:
        """Add ``message`` as an error unless stage 0 or this stage already said it."""
        if message not in self._stated_defects:
            self._stated_defects.add(message)
            self.result.add_error(message)

    def _validate_terminal_states(self):
        """A terminal state exists and at least one is reachable from the initial state."""
        terminal_states = self._get_terminal_states()

        if not terminal_states:
            self.result.add_error(
                "No terminal states found. At least one state must have no outgoing transitions."
            )
            return

        self.result.add_info(f"Terminal states: {', '.join(terminal_states)}")

        reachable_states = self._get_reachable_states()
        reachable_terminal_states = terminal_states.intersection(reachable_states)

        if not reachable_terminal_states:
            self.result.add_error(
                "No terminal states are reachable from the initial state."
            )
        else:
            self.result.add_info(
                f"Reachable terminal states: {', '.join(reachable_terminal_states)}"
            )

    def _validate_required_context_keys(self):
        """Warn on a required context key that nothing gates on.

        Each ``required_context_keys`` entry must itself be named by some transition
        condition of the state, in its ``requires_context_keys`` or read by its
        ``logic``: a gate on another key does not count. WARNING only: the loader
        accepts an ungated required key.
        """
        for state_id, state in self.states.items():
            # Read lists with `or []`, never `.get(k, [])`: `model_dump()` writes an explicit `None`, and a dumped FSM would be reported invalid.
            required_keys = state.get("required_context_keys") or []

            if not required_keys:
                continue

            gated_keys = _condition_keys(state)

            ungated = [key for key in required_keys if key not in gated_keys]
            if not ungated:
                continue

            if not gated_keys:
                self.result._add(
                    "warning",
                    f"State '{state_id}' has required_context_keys {required_keys} "
                    "but no transitions with conditions requiring these keys",
                    code=NO_GATING_EDGE,
                    state=state_id,
                )
            else:
                self.result._add(
                    "warning",
                    f"State '{state_id}' declares required_context_keys {ungated} "
                    f"that no transition condition gates on "
                    f"(conditions require {sorted(gated_keys)})",
                    code="ungated-key",
                )

    def _validate_handler_only_keys(self):
        """Report a ``handler_only_keys`` entry that may protect nothing.

        A security control whose failure mode is silence: a typo in the list is
        accepted and guards no key. Never an error. A listed key that is a
        ``classification_extractions`` field name is a WARNING (the list does not
        cover the classification channel). A listed key no state references is an
        INFO line: a key only a handler writes looks the same, and the validator
        cannot see handlers.
        """
        listed = self.fsm_data.get("handler_only_keys") or []
        if not listed:
            return
        referenced: set[str] = set()
        classified: set[str] = set()
        for state in self.states.values():
            referenced.update(state.get("required_context_keys") or [])
            for fe in state.get("field_extractions") or []:
                referenced.add(fe.get("field_name"))
            for ce in state.get("classification_extractions") or []:
                classified.add(ce.get("field_name"))
            referenced |= _condition_keys(state)
        referenced |= classified
        for key in listed:
            if key in classified:
                self.result.add_warning(
                    f"handler_only_keys lists '{key}', a classification_extractions "
                    "field name: classification writes are not covered by the list"
                )
            elif key not in referenced:
                self.result.add_info(
                    f"handler_only_keys lists '{key}' and no state references it "
                    "(expected for a key only a handler writes; otherwise check "
                    "for a typo)"
                )

    def _validate_kind_states(self) -> None:
        """Warn on kind-specific designs that fail silently at run time.

        Each kind's own raw lint, and an extraction channel naming a handler-owned
        key, which the pipeline never extracts: a kind's result key (closed to
        every channel) or a ``handler_only_keys`` entry (classification may write
        one, so ``_validate_handler_only_keys`` reports that channel). WARNINGs
        only: the loader accepts these shapes.
        """
        services = RawLintServices(
            result_kinds=_RESULT_KINDS,
            default_result_key=DEFAULT_COMPLETION_RESULT_KEY,
            string_literals=_string_literals,
        )
        result_keys: dict[str, str] = {}
        for state_id, state in self.states.items():
            for spec in raw_kinds(state):
                key = spec.raw_result_key(state, services)
                if key is not None:
                    # every extraction channel is closed to it
                    result_keys[key] = spec.writer_label
                for message in spec.lint_raw(state_id, state, self.fsm_data, services):
                    self.result.add_warning(message)
            written = state.get("set")
            if state.get("origin") == SYNTHESIZE_ORIGIN and isinstance(written, dict):
                result_keys.update(dict.fromkeys(written, "a synthesize state"))
        handler_only = set(self.fsm_data.get("handler_only_keys") or [])
        for state_id, state in self.states.items():
            declared = [
                ("field_extractions", fe.get("field_name"))
                for fe in state.get("field_extractions") or []
            ]
            declared += [
                ("classification_extractions", ce.get("field_name"))
                for ce in state.get("classification_extractions") or []
            ]
            declared += [
                ("required_context_keys", key)
                for key in state.get("required_context_keys") or []
            ]
            for channel, key in declared:
                owned = key in result_keys or (
                    key in handler_only and channel != "classification_extractions"
                )
                if owned:
                    writer = result_keys.get(key, LLM.writer_label)
                    self.result.add_warning(
                        f"State '{state_id}' {channel} names '{key}', a key only "
                        f"handlers or {writer} write: it is never extracted"
                    )

    def _validate_unknown_keys(self):
        """Warn (never error) on FSM-JSON keys that no model field declares.

        Walks the fixed-schema levels only (FSM, states, transitions, conditions,
        field and classification extractions, intents) and compares each raw dict's
        keys with the `model_fields` of its model. The loader silently drops a
        misspelled optional key, so this warning is the only signal the author gets.

        Warning tier only, never `add_error` (the loader accepts extra keys), and never descend into the free-form dict fields: their keys are data.
        """

        def _warn_unknown(node: Any, model: type[BaseModel], where: str) -> None:
            if not isinstance(node, dict):
                return
            allowed = set(model.model_fields.keys())
            for key in node:
                if key not in allowed:
                    self.result.add_warning(
                        f"Unknown key '{key}' in {where} (not a recognized "
                        f"{model.__name__} field); it will be ignored on load"
                    )

        _warn_unknown(self.fsm_data, FSMDefinition, "FSM definition")

        if not isinstance(self.states, dict):
            return
        for state_id, state in self.states.items():
            _warn_unknown(state, State, f"state '{state_id}'")
            if not isinstance(state, dict):
                continue
            for f_idx, field in enumerate(_entries(state.get("field_extractions"))):
                where = f"state '{state_id}' field_extractions #{f_idx}"
                _warn_unknown(field, FieldExtractionConfig, where)
            classified = _entries(state.get("classification_extractions"))
            for c_idx, entry in enumerate(classified):
                where = f"state '{state_id}' classification_extractions #{c_idx}"
                _warn_unknown(entry, ClassificationExtractionConfig, where)
                intents = _entries(
                    entry.get("intents") if isinstance(entry, dict) else None
                )
                for i_idx, intent in enumerate(intents):
                    _warn_unknown(intent, IntentDefinition, f"{where} intent #{i_idx}")
            transitions = state.get("transitions", [])
            if not isinstance(transitions, list):
                continue
            for t_idx, transition in enumerate(transitions):
                _warn_unknown(
                    transition, Transition, f"state '{state_id}' transition #{t_idx}"
                )
                if not isinstance(transition, dict):
                    continue
                conditions = transition.get("conditions") or []
                if not isinstance(conditions, list):
                    continue
                for c_idx, condition in enumerate(conditions):
                    _warn_unknown(
                        condition,
                        TransitionCondition,
                        f"state '{state_id}' transition #{t_idx} condition #{c_idx}",
                    )

    def _validate_schema_versions(self) -> None:
        """Warn (never error) when the declared version predates a field used.

        Warning tier only, never `add_error`: the loader accepts a definition whose declared version predates a field it uses.
        """
        if self._definition is None:
            return
        for finding in newer_fields(self._definition):
            self.result.add_warning(f"Version: {finding.message}")

    def _validate_transition_classification_keys(self) -> None:
        """Warn on a ``transition_classification`` key that names no target.

        Every key but the reserved threshold key must name a target state of one of
        the state's own transitions: the pipeline reads the config for the tied
        options only, so any other key is never used. WARNING only: the loader
        accepts the shape.
        """
        for state_id, state in self.states.items():
            config = state.get("transition_classification")
            if not isinstance(config, dict):
                continue
            targets = {t.get("target_state") for t in state.get("transitions") or []}
            for key in config:
                if (
                    key != TRANSITION_CLASSIFICATION_THRESHOLD_KEY
                    and key not in targets
                ):
                    self.result.add_warning(
                        f"State '{state_id}' transition_classification key "
                        f"'{key}' names no target of its transitions; it is "
                        "never used"
                    )
