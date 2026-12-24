"""The graph rules of ``FSMValidator``, over a definition that loaded: ties, loops, paths.

A rule takes ``(definition, raw, result)`` and adds warnings and INFO lines, never an error.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from fsm_llm.constants import TRANSITION_CLASSIFICATION_FALLBACK_INTENT
from fsm_llm.core.definitions import (
    MAX_CLASSIFICATION_INTENTS,
    FSMDefinition,
    reachable_from,
)

from .flow import strongly_connected_components
from .result import FSMValidationResult


def _targets(definition: FSMDefinition) -> dict[str, list[str]]:
    """The targets of each state, in the order of its transitions."""
    return {
        state_id: [t.target_state for t in state.transitions]
        for state_id, state in definition.states.items()
    }


def _state_complexity(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """INFO on states with many transitions; WARNING on a tie the classifier cannot hold."""
    states = definition.states
    complex_states = [
        f"'{state_id}' ({len(state.transitions)} transitions)"
        for state_id, state in states.items()
        if len(state.transitions) > 3
    ]
    if complex_states:
        result.add_info(
            f"Complex states with many transitions: {', '.join(complex_states)}"
        )

    # A tie the classifier schema cannot hold stays in the state at run time: the
    # schema takes MAX_CLASSIFICATION_INTENTS intents, one of them the fallback.
    max_targets = MAX_CLASSIFICATION_INTENTS - 1
    for state_id, state in states.items():
        by_priority: dict[int, set[str]] = {}
        for t in state.transitions:
            by_priority.setdefault(t.priority, set()).add(t.target_state)
        for priority, targets in by_priority.items():
            if (
                len(targets) > max_targets
                or TRANSITION_CLASSIFICATION_FALLBACK_INTENT in targets
            ):
                result.add_warning(
                    f"State '{state_id}': {len(targets)} transitions at "
                    f"priority {priority} go to distinct targets; if they "
                    f"tie the classifier cannot hold them (at most {max_targets}, none "
                    f"named '{TRANSITION_CLASSIFICATION_FALLBACK_INTENT}') "
                    f"and the conversation stays in the state"
                )


def _loops(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """Report each loop of the graph once: INFO, or a WARNING when it is a trap.

    A loop is a strongly connected component of two or more states, or a state with an
    edge to itself. It is a trap when no terminal state can be reached from it: a
    conversation that enters it can never end. The INFO line names one shortest cycle
    through the first state of the component.
    """
    adjacency = _targets(definition)
    order = {state_id: i for i, state_id in enumerate(adjacency)}
    reverse: dict[str, list[str]] = {state_id: [] for state_id in adjacency}
    for state_id, targets in adjacency.items():
        for target in targets:
            reverse[target].append(state_id)
    can_finish = reachable_from(reverse, [s for s in adjacency if not adjacency[s]])
    loops = [
        component
        for component in strongly_connected_components(adjacency, order)
        if len(component) > 1 or component[0] in adjacency[component[0]]
    ]
    if not loops:
        result.add_info("No cycles detected in the FSM")
    traps = []
    for component in sorted(loops, key=lambda members: order[members[0]]):
        first = component[0]
        if first not in can_finish:
            traps.append(", ".join(f"'{state_id}'" for state_id in component))
            continue
        ways = [_shortest_path(adjacency, target, first) for target in adjacency[first]]
        cycle = min((way for way in ways if way), key=len)
        result.add_info(f"Cycle detected: {' → '.join([first, *cycle[:-1]])}")
    for states_str in traps:
        result.add_warning(
            f"Trap cycle with no path to a terminal state: {states_str} "
            "(a conversation that enters it can never end)"
        )


def _paths(
    definition: FSMDefinition, raw: dict[str, Any], result: FSMValidationResult
) -> None:
    """INFO: the shortest path from the initial state to each terminal state."""
    adjacency = _targets(definition)
    for terminal in (state_id for state_id in adjacency if not adjacency[state_id]):
        path = _shortest_path(adjacency, definition.initial_state, terminal)
        if path:
            result.add_info(
                f"Shortest path to terminal state '{terminal}': {' → '.join(path)}"
            )


def _shortest_path(
    adjacency: dict[str, list[str]], start: str, end: str
) -> list[str] | None:
    """The shortest path of state ids from *start* to *end*, or None when there is none."""
    came_from: dict[str, str | None] = {start: None}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == end:
            path = []
            at: str | None = node
            while at is not None:
                path.append(at)
                at = came_from[at]
            return path[::-1]
        for target in adjacency[node]:
            if target not in came_from:
                came_from[target] = node
                queue.append(target)
    return None


#: The rules in the order their lines are reported.
GRAPH_RULES = (_state_complexity, _loops, _paths)
