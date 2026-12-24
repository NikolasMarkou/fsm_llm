"""Graph analysis of ``FSMValidator`` (``GraphMixin``): complexity, cycles, traps, paths."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import TRANSITION_CLASSIFICATION_FALLBACK_INTENT
from fsm_llm.core.definitions import MAX_CLASSIFICATION_INTENTS, reachable_from

from .flow import strongly_connected_components

if TYPE_CHECKING:
    from .result import FSMValidationResult


class GraphMixin:
    """The graph analysis of ``FSMValidator`` (stages 4 to 6 of ``validate``): complexity, cycles, paths."""

    if TYPE_CHECKING:
        # Provided by ``FSMValidator`` (declared for mypy only).
        fsm_data: dict[str, Any]
        states: Any
        initial_state: Any
        result: FSMValidationResult
        _reachable_states_cache: set[str] | None

    def _analyze_state_complexity(self):
        """INFO on states with many transitions; WARNING on a tie the classifier cannot hold."""
        complex_states = []

        for state_id, state in self.states.items():
            transitions = state.get("transitions", [])

            if len(transitions) > 3:
                complex_states.append((state_id, len(transitions)))

        if complex_states:
            states_str = ", ".join(
                [f"'{s}' ({t} transitions)" for s, t in complex_states]
            )
            self.result.add_info(f"Complex states with many transitions: {states_str}")

        # A tie the classifier schema cannot hold stays in the state at run time: the
        # schema takes MAX_CLASSIFICATION_INTENTS intents, one of them the fallback.
        max_targets = MAX_CLASSIFICATION_INTENTS - 1
        for state_id, state in self.states.items():
            by_priority: dict[Any, set[Any]] = {}
            for t in state.get("transitions", []):
                by_priority.setdefault(t.get("priority", 100), set()).add(
                    t.get("target_state")
                )
            for priority, targets in by_priority.items():
                if (
                    len(targets) > max_targets
                    or TRANSITION_CLASSIFICATION_FALLBACK_INTENT in targets
                ):
                    self.result.add_warning(
                        f"State '{state_id}': {len(targets)} transitions at "
                        f"priority {priority} go to distinct targets; if they "
                        f"tie the classifier cannot hold them (at most {max_targets}, none "
                        f"named '{TRANSITION_CLASSIFICATION_FALLBACK_INTENT}') "
                        f"and the conversation stays in the state"
                    )

    def _detect_cycles(self):
        """Report each loop of the graph once: INFO, or a WARNING when it is a trap.

        A loop is a strongly connected component of two or more states, or a state with an
        edge to itself. It is a trap when no terminal state can be reached from it: a
        conversation that enters it can never end. The INFO line names one shortest cycle
        through the first state of the component.
        """
        order = {state_id: i for i, state_id in enumerate(self.states)}
        adjacency = {
            state_id: [
                target
                for transition in state.get("transitions", [])
                if (target := transition.get("target_state")) in order
            ]
            for state_id, state in self.states.items()
        }
        reverse: dict[str, list[str]] = {state_id: [] for state_id in adjacency}
        for state_id, targets in adjacency.items():
            for target in targets:
                reverse[target].append(state_id)
        can_finish = reachable_from(reverse, self._get_terminal_states())
        loops = [
            component
            for component in strongly_connected_components(adjacency, order)
            if len(component) > 1 or component[0] in adjacency[component[0]]
        ]
        if not loops:
            self.result.add_info("No cycles detected in the FSM")
        traps = []
        for component in sorted(loops, key=lambda members: order[members[0]]):
            first = component[0]
            if first not in can_finish:
                traps.append(", ".join(f"'{state_id}'" for state_id in component))
                continue
            ways = [
                [first] if target == first else self._find_shortest_path(target, first)
                for target in adjacency[first]
            ]
            cycle = min((way for way in ways if way), key=len)
            self.result.add_info(f"Cycle detected: {' → '.join([first, *cycle[:-1]])}")
        for states_str in traps:
            self.result.add_warning(
                f"Trap cycle with no path to a terminal state: {states_str} "
                "(a conversation that enters it can never end)"
            )

    def _analyze_paths(self):
        """INFO: the shortest path from the initial state to each terminal state."""
        terminal_states = self._get_terminal_states()

        if not terminal_states:
            return  # This would be caught by the terminal state validation

        for terminal in terminal_states:
            shortest_path = self._find_shortest_path(self.initial_state, terminal)
            # No path: caught by the terminal-state reachability check.
            if shortest_path:
                path_str = " → ".join(shortest_path)
                self.result.add_info(
                    f"Shortest path to terminal state '{terminal}': {path_str}"
                )

    def _get_reachable_states(self) -> set[str]:
        """The state ids reachable from the initial state (cached)."""
        if self._reachable_states_cache is not None:
            return self._reachable_states_cache
        adjacency = {
            state_id: [
                target
                for transition in state.get("transitions", [])
                if (target := transition.get("target_state", ""))
            ]
            for state_id, state in self.states.items()
        }
        self._reachable_states_cache = reachable_from(adjacency, [self.initial_state])
        return self._reachable_states_cache

    def _get_terminal_states(self) -> set[str]:
        """The state ids with no outgoing transitions."""
        return {
            state_id
            for state_id, state in self.states.items()
            if not state.get("transitions", [])
        }

    def _find_shortest_path(self, start: str, end: str) -> list[str] | None:
        """The shortest path of state ids from *start* to *end*, or None when there is none."""
        if start == end:
            return [start]

        queue = deque([(start, [start])])  # (current_state, path_so_far)
        visited = {start}

        while queue:
            node, path = queue.popleft()
            state = self.states.get(node, {})
            transitions = state.get("transitions", [])

            for transition in transitions:
                target = transition.get("target_state", "")
                if not target:
                    continue

                if target == end:
                    return [*path, target]

                if target not in visited:
                    visited.add(target)
                    queue.append((target, [*path, target]))

        return None
