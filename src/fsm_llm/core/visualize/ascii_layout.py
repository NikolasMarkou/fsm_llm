"""ASCII drawing constants, box geometry, state ordering and the state boxes.

The glyph tables (``BOX_STYLES``, ``ARROW_STYLES``, ``ICONS``), the row-fitting helpers,
the graph walks (depths, longest path, loops, ordering) and ``build_state_boxes``.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.core.state_kinds import raw_conversation

from .shapes import _is_terminal, _key_list, _transitions_of

# ASCII drawing characters for different box styles
BOX_STYLES = {
    "default": {
        "topleft": "┌",
        "topright": "┐",
        "bottomleft": "└",
        "bottomright": "┘",
        "horizontal": "─",
        "vertical": "│",
        "title_sep": "─",
    },
    "initial": {
        "topleft": "╔",
        "topright": "╗",
        "bottomleft": "╚",
        "bottomright": "╝",
        "horizontal": "═",
        "vertical": "║",
        "title_sep": "═",
    },
    "terminal": {
        "topleft": "┏",
        "topright": "┓",
        "bottomleft": "┗",
        "bottomright": "┛",
        "horizontal": "━",
        "vertical": "┃",
        "title_sep": "━",
    },
    "both": {  # For states that are both initial and terminal
        "topleft": "╔",
        "topright": "╗",
        "bottomleft": "┗",
        "bottomright": "┛",
        "horizontal": "═",
        "vertical": "║",
        "title_sep": "═",
    },
}


# Arrow styles for transitions
ARROW_STYLES = {
    "forward": "↓",
    "backward": "↑",
    "self": "⟲",
    "connector": "→",
    "bidirectional": "↔",
}


# Icons for different state attributes
ICONS = {
    "input": "*",  # States that require user input
    "branching": "+",  # States with multiple outbound transitions
    "merge": "o",  # States with multiple inbound transitions
    "key": "#",  # Used for required keys
}


# The compact diagram's per-state prefix, keyed like `BOX_STYLES`.
_COMPACT_PREFIXES = {
    "both": "╔═╤═╝ ",
    "initial": "╔═══> ",
    "terminal": "┗━━━> ",
    "default": "────> ",
}


# The marker left behind when a row is shortened. Exactly ONE character wide, so
# every `len()`-based alignment guarantee in this module is unaffected.
_ELLIPSIS = "…"


def _fit(content: str, width: int) -> str:
    """Shorten ``content`` to ``width`` characters, VISIBLY and without losing the tail.

    Unchanged when it fits, else ``head + "…" + tail`` of exactly ``width`` characters.
    """
    # Middle elision, never `content[:width]`: the ellipsis makes the loss visible and the kept tail keeps same-prefix ids distinguishable.
    if len(content) <= width:
        return content
    if width <= 1:
        return content[:width]
    keep = width - 1
    head = (keep + 1) // 2
    return content[:head] + _ELLIPSIS + content[len(content) - (keep - head) :]


# Width, in characters, of the content area between the outer "│ " and " │" of any
# top-level section box (METADATA, PERSONA, STATES, TRANSITIONS).
_SECTION_BOX_INNER_WIDTH = 58


def _section_box_row(content: str) -> str:
    """One content row of a top-level section box, as wide as the section's border.

    ``content`` is the full logical line WITHOUT border glyphs or padding: this
    function owns both, for ANY input including one longer than the box.
    """
    # Every bordered row goes through this helper; never a per-row `.ljust(N)` literal (hand-counted widths drift and never truncate).
    width = _SECTION_BOX_INNER_WIDTH
    return "│ " + _fit(content, width).ljust(width) + " │"


def _box_style_name(is_initial: bool, is_terminal: bool) -> str:
    """The ``BOX_STYLES`` key of a state: ``both``, ``initial``, ``terminal`` or
    ``default``."""
    if is_initial and is_terminal:
        return "both"
    if is_initial:
        return "initial"
    return "terminal" if is_terminal else "default"


def _state_icons(metrics: dict[str, Any]) -> list[str]:
    """The icons of a state: user input, branching, merge (in that order)."""
    return [
        icon
        for icon, on in (
            (ICONS["input"], metrics.get("required_keys")),
            (ICONS["branching"], metrics.get("outbound", 0) > 1),
            (ICONS["merge"], metrics.get("inbound", 0) > 1),
        )
        if on
    ]


def build_graph_representation(
    states: dict[str, Any], initial_state: str | None = None
) -> tuple[dict[str, list], dict[str, dict[str, Any]]]:
    """Build a representation of the graph structure and analyze state metrics."""
    graph = {}
    state_metrics: dict[str, dict[str, Any]] = {}

    # First pass: build the basic graph
    for state_id, state in states.items():
        targets = []
        for transition in _transitions_of(state):
            target = transition.get("target_state", "")
            desc = transition.get("description", "")
            # Extract required context keys if available
            required_keys: list[str] = []
            for condition in transition.get("conditions") or []:
                required_keys.extend(
                    _key_list(
                        condition.get("requires_context_keys"),
                        f"'requires_context_keys' of a condition of state {state_id!r}",
                    )
                )

            # Add this transition to the targets list
            targets.append((target, desc, required_keys))

        graph[state_id] = targets

        # Initialize metrics
        state_metrics[state_id] = {
            "outbound": len(targets),
            "inbound": 0,
            "required_keys": _key_list(
                raw_conversation(state).get("required_context_keys"),
                f"'required_context_keys' of state {state_id!r}",
            ),
            "is_terminal": _is_terminal(state),
            "depth": 0,  # Will be calculated in the next pass
        }

    # Second pass: calculate inbound transitions and depths
    for _state_id, targets in graph.items():
        for target, _, _ in targets:
            if target in state_metrics:
                state_metrics[target]["inbound"] += 1

    # Calculate depths (distance from initial state)
    calculate_depths(graph, state_metrics, initial_state)

    return graph, state_metrics


def calculate_depths(
    graph: dict[str, list],
    state_metrics: dict[str, dict[str, Any]],
    initial_state: str | None = None,
) -> None:
    """Calculate the depth of each state from the initial state."""
    # Find the initial state if not provided
    if initial_state is None:
        # Assume the state with no inbound transitions is the initial state
        for state_id, metrics in state_metrics.items():
            if metrics["inbound"] == 0:
                initial_state = state_id
                break

    if not initial_state:
        return  # Can't determine depths without an initial state

    # Start with the initial state at depth 0
    visited = {initial_state}

    # Use breadth-first search to calculate depths
    current_depth = 0
    current_frontier = [initial_state]

    while current_frontier:
        next_frontier = []
        current_depth += 1

        for state_id in current_frontier:
            for target, _, _ in graph.get(state_id, []):
                if target not in visited:
                    visited.add(target)
                    state_metrics[target]["depth"] = current_depth
                    next_frontier.append(target)

        current_frontier = next_frontier


def sort_states_logically(
    states: dict[str, Any],
    initial_state: str,
    terminal_states: set[str],
    state_metrics: dict[str, dict[str, Any]],
) -> list[str]:
    """Sort states in a logical order for display."""
    # Start with initial state
    sorted_states = [initial_state]
    visited = {initial_state}

    # Sort non-terminal states by depth
    non_terminal_states = [
        (state_id, state_metrics.get(state_id, {}).get("depth", 0))
        for state_id in states
        if state_id != initial_state and state_id not in terminal_states
    ]

    sorted_non_terminals = [
        s[0] for s in sorted(non_terminal_states, key=lambda x: x[1])
    ]

    # Add sorted non-terminals
    for state_id in sorted_non_terminals:
        if state_id not in visited:
            sorted_states.append(state_id)
            visited.add(state_id)

    # End with terminal states
    # `sorted()` is load-bearing: a set of str iterates in PYTHONHASHSEED order, so the diagram would differ from run to run.
    terminal_states_list = sorted(terminal_states)
    # Don't add initial state again if it's also terminal
    if initial_state in terminal_states_list:
        terminal_states_list.remove(initial_state)

    for ts in terminal_states_list:
        sorted_states.append(ts)
        visited.add(ts)

    # Add any remaining states
    for state_id in states:
        if state_id not in visited:
            sorted_states.append(state_id)
            visited.add(state_id)

    return sorted_states
