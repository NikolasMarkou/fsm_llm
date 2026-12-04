"""The three ASCII diagram styles: full, compact and minimal.

Layer ``core`` (plan 0bcc06f1, step 11): split out of ``ascii_render`` as a pure move so
that module keeps its headroom under the size cap. ``visualize_fsm_ascii`` in
``ascii_render`` picks one of these generators; the geometry they use is in
``ascii_layout``.
"""

from __future__ import annotations

import textwrap
from typing import Any

from .ascii_layout import (
    _COMPACT_PREFIXES,
    ARROW_STYLES,
    ICONS,
    _box_style_name,
    _state_icons,
    build_state_boxes,
    detect_loops,
    sort_states_by_depth,
    sort_states_logically,
)
from .shapes import _role_tag


def generate_enhanced_ascii_diagram(
    graph: dict[str, list],
    initial_state: str,
    terminal_states: set[str],
    states: dict[str, Any],
    state_metrics: dict[str, dict[str, Any]],
) -> list[str]:
    """
    Generate an enhanced ASCII diagram of the FSM.

    Args:
        graph: Dictionary mapping state_id to list of (target, desc, keys) tuples
        initial_state: ID of the initial state
        terminal_states: Set of terminal state IDs
        states: Dictionary containing state definitions
        state_metrics: Dictionary of metrics for each state

    Returns:
        list of strings representing the ASCII diagram
    """
    # Organize states in a logical order
    ordered_states = sort_states_logically(
        states, initial_state, terminal_states, state_metrics
    )

    # Create state boxes
    state_boxes = build_state_boxes(
        ordered_states, initial_state, terminal_states, states
    )

    # Generate the diagram layout
    diagram_lines = []

    # First, stack states vertically
    connections = []  # Store connection information for drawing arrows later

    for i, state_id in enumerate(ordered_states):
        box = state_boxes[state_id]

        # Extend diagram with current state box
        diagram_lines.extend(box)

        # Process transitions
        if state_id not in terminal_states:
            targets = graph.get(state_id, [])
            for target, desc, required_keys in targets:
                # Skip self-loops for now (we'll handle them separately)
                if target == state_id:
                    # Add self-loop arrow
                    self_loop_line = f"  {ARROW_STYLES['self']} Self loop: {desc}" + (
                        f" [{ICONS['key']} {', '.join(required_keys)}]"
                        if required_keys
                        else ""
                    )
                    diagram_lines.append(self_loop_line)
                    continue

                # Store connection info for drawing later (every target is a
                # state: `_require_valid_transition_targets`)
                target_idx = ordered_states.index(target)
                direction = "forward" if target_idx > i else "backward"
                connections.append((i, target_idx, direction, desc, required_keys))

            # Add spacing between states
            diagram_lines.append("")

    # Process connections to add transition arrows
    diagram_lines.append("")
    diagram_lines.append("Connections:")
    for from_idx, to_idx, direction, desc, required_keys in connections:
        from_state = ordered_states[from_idx]
        to_state = ordered_states[to_idx]

        arrow = (
            ARROW_STYLES["forward"]
            if direction == "forward"
            else ARROW_STYLES["backward"]
        )
        req_str = (
            f" [{ICONS['key']} {', '.join(required_keys)}]" if required_keys else ""
        )

        diagram_lines.append(
            f"  {from_state} {arrow} {ARROW_STYLES['connector']} {to_state}: {desc}{req_str}"
        )

    # Add loop detection information
    found_loops = detect_loops(graph, ordered_states)
    if found_loops:
        diagram_lines.append("")
        diagram_lines.append("Loops:")
        for loop in found_loops:
            if len(loop) == 2:  # Self-loop
                state_id, desc = loop
                desc_str = f" ({desc})" if desc else ""
                diagram_lines.append(
                    f"  * {state_id} {ARROW_STYLES['self']} {state_id}{desc_str}"
                )
            else:  # Loop between states
                from_state, to_state, desc = loop
                desc_str = f" ({desc})" if desc else ""
                diagram_lines.append(
                    f"  * {from_state} {ARROW_STYLES['bidirectional']} {to_state}{desc_str}"
                )

    return diagram_lines


def generate_compact_ascii_diagram(
    graph: dict[str, list],
    initial_state: str,
    terminal_states: set[str],
    states: dict[str, Any],
    state_metrics: dict[str, dict[str, Any]],
) -> list[str]:
    """Generate a more compact ASCII diagram with simpler state boxes."""
    # Organize states in a logical order
    ordered_states = sort_states_logically(
        states, initial_state, terminal_states, state_metrics
    )

    # Generate the diagram layout
    diagram_lines = []

    # Create a more compact representation
    for _i, state_id in enumerate(ordered_states):
        # Determine the box style based on state type
        prefix = _COMPACT_PREFIXES[
            _box_style_name(state_id == initial_state, state_id in terminal_states)
        ]

        # Add icons for state properties
        icons = _state_icons(state_metrics.get(state_id, {}))

        icon_str = " " + " ".join(icons) if icons else ""

        # Add the state line
        state_line = f"{prefix}{state_id}{icon_str}"
        if role_tag := _role_tag(states.get(state_id, {}).get("role")):
            state_line += f" {role_tag}"

        # Add purpose if available, but shortened
        purpose = states.get(state_id, {}).get("purpose", "")
        if purpose:
            max_purpose_len = 80 - len(state_line) - 5  # Allow for some padding
            if max_purpose_len > 10:  # Only add if there's enough space
                purpose_short = textwrap.shorten(purpose, width=max_purpose_len)
                state_line += f" - {purpose_short}"

        diagram_lines.append(state_line)

        # Add outgoing transitions if not a terminal state
        if state_id not in terminal_states:
            # Drop self-loops for compactness BEFORE the closing connector is chosen,
            # so the last DRAWN edge gets it.
            targets = [t for t in graph.get(state_id, []) if t[0] != state_id]
            for j, (target, desc, required_keys) in enumerate(targets):
                # Determine prefix based on position
                if j == len(targets) - 1:
                    t_prefix = "    └─"
                else:
                    t_prefix = "    ├─"

                # Add transition with shortened description
                arrow = ARROW_STYLES["connector"]
                if required_keys:
                    req_str = f" [{ICONS['key']} {', '.join(required_keys)}]"
                else:
                    req_str = ""

                if desc:
                    max_desc_len = 80 - len(t_prefix) - len(target) - len(req_str) - 5
                    if max_desc_len > 10:
                        desc_short = textwrap.shorten(desc, width=max_desc_len)
                        diagram_lines.append(
                            f"{t_prefix} {arrow} {target}: {desc_short}{req_str}"
                        )
                    else:
                        diagram_lines.append(f"{t_prefix} {arrow} {target}{req_str}")
                else:
                    diagram_lines.append(f"{t_prefix} {arrow} {target}{req_str}")

            # Add spacing between states
            diagram_lines.append("")

    return diagram_lines


def generate_minimal_ascii_diagram(
    graph: dict[str, list],
    initial_state: str,
    terminal_states: set[str],
    states: dict[str, Any],
    state_metrics: dict[str, dict[str, Any]],
) -> list[str]:
    """Generate a minimal ASCII diagram showing just the states and connections."""
    diagram_lines: list[str] = []

    # Sort states by depth for better layout
    ordered_states = sort_states_by_depth(initial_state, state_metrics)

    # Create a mapping of states to their line position in the diagram
    state_positions = {}

    # Draw the states as simple boxes with arrows
    for _i, state_id in enumerate(ordered_states):
        # Format the state label
        if state_id == initial_state:
            label = f"[{state_id}]* "  # Initial state indicator
        elif state_id in terminal_states:
            label = f"[{state_id}]# "  # Terminal state indicator
        else:
            label = f"[{state_id}] "
        if role_tag := _role_tag(states.get(state_id, {}).get("role")):
            label += f"{role_tag} "

        # Add icons for required input
        if state_metrics.get(state_id, {}).get("required_keys"):
            label += f"{ICONS['input']} "

        state_positions[state_id] = len(diagram_lines)
        diagram_lines.append(label)

        # Add immediate transitions with simple arrows
        # Self-loops and backward references are left out for clarity, BEFORE the
        # closing connector is chosen, so the last DRAWN edge gets it.
        targets = [
            t
            for t in graph.get(state_id, [])
            if t[0] != state_id and t[0] not in state_positions
        ]
        for j, (target, _desc, required_keys) in enumerate(targets):
            prefix = "  ├→" if j < len(targets) - 1 else "  └→"
            target_label = f"{prefix} {target}"

            # Add minimal info about requirements
            if required_keys:
                target_label += f" {ICONS['key']}"

            diagram_lines.append(target_label)

    # Add a simple legend
    diagram_lines.append("")
    diagram_lines.append(
        "Legend: [State]* = Initial, [State]# = Terminal, "
        + f"{ICONS['input']} = User Input, {ICONS['key']} = Required Data"
    )

    return diagram_lines
