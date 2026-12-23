"""The ASCII diagram generator of ``visualize_fsm_ascii``; its geometry is in ``ascii_layout``."""

from __future__ import annotations

import textwrap
from typing import Any

from fsm_llm.core.state_kinds import raw_conversation

from .ascii_layout import (
    _COMPACT_PREFIXES,
    ARROW_STYLES,
    ICONS,
    _box_style_name,
    _state_icons,
    sort_states_logically,
)
from .shapes import _role_tag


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
        purpose = raw_conversation(states.get(state_id)).get("purpose", "")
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
