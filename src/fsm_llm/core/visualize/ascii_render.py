"""The ASCII renderer: ``visualize_fsm_ascii``, its header and its legend.

The geometry is in ``ascii_layout``; the diagram generator is in ``ascii_styles``.
"""

from __future__ import annotations

import textwrap
from typing import Any

from .ascii_layout import (
    _SECTION_BOX_INNER_WIDTH,
    ARROW_STYLES,
    BOX_STYLES,
    ICONS,
    _fit,
    _section_box_row,
    build_graph_representation,
)
from .ascii_styles import (
    generate_compact_ascii_diagram,
)
from .shapes import (
    _DEFAULT_NAME,
    _one_line,
    _require_definition_shapes,
    _require_initial_state,
    _require_text_fields,
    _require_valid_transition_targets,
)


def visualize_fsm_ascii(fsm_data: dict[str, Any]) -> str:
    """The ASCII diagram of the FSM definition dict ``fsm_data``, as one string.

    Raises ``ValueError`` when ``states``, a state or a transition is not a mapping, a key
    list is not a list of strings, a ``description``, ``purpose`` or ``persona`` is not text,
    ``initial_state`` is not a key of ``states`` or a transition names a ``target_state``
    that is not one: a renderer failure is never hidden behind a half diagram.
    """
    states = fsm_data.get("states", {})
    initial_state = fsm_data.get("initial_state", "")
    persona = fsm_data.get("persona", None)

    _require_definition_shapes(states)
    _require_text_fields(fsm_data)
    _require_initial_state(states, initial_state)
    _require_valid_transition_targets(states)

    graph, state_metrics = build_graph_representation(states, initial_state)
    terminal_states = {s for s, m in state_metrics.items() if m["is_terminal"]}

    lines = build_fancy_header(_one_line(fsm_data.get("name"), _DEFAULT_NAME))
    if persona:
        lines.append("╭" + "─" * 60 + "╮")
        # The row goes through `_section_box_row`, never hand-padded: its width must
        # equal the border.
        label = "PERSONA:  "
        lines.append(
            _section_box_row(
                label
                + textwrap.shorten(persona, width=_SECTION_BOX_INNER_WIDTH - len(label))
            )
        )
        lines.append("╰" + "─" * 60 + "╯")
        lines.append("")

    lines.append("")
    lines.append("╭" + "─" * 60 + "╮")
    lines.append("│" + " STATE DIAGRAM ".center(60) + "│")
    lines.append("╰" + "─" * 60 + "╯")
    lines.append("")
    lines.extend(
        build_legend(
            initial_state in terminal_states,
            any(len(m["required_keys"]) > 0 for m in state_metrics.values()),
        )
    )
    lines.append("")
    lines.extend(
        generate_compact_ascii_diagram(
            graph, initial_state, terminal_states, states, state_metrics
        )
    )
    return "\n".join(lines)


def build_fancy_header(name: str) -> list[str]:
    """Create a fancy header for the FSM visualization."""
    # The header box is 60 wide like its siblings and a long name is elided through `_fit()`; never let the width grow with the name.
    width = 60
    display_name = _fit(name, width - 2)
    lines = [
        "╭" + "─" * width + "╮",
        "│" + f" {display_name} ".center(width) + "│",
        "│" + "FINITE STATE MACHINE VISUALIZATION".center(width) + "│",
        "╰" + "─" * width + "╯",
        "",
    ]
    return lines


def build_legend(is_initial_terminal: bool, has_input_states: bool) -> list[str]:
    """Create a legend explaining the diagram symbols."""
    legend = [
        "Legend:",
        f"  {BOX_STYLES['initial']['topleft']}{BOX_STYLES['initial']['horizontal'] * 3}{BOX_STYLES['initial']['topright']}  - Initial state",
        f"  {BOX_STYLES['terminal']['topleft']}{BOX_STYLES['terminal']['horizontal'] * 3}{BOX_STYLES['terminal']['topright']}  - Terminal state",
    ]

    if is_initial_terminal:
        legend.append(
            f"  {BOX_STYLES['both']['topleft']}{BOX_STYLES['both']['horizontal'] * 3}{BOX_STYLES['both']['topright']}  - State that is both initial and terminal"
        )

    legend.extend(
        [
            f"  {ARROW_STYLES['forward']} {ARROW_STYLES['connector']}  - Forward transition",
            f"  {ARROW_STYLES['backward']} {ARROW_STYLES['connector']}  - Backward transition (loop)",
            f"  {ARROW_STYLES['self']}  - Self-loop",
        ]
    )

    if has_input_states:
        legend.extend(
            [
                f"  {ICONS['input']}  - State that collects user input",
                f"  {ICONS['key']}  - Required input data",
            ]
        )

    legend.extend(
        [
            f"  {ICONS['branching']}  - Branching state (multiple outgoing transitions)",
            f"  {ICONS['merge']}  - Merge state (multiple incoming transitions)",
        ]
    )

    return legend
