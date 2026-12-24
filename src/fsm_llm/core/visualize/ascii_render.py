"""The ASCII renderer ``visualize_fsm_ascii``: ``FSMGraph`` as one line per state and edge."""

from __future__ import annotations

import textwrap
from typing import Any

from .graph import FSMGraph, FSMGraphNode, build_fsm_graph
from .shapes import _role_tag

# The inner width of every box, borders excluded, and of a whole diagram line.
_BOX_WIDTH = 60
_LINE_WIDTH = 80

# The per-state prefix, by (is_initial, is_terminal).
_PREFIXES = {
    (True, True): "╔═╤═╝ ",
    (True, False): "╔═══> ",
    (False, True): "┗━━━> ",
    (False, False): "────> ",
}
_ARROW = "→"
_INPUT, _BRANCHING, _MERGE, _KEY = "*", "+", "o", "#"


def visualize_fsm_ascii(fsm_data: dict[str, Any]) -> str:
    """The ASCII diagram of the FSM definition dict ``fsm_data``, as one string.

    Raises ``ValueError`` for what ``build_fsm_graph`` refuses and for a ``persona`` that
    is not text: a renderer failure is never hidden behind a half diagram.
    """
    graph = build_fsm_graph(fsm_data)
    persona = fsm_data.get("persona")
    if persona is not None and not isinstance(persona, str):
        raise ValueError(
            f"'persona' of the definition must be text, got {type(persona).__name__}"
        )
    name = f" {_fit(graph.name, _BOX_WIDTH - 2)} "
    lines = [*_box(name, "FINITE STATE MACHINE VISUALIZATION"), ""]
    if persona:
        shown = "PERSONA:  " + textwrap.shorten(persona, width=_BOX_WIDTH - 12)
        lines += [*_box(f" {shown}".ljust(_BOX_WIDTH)), ""]
    lines += ["", *_box(" STATE DIAGRAM "), "", *_legend(graph), ""]
    return "\n".join([*lines, *_diagram(graph)])


def _fit(content: str, width: int) -> str:
    """``content`` cut in the middle to ``width`` characters, so that a kept tail still
    tells two names of one prefix apart."""
    if len(content) <= width:
        return content
    head = width // 2
    return f"{content[:head]}…{content[len(content) - (width - 1 - head) :]}"


def _box(*rows: str) -> list[str]:
    """A border around *rows*, each centered."""
    edge = "─" * _BOX_WIDTH
    return [f"╭{edge}╮", *(f"│{row.center(_BOX_WIDTH)}│" for row in rows), f"╰{edge}╯"]


def _legend(graph: FSMGraph) -> list[str]:
    """What each symbol of the diagram means."""
    legend = ["Legend:", "  ╔═══╗  - Initial state", "  ┏━━━┓  - Terminal state"]
    if any(node.is_initial and node.is_terminal for node in graph.nodes):
        legend.append("  ╔═══╗  - State that is both initial and terminal")
    legend += [
        f"  ↓ {_ARROW}  - Forward transition",
        f"  ↑ {_ARROW}  - Backward transition (loop)",
        "  ⟲  - Self-loop",
    ]
    if any(node.requires for node in graph.nodes):
        legend += [
            f"  {_INPUT}  - State that collects user input",
            f"  {_KEY}  - Required input data",
        ]
    return [
        *legend,
        f"  {_BRANCHING}  - Branching state (multiple outgoing transitions)",
        f"  {_MERGE}  - Merge state (multiple incoming transitions)",
    ]


def _ordered(graph: FSMGraph) -> list[FSMGraphNode]:
    """The initial state, the others by their distance from it, then the terminal ones by id."""
    depth = {graph.initial_state: 0}
    queue = [graph.initial_state]
    for state_id in queue:
        for edge in graph.edges:
            if edge.source == state_id and edge.target not in depth:
                depth[edge.target] = depth[state_id] + 1
                queue.append(edge.target)

    def rank(node: FSMGraphNode) -> tuple[bool, bool, str, int]:
        name = node.id if node.is_terminal else ""
        return (not node.is_initial, node.is_terminal, name, depth.get(node.id, 0))

    return sorted(graph.nodes, key=rank)


def _shortened(text: str, taken: int) -> str:
    """*text* in what a line has left past *taken* characters, ``""`` when that is no room."""
    room = _LINE_WIDTH - taken - 5
    return textwrap.shorten(text, width=room) if text and room > 10 else ""


def _diagram(graph: FSMGraph) -> list[str]:
    """One line per state (its marks, role and purpose) and one per edge out of it."""
    lines = []
    for node in _ordered(graph):
        outgoing = [edge for edge in graph.edges if edge.source == node.id]
        marks = [
            mark
            for mark, on in (
                (_INPUT, node.requires),
                (_BRANCHING, len(outgoing) > 1),
                (_MERGE, sum(edge.target == node.id for edge in graph.edges) > 1),
            )
            if on
        ]
        line = _PREFIXES[node.is_initial, node.is_terminal] + " ".join(
            [node.id, *marks]
        )
        if node.role:
            line += f" {_role_tag(node.role)}"
        if purpose := _shortened(node.purpose, len(line)):
            line += f" - {purpose}"
        lines.append(line)
        if node.is_terminal:
            continue
        # a self-loop is not drawn; the last DRAWN edge gets the closing connector
        drawn = [edge for edge in outgoing if edge.target != node.id]
        for position, edge in enumerate(drawn, 1):
            branch = "    └─" if position == len(drawn) else "    ├─"
            keys = f" [{_KEY} {', '.join(edge.requires)}]" if edge.requires else ""
            text = _shortened(
                edge.description, len(branch) + len(edge.target) + len(keys)
            )
            lines.append(
                f"{branch} {_ARROW} {edge.target}{f': {text}' if text else ''}{keys}"
            )
        lines.append("")
    return lines
