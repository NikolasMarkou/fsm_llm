"""FSM diagrams: the graph model (``FSMGraph``), Mermaid and DOT export, the ASCII renderer.

This package re-exports the public names; a private helper or an ASCII building
block is imported from its defining module. The renderers read raw dicts: no loader,
no validator and no expansion runs here.
"""

from .ascii_layout import ASCII_STYLES
from .ascii_render import visualize_fsm_ascii
from .cli import visualize_fsm_from_file
from .graph import (
    OUTPUT_FORMATS,
    FSMGraph,
    FSMGraphEdge,
    FSMGraphNode,
    build_fsm_graph,
    to_dot,
    to_mermaid,
)

__all__ = [
    "ASCII_STYLES",
    "OUTPUT_FORMATS",
    "FSMGraph",
    "FSMGraphEdge",
    "FSMGraphNode",
    "build_fsm_graph",
    "to_dot",
    "to_mermaid",
    "visualize_fsm_ascii",
    "visualize_fsm_from_file",
]
