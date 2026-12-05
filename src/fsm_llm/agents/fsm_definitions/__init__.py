"""Pre-built FSM definitions for the agent patterns that are code, not a file.

``from fsm_llm.agents.fsm_definitions import build_react_fsm`` is the import form
(``examples/agents/workflow_agent/run.py`` imports ``build_self_consistency_fsm``
this way). A pattern that is a file under ``agents/patterns/`` has no builder here:
``pattern_inputs.pattern_fsm`` over ``pattern_files.load_envelope`` makes its FSM. The shared helpers live in ``_common`` (state, edge and condition
constructors) and ``_loop`` (the think, act and conclude parts of the loop
patterns); import a private helper from its defining module, never from here.
"""

from ._loop import conclude_on_evidence_logic, loop_field_context_keys
from .adapt import build_adapt_fsm
from .meta_builder import build_meta_builder_fsm
from .native_fc import build_native_fc_fsm
from .parallel_react import build_parallel_react_fsm
from .prompt_chain import build_prompt_chain_fsm
from .react import build_react_fsm
from .self_consistency import build_self_consistency_fsm

__all__ = [
    "build_adapt_fsm",
    "build_meta_builder_fsm",
    "build_native_fc_fsm",
    "build_parallel_react_fsm",
    "build_prompt_chain_fsm",
    "build_react_fsm",
    "build_self_consistency_fsm",
    "conclude_on_evidence_logic",
    "loop_field_context_keys",
]
