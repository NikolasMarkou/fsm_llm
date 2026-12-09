"""Context management for FSM-LLM (layer ``context``).

The package is the one import surface of the layer (``from fsm_llm.context import
ContextCompactor``); each name is re-exported here from its defining module, and a patch or a
private-name import aims at that module:

- ``compactor``: ``ContextCompactor`` and ``clean_context_keys``;
- ``commit``: ``clear_keys_delta``, ``commit_with_key_rollback``, ``was_cut_off`` and
  ``record_cut_off``;
- ``filtering``: the depth-bounded context-tree filter and the JSON leaf redaction (not
  re-exported here: import ``fsm_llm.context.filtering``);
- ``layout``: the prompt builders.

The layer imports no engine module.
"""

from .commit import (
    clear_keys_delta,
    commit_with_key_rollback,
    record_cut_off,
    was_cut_off,
)
from .compactor import ContextCompactor, clean_context_keys

__all__ = [
    "ContextCompactor",
    "clean_context_keys",
    "clear_keys_delta",
    "commit_with_key_rollback",
    "record_cut_off",
    "was_cut_off",
]
