"""Context management for FSM-LLM (layer ``context``).

The package re-exports the names of ``compactor`` and ``commit``; ``filtering`` and
``layout`` are imported by module name. A patch or a private-name import aims at the
defining module. The layer imports no engine module.
"""

from .commit import record_cut_off, was_cut_off
from .compactor import ContextCompactor, clean_context_keys

__all__ = [
    "ContextCompactor",
    "clean_context_keys",
    "record_cut_off",
    "was_cut_off",
]
