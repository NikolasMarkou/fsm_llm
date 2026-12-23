"""The conversation lifecycle manager: ``FSMManager`` and its helpers.

A private helper is imported from its defining module and a patch aims at the module that
performs the lookup (``fsm_llm.engine.fsm.snapshots.END_CONVERSATION_LOCK_TIMEOUT_SECONDS``),
never at this package.
"""

from .helpers import with_conversation_context
from .manager import FSMManager

__all__ = ["FSMManager", "with_conversation_context"]
