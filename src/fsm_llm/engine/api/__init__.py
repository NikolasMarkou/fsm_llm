"""The conversation API: ``API`` and the stack types.

A private helper is imported from its defining module and a patch aims at the module that
performs the lookup (``fsm_llm.engine.api.conversation.LiteLLMInterface``,
``fsm_llm.engine.api.run.time``), never at this package.
"""

from .conversation import API
from .helpers import handle_conversation_errors, llm_settings_for
from .lifecycle import MAX_ENDED_CONVERSATIONS_CACHE
from .stack import ContextMergeStrategy, FSMStackFrame

__all__ = [
    "API",
    "MAX_ENDED_CONVERSATIONS_CACHE",
    "ContextMergeStrategy",
    "FSMStackFrame",
    "handle_conversation_errors",
    "llm_settings_for",
]
