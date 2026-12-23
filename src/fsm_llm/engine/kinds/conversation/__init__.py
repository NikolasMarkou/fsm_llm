"""The conversation kind's Pass 1.

``ConversationExecutor`` is the registered, stateless executor; ``ConversationPass1`` is the
mixins of this package bound to one pipeline's services for one call.

A private helper is imported from its defining module and a patch aims at the module that
performs the lookup (``fsm_llm.engine.kinds.conversation.fields.logger``), never at this package.
"""

from .executor import ConversationExecutor

__all__ = ["ConversationExecutor"]
