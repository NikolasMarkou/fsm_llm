"""The conversation kind's Pass 1.

- ``executor.py``: ``ConversationExecutor`` (the registered, stateless executor) and
  ``ConversationPass1`` (the mixins below, bound to one pipeline's services for one call).
- ``extraction.py``: the data extraction of a state (bulk, per field, classification, retry).
- ``bulk.py``: the one bulk call and ``_BulkFailed``.
- ``fields.py``: the field configs, the per-field calls, the validation and the type coercers.
- ``classification.py``: the ``classification_extractions``.
- ``post_transition.py``: what runs after a transition.
- ``surface.py``: the mypy-only declarations the mixins share.

A private helper is imported from its defining module and a patch aims at the module that
performs the lookup (``fsm_llm.engine.kinds.conversation.fields.logger``), never at this package.
"""

from .executor import ConversationExecutor

__all__ = ["ConversationExecutor"]
