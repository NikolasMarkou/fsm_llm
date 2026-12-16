"""The conversation API: ``API`` and the stack types.

Modules:

- ``conversation.py``: ``API``, the shell (constructor, factories, ``close``), composed of the
  mixins below.
- ``turn_entries.py``: ``TurnEntriesMixin``, ``start_conversation``, the turn entries
  ``converse`` and ``advance`` with their streams, and the two helpers every entry shares
  (``_turn_errors``, ``_auto_save_session``).
- ``run.py``: ``RunMixin``, ``run_until_terminal`` and its stream, the budgets and the
  ``before_step`` hook rounds. ``suspension.py`` holds the dwell view the rounds ask.
- ``stack.py``: ``StackMixin``, ``push_fsm``, ``pop_fsm``, the context merge, the top-of-stack
  lookup, and the public ``FSMStackFrame`` and ``ContextMergeStrategy``. ``push_support.py``
  holds the depth check, the push context and the rollback of a failed push.
- ``lifecycle.py``: ``LifecycleMixin``, the ended-conversation cache, the getters,
  ``end_conversation`` and the idle sweep.
- ``sessions.py``: ``SessionsMixin``, ``save_session``, ``load_session``, ``restore_session``.
- ``ledger.py``: ``release_dropped_frames``, the one cleanup of "these frames are gone", and
  the count of pushes in flight per definition id.
- ``calls.py``: ``settle`` (the call record applied after the turn), with ``call_push.py`` (its push side),
  ``pop_outcome.py``
  (the outcome of a popped call frame), ``primitive_run.py`` (a tool applied in place) and
  ``primitive_approval.py`` (its approval gate).
- ``forks.py``, ``events.py``, ``budget.py``, ``registration.py``: ``fork`` and ``resume``, the
  event-log opt-in, the lifetime turn budget of a conversation, and the handler registration.
- ``helpers.py``: the module-level helpers (``handle_conversation_errors``, ``llm_settings_for``
  and the private error and read helpers).
- ``surface.py``: ``_ApiSurface``, the mypy-only declarations the mixins share.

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
