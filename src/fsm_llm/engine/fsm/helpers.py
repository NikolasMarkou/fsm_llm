"""Module-level helpers of ``FSMManager``: the caller-visible context filter, the logger-binding
decorator, the turn-failure mapping and the conversation lookup.
"""

from __future__ import annotations

import traceback
from functools import wraps
from typing import TYPE_CHECKING, Any, Literal, Protocol, overload

from fsm_llm.constants import MAX_CONTEXT_FILTER_DEPTH, has_internal_prefix
from fsm_llm.context.filtering import filter_context_tree
from fsm_llm.core.definitions import FSMError, FSMInstance
from fsm_llm.logging import logger

if TYPE_CHECKING:
    from .gate import TurnGate

# --------------------------------------------------------------
# Caller-visible context filter
# --------------------------------------------------------------


# This filter drops internal-prefixed keys at every depth (never redacts: `get_data` returns application data) and fails closed at the depth bound; do not reuse `clean_context_keys`.
# The recursion is the shared `context.filtering.filter_context_tree`; this site supplies only the prefix predicate, never None or forbidden-entry handling.
def _strip_internal_mapping(source: dict[Any, Any]) -> dict[Any, Any]:
    """Apply the internal-prefix drop at every level via the shared walker."""

    def _should_drop(key: Any, _value: Any, _full_key: str) -> str | None:
        # A non-`str` key has no prefix to match and `has_internal_prefix` would raise
        # on it, so it is kept; its VALUE is still filtered.
        if isinstance(key, str) and has_internal_prefix(key):
            return "internal key prefix"
        return None

    # No `leaf` hook here: an object the host stored is application data for `get_data`.
    # No node budget either: `get_data` and the state blob must return the whole value or raise, never a truncated one.
    return filter_context_tree(source, MAX_CONTEXT_FILTER_DEPTH, _should_drop)


# --------------------------------------------------------------


def with_conversation_context(func):
    """Bind ``conversation_id`` to a contextual logger passed as ``log=``.

    A caller that passes ``log=`` itself keeps it (a sync name that hands its own logger to
    the async body it drives).
    """

    @wraps(func)
    def wrapper(self, conversation_id, *args, **kwargs):
        kwargs.setdefault("log", logger.bind(conversation_id=conversation_id))
        return func(self, conversation_id, *args, **kwargs)

    return wrapper


def _unexpected_turn_failure(log: Any, message: str | None, exc: Exception) -> FSMError:
    """Log an unexpected turn failure (call inside its ``except`` arm); return the FSMError to raise."""
    what = "advance conversation" if message is None else "process message"
    log.error(f"Failed to {what}: {exc!s}\n{traceback.format_exc()}")
    return FSMError(f"Failed to {what}: {exc!s}")


class _ConversationRegistry(Protocol):
    """What ``_conversation_entry`` reads of a manager: its two lookup tables (mypy only, so
    the mixins of ``FSMManager`` can pass ``self``)."""

    instances: dict[str, FSMInstance]
    _conversation_locks: dict[str, TurnGate]


@overload
def _conversation_entry(
    manager: _ConversationRegistry,
    conversation_id: str,
    *,
    missing_lock: Literal["raise", "keyerror"],
) -> tuple[FSMInstance, TurnGate]: ...


@overload
def _conversation_entry(
    manager: _ConversationRegistry,
    conversation_id: str,
    *,
    missing_lock: Literal["unlocked"],
) -> tuple[FSMInstance, TurnGate | None]: ...


def _conversation_entry(
    manager: _ConversationRegistry,
    conversation_id: str,
    *,
    missing_lock: Literal["raise", "keyerror", "unlocked"],
) -> tuple[FSMInstance, TurnGate | None]:
    """The instance and the per-conversation lock of ``conversation_id``.

    The CALLER HOLDS ``manager._lock``: the lookup takes no lock of its own. Raises
    ``FSMError("Conversation <id> not found")`` for an unknown conversation. ``missing_lock``
    says what an instance with no lock means (the two are created and removed together, so it
    is a broken invariant): ``"raise"`` an ``FSMError``, ``"keyerror"`` a bare ``KeyError``,
    ``"unlocked"`` returns ``None`` for the lock and the caller proceeds without it.
    """
    if conversation_id not in manager.instances:
        raise _not_found(conversation_id)
    conv_lock = manager._conversation_locks.get(conversation_id)
    if conv_lock is None:
        if missing_lock == "raise":
            raise FSMError(
                f"Conversation {conversation_id} has an instance but no "
                "per-conversation lock (broken invariant)"
            )
        if missing_lock == "keyerror":
            raise KeyError(conversation_id)
    return manager.instances[conversation_id], conv_lock


def _not_found(conversation_id: str) -> FSMError:
    """The error of an unknown or ended conversation (one text for every lookup)."""
    return FSMError(f"Conversation {conversation_id} not found")


def _require_registered(
    manager: _ConversationRegistry, conversation_id: str, instance: FSMInstance
) -> None:
    """Refuse a conversation that ended while the caller waited on its gate.

    Call it AFTER ``conv_lock`` is held, on the ``instance`` the earlier lookup returned.
    Raises ``_not_found`` when ``instances`` no longer holds that very object. Takes NO
    lock: ``_lock`` under ``conv_lock`` would invert the lock order.
    """
    if manager.instances.get(conversation_id) is not instance:
        raise _not_found(conversation_id)
