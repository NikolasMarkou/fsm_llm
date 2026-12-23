"""Context cleaning and compaction: ``ContextCompactor`` and ``clean_context_keys``.

Stateless utilities, kept apart from the orchestration classes.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.constants import (
    MAX_CONTEXT_FILTER_DEPTH,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.codes import Purpose
from fsm_llm.core.definitions import (
    CONVERSATION_SUMMARY_MAX_CHARS,
    ResponseGenerationRequest,
    checked_key_names,
    exchange_preview_lines,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.llm.purpose import purpose_scope
from fsm_llm.logging import logger

from .commit import clear_keys_delta
from .filtering import filter_context_tree, redact_non_json_leaf


class ContextCompactor:
    """Configurable context compaction for FSM conversations.

    ``compact`` clears *transient_keys* every turn and ``prune`` clears the keys
    *prune_on_entry* maps to a state when that state is entered. Both are handler
    callbacks::

        compactor = ContextCompactor(
            transient_keys={"action_result"},
            prune_on_entry={"review": {"structure_done"}},
        )
        api.register_handler(
            api.create_handler("compactor")
            .at(HandlerTiming.PRE_PROCESSING)
            .do(compactor.compact)
        )
        api.register_handler(
            api.create_handler("pruner")
            .at(HandlerTiming.POST_TRANSITION)
            .do(compactor.prune)
        )
    """

    def __init__(
        self,
        transient_keys: set[str] | None = None,
        prune_on_entry: dict[str, set[str]] | None = None,
    ) -> None:
        self.transient_keys: set[str] = (
            set()
            if transient_keys is None
            else set(checked_key_names(transient_keys, argument="transient_keys"))
        )
        self.prune_on_entry: dict[str, set[str]] = {
            state: set(checked_key_names(keys, argument=f"prune_on_entry[{state!r}]"))
            for state, keys in (prune_on_entry or {}).items()
        }

    def compact(self, context: dict[str, Any]) -> dict[str, Any]:
        """Clear the transient keys of the previous turn (a ``PRE_PROCESSING`` callback).

        Returns a delta of ``None`` for every transient key holding a value in
        *context*; it never touches ``context.data`` itself.
        """
        removals = clear_keys_delta(self.transient_keys, context)
        if removals:
            logger.debug(f"Context compactor cleared transient keys: {list(removals)}")
        return removals

    def prune(self, context: dict[str, Any]) -> dict[str, Any]:
        """Clear state-specific keys on entry (a ``POST_TRANSITION`` callback).

        Reads ``_current_state`` to choose the keys. Returns a delta only, like
        ``compact``.
        """
        target = context.get("_current_state", "")
        removals = clear_keys_delta(self.prune_on_entry.get(target, set()), context)
        if removals:
            logger.debug(
                f"Context compactor pruned keys on entry to '{target}': {list(removals)}"
            )
        return removals

    def summarize(
        self,
        conversation: Any,
        llm_interface: LLMInterface | None = None,
    ) -> str | None:
        """Summarize the exchanges of *conversation* into ``conversation.summary``.

        With an *llm_interface* the summary is one model call; without one, or when
        that call fails (a WARNING), it is the joined message previews. The summary
        is stored in place and returned; ``None`` when there is no exchange.
        """
        if not hasattr(conversation, "exchanges") or not conversation.exchanges:
            return None

        lines = exchange_preview_lines(conversation.exchanges, 200)

        if not lines:
            return None

        if llm_interface is not None:
            try:
                prompt = (
                    "Summarize the following conversation exchanges into a concise "
                    "paragraph preserving key facts, decisions, and user preferences. "
                    "Keep the summary under 500 characters.\n\n" + "\n".join(lines)
                )
                request = ResponseGenerationRequest(
                    system_prompt="You are a conversation summarizer.",
                    user_message=prompt,
                )
                with purpose_scope(Purpose.SUMMARIZE):
                    response = llm_interface.generate_response(request)
                summary = response.message
                conversation.summary = summary[:CONVERSATION_SUMMARY_MAX_CHARS]
                logger.debug("Context compactor: LLM-powered summary generated")
                result: str | None = conversation.summary
                return result
            except Exception as e:
                logger.warning(
                    f"Context compactor: LLM summarization failed ({e}), "
                    "falling back to text extraction"
                )

        # Fallback: simple text concatenation
        conversation.summary = " | ".join(lines)[:CONVERSATION_SUMMARY_MAX_CHARS]
        logger.debug("Context compactor: text-based summary generated")
        fallback_result: str | None = conversation.summary
        return fallback_result


# The depth bound is a security control and fails closed: do NOT return a too-deep sub-tree unfiltered (a one-line bypass) or swap the bound for a `seen` set (the bound is what ends a self-referential dict).
# The recursion lives once in `context.filtering.filter_context_tree`; this call site keeps its own 5-reason predicate and logging in the `should_drop`/`on_drop` closures.


def clean_context_keys(
    data: dict[str, Any],
    conversation_id: str,
    remove_none_values: bool = True,
    strip_forbidden_keys: bool = False,
) -> dict[str, Any]:
    """Clean invalid keys from context data, at every nesting level.

    Drops empty-string keys, internal-prefixed keys and, by default, ``None`` values.
    Empty lists and empty strings are kept (``{"allergies": []}`` means "no
    allergies"). A secret-looking entry is only warned about unless
    *strip_forbidden_keys* is set. A value that is not JSON-native is redacted, and
    a non-``str`` key skips the name checks with a WARNING.

    Anything nested deeper than ``MAX_CONTEXT_FILTER_DEPTH``, and a reference cycle,
    is dropped, never passed through unfiltered. *conversation_id* is for logging.
    """
    log = logger.bind(conversation_id=conversation_id)
    removed_keys: list[str] = []
    warned_keys: list[str] = []

    def should_drop(key: Any, value: Any, full_key: str) -> str | None:
        """Return a removal reason, or ``None`` to keep ``key``.

        The ``isinstance(key, str)`` guard stays ABOVE the emptiness check (else the
        falsy non-``str`` keys ``0``, ``False`` and ``()`` are dropped as empty).
        """
        if not isinstance(key, str):
            log.warning(
                f"Context key {key!r} ({type(key).__name__}) skipped the "
                "security name checks: only str keys can be matched "
                "against internal prefixes and forbidden patterns"
            )
            if remove_none_values and value is None:
                return "None value"
            return None

        if not key:
            return "empty key"

        if remove_none_values and value is None:
            return "None value"

        if has_internal_prefix(key):
            return "internal key prefix"

        # `value` feeds the value-shape check, which decides an ambiguous
        # `<qualifier>_key` name: the NAME cannot separate `stripe_key` from
        # `order_key`.
        if is_forbidden_context_entry(key, value):
            if strip_forbidden_keys:
                return "forbidden security pattern"
            warned_keys.append(full_key)

        return None

    def on_drop(full_key: str, reason: str) -> None:
        if reason == "too_deep":
            removed_keys.append(f"{full_key} (nested deeper than max depth)")
            log.warning(
                f"Context value '{full_key}' dropped: nested deeper than "
                f"{MAX_CONTEXT_FILTER_DEPTH} levels and cannot be security-filtered"
            )
        elif reason == "cycle":
            removed_keys.append(f"{full_key} (reference cycle)")
            log.warning(f"Context value '{full_key}' dropped: reference cycle")
        else:
            removed_keys.append(f"{full_key} ({reason})")
            log.debug(f"Context key '{full_key}' removed: {reason}")

    # Keep the leaf hook (a non-JSON value's str() carried object fields past the key filter) and pass NO truncating node budget: the result is committed to context, so a cut value is lost data.
    cleaned = filter_context_tree(
        data,
        MAX_CONTEXT_FILTER_DEPTH,
        should_drop,
        on_drop,
        leaf=redact_non_json_leaf,
    )

    if warned_keys:
        log.warning(
            f"Context contains keys matching forbidden security patterns: {warned_keys}. "
            "Storing sensitive data (passwords, secrets, tokens, API keys) in FSM context "
            "is a security risk. Set strip_forbidden_keys=True to auto-remove."
        )

    if removed_keys:
        log.debug(f"Removed context keys: {removed_keys}")

    return cleaned
