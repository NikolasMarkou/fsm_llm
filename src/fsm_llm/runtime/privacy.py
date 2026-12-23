"""Privacy of the event log: two levels, one redaction hook, one field allow-list.

Levels: ``values`` (the default) stores prompts, replies, user messages and states as blobs;
``shape`` stores no value at all, only the per-type fields of ``SHAPE_FIELDS``. A field a
producer gains is dropped at ``shape`` until it is listed there, so it fails closed.

The hook of ``EventLog(redact=)`` runs INSIDE the log, on the JSON-ready value, AFTER the
built-in filters and before canonical encoding, so what it returns is what is stored. It
must be PURE and DETERMINISTIC: the state digest of a turn compares two blobs, and a blob is
deduplicated by its bytes. A hook that rewrites a ``state`` or a ``definition`` blob can
make a fork, resume or restore fail or differ.

The built-in filters judge context ENTRIES, not free text: at ``values`` a secret typed into
a message reaches disk unless the hook handles it. This module ships no scanner, because a
half filter gives false safety. A ``shape`` log still says which states a conversation
visited and when.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from enum import Enum
from types import MappingProxyType
from typing import Any

from fsm_llm.core.codes import _parse
from fsm_llm.runtime.constants import LEVEL_KEY, MAX_PAYLOAD_DEPTH
from fsm_llm.runtime.events import (
    EventPayloadError,
    EventType,
    LogPrivacyError,
    check_depth,
)


class PrivacyLevel(str, Enum):
    """What an event log may hold (see the module docstring)."""

    SHAPE = "shape"
    VALUES = "values"

    @classmethod
    def from_string(cls, value: PrivacyLevel | str) -> PrivacyLevel:
        """Return the member for a member or an exact value string (``ValueError`` else)."""
        return _parse(cls, value, "privacy level")


class RedactionKind(str, Enum):
    """The first argument of a redaction hook: what kind of value it is handed."""

    PROMPT = "prompt"
    RESPONSE = "response"
    USER_MESSAGE = "user_message"
    STATE = "state"
    DELTA = "delta"
    ARGUMENTS = "arguments"
    DEFINITION = "definition"

    @classmethod
    def from_string(cls, value: RedactionKind | str) -> RedactionKind:
        """Return the member for a member or an exact value string (``ValueError`` else)."""
        return _parse(cls, value, "redaction kind")


#: The hook of ``EventLog(redact=)``: ``(kind, value) -> value``.
RedactionHook = Callable[[RedactionKind, Any], Any]

_PROVIDER_CALL = ("source", "call_type", "stream", "purpose")

#: The fields a ``shape`` event may carry: names, ids, counts, codes and flags. No reference,
#: no text, no value. A type absent here carries no field at all.
SHAPE_FIELDS: Mapping[EventType, frozenset[str]] = MappingProxyType(
    {
        EventType.TURN_START: frozenset({"state", "has_user_message", "source"}),
        EventType.TURN_END: frozenset({"outcome", "error_type"}),
        EventType.LLM_REQUEST: frozenset({*_PROVIDER_CALL, "model", "role"}),
        EventType.LLM_RESPONSE: frozenset(
            {
                *_PROVIDER_CALL,
                "request_seq",
                "finish_reason",
                "abandoned",
                "model",
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
            }
        ),
        EventType.PROVIDER_ERROR: frozenset(
            {
                *_PROVIDER_CALL,
                "request_seq",
                "error_type",
                "failure_code",
                "status_code",
            }
        ),
        EventType.TOOL_CALL: frozenset(
            {"name", "call_id", "side_effecting", "gated", "argument_keys"}
        ),
        EventType.TOOL_RESULT: frozenset(
            {
                "name",
                "call_id",
                "status",
                "error_type",
                "error_code",
                "truncated",
                "elapsed_ms",
                "call_frame",
            }
        ),
        EventType.EXTRACTION: frozenset({"state", "keys"}),
        EventType.EXTRACTION_MISS: frozenset({"state", "keys"}),
        EventType.INTENT_OUT_OF_SCOPE: frozenset(
            {"state", "field", "intent", "confidence", "low_confidence"}
        ),
        EventType.HANDLER: frozenset(
            {"name", "timing", "outcome", "error_type", "keys"}
        ),
        EventType.EXECUTABLE_RESOLVE: frozenset(
            {
                "target",
                "mode",
                "template_identity",
                "instance_identity",
                "role",
                "role_digest",
            }
        ),
        EventType.APPROVAL_REQUEST: frozenset(
            {"tool_name", "has_callback", "argument_keys"}
        ),
        EventType.APPROVAL_OUTCOME: frozenset(
            {"request_seq", "approved", "reason", "error_type"}
        ),
        EventType.CONTEXT_RECORD: frozenset(
            {
                "source",
                "state",
                "keys",
                "restored_from",
                "forked_from",
                "resumed_from",
            }
        ),
        EventType.STACK_PUSH: frozenset(
            {
                "child_conversation_id",
                "fsm_id",
                "depth",
                "shared_context_keys",
                "preserve_history",
                "restored",
                "max_steps",
                "max_seconds",
            }
        ),
        EventType.STACK_POP: frozenset(
            {
                "child_conversation_id",
                "fsm_id",
                "merge_strategy",
                "merged_key_count",
                "depth",
            }
        ),
        EventType.EXECUTOR_START: frozenset({"kind", "state"}),
        EventType.EXECUTOR_RESULT: frozenset(
            {"kind", "state", "extracted_keys", "extraction_failed"}
        ),
        EventType.TRANSITION: frozenset(
            {
                "from_state",
                "to_state",
                "outcome",
                "executed",
                "priority",
                "candidates",
            }
        ),
        EventType.DECISION: frozenset({"kind", "budget", "limit", "steps_done"}),
        EventType.RUN_START: frozenset(
            {
                "handle",
                "target",
                "template_identity",
                "instance_identity",
                "source",
                "parent",
            }
        ),
        EventType.RUN_END: frozenset(
            {
                "handle",
                "target",
                "status",
                "reason",
                "template_identity",
                "instance_identity",
            }
        ),
        EventType.NOTICE_SEND: frozenset({"notice", "source", "payload_chars"}),
        EventType.NOTICE_DELIVER: frozenset({"notice", "send_seq", "state"}),
    }
)


def shape_only(event_type: EventType, fields: Mapping[str, Any]) -> dict[str, Any]:
    """Return *fields* cut to the allow-list of *event_type* (empty for an unlisted type)."""
    allowed = SHAPE_FIELDS.get(event_type, frozenset())
    return {name: value for name, value in fields.items() if name in allowed}


def refuse_shape(event: Mapping[str, Any]) -> None:
    """Raise ``LogPrivacyError`` when *event* was written at a level without values.

    The folds call it on EVERY event they read, so a ``values`` log a ``shape`` writer
    continued is refused too, never answered with ``None``.
    """
    if LEVEL_KEY in event:
        raise LogPrivacyError(
            f"event {event.get('seq')} of this log was written at privacy level "
            f"{event[LEVEL_KEY]!r:.20}: a log without values holds no state, so it cannot "
            "be restored, forked or resumed"
        )


def run_redaction(hook: RedactionHook, kind: RedactionKind | str, value: Any) -> Any:
    """Return what *hook* makes of a deep copy of *value*.

    ``EventPayloadError``, and nothing is written, for an unknown *kind*, a value nested too
    deep to hand over and a hook that raises (only the type name is kept). A result that is
    not JSON or too deep fails at the canonical encoding the caller applies next.
    """
    try:
        member = RedactionKind.from_string(kind)
    except ValueError as exc:
        raise EventPayloadError(f"a redaction hook is set: {exc}") from None
    if not check_depth(value, MAX_PAYLOAD_DEPTH):
        raise EventPayloadError(
            f"a {member.value} value nests too deep for the redaction hook (or holds a "
            "cycle); nothing was written"
        )
    try:
        result = hook(member, copy.deepcopy(value))
    except Exception as exc:
        raise EventPayloadError(
            f"the redaction hook failed on a {member.value} value "
            f"({type(exc).__name__}); nothing was written"
        ) from None
    return result
