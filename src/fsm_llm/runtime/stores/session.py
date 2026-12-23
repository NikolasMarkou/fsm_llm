"""The projection of one frame of the event log (``SessionProjection``) and the state rule and
builder the stack fold reads it with.

Plain dicts and this module's own pydantic model, never an engine type. No log is trusted to
hold only public keys: internal-prefixed keys of ``context_data`` are dropped at this reader.
``completion_context`` holds the transcript and response format values the log carried, NOT
yet checked against a definition: the restore does that.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from fsm_llm.constants import has_internal_prefix
from fsm_llm.runtime.checkpoint import unresolved_tool_calls
from fsm_llm.runtime.events import EventType, LogCorruptError, TurnOutcome


class SessionProjection(BaseModel):
    """The state of one conversation as the log says it was."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str
    fsm_id: str
    current_state: str
    context_data: dict[str, Any] = Field(default_factory=dict)
    conversation_history: list[dict[str, str]] = Field(default_factory=list)
    conversation_summary: str | None = None
    working_memory: dict[str, Any] | None = None
    provenance: dict[str, Any] = Field(default_factory=dict)
    completion_context: dict[str, Any] = Field(default_factory=dict)
    unknown_tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    last_seq: int = 0


def _validated(data: Mapping[str, Any]) -> SessionProjection:
    """Validate *data*; the error names the failing fields and never echoes a value."""
    try:
        return SessionProjection.model_validate(dict(data))
    except ValidationError as exc:
        fields = sorted({".".join(str(p) for p in e["loc"]) for e in exc.errors()})
        raise LogCorruptError(
            f"a state of the log is not a valid projection (fields: {', '.join(fields)})"
        ) from None


def public_context(context_data: Any) -> Any:
    """*context_data* without its internal-prefixed top-level keys (``has_internal_prefix``).

    Anything that is not a dict is returned as it is for the validation to refuse.
    """
    if not isinstance(context_data, dict):
        return context_data
    return {
        key: value
        for key, value in context_data.items()
        if not (isinstance(key, str) and has_internal_prefix(key))
    }


def _apply_delta(context: dict[str, Any], internal: dict[str, Any], delta: Any) -> None:
    """Apply one ``update_context`` delta blob; a ``None`` value is a value, as in the write.

    A whole delta that is not an object is a forged blob (``LogCorruptError``). A PART that
    is absent, ``None`` or not an object is skipped: a redaction hook may replace a part, and
    a log written with one must stay restorable.
    """
    if not isinstance(delta, dict):
        raise LogCorruptError("a context delta blob is not a JSON object")
    for target, part, keep_internal in (
        (context, delta.get("context"), False),
        (internal, delta.get("internal"), True),
    ):
        if not isinstance(part, dict):
            continue
        for key, value in part.items():
            if not keep_internal and has_internal_prefix(key):
                continue
            target[key] = value


@dataclass
class ReplayFrame:
    """What a replay tracks of one frame: blob references only, read at the end."""

    push: Mapping[str, Any] | None  # the stack/push that made it; None for the root
    ref: str | None = None  # the state blob in force
    deltas: list[str] = field(default_factory=list)  # the delta blobs written after it
    turn_start: str | None = None  # the state blob the open turn began with

    @property
    def child_id(self) -> Any:
        return None if self.push is None else self.push.get("child_conversation_id")


#: The wire strings the state rule reads for every event (an enum ``.value`` is a call).
_TURN_START = EventType.TURN_START.value
_TURN_END = EventType.TURN_END.value
_CONTEXT_RECORD = EventType.CONTEXT_RECORD.value
_ROLLED_BACK = TurnOutcome.ROLLED_BACK.value


def event_ref(event: Mapping[str, Any], key: str) -> str | None:
    """The non-empty string at *key* of *event*, else ``None``. Never raises."""
    value = event.get(key)
    return value if isinstance(value, str) and value else None


def carries_state(event: Mapping[str, Any]) -> bool:
    """True for the events that move a frame's state: both turn boundaries and a record that
    brings a state or a delta."""
    kind = event.get("type")
    if kind == _TURN_START or kind == _TURN_END:
        return True
    return kind == _CONTEXT_RECORD and bool(
        event_ref(event, "state_ref") or event_ref(event, "delta_ref")
    )


def apply_state(frame: ReplayFrame, event: Mapping[str, Any]) -> None:
    """Apply one state-carrying event to its frame.

    The one state rule of the fold. A push and a pop move a frame in the fold itself.
    """
    kind = event.get("type")
    state_ref = event_ref(event, "state_ref")
    if kind == _TURN_START and state_ref:
        frame.ref, frame.deltas = state_ref, []
        frame.turn_start = state_ref
    elif kind == _TURN_END:
        if event.get("outcome") == _ROLLED_BACK:
            state_ref = frame.turn_start or state_ref
        if state_ref:
            frame.ref, frame.deltas = state_ref, []
        frame.turn_start = None
    elif kind == _CONTEXT_RECORD:
        if state_ref:
            frame.ref, frame.deltas = state_ref, []
        elif frame.ref and (delta_ref := event_ref(event, "delta_ref")):
            frame.deltas.append(delta_ref)


def _mapping(blob: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = blob.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise LogCorruptError(f"state blob field {key!r} is not a JSON object")
    return value


def _working_memory(blob: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ``working_memory`` of a state blob for the projection: ``None`` when it has none.

    A forged blob is ``LogCorruptError`` here, never a raw error at the restore.
    """
    memory = blob.get("working_memory")
    hidden = blob.get("hidden_buffers")
    if hidden is None:
        hidden = []
    if not isinstance(hidden, list) or not all(isinstance(n, str) for n in hidden):
        raise LogCorruptError(
            "state blob field 'hidden_buffers' is not a list of names"
        )
    if memory is None:
        return None
    if not isinstance(memory, dict):
        raise LogCorruptError("state blob field 'working_memory' is not a JSON object")
    return {"buffers": memory, "hidden_buffers": hidden}


def build_projection(
    ref: str,
    deltas: list[str],
    load_blob: Callable[[str], Any],
    conversation_id: Any,
    last_seq: int,
    tools: list[Mapping[str, Any]],
) -> SessionProjection:
    """Read the winning state blob, apply the deltas after it and validate the result.

    For a frame above the root *conversation_id* is the frame's own id.
    """
    # The fold drops internal-prefixed keys of `context_data` whatever a blob says: a forged `_approval_granted` would otherwise reach the HITL gate at restore.
    blob = load_blob(ref)
    if not isinstance(blob, dict):
        raise LogCorruptError("a state blob is not a JSON object")
    context = public_context(_mapping(blob, "context_data"))
    internal = dict(_mapping(blob, "internal"))
    for delta_ref in deltas:
        _apply_delta(context, internal, load_blob(delta_ref))
    return _validated(
        {
            "conversation_id": conversation_id,
            "fsm_id": blob.get("fsm_id"),
            "current_state": blob.get("current_state"),
            "context_data": context,
            "conversation_history": blob.get("conversation_history") or [],
            "conversation_summary": blob.get("conversation_summary"),
            "working_memory": _working_memory(blob),
            "provenance": _mapping(blob, "provenance"),
            "completion_context": internal,
            "unknown_tool_calls": unresolved_tool_calls(tools),
            "last_seq": last_seq,
        }
    )
