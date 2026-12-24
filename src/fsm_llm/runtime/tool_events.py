"""``ToolEventsMixin``: the tool and approval emitters of ``EventLog`` (layer ``runtime``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.core.redaction import redact_context
from fsm_llm.runtime.blobs import BlobStore
from fsm_llm.runtime.constants import MAX_INLINE_BYTES, MAX_PAYLOAD_DEPTH
from fsm_llm.runtime.events import (
    EventPayloadError,
    EventType,
    canonical_json,
    check_depth,
    to_jsonable,
)
from fsm_llm.runtime.privacy import RedactionKind

if TYPE_CHECKING:
    from fsm_llm.runtime.stores.memory import MemoryStore


class ToolEventsMixin:
    """``tool_begin``, ``tool_end`` and ``approval_request`` of ``EventLog``."""

    if TYPE_CHECKING:  # provided by ``EventLog``, declared for mypy only
        _blobs: BlobStore | MemoryStore

        @property
        def stores_values(self) -> bool: ...
        def append(
            self,
            conversation_id: str,
            type: EventType | str,
            *,
            frame: int = 0,
            checkpoint: bool | None = None,
            **fields: Any,
        ) -> int: ...
        def _redacted(self, kind: RedactionKind | str | None, value: Any) -> Any: ...

    def tool_begin(
        self,
        conversation_id: str,
        *,
        name: str,
        call_id: str,
        arguments: Mapping[str, Any],
        side_effecting: bool = True,
        gated: bool | None = None,
        frame: int = 0,
    ) -> None:
        """Append ``tool/call`` BEFORE a tool body runs (the one emitter of that event).

        The *arguments* go through ``redact_context`` and then the redaction hook (kind
        ``arguments``): inline when small, else ``arguments_ref`` to a blob. At level
        ``shape`` the event carries ``argument_keys`` (the sorted names) and no value. A
        side-effecting call is fsynced first, so if this raises the body must not run.
        *side_effecting* defaults to True: a tool is side-effecting unless it says it only
        reads.
        """
        if (
            not isinstance(name, str)
            or not name
            or not isinstance(call_id, str)
            or not call_id
        ):
            raise EventPayloadError("a tool call needs a non-empty name and call_id")
        self._append_call(
            EventType.TOOL_CALL,
            conversation_id,
            frame,
            arguments,
            gated,
            name=name,
            call_id=call_id,
            side_effecting=bool(side_effecting),
        )

    def _append_call(
        self,
        kind: EventType,
        conversation_id: str,
        frame: int,
        arguments: Mapping[str, Any],
        gated: bool | None = None,
        **fields: Any,
    ) -> int:
        """Append *kind* with *fields* and the *arguments* as ``arguments``, ``arguments_ref`` or (at
        shape) ``argument_keys``, after ``redact_context`` and the user hook (kind ``arguments``)."""
        if not isinstance(arguments, Mapping):
            raise EventPayloadError("tool call arguments are a mapping")
        safe = to_jsonable(redact_context(dict(arguments)))
        where: dict[str, Any]
        if not self.stores_values:
            where = {"argument_keys": sorted(str(name) for name in arguments)}
        else:
            safe = self._redacted(RedactionKind.ARGUMENTS, safe)
            # inline only what the event field can hold whole: the envelope is one level and
            # `to_jsonable` cuts at MAX_PAYLOAD_DEPTH - 1, so a hook output of depth 31 or 32
            # (which a blob keeps) would be cut inline
            if (
                check_depth(safe, MAX_PAYLOAD_DEPTH - 2)
                and len(canonical_json(safe, what="tool arguments")) <= MAX_INLINE_BYTES
            ):
                where = {"arguments": safe}
            else:  # the hook already ran: store the blob as it is
                where = {"arguments_ref": self._blobs.put_json(safe)}
        if gated is not None:
            where["gated"] = bool(gated)
        return self.append(conversation_id, kind, frame=frame, **fields, **where)

    def tool_end(
        self,
        conversation_id: str,
        *,
        name: str,
        call_id: str,
        status: str,
        frame: int = 0,
        error_type: str | None = None,
        error_code: str | None = None,
        truncated: bool | None = None,
        elapsed_ms: float | None = None,
    ) -> None:
        """Append ``tool/result`` for a ``tool_begin`` (the one emitter of that event).

        ``status`` is ``ok``, ``failed`` or ``unknown``; ``error_type`` is a class name, never
        message text; ``error_code`` a ``ToolErrorCode`` value; a field left ``None`` is
        omitted. No result value is ever written.
        """
        extra: dict[str, Any] = {
            key: value
            for key, value in (
                ("error_type", error_type),
                ("error_code", error_code),
                ("truncated", truncated),
                ("elapsed_ms", elapsed_ms),
            )
            if value is not None
        }
        self.append(
            conversation_id,
            EventType.TOOL_RESULT,
            frame=frame,
            name=name,
            call_id=call_id,
            status=status,
            held=True,  # a late outcome never reopens a released log
            **extra,
        )

    def approval_request(
        self,
        conversation_id: str,
        *,
        tool_name: str,
        arguments: Mapping[str, Any],
        has_callback: bool,
        frame: int = 0,
    ) -> int:
        """Append ``approval/request`` BEFORE the ask and return its ``seq``: ``tool_name``,
        ``has_callback`` and the arguments as ``tool/call`` has them; never the context or a grant."""
        return self._append_call(
            EventType.APPROVAL_REQUEST,
            conversation_id,
            frame,
            arguments,
            tool_name=tool_name,
            has_callback=bool(has_callback),
        )
