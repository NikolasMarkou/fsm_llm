"""The turn scope: how the engine reaches the event log without carrying it in signatures.

A ``TurnScope`` names the log, the ROOT conversation id and the stack frame of what is
running. ``bind`` and ``activate`` bind it around a turn and install its request observer
(``llm.observer``) and tool observer (``core.tool_observer``).

A model-call event carries ``source`` (``"provider"`` or ``"engine"``), ``call_type`` and
``purpose``; an ``llm/response`` and a ``provider/error`` name their request by
``request_seq``. A reply that cannot be written is ``unrecorded: true`` and the call still
succeeds. At level ``shape`` a request and a reply build and store no blob.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import partial
from typing import Any, NamedTuple

from fsm_llm.aio import SYNC, run_sync
from fsm_llm.core.definitions.role import is_role_name
from fsm_llm.core.redaction import redact_context
from fsm_llm.core.tool_observer import install_tool_observer, reset_tool_observer
from fsm_llm.llm.failures import classify_failure
from fsm_llm.llm.observer import install_observer, reset_observer
from fsm_llm.llm.parsing import _finish_reason
from fsm_llm.llm.purpose import current_role, resolve_purpose
from fsm_llm.llm.usage import usage_counts
from fsm_llm.logging import logger
from fsm_llm.runtime.constants import MAX_PAYLOAD_DEPTH, USAGE_TOKEN_FIELDS
from fsm_llm.runtime.events import EventType, LogWriteError, to_jsonable
from fsm_llm.runtime.log import EventLog, warn_on_failure
from fsm_llm.runtime.privacy import RedactionKind

SCOPE: ContextVar[TurnScope | None] = ContextVar("fsm_llm_turn_scope", default=None)

SOURCE_PROVIDER = "provider"
SOURCE_ENGINE = "engine"


class _Pending(NamedTuple):
    """What the observer remembers between ``begin_send`` and ``end_send`` or ``fail_send``."""

    request_seq: int
    call_type: str
    stream: bool
    model: str | None = None
    purpose: str = ""
    tools_sent: bool = False


@dataclass(frozen=True)
class TurnScope:
    """The log, root conversation id and frame of what is running."""

    log: EventLog
    root_id: str
    frame: int = 0
    observer: _ScopeObserver = field(init=False, repr=False, compare=False)
    tool_observer: _ToolObserver = field(init=False, repr=False, compare=False)
    # what to log for each request of an async body that has no recorded outcome yet: its
    # write is still awaited, or its model call is in flight (``alog_request``); by ``seq``
    # once that is known
    unfinished: dict[object, Callable[[], None]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def settled(self, request_seq: object) -> None:
        """The outcome of *request_seq* is being recorded: a close owes it nothing."""
        self.unfinished.pop(request_seq, None)

    def close_requests(self) -> None:
        """Queue the ``provider/error`` of every request a closed turn left unfinished, as a
        cancel of the write or of the model call does."""
        for key in list(self.unfinished):
            closed = self.unfinished.pop(key, None)
            if closed is not None:
                closed()

    def __post_init__(self) -> None:
        object.__setattr__(self, "observer", _ScopeObserver(self))
        object.__setattr__(self, "tool_observer", _ToolObserver(self))


def current_scope() -> TurnScope | None:
    """Return the scope bound in this context, or ``None``."""
    return SCOPE.get()


@contextmanager
def activate(scope: TurnScope) -> Iterator[TurnScope]:
    """Bind *scope* and its two observers for the ``with`` body, then reset them."""
    scope_token = SCOPE.set(scope)
    observer_token = install_observer(scope.observer)
    tool_token = install_tool_observer(scope.tool_observer)
    try:
        yield scope
    finally:
        reset_tool_observer(tool_token)
        reset_observer(observer_token)
        SCOPE.reset(scope_token)


@contextmanager
def detach() -> Iterator[None]:
    """Clear the scope and both observers for the ``with`` body, then restore them.

    For an ``API`` with NO event log that runs a turn while another log's scope is bound in
    the same Context (a tool or an executable run on a worker thread that copied it): its
    calls belong to no log, never to the outer conversation's.
    """
    scope_token = SCOPE.set(None)
    observer_token = install_observer(None)
    tool_token = install_tool_observer(None)
    try:
        yield
    finally:
        reset_tool_observer(tool_token)
        reset_observer(observer_token)
        SCOPE.reset(scope_token)


def bind(
    log: EventLog, root_id: str, frame: int = 0
) -> AbstractContextManager[TurnScope]:
    """Return the context manager of ``activate(TurnScope(log, root_id, frame))``."""
    return activate(TurnScope(log, root_id, frame))


def emit(type: EventType | str, **fields: Any) -> int | None:
    """Append one event under the current scope and return its ``seq`` (``None`` without one).

    No I/O without a scope. A failing append RAISES: a log that drops events silently would
    lie. ``frame`` is not a field (the scope owns it).
    """
    scope = SCOPE.get()
    if scope is None:
        return None
    return scope.log.append(scope.root_id, type, frame=scope.frame, **fields)


def scoped_iter(scope: TurnScope, iterator: Iterable[Any]) -> Iterator[Any]:
    """Yield what *iterator* yields, with *scope* bound only while *iterator* runs.

    The binding covers each ``next()`` and the ``close()``; the yield is OUTSIDE it, so a
    stream consumed on another thread or context never resets a token it did not set.
    """
    inner = iter(iterator)
    try:
        while True:
            with activate(scope):
                try:
                    item = next(inner)
                except StopIteration:
                    return
            yield item
    finally:
        close = getattr(inner, "close", None)
        if close is not None:
            with activate(scope):
                close()


def write_quietly(scope: TurnScope, kind: EventType, **fields: Any) -> None:
    """Append an after-the-call event; a failure is a WARNING (``warn_on_failure``)."""
    with warn_on_failure(kind):
        scope.log.append(scope.root_id, kind, frame=scope.frame, **fields)


def _dump(value: Any) -> Any:
    """The JSON-ready form of a reply or request, through ``to_jsonable``.

    A value ``model_dump(mode="json")`` refuses is dumped in Python mode instead.
    ``to_jsonable`` cuts only below ``MAX_PAYLOAD_DEPTH + 1``, so a value that is really too
    deep is refused by ``put_json``, never recorded cut.
    """
    dump = getattr(value, "model_dump", None)
    if not callable(dump):
        return to_jsonable(value, max_depth=MAX_PAYLOAD_DEPTH + 1)
    try:
        dumped = dump(mode="json")
    except Exception:
        dumped = dump()
    return to_jsonable(dumped, max_depth=MAX_PAYLOAD_DEPTH + 1)


def request_body(request: Any) -> Any:
    """The JSON form of an engine request with secret-looking entries redacted.

    A request object carries raw context mappings beside its prompt text, and the prompt
    builders keep secret-looking entries out of the text only, so the dump goes through
    ``redact_context`` before it becomes a blob.
    """
    body = _dump(request)
    return redact_context(body) if isinstance(body, dict) else body


def response_fields(
    log: EventLog, response: Any, *, wrap: str | None
) -> dict[str, Any]:
    """The ``response_ref`` and ``finish_reason`` fields of a reply, or ``unrecorded: true``.

    *wrap* names the reply type for an engine reply (stored as ``{source, response_type,
    response}``); ``None`` stores the provider reply as its own JSON.
    """
    fields: dict[str, Any] = {}
    if log.stores_values:
        try:
            body = _dump(response)
            if wrap is not None:
                body = {
                    "source": SOURCE_ENGINE,
                    "response_type": wrap,
                    "response": body,
                }
            fields["response_ref"] = log.put_json(body, kind=RedactionKind.RESPONSE)
        except Exception as exc:
            logger.warning(f"event log: reply not recorded ({type(exc).__name__})")
            return {"unrecorded": True}
    reason = (
        _finish_reason(response)
        if wrap is None
        else getattr(response, "finish_reason", None)
    )
    if isinstance(reason, str) and reason:
        fields["finish_reason"] = reason
    return fields


def _usage_fields(response: Any, model: str | None) -> dict[str, Any]:
    """The inline token integers of a provider reply (none without usage) and its model.

    Integers only, so the usage fold never reads a blob and a ``shape`` log can hold them.
    """
    counts = usage_counts(response)
    fields: dict[str, Any] = (
        {} if counts is None else dict(zip(USAGE_TOKEN_FIELDS, counts, strict=True))
    )
    if isinstance(model, str):
        fields["model"] = model
    return fields


def error_fields(error: BaseException, *, tools_sent: bool) -> dict[str, Any]:
    """``error_type`` (a class name), ``failure_code`` and an integer ``status_code``; never text."""
    fields: dict[str, Any] = {
        "error_type": type(error).__name__,
        "failure_code": classify_failure(error, tools_sent=tools_sent).value,
    }
    status = getattr(error, "status_code", None)
    if type(status) is int:
        fields["status_code"] = status
    return fields


def role_field() -> dict[str, str]:
    """``{"role": name}`` when this context has a role scope holding a role name, else ``{}``.

    The label goes on ``llm/request`` only. The key is absent, never ``None``, so a request
    with no role keeps its line byte for byte. Call it on the caller's side, where
    ``resolve_purpose`` is called: a lane job runs in another context.
    """
    role = current_role()
    return {"role": role} if role is not None and is_role_name(role) else {}


def log_request(scope: TurnScope, build: Callable[[], Any], **fields: Any) -> int:
    """Build the request blob, write it and the ``llm/request`` checkpoint; fail closed.

    EVERY failure (a request that cannot be dumped, a blob or an append that cannot be
    written) is one ``LogWriteError`` and the model call is not made.
    """
    try:
        if scope.log.stores_values:  # a shape log builds no request blob at all
            fields["prompt_ref"] = scope.log.put_json(
                build(), kind=RedactionKind.PROMPT
            )
        return scope.log.append(
            scope.root_id, EventType.LLM_REQUEST, frame=scope.frame, **fields
        )
    except Exception as exc:
        raise LogWriteError(
            "event log: the request could not be recorded, so the model call was not made "
            f"({type(exc).__name__})"
        ) from exc


def prebuilt(scope: TurnScope, build: Callable[[], Any]) -> Callable[[], Any]:
    """Evaluate *build* NOW (on the loop, it reads live objects) and return a callable giving its
    result; a failure is re-raised by that callable, so ``log_request`` makes it its one
    ``LogWriteError``. A ``shape`` log builds nothing."""
    if not scope.log.stores_values:
        return build
    try:
        body = build()
    except Exception as exc:

        def failed(error: Exception = exc) -> Any:
            raise error

        return failed
    return lambda: body


async def alog_request(
    scope: TurnScope,
    build: Callable[[], Any],
    *,
    tools_sent: bool = False,
    **fields: Any,
) -> int:
    """The async twin of ``log_request``: ONE lane job. *fields* hold ``source``, ``call_type``,
    ``purpose`` (and ``stream``): a cancelled await queues the request's ``provider/error``."""
    seen: list[int] = []
    body = prebuilt(scope, build)

    def job() -> int:
        seq = log_request(scope, body, **fields)
        seen.append(seq)
        return seq

    def cancelled(error: BaseException) -> None:
        scope.log.lane_after(
            scope.root_id,
            partial(_failed_request, scope, seen, error, tools_sent, fields),
        )

    def closed() -> None:
        cancelled(asyncio.CancelledError())

    # A closed coroutine may never unwind to here (Python 3.11 and 3.12 do not throw into an
    # async generator awaited on, and `allm_call` is one), and no arm of the model call sees a
    # `GeneratorExit`. So the error is left for `TurnScope.close_requests`, which the closed
    # turn calls before its `turn/end`: first while the write is awaited, then, by `seq`, until
    # the outcome of the call is recorded. A stream records its own end, and in sync mode the
    # body runs to its end whoever closes the caller.
    writing = object()
    scope.unfinished[writing] = closed
    try:
        seq = await scope.log.lane_call(scope.root_id, job)
    except asyncio.CancelledError as exc:
        # The job still runs and its `provider/error` is queued on the same lane behind it; never shield or await here, and never narrow the arm to `Exception`.
        scope.settled(writing)
        cancelled(exc)
        raise
    except Exception:
        scope.settled(writing)
        raise
    scope.settled(writing)
    if not (fields.get("stream") or SYNC.get()):
        scope.unfinished[seq] = closed
    return seq


def _failed_request(
    scope: TurnScope,
    seen: list[int],
    error: BaseException,
    tools_sent: bool,
    fields: Mapping[str, Any],
) -> None:
    """The ``provider/error`` of a request whose await was cancelled."""
    if seen:  # a job that failed wrote no request, so there is nothing to pair
        write_quietly(
            scope,
            EventType.PROVIDER_ERROR,
            request_seq=seen[0],
            source=fields["source"],
            call_type=fields["call_type"],
            purpose=fields["purpose"],
            **error_fields(error, tools_sent=tools_sent),
            **({"stream": True} if fields.get("stream") else {}),
        )


class _ScopeObserver:
    """The ``RequestObserver`` of one scope: logs the exact provider request of ``_send``."""

    def __init__(self, scope: TurnScope) -> None:
        self._scope = scope
        #: ``seq`` of the latest ``llm/request`` this observer wrote (a stream's reply links to it).
        self.last_request_seq: int | None = None

    def begin_send(self, call: dict[str, Any], *, call_type: str) -> object | None:
        return run_sync(self.abegin_send(call, call_type=call_type))

    async def abegin_send(
        self, call: dict[str, Any], *, call_type: str
    ) -> object | None:
        """The one body: the request is ONE lane job (``alog_request``), inline in sync mode."""
        purpose = resolve_purpose(call_type).value
        stream, tools_sent = bool(call.get("stream")), call.get("tools") is not None
        model = call.get("model")
        seq = await alog_request(
            self._scope,
            lambda: call,
            tools_sent=tools_sent,
            source=SOURCE_PROVIDER,
            call_type=call_type,
            purpose=purpose,
            model=model,
            stream=stream,
            **role_field(),
        )
        self.last_request_seq = seq
        model = model if isinstance(model, str) else None
        return _Pending(seq, call_type, stream, model, purpose, tools_sent)

    async def aend_send(self, token: object | None, response: Any) -> None:
        """The async twin of ``end_send``: the reply blob and line are ONE lane job."""
        if isinstance(token, _Pending) and not token.stream:
            self._scope.settled(token.request_seq)
            await self._scope.log.lane_call(
                self._scope.root_id, self.end_send, token, response
            )

    def end_send(self, token: object | None, response: Any) -> None:
        # A stream is never read here: its one ``llm/response`` is ``LlmCall.stream_done``.
        if not isinstance(token, _Pending) or token.stream:
            return
        scope = self._scope
        scope.settled(token.request_seq)
        write_quietly(
            scope,
            EventType.LLM_RESPONSE,
            request_seq=token.request_seq,
            source=SOURCE_PROVIDER,
            call_type=token.call_type,
            purpose=token.purpose,
            **response_fields(scope.log, response, wrap=None),
            **_usage_fields(response, token.model),
        )

    def fail_send(self, token: object | None, error: BaseException) -> None:
        # A stream fails while it is read, outside `_send`: `llm_call` writes its one
        # `provider/error` (as `end_send` leaves its one reply to `stream_done`).
        if not isinstance(token, _Pending) or token.stream:
            return
        self._scope.settled(token.request_seq)
        write_quietly(
            self._scope,
            EventType.PROVIDER_ERROR,
            request_seq=token.request_seq,
            source=SOURCE_PROVIDER,
            call_type=token.call_type,
            purpose=token.purpose,
            **error_fields(error, tools_sent=token.tools_sent),
        )


class _OpenTool(NamedTuple):
    """What the tool observer remembers between ``begin_tool`` and ``end_tool``."""

    call_id: str
    name: str


class _ToolObserver:
    """The ``ToolObserver`` of one scope (``core.tool_observer``): ``tool/call`` and ``tool/result``.

    ``begin_tool`` RAISES when it cannot write ``tool/call`` (the registry then runs no
    body); a failed ``tool/result`` write is a WARNING, so the call stays ``unknown``.
    """

    def __init__(self, scope: TurnScope) -> None:
        self._scope = scope

    def begin_tool(
        self,
        *,
        name: str,
        arguments: Mapping[str, Any],
        side_effecting: bool,
        gated: bool,
    ) -> object | None:
        call_id = uuid.uuid4().hex
        scope = self._scope
        scope.log.tool_begin(
            scope.root_id,
            name=name,
            call_id=call_id,
            arguments=arguments,
            side_effecting=side_effecting,
            gated=gated,
            frame=scope.frame,
        )
        return _OpenTool(call_id, name)

    def end_tool(
        self,
        token: object | None,
        *,
        status: str,
        error_type: str | None,
        error_code: str | None,
        truncated: bool,
        elapsed_ms: float,
    ) -> None:
        if not isinstance(token, _OpenTool):
            return
        scope = self._scope
        with warn_on_failure(EventType.TOOL_RESULT):
            scope.log.tool_end(
                scope.root_id,
                name=token.name,
                call_id=token.call_id,
                status=status,
                frame=scope.frame,
                error_type=error_type,
                error_code=error_code,
                truncated=truncated,
                elapsed_ms=elapsed_ms,
            )

    def begin_approval(
        self, *, tool_name: str, arguments: Mapping[str, Any], has_callback: bool
    ) -> object | None:
        scope = self._scope
        return scope.log.approval_request(
            scope.root_id,
            tool_name=tool_name,
            arguments=arguments,
            has_callback=has_callback,
            frame=scope.frame,
        )

    def end_approval(
        self,
        token: object | None,
        *,
        approved: bool,
        reason: str,
        error_type: str | None,
    ) -> None:
        scope = self._scope
        extra: dict[str, Any] = {} if error_type is None else {"error_type": error_type}
        scope.log.append(
            scope.root_id,
            EventType.APPROVAL_OUTCOME,
            frame=scope.frame,
            request_seq=token,
            approved=approved,
            reason=reason,
            **extra,
        )
