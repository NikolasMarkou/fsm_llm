"""The engine-call recorder: ``allm_call`` and ``LlmCall``.

``async with allm_call(llm, "completion", request) as call: ...; await call.aresponse(reply)``.

An observed interface (``is_observed``) is logged by the request observer of the scope and
the call adds nothing. Any other interface is logged here: ``llm/request`` BEFORE the call,
``llm/response`` after, ``provider/error`` when an ``Exception`` escapes or the call is
cancelled.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from functools import partial
from typing import Any

from fsm_llm.llm.interface import interface_model
from fsm_llm.llm.observer import install_observer, is_observed, reset_observer
from fsm_llm.llm.purpose import resolve_purpose
from fsm_llm.runtime.events import EventType
from fsm_llm.runtime.scope import (
    SCOPE,
    SOURCE_ENGINE,
    TurnScope,
    alog_request,
    error_fields,
    request_body,
    response_fields,
    role_field,
    write_quietly,
)


class LlmCall:
    """The recorder ``allm_call`` yields. An internal helper, not for construction."""

    __slots__ = (
        "_call_type",
        "_done",
        "_purpose",
        "_replying",
        "_request_seq",
        "_scope",
        "_tools_sent",
    )

    def __init__(
        self,
        scope: TurnScope | None,
        request_seq: int | None,
        call_type: str,
        *,
        purpose: str = "",
        tools_sent: bool = False,
    ) -> None:
        self._purpose = purpose
        self._tools_sent = tools_sent
        self._scope = scope
        self._request_seq = request_seq
        self._call_type = call_type
        self._done = False
        self._replying = False  # an ``aresponse`` job is queued or running

    def response(self, reply: Any) -> None:
        """Record the reply (once; a no-op for a call this recorder does not log)."""
        if self._scope is None or self._done:
            return
        self._done = True
        self._scope.settled(self._request_seq)
        write_quietly(
            self._scope,
            EventType.LLM_RESPONSE,
            request_seq=self._request_seq,
            source=SOURCE_ENGINE,
            call_type=self._call_type,
            purpose=self._purpose,
            **response_fields(self._scope.log, reply, wrap=type(reply).__name__),
        )

    async def aresponse(self, reply: Any) -> None:
        """The async twin of ``response``: the reply blob and line are ONE lane job."""
        if self._scope is None or self._done:
            return
        self._scope.settled(self._request_seq)
        self._replying = (
            True  # stays set when the await is cancelled: the job still runs
        )
        await self._scope.log.lane_call(self._scope.root_id, self.response, reply)
        self._replying = False

    def _failed(self, error: BaseException) -> None:
        if self._scope is None or self._done:
            return
        self._done = True
        self._scope.settled(self._request_seq)
        write_quietly(
            self._scope,
            EventType.PROVIDER_ERROR,
            request_seq=self._request_seq,
            source=SOURCE_ENGINE,
            call_type=self._call_type,
            purpose=self._purpose,
            **error_fields(error, tools_sent=self._tools_sent),
        )


_NO_CALL = LlmCall(None, None, "")


@asynccontextmanager
async def allm_call(
    interface: Any, call_type: str, request: Any
) -> AsyncIterator[LlmCall]:
    """Wrap one engine model call so the log holds its request and outcome. The request of an engine-logged call is ONE lane job (the
    body is built on the loop first; inline in sync mode); an observed interface logs through
    the request observer of the scope."""
    scope = SCOPE.get()
    if scope is None or is_observed(interface):
        yield _NO_CALL
        return
    purpose = resolve_purpose(call_type).value
    tools_sent = getattr(request, "tools", None) is not None
    seq = await alog_request(
        scope,
        lambda: {
            "source": SOURCE_ENGINE,
            "request_type": type(request).__name__,
            "request": request_body(request),
        },
        tools_sent=tools_sent,
        source=SOURCE_ENGINE,
        call_type=call_type,
        purpose=purpose,
        model=interface_model(interface),
        **role_field(),
    )
    with _recorded(scope, seq, call_type, purpose, tools_sent) as call:
        yield call


@contextmanager
def _recorded(
    scope: TurnScope, seq: int, call_type: str, purpose: str, tools_sent: bool
) -> Iterator[LlmCall]:
    """Yield the ``LlmCall`` of an engine-logged request written as *seq*. A failure is written
    inline, except behind the reply job of a cancelled ``aresponse`` (on the tree's lane)."""
    call = LlmCall(scope, seq, call_type, purpose=purpose, tools_sent=tools_sent)
    # An inner LiteLLMInterface (a wrapper) must not log the call a second time.
    token = install_observer(None)
    try:
        yield call
    except (Exception, asyncio.CancelledError) as exc:
        # The cancel is caught too: a cancelled call was already requested, so the log gets its `provider/error` and the cancel goes on; never narrow to `Exception`.
        if call._replying:
            scope.log.lane_after(scope.root_id, partial(call._failed, exc))
        else:
            call._failed(exc)
        raise
    finally:
        reset_observer(token)
