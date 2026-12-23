"""The request observer seam of the ``llm`` layer.

``LiteLLMInterface._send`` and ``_asend`` call the helpers below around the one provider
call, so a consumer above this layer (the event log of ``fsm_llm.runtime``) can see the
exact provider request. ``llm`` never imports ``runtime``: the consumer installs an object
that implements ``RequestObserver``.

- The active observer is a ``ContextVar``, never process-global; ``install_observer(None)``
  suppresses the seam for one call. A thread sees the observer only when started through
  ``contextvars.copy_context().run``.
- The observer gets a NEW dict of the keys in ``OBSERVED_CALL_KEYS`` (values shared with the
  request: treat them read-only).
- An exception from ``RequestObserver.begin_send`` PROPAGATES: the call is not made.
  ``end_send`` and ``fail_send`` never raise (a WARNING with the type name only). A
  streamed call gets ``end_send`` with the iterator, never read.
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from typing import Any, NamedTuple, Protocol

from fsm_llm.logging import logger

# The observer gets an allow-list of the request, never the whole `call_params` or a deny-list; it is not a counter and is never attached to an interface.
OBSERVED_CALL_KEYS: tuple[str, ...] = (
    "model",
    "messages",
    "temperature",
    "max_tokens",
    "stream",
    "response_format",
    "tools",
    "tool_choice",
    "reasoning_effort",
    "seed",
)


class RequestObserver(Protocol):
    """What ``LiteLLMInterface._send`` calls around one provider request.

    ``begin_send`` returns a token of its own (any object, or ``None``) that comes back
    to ``end_send`` or ``fail_send`` of the same request.
    """

    def begin_send(self, call: dict[str, Any], *, call_type: str) -> object | None: ...

    def end_send(self, token: object | None, response: Any) -> None: ...

    def fail_send(self, token: object | None, error: BaseException) -> None: ...


class SendHandle(NamedTuple):
    """The observer of one request and the token its ``begin_send`` returned."""

    observer: RequestObserver
    token: object | None


_ACTIVE: ContextVar[RequestObserver | None] = ContextVar(
    "fsm_llm_request_observer", default=None
)


def install_observer(observer: RequestObserver | None) -> Token[RequestObserver | None]:
    """Make ``observer`` the active one in this context; ``None`` means no observer."""
    return _ACTIVE.set(observer)


def reset_observer(token: Token[RequestObserver | None]) -> None:
    """Undo one ``install_observer``, in the context that made it."""
    _ACTIVE.reset(token)


def _allowed(call_params: dict[str, Any]) -> dict[str, Any]:
    return {key: call_params[key] for key in OBSERVED_CALL_KEYS if key in call_params}


def begin_send(call_params: dict[str, Any], *, call_type: str) -> SendHandle | None:
    """Tell the active observer a request is about to be sent; propagate its refusal.

    Returns ``None`` without an observer (nothing is built), else a ``SendHandle``.
    """
    observer = _ACTIVE.get()
    if observer is None:
        return None
    return SendHandle(
        observer, observer.begin_send(_allowed(call_params), call_type=call_type)
    )


async def abegin_send(
    call_params: dict[str, Any], *, call_type: str
) -> SendHandle | None:
    """The async twin of ``begin_send``.

    Awaits the observer's ``abegin_send`` when its CLASS defines one, else calls its
    sync ``begin_send`` inline.
    """
    observer = _ACTIVE.get()
    if observer is None:
        return None
    call = _allowed(call_params)
    twin = getattr(type(observer), "abegin_send", None)
    if twin is None:
        return SendHandle(observer, observer.begin_send(call, call_type=call_type))
    return SendHandle(observer, await twin(observer, call, call_type=call_type))


def end_send(handle: SendHandle | None, response: Any) -> None:
    """Hand the provider reply (a stream iterator when streaming) to the observer."""
    if handle is None:
        return
    try:
        handle.observer.end_send(handle.token, response)
    except Exception as e:
        logger.warning(f"Request observer end_send failed: {type(e).__name__}")


async def aend_send(handle: SendHandle | None, response: Any) -> None:
    """The async twin of ``end_send`` (the observer's ``aend_send`` when its class has one)."""
    if handle is None:
        return
    try:
        twin = getattr(type(handle.observer), "aend_send", None)
        if twin is None:
            handle.observer.end_send(handle.token, response)
        else:
            await twin(handle.observer, handle.token, response)
    except Exception as e:
        logger.warning(f"Request observer end_send failed: {type(e).__name__}")


def fail_send(handle: SendHandle | None, error: BaseException) -> None:
    """Hand a provider error to the observer; the caller re-raises the error itself."""
    if handle is None:
        return
    try:
        handle.observer.fail_send(handle.token, error)
    except Exception as e:
        logger.warning(f"Request observer fail_send failed: {type(e).__name__}")


def is_observed(interface: object) -> bool:
    """True when ``interface`` sends through the ``_send`` and ``_asend`` that call the hooks.

    The marker ``observes_requests`` must be true, and the class that defines ``_send`` (and
    the one that defines ``_asend``) must not be MORE derived than the class that defines the
    marker. A subclass that replaces either without restating the marker is not observed (the
    engine logs its calls itself); a double or a mock is not observed either.
    """
    if getattr(interface, "observes_requests", False) is not True:
        return False
    mro = type(interface).__mro__
    marker = next(
        (i for i, c in enumerate(mro) if "observes_requests" in vars(c)), None
    )
    for name in ("_send", "_asend"):
        sender = next((i for i, c in enumerate(mro) if name in vars(c)), None)
        if marker is not None and sender is not None and sender < marker:
            return False
    return True
