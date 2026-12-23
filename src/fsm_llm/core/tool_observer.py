"""The tool observer seam: how a tool call reaches the event log.

The event log (layer ``runtime``) lives above ``tools``, which may not import it. So
``tools`` and ``policy`` call the helpers below and a consumer installs an object
that implements ``ToolObserver``. This module knows no consumer.

The active observer is a ``ContextVar``, never process-global: a thread sees it only
when started through ``contextvars.copy_context().run``. ``begin_tool`` fails closed
(an observer error propagates, so a call that cannot be logged does not run);
``end_tool``, ``begin_approval`` and ``end_approval`` never raise.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar, Token
from types import MappingProxyType
from typing import Any, NamedTuple, Protocol

from fsm_llm.logging import logger

# The seam lives in core (tools may not import runtime): `begin_tool` never swallows an observer error and `end_tool` never raises.


class ToolObserver(Protocol):
    """What ``ToolRegistry.execute`` calls around one tool body.

    ``begin_tool`` returns a token of its own (any object, or ``None``) that comes back to the
    ``end_tool`` of the same call.
    """

    def begin_tool(
        self,
        *,
        name: str,
        arguments: Mapping[str, Any],
        side_effecting: bool,
        gated: bool,
    ) -> object | None: ...

    def end_tool(
        self,
        token: object | None,
        *,
        status: str,
        error_type: str | None,
        error_code: str | None,
        truncated: bool,
        elapsed_ms: float,
    ) -> None: ...

    def begin_approval(
        self, *, tool_name: str, arguments: Mapping[str, Any], has_callback: bool
    ) -> object | None: ...

    def end_approval(
        self,
        token: object | None,
        *,
        approved: bool,
        reason: str,
        error_type: str | None,
    ) -> None: ...


class ToolHandle(NamedTuple):
    """The observer of one tool call and the token its ``begin_tool`` returned."""

    observer: ToolObserver
    token: object | None


_ACTIVE: ContextVar[ToolObserver | None] = ContextVar(
    "fsm_llm_tool_observer", default=None
)


def install_tool_observer(observer: ToolObserver | None) -> Token[ToolObserver | None]:
    """Make ``observer`` the active one in this context; ``None`` means no observer."""
    return _ACTIVE.set(observer)


def reset_tool_observer(token: Token[ToolObserver | None]) -> None:
    """Undo one ``install_tool_observer``, in the context that made it."""
    _ACTIVE.reset(token)


def begin_tool(
    name: str,
    arguments: Mapping[str, Any],
    *,
    side_effecting: bool,
    gated: bool,
) -> ToolHandle | None:
    """Tell the active observer a tool body is about to run; propagate its refusal.

    ``None`` without an observer. The observer gets a READ-ONLY view of the
    arguments: it must not change what the tool receives.
    """
    observer = _ACTIVE.get()
    if observer is None:
        return None
    token = observer.begin_tool(
        name=name,
        arguments=MappingProxyType(arguments),
        side_effecting=side_effecting,
        gated=gated,
    )
    return ToolHandle(observer, token)


def end_tool(
    handle: ToolHandle | None,
    *,
    status: str,
    error_type: str | None,
    error_code: str | None,
    truncated: bool,
    elapsed_ms: float,
) -> None:
    """Hand the outcome of the tool call to the observer; never raises.

    The caller that ran the tool calls it once, after the body returned, raised or
    timed out; a worker thread never does.
    """
    if handle is None:
        return
    try:
        handle.observer.end_tool(
            handle.token,
            status=status,
            error_type=error_type,
            error_code=error_code,
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )
    except Exception as e:
        logger.warning(f"Tool observer end_tool failed: {type(e).__name__}")


# Unlike `begin_tool`, these swallow every observer error: an approval event is evidence, never a gate.
def begin_approval(
    tool_name: str, arguments: Mapping[str, Any], *, has_callback: bool
) -> ToolHandle | None:
    """Tell the active observer an approval is about to be asked; never raises."""
    observer = _ACTIVE.get()
    if observer is None:
        return None
    try:
        token = observer.begin_approval(
            tool_name=tool_name,
            arguments=MappingProxyType(arguments),
            has_callback=has_callback,
        )
    except Exception as e:
        logger.warning(f"Tool observer begin_approval failed: {type(e).__name__}")
        return None
    return ToolHandle(observer, token)


def end_approval(
    handle: ToolHandle | None,
    *,
    approved: bool,
    reason: str,
    error_type: str | None = None,
) -> None:
    """Hand the verdict of the ask to the observer; never raises."""
    if handle is None:
        return
    try:
        handle.observer.end_approval(
            handle.token, approved=approved, reason=reason, error_type=error_type
        )
    except Exception as e:
        logger.warning(f"Tool observer end_approval failed: {type(e).__name__}")
