"""The purpose and role of a model call: ContextVar labels the event log reads.

``Purpose`` (``fsm_llm.core.codes``) says why a call was made and the role name says who
spoke. ``runtime.scope`` writes them on the log events of the call. Neither label ever
reaches a provider request, a request builder or a ``CompletionRequest``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from types import MappingProxyType

from fsm_llm.core.codes import Purpose

from .call_types import CALL_PROFILES, profile_of

__all__ = [
    "PURPOSE_BY_CALL_TYPE",
    "current_purpose",
    "current_role",
    "purpose_of",
    "purpose_scope",
    "resolve_purpose",
    "role_scope",
]

# The purpose is a ContextVar read where events are written: never a request field, an observer keyword or the `call_type`, and never held across a `yield`.
_PURPOSE: ContextVar[Purpose | None] = ContextVar("fsm_llm_purpose", default=None)

#: The purpose each known call type implies when no scope is set: the ``purpose`` column of
#: ``call_types.CALL_PROFILES``.
PURPOSE_BY_CALL_TYPE: Mapping[str, Purpose] = MappingProxyType(
    {name: profile.purpose for name, profile in CALL_PROFILES.items()}
)


@contextmanager
def purpose_scope(purpose: Purpose) -> Iterator[Purpose]:
    """Make *purpose* the current purpose for the ``with`` body, reset on exit.

    Wrap a non-stream call only, never a ``yield``: a generator that holds the
    scope open across a yield would reset a token in the wrong context.
    """
    token = _PURPOSE.set(purpose)
    try:
        yield purpose
    finally:
        _PURPOSE.reset(token)


def current_purpose() -> Purpose | None:
    """The purpose scope bound in this context, or ``None``."""
    return _PURPOSE.get()


def purpose_of(call_type: str) -> Purpose:
    """The purpose a call type implies; ``COMPLETE`` for one the table does not list."""
    return profile_of(call_type).purpose


def resolve_purpose(call_type: str) -> Purpose:
    """The scope when one is set, else the purpose the call type implies. Never raises."""
    return _PURPOSE.get() or purpose_of(call_type)


# The role is a second label beside the purpose: who spoke, where the purpose says why. It is
# a ContextVar and never a `CompletionRequest` field, a request-builder input or a provider
# keyword (no request byte moves). It is set only around a model call of a state that names a
# role, never for a state with no role.
_ROLE: ContextVar[str | None] = ContextVar("fsm_llm_role", default=None)

#: What ``role_scope(None)`` returns: one reusable no-op manager, so a state with no role
#: allocates nothing on the hot path.
_NO_ROLE_SCOPE: AbstractContextManager[None] = nullcontext()


@contextmanager
def _named_role_scope(name: str) -> Iterator[str]:
    token = _ROLE.set(name)
    try:
        yield name
    finally:
        _ROLE.reset(token)


def role_scope(name: str | None) -> AbstractContextManager[str | None]:
    """Make the role *name* current for the ``with`` body; ``None`` sets nothing.

    ``None`` is a state with no role: a shared no-op manager, nothing allocated.
    As for ``purpose_scope``: wrap a non-stream call, or the single ``await``
    that opens or reads a stream, never a ``yield``.
    """
    return _NO_ROLE_SCOPE if name is None else _named_role_scope(name)


def current_role() -> str | None:
    """The role name bound in this context, or ``None``."""
    return _ROLE.get()
