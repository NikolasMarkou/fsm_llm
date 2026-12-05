"""The purpose of a model call: a ContextVar scope the event log reads (roadmap row 1.15).

``Purpose`` (``fsm_llm.core.codes``) says why a call was made. It is written on ``llm/request``,
``llm/response`` and ``provider/error`` by ``runtime.scope`` and read nowhere else: it never
reaches a provider request.

Interface contract:
    - ``purpose_scope(purpose)``: a context manager that makes *purpose* the current one for
      the ``with`` body and resets it on exit (an error included). Wrap a non-stream call only,
      never a ``yield``: a generator that holds the scope open across a yield would reset a
      token in the wrong context.
    - ``current_purpose() -> Purpose | None``: the scope in this context, or ``None``.
    - ``purpose_of(call_type) -> Purpose``: the label a call type implies
      (``PURPOSE_BY_CALL_TYPE``, fallback ``COMPLETE``). It is also how an old log, written
      before the field existed, folds into usage by purpose.
    - ``resolve_purpose(call_type) -> Purpose``: the scope when one is set, else
      ``purpose_of(call_type)``, so no event is ever unlabeled. Never raises.
    - ``role_scope(name)``: a context manager that makes the ROLE NAME *name* the current one
      for the ``with`` body and resets it on exit (plan 32019baf, step 10). ``None`` is a state
      with no role: nothing is set, the context is left as it is, and nothing is allocated (a
      shared no-op manager). Same rule
      as ``purpose_scope``: wrap a non-stream call, or the single ``await`` that opens or reads
      a stream, never a ``yield``. A label only: it never reaches a request, a builder or a
      provider.
    - ``current_role() -> str | None``: the role name in this context, or ``None``. The event log
      reads it where it reads the purpose (``runtime.scope.role_field``, plan 32019baf step 19)
      and writes it as the ``role`` of an ``llm/request`` only.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager, nullcontext
from contextvars import ContextVar
from types import MappingProxyType

from fsm_llm.core.codes import Purpose

__all__ = [
    "PURPOSE_BY_CALL_TYPE",
    "current_purpose",
    "current_role",
    "purpose_of",
    "purpose_scope",
    "resolve_purpose",
    "role_scope",
]

# DECISION plan-2026-11-24T193347-3f4530d3/D-011
# The purpose is a ContextVar read where the events are written (`runtime/scope.py`), never a
# `CompletionRequest` field (it would move `kind_equality_baseline.json`, the D5 request
# goldens and the API snapshot), never a keyword of `RequestObserver` (every fake observer
# would break) and never the `call_type` (it is behaviour-bearing: Ollama temperature 0, the
# forced `response_format`, the usage kind). Do NOT read it in a request builder or pass it to
# a provider, and do NOT hold the scope across a `yield`. See decisions.md D-011.
_PURPOSE: ContextVar[Purpose | None] = ContextVar("fsm_llm_purpose", default=None)

#: The purpose each engine call type implies when no scope is set. Every call type of
#: ``constants.USAGE_KIND_BY_CALL_TYPE`` is here (a test holds that), plus ``response_stream``.
PURPOSE_BY_CALL_TYPE: Mapping[str, Purpose] = MappingProxyType(
    {
        "data_extraction": Purpose.EXTRACT,
        "field_extraction": Purpose.EXTRACT,
        "classification": Purpose.CLASSIFY,
        "response_generation": Purpose.REPLY,
        "response_stream": Purpose.REPLY,
        "greeting": Purpose.REPLY,
        "completion": Purpose.COMPLETE,
    }
)


@contextmanager
def purpose_scope(purpose: Purpose) -> Iterator[Purpose]:
    """Make *purpose* the current purpose for the ``with`` body (see the module docstring)."""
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
    return PURPOSE_BY_CALL_TYPE.get(call_type, Purpose.COMPLETE)


def resolve_purpose(call_type: str) -> Purpose:
    """The scope when one is set, else the purpose the call type implies."""
    return _PURPOSE.get() or purpose_of(call_type)


# The role is a second label beside the purpose (plan 32019baf, step 10): who spoke, where the
# purpose says why. The same rule holds, so it is a ContextVar and never a `CompletionRequest`
# field, a request-builder input or a provider keyword (no request byte moves; the request
# goldens and the differential of `test_role_overlay.py` hold that). It is set only around a
# model call of a state that names a role, never for a state with no role.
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
    """Make the role *name* current for the ``with`` body; ``None`` sets nothing."""
    return _NO_ROLE_SCOPE if name is None else _named_role_scope(name)


def current_role() -> str | None:
    """The role name bound in this context, or ``None``."""
    return _ROLE.get()
