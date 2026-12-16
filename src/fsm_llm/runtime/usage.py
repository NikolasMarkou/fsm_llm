"""Usage as a projection of the event log.

The meter of an interface (``fsm_llm.llm.usage``) and the events of a log are two records of the
same calls. They fold through ONE function and ONE record shape (``UsageRecord``, ``fold``), so
a count means the same thing in both. A reader picks ONE source: the ledger and the events are
never added (one outcome event exists per call, so a sum would count twice). Tokens, calls and
errors are counted; cost is not.

Interface contract (caller: ``monitor.eventlog``):
    - ``usage_from_events(events) -> LLMUsage``: folds the ``llm/response`` and ``provider/error``
      events of any iterable (``log.read(id)``, ``log.query(...)``); other events are skipped
      and a ``llm/request`` is never counted. An event is one call: a response is an answered
      call whose three inline token integers (all present) are its usage, any other response
      (an engine-logged reply, a stream, ``unrecorded: true``) counts as ``usage_missing``, an
      error is a call that raised. The kind is ``usage_kind(call_type, stream)``. Never reads a
      blob and never raises on an event it can read. One difference from the meter: a stream
      that raises while it is read is one error here, where the meter (which counts at the
      send) saw an answered call.
    - ``usage_by_purpose(events) -> dict[str, LLMCallCounts]``: the same fold keyed by
      ``purpose`` (a ``Purpose`` value) instead of by kind. An event with no ``purpose``, or one
      outside ``Purpose``, takes the purpose its ``call_type`` implies. The sums equal
      ``usage_from_events`` of the same events.
    - ``usage_by_role(events) -> dict[str, LLMCallCounts]``: the same fold keyed by the ``role``
      label of the ``llm/request`` a response or error answers (``request_seq`` names it), so
      the events given must include the requests (``log.read(id)`` does; a ``log.query`` that
      leaves them out folds everything as unattributed). One tree per call: ``seq`` is per
      tree. A call with no label, an outcome whose request is not in *events* and a label that
      is not a role name (``is_role_name``) fall in ``USAGE_UNATTRIBUTED_ROLE`` (``"-"``);
      every event lands in exactly one bucket, so the sums equal ``usage_from_events``. The
      label is a record of the role scope (``llm.purpose.role_scope``) and decides nothing.

Imports ``core``, ``llm`` and ``runtime`` modules only.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from typing import Any

from fsm_llm.core.codes import Purpose
from fsm_llm.core.definitions import LLMCallCounts, LLMUsage
from fsm_llm.core.definitions.role import is_role_name
from fsm_llm.llm.purpose import purpose_of
from fsm_llm.llm.usage import UsageRecord, fold, usage_kind
from fsm_llm.runtime.constants import USAGE_TOKEN_FIELDS, USAGE_UNATTRIBUTED_ROLE
from fsm_llm.runtime.events import EventType

_REQUEST = EventType.LLM_REQUEST.value
_RESPONSE = EventType.LLM_RESPONSE.value
_ERROR = EventType.PROVIDER_ERROR.value


def _tokens_of(event: Mapping[str, Any]) -> tuple[int, int, int] | None:
    """The three inline token integers of a response, or ``None`` unless all are present."""
    values = tuple(event.get(name) for name in USAGE_TOKEN_FIELDS)
    if all(type(v) is int and v >= 0 for v in values):
        return values  # type: ignore[return-value]
    return None


def _purpose_key(event: Mapping[str, Any], call_type: str) -> str:
    """The ``purpose`` of an event, or the one its call type implies (absent or foreign value)."""
    try:
        return Purpose.from_string(event.get("purpose")).value  # type: ignore[arg-type]
    except ValueError:
        return purpose_of(call_type).value


def _role_label(event: Mapping[str, Any]) -> str | None:
    """The ``role`` of a ``llm/request`` event when it is a role name, else ``None``."""
    role = event.get("role")
    return role if is_role_name(role) else None


def _records(
    events: Iterable[Mapping[str, Any]],
    *,
    by_purpose: bool = False,
    by_role: bool = False,
) -> Iterator[UsageRecord]:
    roles: dict[int, str] = {}  # request seq -> role, for the requests that carry one
    for event in events:
        kind = event.get("type")
        if kind == _REQUEST:
            label, seq = _role_label(event), event.get("seq")
            if by_role and label is not None and type(seq) is int:
                roles[seq] = label
            continue
        if kind != _RESPONSE and kind != _ERROR:
            continue
        call_type = event.get("call_type")
        call_type = call_type if isinstance(call_type, str) else ""
        if by_role:
            key = roles.pop(event.get("request_seq"), USAGE_UNATTRIBUTED_ROLE)  # type: ignore[arg-type]
        elif by_purpose:
            key = _purpose_key(event, call_type)
        else:
            key = usage_kind(call_type, event.get("stream") is True)
        yield UsageRecord(
            key,
            kind == _RESPONSE,
            _tokens_of(event) if kind == _RESPONSE else None,
        )


def usage_from_events(events: Iterable[Mapping[str, Any]]) -> LLMUsage:
    """The usage the ``llm/response`` and ``provider/error`` events of *events* describe."""
    return fold(_records(events))


def usage_by_purpose(events: Iterable[Mapping[str, Any]]) -> dict[str, LLMCallCounts]:
    """The calls, errors and tokens of *events* per purpose (see the module docstring)."""
    return dict(fold(_records(events, by_purpose=True)).by_kind)


def usage_by_role(events: Iterable[Mapping[str, Any]]) -> dict[str, LLMCallCounts]:
    """The calls, errors and tokens of *events* per role label (see the module docstring)."""
    return dict(fold(_records(events, by_role=True)).by_kind)
