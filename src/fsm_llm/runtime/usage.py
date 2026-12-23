"""Usage as a projection of the event log.

The meter of an interface (``fsm_llm.llm.usage``) and the events of a log are two records of
the same calls, folded through ONE function and ONE record shape. A reader picks ONE source
and never adds them. Tokens, calls and errors are counted; cost is not. The fold never reads
a blob.

An event is one call: an ``llm/response`` with all three inline token integers is an
answered call with usage, any other response (an engine-logged reply, a stream,
``unrecorded: true``) counts as ``usage_missing``, and a ``provider/error`` is a call that
raised. One difference from the meter: a stream that raises while it is read is one error
here, where the meter, which counts at the send, saw an answered call.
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
    """The usage the ``llm/response`` and ``provider/error`` events of *events* describe.

    Keyed by ``usage_kind(call_type, stream)``; every other event is skipped.
    """
    return fold(_records(events))


def usage_by_purpose(events: Iterable[Mapping[str, Any]]) -> dict[str, LLMCallCounts]:
    """The calls, errors and tokens of *events* per purpose.

    An event with no ``purpose``, or one outside ``Purpose``, takes the purpose its
    ``call_type`` implies. The sums equal ``usage_from_events`` of the same events.
    """
    return dict(fold(_records(events, by_purpose=True)).by_kind)


def usage_by_role(events: Iterable[Mapping[str, Any]]) -> dict[str, LLMCallCounts]:
    """The calls, errors and tokens of *events* per role label.

    The label is the ``role`` of the ``llm/request`` an outcome names by ``request_seq``, so
    *events* must include the requests, and of ONE tree (``seq`` is per tree). A call with
    no label, an outcome whose request is not in *events* and a label that is not a role
    name fall in ``USAGE_UNATTRIBUTED_ROLE``. The label decides nothing.
    """
    return dict(fold(_records(events, by_role=True)).by_kind)
