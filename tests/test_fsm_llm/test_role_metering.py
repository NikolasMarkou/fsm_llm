"""Metering of role connections: ``usage_by_role`` groups a call by the role of its request."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import RoleCatalog
from fsm_llm.runtime.usage import (
    USAGE_UNATTRIBUTED_ROLE,
    usage_by_role,
    usage_from_events,
)


def _request(seq: int, role: Any = None, *, call_type: str = "response_generation"):
    event: dict[str, Any] = {
        "type": "llm/request",
        "seq": seq,
        "call_type": call_type,
        "purpose": "reply",
    }
    if role is not None:
        event["role"] = role
    return event


def _response(seq: int, request_seq: Any, tokens: int = 3, **extra: Any):
    return {
        "type": "llm/response",
        "seq": seq,
        "request_seq": request_seq,
        "call_type": "response_generation",
        "purpose": "reply",
        "prompt_tokens": tokens,
        "completion_tokens": tokens,
        "total_tokens": 2 * tokens,
        **extra,
    }


def _error(seq: int, request_seq: Any):
    return {
        "type": "provider/error",
        "seq": seq,
        "request_seq": request_seq,
        "call_type": "response_generation",
        "purpose": "reply",
    }


class TestUsageByRole:
    def test_every_call_is_in_the_bucket_of_its_role_or_the_unattributed_one(
        self,
    ) -> None:
        events = [
            _request(1, "writer"),
            _response(2, 1, tokens=5),
            _request(3, "reviewer"),
            _error(4, 3),
            _request(5),
            _response(6, 5, tokens=1),
            _request(7, "writer"),
            _response(8, 7, tokens=2),
            _response(9, 99),  # its request is not in the events
        ]
        by_role = usage_by_role(events)
        assert {
            role: (c.calls, c.errors, c.total_tokens) for role, c in by_role.items()
        } == {
            "writer": (2, 0, 14),
            "reviewer": (1, 1, 0),
            USAGE_UNATTRIBUTED_ROLE: (2, 0, 8),
        }
        whole = usage_from_events(events)
        assert (whole.calls, whole.errors, whole.total_tokens) == (5, 1, 22)

    @pytest.mark.parametrize("label", ["", "9lives", "a/b", "x" * 101, 7, ["w"], {}])
    def test_a_label_that_is_no_role_name_is_unattributed(self, label: Any) -> None:
        by_role = usage_by_role([_request(1, label), _response(2, 1)])
        assert set(by_role) == {USAGE_UNATTRIBUTED_ROLE}


class TestBuiltInterfaces:
    def test_an_empty_catalog_lists_nothing(self) -> None:
        assert RoleCatalog().built_interfaces() == ()
