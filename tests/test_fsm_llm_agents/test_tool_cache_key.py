"""The key of ``CachingToolRegistry`` is injective over the parameters of a call.

Two calls share a cached result only when their parameters are the same values of the same
types: ``1``, ``True`` and ``1.0`` compare equal in Python and are three different calls.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import CachingToolRegistry
from fsm_llm.tools import ToolCall, ToolDefinition


def _registry() -> tuple[CachingToolRegistry, list[Any]]:
    seen: list[Any] = []

    def probe(params: dict[str, Any]) -> str:
        seen.append(params["q"])
        return repr(params["q"])

    registry = CachingToolRegistry()
    registry.register(
        ToolDefinition(
            name="probe",
            description="Return the argument as it came",
            parameter_schema={
                "type": "object",
                "properties": {"q": {}},
                "required": ["q"],
            },
            execute_fn=probe,
        )
    )
    return registry, seen


def _call(registry: CachingToolRegistry, q: Any) -> str:
    result = registry.execute(ToolCall(tool_name="probe", parameters={"q": q}))
    assert result.success, result.error
    return result.result


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (1, True),
        (1, 1.0),
        (True, 1.0),
        (0, False),
        (0.0, -0.0),
        ({"a": 1}, [["a", 1]]),
        ({}, []),
        ([1], [True]),
        ({"a": 1}, {"a": 1.0}),
        ([{"a": False}], [{"a": 0}]),
    ],
    ids=repr,
)
def test_calls_that_differ_only_by_type_do_not_share_a_result(first, second):
    registry, seen = _registry()
    assert _call(registry, first) == repr(first)
    assert _call(registry, second) == repr(second)
    assert len(seen) == 2
    assert registry.cache_hits == 0


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (1, 1),
        ("x", "x"),
        (None, None),
        (1.5, 1.5),
        ({"a": 1, "b": [1, {"c": "d"}]}, {"b": [1, {"c": "d"}], "a": 1}),
    ],
    ids=repr,
)
def test_an_identical_call_is_still_served_from_the_cache(first, second):
    registry, seen = _registry()
    _call(registry, first)
    _call(registry, second)
    assert len(seen) == 1
    assert registry.cache_hits == 1
