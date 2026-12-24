"""What a graph agent shows of a tool result, and how it is cut.

The reference is ``ToolResult.summary`` (``str`` of the result, cut at ``MAX_OBSERVATION_LENGTH``) for
the trace entry and ``smart_truncate`` of the whole entry for ``observations``, which is what
``agents.recording.record_tool_step`` writes for the agents that run their own tools.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.agents import Agent, ToolDefinition, ToolRegistry
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolCall, ToolResult, smart_truncate
from tests.pattern_runs import ScriptedModel

_LIMIT = 2000
_MARK = "| Result: "


class _Plain:
    """A result JSON cannot hold, with a stable text."""

    def __repr__(self) -> str:
        return "<Plain NEEDLE " + "z" * 9000 + ">"


class _Broken:
    def __str__(self) -> str:
        raise RuntimeError("no text")

    __repr__ = __str__


_SHAPES: dict[str, Any] = {
    "dict_small": {"rows": "NEEDLE", "n": 1},
    "dict_3000": {"rows": "NEEDLE" + "y" * 3000},
    "dict_9000": {"rows": "NEEDLE" + "y" * 9000},
    "list_9000": ["NEEDLE" + "y" * 9000],
    "text_small": "NEEDLE",
    "text_empty": "",
    "text_1950": "NEEDLE" + "y" * 1944,
    "text_9000": "NEEDLE" + "y" * 9000,
    "lines_9000": "\n".join(f"line {i} NEEDLE" for i in range(600)),
    "none": None,
    "int": 7,
    "int_huge": 10**1500,
    "float": 5.0,
    "bool": True,
    "object": _Plain(),
}


def _registry(
    fn: Any, *, flagged: bool = False, cls: type[ToolRegistry] = ToolRegistry
) -> ToolRegistry:
    registry = cls()
    registry.register(
        ToolDefinition(
            name="search",
            description="Tool search {x}",
            execute_fn=fn,
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=flagged,
        )
    )
    return registry


def _returning(value: Any) -> Any:
    def search(x: str) -> Any:
        return value

    return search


def _config(**extra: Any) -> dict[str, Any]:
    return {"model": "mock-model", "max_iterations": 5, **extra}


def _run(
    pattern: str, registry: ToolRegistry, *, model: Any = None, **kwargs: Any
) -> Any:
    model = model or ScriptedModel()
    config = kwargs.pop("config", None) or _config()
    return Agent(pattern, registry, **config, llm_interface=model, **kwargs).run("t")


def _expected(value: Any) -> str:
    """The text a successful call is shown as."""
    return ToolResult(tool_name="search", success=True, result=value).observation


def _check(result: Any, value: Any) -> None:
    text = _expected(value)
    entry = result.outputs["agent_trace"][0]
    # a machine-size int stays a number; its text is the same
    assert entry["observation"] == (7 if value == 7 else text)
    observation = result.outputs["observations"][0]
    head = observation.split(_MARK)[0] if _MARK in observation else None
    assert head is not None, observation[:200]
    assert observation == smart_truncate(head + _MARK + text, _LIMIT)
    assert len(observation) <= _LIMIT
    assert "not returned>" not in observation


class TestWhatTheViewKeeps:
    def test_an_approved_call_shows_a_large_result_and_asks_once(self):
        asked: list[tuple[str, dict[str, Any]]] = []
        ran: list[str] = []

        def search(x: str) -> dict[str, str]:
            ran.append(x)
            return _SHAPES["dict_9000"]

        def approve(request: Any) -> bool:
            asked.append((request.tool_name, dict(request.parameters)))
            return True

        result = _run(
            "react",
            _registry(search, flagged=True),
            hitl=HumanInTheLoop(approval_callback=approve),
        )
        assert asked == [("search", {"x": "1"})]
        assert ran == ["1"]
        _check(result, _SHAPES["dict_9000"])

    def test_the_callers_registry_is_not_changed(self):
        registry = _registry(_returning(_SHAPES["dict_9000"]))
        definition = registry.get("search")
        _run("react", registry)
        assert registry.get("search") is definition
        raw = registry.execute(ToolCall(tool_name="search", parameters={"x": "1"}))
        assert raw.result == _SHAPES["dict_9000"]


def test_a_result_with_no_text_runs_once_and_says_so():
    ran: list[str] = []

    def search(x: str) -> Any:
        ran.append(x)
        return _Broken()

    agent = Agent(
        "react", _registry(search), llm_interface=ScriptedModel(), **_config()
    )
    (entry,) = agent.run("do it").outputs["agent_trace"]
    assert ran == ["1"]
    assert entry["tool_status"] == "success"
    assert "could not be shown" in entry["observation"]
