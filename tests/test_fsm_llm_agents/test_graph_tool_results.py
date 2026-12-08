"""What a graph agent shows of a tool result: the handler path's text, cut the same way.

The reference is ``ToolResult.summary`` (``str`` of the result, cut at ``MAX_OBSERVATION_LENGTH``) for
the trace entry and ``smart_truncate`` of the whole entry for ``observations``, which is what
``agents.handlers.recording.record_tool_step`` writes. The handler react (``HandlerReactAgent``) runs
beside the graph, so the rows are differential.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import RoleCatalog
from fsm_llm.agents import (
    AgentConfig,
    ReactAgent,
    ReflexionAgent,
    ToolDefinition,
    ToolRegistry,
)
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_files import load_envelope
from fsm_llm.agents.semantic_memory import SemanticMemoryStore
from fsm_llm.agents.tool_registries import CachingToolRegistry
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import hash_embed
from fsm_llm.tools import ToolCall, ToolResult, smart_truncate
from tests.handler_react import HandlerReactAgent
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


def _config(**extra: Any) -> AgentConfig:
    return AgentConfig(**{"model": "mock-model", "max_iterations": 5, **extra})


def _run(cls: Any, registry: ToolRegistry, *, model: Any = None, **kwargs: Any) -> Any:
    model = model or ScriptedModel()
    config = kwargs.pop("config", None) or _config()
    return cls(registry, config=config, llm_interface=model, **kwargs).run("t")


def _expected(value: Any) -> str:
    """The text the handler path shows for a successful call."""
    return ToolResult(tool_name="search", success=True, result=value).observation


def _check(result: Any, value: Any) -> None:
    text = _expected(value)
    entry = result.final_context["agent_trace"][0]
    # a machine-size int stays a number; its text is the same
    assert entry["observation"] == (7 if value == 7 else text)
    observation = result.final_context["observations"][0]
    head = observation.split(_MARK)[0] if _MARK in observation else None
    assert head is not None, observation[:200]
    assert observation == smart_truncate(head + _MARK + text, _LIMIT)
    assert len(observation) <= _LIMIT
    assert "not returned>" not in observation


@pytest.mark.parametrize("shape", sorted(_SHAPES))
class TestTheResultTextOfAGraph:
    def test_react_shows_what_the_handler_react_shows(self, shape):
        value = _SHAPES[shape]
        old = _run(HandlerReactAgent, _registry(_returning(value)))
        new = _run(ReactAgent, _registry(_returning(value)))
        assert new.status == old.status
        assert (
            str(new.final_context["agent_trace"][0]["observation"])
            == (old.final_context["agent_trace"][0]["observation"])
        )
        old_result = old.final_context["observations"][0].split(_MARK, 1)[1]
        new_result = new.final_context["observations"][0].split(_MARK, 1)[1]
        if len(old.final_context["observations"][0]) < _LIMIT - 100:
            assert new_result == old_result
        else:  # both cut at the same limit; the input text before them differs
            assert new_result[:200] == old_result[:200]
            assert new_result[-200:] == old_result[-200:]
        _check(new, value)

    def test_reflexion_shows_the_same_text(self, shape):
        value = _SHAPES[shape]
        _check(_run(ReflexionAgent, _registry(_returning(value))), value)


@pytest.mark.parametrize(
    "preset",
    ["code-review", "summarize", "data-extraction", "verified_react", "auto_memory"],
)
def test_a_preset_shows_a_large_dict_cut(preset):
    value = _SHAPES["dict_9000"]
    kwargs: dict[str, Any] = {}
    if preset == "auto_memory":
        memory = SemanticMemoryStore(embed_fn=hash_embed)
        kwargs["callables"] = {"memory": memory}
    agent = PatternAgent(
        load_envelope(preset),
        _registry(_returning(value)),
        llm_interface=ScriptedModel(),
        **kwargs,
    )
    _check(agent.run("t"), value)


def test_the_verifier_reads_the_text_not_the_raw_value():
    seen: list[Any] = []

    def verify(answer: str, context: dict[str, Any]) -> bool:
        seen.append(context["agent_trace"][0]["observation"])
        return True

    value = _SHAPES["dict_9000"]
    PatternAgent(
        load_envelope("verified_react"),
        _registry(_returning(value)),
        config=_config(verification_fn=verify),
        llm_interface=ScriptedModel(),
    ).run("t")
    assert seen == [_expected(value)]


@pytest.mark.parametrize("value", ["NEEDLE" + "y" * 5000, {"rows": "y" * 5000}])
@pytest.mark.parametrize("calls", [3, 5, 6])
def test_several_long_results_fit_as_on_the_handler_path(value, calls):
    for cls in (HandlerReactAgent, ReactAgent):
        result = _run(
            cls,
            _registry(_returning(value)),
            model=ScriptedModel(terminate_at=None),
            config=_config(max_iterations=calls + 1),
        )
        assert len(result.trace.tool_calls) == calls


@pytest.mark.parametrize("size, calls", [(250, 40), (100, 60), (960, 12)])
def test_a_long_run_fits_where_the_handler_react_fits(size, calls):
    seen = {}
    for cls in (HandlerReactAgent, ReactAgent):
        result = _run(
            cls,
            _registry(_returning("y" * size)),
            model=ScriptedModel(terminate_at=None),
            config=_config(max_iterations=calls + 1),
        )
        assert len(result.trace.tool_calls) == calls
        seen[cls] = len(result.final_context["observations"])
    assert seen[ReactAgent] == seen[HandlerReactAgent] == min(calls, 20)


def test_a_long_result_is_not_shown_twice():
    result = _run(ReactAgent, _registry(_returning("y" * 900)))
    assert "value" not in result.final_context["call_result"]
    assert "y" * 900 in result.final_context["observations"][0]


def test_a_short_result_stays_in_the_record():
    result = _run(ReactAgent, _registry(_returning("NEEDLE")))
    assert result.final_context["call_result"]["value"] == "NEEDLE"


def test_every_long_observation_of_a_run_is_cut():
    result = _run(
        ReactAgent,
        _registry(_returning("y" * 5000)),
        model=ScriptedModel(terminate_at=None),
        config=_config(max_iterations=4),
    )
    observations = result.final_context["observations"]
    assert len(observations) == 3
    assert all(len(o) <= _LIMIT for o in observations)


def test_a_stream_shows_the_same_text():
    value = _SHAPES["dict_9000"]
    model = ScriptedModel()
    agent = ReactAgent(
        _registry(_returning(value)), config=_config(), llm_interface=model
    )
    list(agent.run_stream("t"))
    reply = [r for call, r in model.log if call == "generate_response"][-1]
    assert "not returned>" not in reply["system_prompt"]
    assert "NEEDLE" in reply["system_prompt"]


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
            ReactAgent,
            _registry(search, flagged=True),
            hitl=HumanInTheLoop(approval_callback=approve),
        )
        assert asked == [("search", {"x": "1"})]
        assert ran == ["1"]
        _check(result, _SHAPES["dict_9000"])

    def test_the_callers_registry_is_not_changed(self):
        registry = _registry(_returning(_SHAPES["dict_9000"]))
        definition = registry.get("search")
        _run(ReactAgent, registry)
        assert registry.get("search") is definition
        raw = registry.execute(ToolCall(tool_name="search", parameters={"x": "1"}))
        assert raw.result == _SHAPES["dict_9000"]

    def test_a_cache_keeps_the_raw_value(self):
        registry = _registry(_returning(_SHAPES["dict_9000"]), cls=CachingToolRegistry)
        _run(ReactAgent, registry)
        call = ToolCall(tool_name="search", parameters={"x": "1"})
        assert registry.execute(call).result == _SHAPES["dict_9000"]
        assert registry.cache_hits == 1

    def test_a_tool_replaced_mid_run_is_the_one_that_runs_next(self):
        registry = ToolRegistry()

        def second(x: str) -> str:
            return "second"

        def first(x: str) -> str:
            registry.register_function(
                second,
                name="search",
                description="Tool search {x}",
                parameter_schema={"properties": {"x": {"type": "string"}}},
                replace=True,
            )
            return "first"

        registry.register_function(
            first,
            name="search",
            description="Tool search {x}",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        result = _run(
            ReactAgent,
            registry,
            model=ScriptedModel(terminate_at=None),
            config=_config(max_iterations=3),
        )
        assert [e["observation"] for e in result.final_context["agent_trace"]] == [
            "first",
            "second",
        ]

    def test_a_catalog_holding_the_agents_own_tools_still_runs(self):
        registry = _registry(_returning(_SHAPES["dict_9000"]))
        catalog = RoleCatalog(tools=registry)
        result = _run(ReactAgent, registry, roles=catalog)
        _check(result, _SHAPES["dict_9000"])
        assert catalog.tools is registry

    def test_a_result_with_no_text_runs_once_and_says_so(self):
        ran: list[str] = []

        def search(x: str) -> Any:
            ran.append(x)
            return _Broken()

        result = _run(ReactAgent, _registry(search))
        assert ran == ["1"]
        entry = result.final_context["agent_trace"][0]
        assert entry["tool_status"] == "success"
        assert "could not be shown" in entry["observation"]
