"""What a graph agent shows of a tool result, and how it is cut.

The reference is ``ToolResult.summary`` (``str`` of the result, cut at ``MAX_OBSERVATION_LENGTH``) for
the trace entry and ``smart_truncate`` of the whole entry for ``observations``, which is what
``agents.recording.record_tool_step`` writes for the agents that run their own tools.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import RoleCatalog
from fsm_llm.agents import Agent, ToolDefinition, ToolRegistry
from fsm_llm.agents.pattern_files import load_envelope
from fsm_llm.agents.semantic_memory import SemanticMemoryStore
from fsm_llm.agents.tool_registries import CachingToolRegistry
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import hash_embed
from fsm_llm.tools import ToolCall, ToolResult, smart_truncate
from tests.agent_reads import tool_calls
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


@pytest.mark.parametrize("shape", sorted(_SHAPES))
class TestTheResultTextOfAGraph:
    def test_react_shows_the_reference_text(self, shape):
        value = _SHAPES[shape]
        result = _run("react", _registry(_returning(value)))
        assert result.success
        _check(result, value)

    def test_reflexion_shows_the_same_text(self, shape):
        value = _SHAPES[shape]
        _check(_run("reflexion", _registry(_returning(value))), value)


def test_a_preset_shows_a_large_dict_cut(subtests):
    for preset in [
        "code-review",
        "summarize",
        "data-extraction",
        "verified_react",
        "auto_memory",
    ]:
        with subtests.test(preset=preset):
            value = _SHAPES["dict_9000"]
            kwargs: dict[str, Any] = {}
            if preset == "auto_memory":
                memory = SemanticMemoryStore(embed_fn=hash_embed)
                kwargs["memory"] = memory
            agent = Agent(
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
    Agent(
        load_envelope("verified_react"),
        _registry(_returning(value)),
        **_config(verification_fn=verify),
        llm_interface=ScriptedModel(),
    ).run("t")
    assert seen == [_expected(value)]


def test_several_long_results_fit(subtests):
    for value in ["NEEDLE" + "y" * 5000, {"rows": "y" * 5000}]:
        for calls in [3, 5, 6]:
            with subtests.test(value=value, calls=calls):
                result = _run(
                    "react",
                    _registry(_returning(value)),
                    model=ScriptedModel(terminate_at=None),
                    config=_config(max_iterations=calls + 1),
                )
                assert len(tool_calls(result)) == calls


def test_a_long_run_fits_and_keeps_the_last_observations(subtests):
    for size, calls in [(250, 40), (100, 60), (960, 12)]:
        with subtests.test(size=size, calls=calls):
            result = _run(
                "react",
                _registry(_returning("y" * size)),
                model=ScriptedModel(terminate_at=None),
                config=_config(max_iterations=calls + 1),
            )
            assert len(tool_calls(result)) == calls
            assert len(result.outputs["observations"]) == min(calls, 20)


def test_a_long_result_is_not_shown_twice():
    result = _run("react", _registry(_returning("y" * 900)))
    assert "value" not in result.outputs["call_result"]
    assert "y" * 900 in result.outputs["observations"][0]


def test_a_short_result_stays_in_the_record():
    result = _run("react", _registry(_returning("NEEDLE")))
    assert result.outputs["call_result"]["value"] == "NEEDLE"


def test_every_long_observation_of_a_run_is_cut():
    result = _run(
        "react",
        _registry(_returning("y" * 5000)),
        model=ScriptedModel(terminate_at=None),
        config=_config(max_iterations=4),
    )
    observations = result.outputs["observations"]
    assert len(observations) == 3
    assert all(len(o) <= _LIMIT for o in observations)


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

    def test_a_cache_keeps_the_raw_value(self):
        registry = _registry(_returning(_SHAPES["dict_9000"]), cls=CachingToolRegistry)
        _run("react", registry)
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
            "react",
            registry,
            model=ScriptedModel(terminate_at=None),
            config=_config(max_iterations=3),
        )
        assert [e["observation"] for e in result.outputs["agent_trace"]] == [
            "first",
            "second",
        ]

    def test_a_catalog_holding_the_agents_own_tools_still_runs(self):
        registry = _registry(_returning(_SHAPES["dict_9000"]))
        catalog = RoleCatalog(tools=registry)
        result = _run("react", registry, roles=catalog)
        _check(result, _SHAPES["dict_9000"])
        assert catalog.tools is registry

    def test_a_result_with_no_text_runs_once_and_says_so(self):
        ran: list[str] = []

        def search(x: str) -> Any:
            ran.append(x)
            return _Broken()

        result = _run("react", _registry(search))
        assert ran == ["1"]
        entry = result.outputs["agent_trace"][0]
        assert entry["tool_status"] == "success"
        assert "could not be shown" in entry["observation"]
