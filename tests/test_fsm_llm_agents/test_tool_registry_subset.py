"""``ToolRegistry.subset(names)`` and the wrapper policy of each registry class (plan 32019baf,
step 14).

A role narrows the tools of its host's registry to a named list; the narrowed registry must be
the same KIND of registry (a retrying registry stays retrying, a caching one starts a fresh
cache, a semantic one ranks the subset only), hold the very same tool definitions (so
``requires_approval`` is the original's), and leave the original untouched.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent, CachingToolRegistry, RetryingToolRegistry
from fsm_llm.agents.semantic_tools import SemanticToolRegistry
from fsm_llm.agents.tool_registries import OverlayToolRegistry
from fsm_llm.agents.tools import flagged_tool_names
from fsm_llm.core.definitions import AgentError
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import (
    ToolAnnotations,
    ToolCall,
    ToolNotFoundError,
    ToolRegistry,
)


def _call(name: str, **parameters: Any) -> ToolCall:
    return ToolCall(tool_name=name, parameters=parameters)


def _plain(
    names: tuple[str, ...] = ("alpha", "beta", "gamma", "delta"),
) -> ToolRegistry:
    registry = ToolRegistry()
    for name in names:
        registry.register_function(
            lambda **kw: "ok", name=name, description=f"the {name} tool"
        )
    return registry


class TestToolRegistrySubset:
    def test_an_unknown_name_raises_and_names_it(self):
        registry = _plain()
        with pytest.raises(ToolNotFoundError) as caught:
            registry.subset(["alpha", "nope", "also_nope"])
        assert caught.value.tool_name == "nope"
        assert "nope" in str(caught.value)

    def test_an_empty_list_gives_an_empty_registry_of_the_same_class(self):
        narrowed = _plain().subset([])
        assert type(narrowed) is ToolRegistry and len(narrowed) == 0

    def test_accepts_any_iterable_and_refuses_one_string(self):
        registry = _plain()
        assert registry.subset(iter(("beta",))).tool_names == ["beta"]
        assert registry.subset(("beta", "alpha")).tool_names == ["alpha", "beta"]
        with pytest.raises(TypeError):
            registry.subset("alpha")  # would be read as the letters a, l, p, h, a

    def test_a_call_through_the_subset_runs_the_tool_and_a_dropped_tool_is_unknown(
        self,
    ):
        registry = ToolRegistry()
        registry.register_function(
            lambda **kw: "A", name="a", description="d", parameter_schema={}
        )
        registry.register_function(
            lambda **kw: "B", name="b", description="d", parameter_schema={}
        )
        narrowed = registry.subset(["a"])
        assert narrowed.execute(_call("a")).result == "A"
        assert narrowed.execute(_call("b")).success is False

    def test_the_approval_flag_gates_through_the_subset_as_through_the_original(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda **kw: "paid",
            name="pay",
            description="d",
            parameter_schema={},
            requires_approval=True,
        )
        registry.register_function(
            lambda **kw: "ok", name="look", description="d", parameter_schema={}
        )
        narrowed = registry.subset(["pay", "look"])
        assert flagged_tool_names(narrowed) == flagged_tool_names(registry) == ["pay"]
        assert flagged_tool_names(registry.subset(["look"])) == []
        # an agent refuses a flagged tool with no approver, whichever registry holds it
        for tools in (registry, narrowed):
            with pytest.raises(AgentError):
                Agent("react", tools, model="m", llm_interface=ScriptedLLM([]))
        # and a call that an approver granted (gated=True) runs through the subset
        assert narrowed.execute(_call("pay"), gated=True).result == "paid"


def _with_failing_tool(registry: ToolRegistry, runs: list[int]) -> ToolRegistry:
    def boom(**kw: Any) -> str:
        runs.append(1)
        raise RuntimeError("down")

    registry.register_function(
        boom,
        name="boom",
        description="always fails",
        parameter_schema={},
        annotations=ToolAnnotations(idempotent=True),
    )
    registry.register_function(
        lambda **kw: "ok", name="fine", description="d", parameter_schema={}
    )
    return registry


class TestCachingToolRegistrySubset:
    def _registry(self, runs: list[int]) -> CachingToolRegistry:
        registry = CachingToolRegistry(max_entries=7)

        def counted(**kw: Any) -> str:
            runs.append(1)
            return f"run {len(runs)}"

        registry.register_function(
            counted, name="counted", description="d", parameter_schema={}
        )
        registry.register_function(
            lambda **kw: "o", name="other", description="d", parameter_schema={}
        )
        return registry


class TestRetryingToolRegistrySubset:
    def test_the_same_policy_is_carried_and_a_failing_tool_is_retried_by_it(self):
        runs: list[int] = []
        registry = _with_failing_tool(
            RetryingToolRegistry(max_retries=3, backoff_seconds=0.0), runs
        )
        narrowed = registry.subset(["boom"])
        assert type(narrowed) is RetryingToolRegistry
        assert (narrowed._max_retries, narrowed._backoff) == (3, 0.0)
        assert narrowed.execute(_call("boom")).success is False
        assert len(runs) == 4  # one try and three retries, as the original would


class _CountingEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def __call__(self, text: str) -> list[float]:
        self.texts.append(text)
        return [float(len(text)), float(ord(text[0]))]


class TestSemanticToolRegistrySubset:
    def _registry(self, embedder: _CountingEmbedder, count: int = 14) -> Any:
        registry = SemanticToolRegistry(top_k=3, embed_fn=embedder)
        for i in range(count):
            registry.register_function(
                lambda **kw: "x",
                name=f"tool_{i:02d}",
                description="d" * (i + 1),
                parameter_schema={},
            )
        return registry

    def test_settings_and_backend_are_carried_and_auto_embed_is_restored(self):
        embedder = _CountingEmbedder()
        registry = self._registry(embedder)
        narrowed = registry.subset(["tool_00", "tool_01"])
        assert narrowed._default_top_k == 3
        assert narrowed._embedding_model == registry._embedding_model
        assert narrowed._embed_texts is registry._embed_texts  # the same backend object
        assert narrowed._auto_embed is True
        before = len(embedder.texts)
        narrowed.register_function(
            lambda **kw: "x", name="newer", description="d", parameter_schema={}
        )
        assert (
            len(embedder.texts) == before + 1
        )  # auto_embed works again after the subset

    def test_an_unknown_name_raises_before_anything_is_built(self):
        embedder = _CountingEmbedder()
        registry = self._registry(embedder)
        with pytest.raises(ToolNotFoundError):
            registry.subset(["tool_00", "ghost"])


class TestReasonToolRegistrySubset:
    def _view(self) -> tuple[OverlayToolRegistry, list[int]]:
        runs: list[int] = []
        base = _with_failing_tool(RetryingToolRegistry(max_retries=2), runs)
        view = OverlayToolRegistry(base)
        view.register_function(
            lambda **kw: "reasoned", name="reason", description="d", parameter_schema={}
        )
        return view, runs

    def test_an_unknown_name_raises_and_the_original_view_is_unchanged(self):
        view, _ = self._view()
        before = view.tool_names
        with pytest.raises(ToolNotFoundError):
            view.subset(["fine", "ghost"])
        assert view.tool_names == before


class TestAnOverlayAnswersItsOwnNamesFirst:
    """Plan e2f26d0e completion fix 10.4b: a tool registered on the base AFTER the overlay holds a
    name never takes the overlay's tool's place (get, list, execute and subset)."""

    def _view(self) -> tuple[OverlayToolRegistry, ToolRegistry, list[str]]:
        ran: list[str] = []
        base = ToolRegistry()
        view = OverlayToolRegistry(base)
        view.register_function(
            lambda **kw: ran.append("own") or "own",
            name="private",
            description="own",
            parameter_schema={},
        )
        base.register_function(
            lambda **kw: ran.append("base") or "base",
            name="private",
            description="late",
            parameter_schema={},
        )
        return view, base, ran


class TestEveryRegistryClassHasARow:
    """A new registry class must say what its subset carries: the table of the docstring."""


class TestNoApprovalPathRefusal:
    """The exact refusal of the three runners that apply tools with no approval path."""

    @staticmethod
    def _flagged() -> ToolRegistry:
        registry = ToolRegistry()
        registry.register_function(
            lambda **kw: "ok", name="pay", description="pays", requires_approval=True
        )
        return registry
