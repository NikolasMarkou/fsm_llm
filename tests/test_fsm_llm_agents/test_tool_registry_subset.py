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
    def test_holds_only_the_named_tools_in_registration_order(self):
        registry = _plain()
        narrowed = registry.subset(["gamma", "alpha"])  # the order given is not used
        assert narrowed.tool_names == ["alpha", "gamma"]
        assert len(narrowed) == 2 and "beta" not in narrowed

    def test_is_a_new_registry_of_the_same_class_and_the_original_is_unchanged(self):
        registry = _plain()
        before = registry.tool_names
        narrowed = registry.subset(["alpha"])
        assert narrowed is not registry
        assert type(narrowed) is type(registry)
        assert registry.tool_names == before
        narrowed.register_function(lambda: "x", name="extra", description="d")
        assert "extra" not in registry  # a registration on the subset never reaches it

    def test_the_tool_definitions_are_the_very_same_objects(self):
        registry = ToolRegistry()
        registry.register_function(
            lambda **kw: "sent",
            name="send",
            description="d",
            requires_approval=True,
            annotations=ToolAnnotations(read_only=False, open_world=True),
            timeout_seconds=3.0,
        )
        narrowed = registry.subset(["send"])
        assert narrowed.get("send") is registry.get("send")
        assert narrowed.get("send").requires_approval is True

    def test_an_unknown_name_raises_and_names_it(self):
        registry = _plain()
        with pytest.raises(ToolNotFoundError) as caught:
            registry.subset(["alpha", "nope", "also_nope"])
        assert caught.value.tool_name == "nope"
        assert "nope" in str(caught.value)

    def test_duplicates_are_ignored(self):
        assert _plain().subset(["beta", "beta", "alpha", "beta"]).tool_names == [
            "alpha",
            "beta",
        ]

    def test_an_empty_list_gives_an_empty_registry_of_the_same_class(self):
        narrowed = _plain().subset([])
        assert type(narrowed) is ToolRegistry and len(narrowed) == 0

    def test_accepts_any_iterable_and_refuses_one_string(self):
        registry = _plain()
        assert registry.subset(iter(("beta",))).tool_names == ["beta"]
        assert registry.subset(("beta", "alpha")).tool_names == ["alpha", "beta"]
        with pytest.raises(TypeError):
            registry.subset("alpha")  # would be read as the letters a, l, p, h, a

    def test_a_subset_of_a_subset_narrows_again(self):
        twice = _plain().subset(["alpha", "beta", "gamma"]).subset(["beta", "gamma"])
        assert twice.tool_names == ["beta", "gamma"]
        with pytest.raises(ToolNotFoundError):
            _plain().subset(["alpha", "beta"]).subset(["gamma"])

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

    def test_a_tool_registered_on_the_original_later_is_not_in_the_subset(self):
        registry = _plain()
        narrowed = registry.subset(["alpha"])
        registry.register_function(lambda **kw: "x", name="late", description="d")
        assert narrowed.tool_names == ["alpha"]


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

    def test_the_subset_has_a_fresh_cache_and_the_original_cache_is_untouched(self):
        runs: list[int] = []
        registry = self._registry(runs)
        registry.execute(_call("counted"))
        registry.execute(_call("counted"))
        assert (len(runs), registry.cache_hits) == (1, 1)

        narrowed = registry.subset(["counted"])
        assert type(narrowed) is CachingToolRegistry
        assert (narrowed.cache_hits, narrowed.cache_misses) == (0, 0)
        assert narrowed._cache == {}
        # a result the whole registry cached is not replayed through the subset
        assert narrowed.execute(_call("counted")).result == "run 2"
        assert len(runs) == 2
        # and the subset caches by itself, apart from the original
        assert narrowed.execute(_call("counted")).result == "run 2"
        assert (narrowed.cache_hits, len(runs)) == (1, 2)
        assert registry.cache_hits == 1
        assert registry.execute(_call("counted")).result == "run 1"

    def test_the_cap_is_carried(self):
        narrowed = self._registry([]).subset(["counted"])
        assert narrowed._max_entries == 7
        assert narrowed._cache is not self._registry([])._cache

    def test_the_subset_never_shares_a_cache_object_with_the_original(self):
        registry = self._registry([])
        narrowed = registry.subset(["counted", "other"])
        assert narrowed._cache is not registry._cache
        assert narrowed._cache_lock is not registry._cache_lock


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

    def test_a_backoff_is_carried_too(self):
        registry = RetryingToolRegistry(max_retries=1, backoff_seconds=0.25)
        narrowed = registry.subset([])
        assert (narrowed._max_retries, narrowed._backoff) == (1, 0.25)

    def test_a_gated_or_flagged_tool_is_still_never_retried(self):
        runs: list[int] = []
        registry = RetryingToolRegistry(max_retries=3)

        def pay(**kw: Any) -> str:
            runs.append(1)
            raise RuntimeError("down")

        registry.register_function(
            pay,
            name="pay",
            description="d",
            parameter_schema={},
            requires_approval=True,
            annotations=ToolAnnotations(idempotent=True),
        )
        narrowed = registry.subset(["pay"])
        narrowed.execute(_call("pay"), gated=True)
        assert runs == [1]  # one approval, one execution

    def test_zero_retries_is_a_policy_too(self):
        runs: list[int] = []
        registry = _with_failing_tool(RetryingToolRegistry(max_retries=0), runs)
        registry.subset(["boom"]).execute(_call("boom"))
        assert len(runs) == 1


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

    def test_retrieve_ranks_the_subset_only(self):
        embedder = _CountingEmbedder()
        registry = self._registry(embedder)
        keep = [
            f"tool_{i:02d}" for i in range(2, 13)
        ]  # eleven tools: past the fallback
        narrowed = registry.subset(keep)

        assert type(narrowed) is SemanticToolRegistry
        found = [tool.name for tool in narrowed.retrieve("q" * 5, top_k=4)]
        assert len(found) == 4 and set(found) <= set(keep)
        assert set(narrowed._embeddings) == set(
            keep
        )  # a narrower index, not the full one
        assert set(registry._embeddings) == {f"tool_{i:02d}" for i in range(14)}

    def test_the_vectors_are_copied_and_no_embedding_call_is_made(self):
        embedder = _CountingEmbedder()
        registry = self._registry(embedder)
        made = len(embedder.texts)
        narrowed = registry.subset([f"tool_{i:02d}" for i in range(11)])
        assert len(embedder.texts) == made  # nothing was embedded for the subset
        assert narrowed._embeddings["tool_03"] == registry._embeddings["tool_03"]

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

    def test_auto_embed_off_stays_off(self):
        registry = SemanticToolRegistry(auto_embed=False, embed_fn=_CountingEmbedder())
        registry.register_function(lambda **kw: "x", name="a", description="d")
        assert registry.subset(["a"])._auto_embed is False

    def test_a_small_subset_falls_back_to_the_subsets_tools_only(self):
        registry = self._registry(_CountingEmbedder())
        narrowed = registry.subset(["tool_00", "tool_05"])
        assert [t.name for t in narrowed.retrieve("anything")] == ["tool_00", "tool_05"]

    def test_a_tool_with_no_vector_is_embedded_lazily_by_retrieve(self):
        embedder = _CountingEmbedder()
        registry = self._registry(embedder)
        registry._embeddings.pop(
            "tool_04"
        )  # a tool whose embedding failed at register time
        keep = [f"tool_{i:02d}" for i in range(11)]
        narrowed = registry.subset(keep)
        assert "tool_04" not in narrowed._embeddings
        narrowed.retrieve("q", top_k=2)
        assert "tool_04" in narrowed._embeddings  # filled by the retrieve path, as ever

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

    def test_the_base_wrapper_policy_is_kept(self):
        view, runs = self._view()
        narrowed = view.subset(["boom", "reason"])
        assert type(narrowed) is OverlayToolRegistry
        assert type(narrowed._base) is RetryingToolRegistry
        assert narrowed._base is not view._base
        assert narrowed._base._max_retries == 2
        assert narrowed.tool_names == ["boom", "reason"]
        narrowed.execute(_call("boom"))
        assert len(runs) == 3  # the retry policy of the caller's registry still applies

    def test_the_reason_tool_is_kept_only_when_named(self):
        view, _ = self._view()
        assert view.subset(["fine"]).tool_names == ["fine"]
        assert view.subset(["reason"]).tool_names == ["reason"]
        assert view.subset([]).tool_names == []

    def test_an_unknown_name_raises_and_the_original_view_is_unchanged(self):
        view, _ = self._view()
        before = view.tool_names
        with pytest.raises(ToolNotFoundError):
            view.subset(["fine", "ghost"])
        assert view.tool_names == before

    def test_the_definitions_are_the_callers_own(self):
        view, _ = self._view()
        assert view.subset(["fine"]).get("fine") is view._base.get("fine")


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

    def test_get_list_and_execute_answer_the_own_tool(self):
        view, _, ran = self._view()
        assert view.get("private").description == "own"
        assert [t.description for t in view.list_tools()] == ["own"]
        assert view.execute(_call("private")).result == "own"
        assert ran == ["own"]

    def test_subset_keeps_the_own_tool_and_not_the_late_one(self):
        view, _, ran = self._view()
        narrowed = view.subset(["private"])
        assert [t.description for t in narrowed.list_tools()] == ["own"]
        narrowed.execute(_call("private"))
        assert ran == ["own"]


class TestEveryRegistryClassHasARow:
    """A new registry class must say what its subset carries: the table of the docstring."""

    def test_every_subclass_in_the_package_is_covered_by_a_test_class_above(self):
        covered = {
            ToolRegistry,
            CachingToolRegistry,
            RetryingToolRegistry,
            SemanticToolRegistry,
            OverlayToolRegistry,
        }
        found: set[type] = set()

        def walk(cls: type) -> None:
            for sub in cls.__subclasses__():
                if sub.__module__.startswith("fsm_llm."):
                    found.add(sub)
                walk(sub)

        walk(ToolRegistry)
        assert found <= covered, (
            f"no subset row for {sorted(c.__name__ for c in found - covered)}"
        )


class TestNoApprovalPathRefusal:
    """The exact refusal of the three runners that apply tools with no approval path."""

    @staticmethod
    def _flagged() -> ToolRegistry:
        registry = ToolRegistry()
        registry.register_function(
            lambda **kw: "ok", name="pay", description="pays", requires_approval=True
        )
        return registry

    @pytest.mark.parametrize(
        ("runner", "subject"),
        [
            ("plan_execute", "the plan executor"),
            ("rewoo", "the plan executor"),
            ("native_fc", "native function calling"),
        ],
    )
    def test_the_message_is_unchanged(self, runner: str, subject: str) -> None:
        from types import SimpleNamespace

        from fsm_llm.agents import native_fc_turns, plan_execute_steps, rewoo_plan
        from fsm_llm.agents.constants import ContextKeys

        tools = self._flagged()
        runs = {
            "plan_execute": lambda: plan_execute_steps.check_step(
                {}, SimpleNamespace(registry=tools), lambda context: {}
            ),
            "rewoo": lambda: rewoo_plan.execute_plans(
                {ContextKeys.PLAN_BLUEPRINT: [{"tool_name": "pay"}]}, tools
            ),
            "native_fc": lambda: native_fc_turns._execute(
                tools, {"name": "pay", "arguments": {}}, []
            ),
        }
        with pytest.raises(AgentError) as caught:
            runs[runner]()
        assert str(caught.value) == (
            f"{subject} has no human-in-the-loop approval, but tools ['pay'] have "
            "requires_approval=True"
        )
