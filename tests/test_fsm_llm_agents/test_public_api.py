"""Step 24 (API-01 / API-03 / PAT-13): the public agents entry points.

``create_agent`` takes the pattern first, ``AgentConfig`` rejects unknown
fields and carries ``instructions``, and the default model honours
``LLM_MODEL``.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path
from typing import ClassVar
from unittest import mock

import pytest
from pydantic import ValidationError

from fsm_llm import ModelNotConfiguredError
from fsm_llm.agents import Agent, AgentError, ToolRegistry, create_agent
from fsm_llm.agents import agent as agent_module
from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.outcome import _with_instructions
from fsm_llm.testing import PromptGroundedLLM


def _search(query: str) -> str:
    """Search the web."""
    return "results"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_search, name="search", description="Search")
    return registry


class TestCreateAgentPatternFirst:
    def test_positional_pattern_builds_that_pattern(self):
        agent = create_agent("debate")

        assert type(agent) is Agent and agent.envelope.id == "debate"

    def test_positional_pattern_and_tools(self):
        agent = create_agent("react", [_search])

        assert type(agent) is Agent and agent.envelope.id == "react"
        assert agent.tools.list_tools()[0].name == "_search"

    @pytest.mark.parametrize(
        ("name", "pattern"),
        [("debate ", "debate"), (" React", "react"), ("DEBATE", "debate")],
    )
    def test_pattern_names_are_stripped_and_lowercased(self, name, pattern):
        # Fix 24.1 (review api #4): "debate " and " React" name a pattern.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            agent = (
                create_agent(name, [_search])
                if pattern == "react"
                else (create_agent(name))
            )

        assert type(agent) is Agent and agent.envelope.id == pattern
        assert agent.config.instructions is None

    @pytest.mark.parametrize("name", ["debat", "Reactt", "x" * 32])
    def test_short_unknown_name_raises_listing_patterns(self, name):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(ValueError, match=r"Available:.*'debate'"):
                create_agent(name)

    def test_instructions_keyword_sets_instructions(self):
        agent = create_agent("debate", instructions="Be terse.")

        assert agent.config.instructions == "Be terse."

    @pytest.mark.parametrize("removed", ["config", "system_prompt"])
    def test_the_removed_keywords_are_refused_by_name(self, removed):
        """Plan f2de25c6 step 5.1: ``create_agent`` has no ``config=`` and no ``system_prompt=``; the
        settings are the keywords of ``Agent``. Red on the parent: both were accepted."""
        with pytest.raises(TypeError, match=removed):
            create_agent("debate", **{removed: "x"})

    def test_a_pattern_without_tools_refuses_them(self):
        with pytest.raises(TypeError, match="does not take tools"):
            create_agent("debate", [_search])

    def test_an_empty_tool_list_is_no_tools_for_a_pattern_without_tools(self):
        assert type(create_agent("debate", [])) is Agent

    def test_a_model_keyword_is_the_agents_setting(self):
        """``model`` is a setting of ``Agent``: it builds the interface when none is given."""
        assert create_agent("debate", model="mock/m").config.model == "mock/m"

    def test_instructions_on_the_swarm_is_refused(self):
        """A swarm has no prompts of its own: its members hold their instructions."""
        with pytest.raises(TypeError, match="instructions"):
            create_agent(
                "swarm", agents={"a": object()}, entry_agent="a", instructions="x"
            )

    def test_native_fc_takes_instructions_as_system_policy(self):
        agent = create_agent("native_fc", [_search], instructions="Rule 1.")

        assert type(agent) is Agent and agent.envelope.id == "native_fc"
        assert agent.system_policy == "Rule 1."


class TestNativeFcPolicyPrecedence:
    def test_explicit_system_policy_wins(self):
        agent = Agent(
            "native_fc",
            _registry(),
            instructions="from config",
            system_policy="explicit",
        )

        assert agent.system_policy == "explicit"

    def test_no_policy_and_no_instructions_leaves_policy_unset(self):
        agent = Agent("native_fc", _registry())

        assert agent.system_policy is None


class TestAgentSettingsStrict:
    def test_unknown_setting_raises(self):
        with pytest.raises(TypeError, match="bogus"):
            Agent("react", _registry(), model="m", bogus=1)

    def test_meta_builder_config_is_strict_too(self):
        with pytest.raises(ValidationError, match="bogus"):
            MetaBuilderConfig(bogus=1)
        assert MetaBuilderConfig(max_turns=3).max_turns == 3

    def test_instructions_are_length_capped(self):
        with pytest.raises(ValueError, match="instructions"):
            Agent("react", _registry(), model="m", instructions="x" * 2001)


class TestModelResolution:
    def test_llm_model_env_is_the_default(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "foo")

        assert Agent("react", _registry()).config.model == "foo"
        assert MetaBuilderConfig().model == "foo"

    def test_explicit_model_wins_over_env(self, monkeypatch):
        monkeypatch.setenv("LLM_MODEL", "foo")

        assert Agent("react", _registry(), model="bar").config.model == "bar"

    @pytest.mark.parametrize("value", [None, "", "   "])
    def test_unset_or_blank_env_raises_the_core_error(self, monkeypatch, value):
        if value is None:
            monkeypatch.delenv("LLM_MODEL", raising=False)
        else:
            monkeypatch.setenv("LLM_MODEL", value)

        with pytest.raises(ModelNotConfiguredError):
            Agent("react", _registry())


class TestPromptSlotOverflow:
    """Fix 24.1 (review api #1): instructions plus a tool catalogue that
    overflow core's instruction limit fail with an actionable AgentError, not
    core's bare FSM-load ValueError."""

    @staticmethod
    def _big_registry(count: int) -> ToolRegistry:
        registry = ToolRegistry()
        for i in range(count):
            registry.register_function(
                _search,
                name=f"tool_{i}",
                description=f"Searches the knowledge base for topic {i}. " * 6,
            )
        return registry

    def test_overflow_raises_agent_error_naming_the_budget(self):
        agent = Agent(
            "react",
            self._big_registry(8),
            instructions="Be careful. " * 100,
            llm_interface=PromptGroundedLLM(),
        )

        with pytest.raises(AgentError) as info:
            agent.run("hello")

        message = str(info.value)
        assert "instructions (1199 characters)" in message
        assert "(8 tools)" in message
        assert "5000-character" in message
        assert "states.think" in message
        assert isinstance(info.value.__cause__, ValueError)

    def test_other_load_errors_are_not_rewritten(self):
        agent = Agent("react", _registry(), llm_interface=None)

        with (
            mock.patch.object(
                agent_module, "graph_definition", return_value={"name": "x"}
            ),
            pytest.raises(ValueError, match="Invalid FSM definition"),
        ):
            agent.run("t")


class TestWithInstructions:
    _FSM: ClassVar[dict] = {
        "persona": "p",
        "states": {
            "think": {
                "extraction_instructions": "",
                "response_instructions": "",
                "field_extractions": [
                    {"field_name": "a", "extraction_instructions": "get a"}
                ],
            },
            "conclude": {"response_instructions": "answer"},
        },
    }

    def test_none_or_blank_returns_the_same_dict(self):
        assert _with_instructions(self._FSM, None) is self._FSM
        assert _with_instructions(self._FSM, "  ") is self._FSM

    def test_fills_only_non_empty_slots_and_copies(self):
        out = _with_instructions(self._FSM, "RULE")
        think = out["states"]["think"]

        assert think["extraction_instructions"] == ""
        assert think["response_instructions"] == ""
        assert think["field_extractions"][0]["extraction_instructions"] == (
            "Agent instructions: RULE\n\nget a"
        )
        assert out["states"]["conclude"]["response_instructions"].startswith(
            "Agent instructions: RULE"
        )
        assert out["persona"] == "p"
        assert (
            self._FSM["states"]["think"]["field_extractions"][0][
                "extraction_instructions"
            ]
            == "get a"
        )


class TestStaticAll:
    """Step 25 (API-05): ``fsm_llm.agents.__all__`` is one static list."""

    _INIT = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "fsm_llm"
        / "agents"
        / "__init__.py"
    )

    def _all_bindings(self) -> list[ast.stmt]:
        tree = ast.parse(self._INIT.read_text(encoding="utf-8"))
        bindings: list[ast.stmt] = []
        for node in ast.walk(tree):
            targets: list[ast.expr] = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            if any(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
                bindings.append(node)
        return bindings

    def test_all_is_a_single_list_of_string_literals(self):
        bindings = self._all_bindings()
        assert len(bindings) == 1
        (binding,) = bindings
        assert isinstance(binding, ast.Assign)
        assert isinstance(binding.value, ast.List)
        assert all(
            isinstance(elt, ast.Constant) and isinstance(elt.value, str)
            for elt in binding.value.elts
        )

    def test_all_names_resolve_once(self):
        import fsm_llm.agents as agents

        assert len(agents.__all__) == len(set(agents.__all__))
        for name in agents.__all__:
            assert hasattr(agents, name), name

    def test_reasoning_react_and_stop_reason_exported(self):
        import fsm_llm.agents as agents
        from fsm_llm.agents.constants import StopReason

        assert (
            "ReasoningReactAgent" not in agents.__all__
        )  # `create_agent("reasoning_react")` builds it
        assert agents.StopReason is StopReason
        assert "StopReason" in agents.__all__
        agent = create_agent("reasoning_react", [_search])
        assert type(agent) is Agent and agent._agent_type == "reasoning_react"


class TestCoreOwnsTypedFieldsAndKeyClearing:
    """Step 21 of plan 944e2692: the typed field builder and the key-clearing
    handler live in core; agents import them and keep no copy or alias."""

    @pytest.mark.parametrize(
        "name",
        ["_typed_field_extraction", "_EXTRACTION_ENVELOPE_KEYS", "TypedFieldType"],
    )
    def test_agents_definitions_are_gone(self, name):
        import fsm_llm.agents as agents
        import fsm_llm.agents.fsm_definitions as fsm_definitions

        assert not hasattr(fsm_definitions, name)
        assert not hasattr(agents, name)

    def test_core_names_exported(self):
        import fsm_llm
        from fsm_llm import handlers
        from fsm_llm.core import definitions

        assert fsm_llm.typed_field_extraction is definitions.typed_field_extraction
        assert fsm_llm.clear_keys_on_entry is handlers.clear_keys_on_entry
        assert {"typed_field_extraction", "clear_keys_on_entry"} <= set(fsm_llm.__all__)

    def test_agents_build_with_the_core_builder(self):
        import fsm_llm
        import fsm_llm.agents as agents
        from fsm_llm.agents.fsm_definitions import _loop

        # the typed-field helper `_field` lives in `_loop`, the one module that
        # builds typed fields; it holds the core builder, not a copy
        assert _loop.typed_field_extraction is fsm_llm.typed_field_extraction
        assert "typed_field_extraction" not in agents.__all__
        assert "clear_keys_on_entry" not in agents.__all__

    def test_no_agents_module_defines_a_key_clearing_copy(self):
        # the meta-builder builds its plain clear with core clear_keys_delta (D-051); no agents
        # module re-implements it. Its two clears live in ``meta_builder/handlers.py``.
        src = Path(__file__).resolve().parents[2] / "src" / "fsm_llm" / "agents"
        for path in ("meta_builder/handlers.py",):
            assert "clear_keys_delta(" in (src / path).read_text(encoding="utf-8"), path


class TestInertParametersRemoved:
    """F-XC-01 / F-AI-06 (D-012): ``SwarmAgent(**api_kwargs)`` was accepted and ignored."""

    @staticmethod
    def _agent():
        from types import SimpleNamespace

        return SimpleNamespace(name="a")

    @pytest.mark.parametrize(
        "kwargs", [{"bogus": 1}, {"llm_interface": object()}, {"seed": 3}]
    )
    def test_swarm_agent_refuses_unknown_and_api_kwargs(self, kwargs):
        from fsm_llm.agents.swarm import SwarmAgent

        with pytest.raises(TypeError, match=next(iter(kwargs))):
            SwarmAgent({"a": self._agent()}, "a", **kwargs)

    def test_swarm_agent_documented_parameters_still_work(self):
        from fsm_llm.agents.swarm import SwarmAgent

        swarm = SwarmAgent({"a": self._agent()}, "a", 3, None, timeout_seconds=2.0)

        assert swarm.entry_agent == "a"

    def test_create_agent_swarm_with_api_kwargs_raises(self):
        with pytest.raises(TypeError, match="llm_interface"):
            create_agent(
                "swarm",
                agents={"a": self._agent()},
                entry_agent="a",
                llm_interface=object(),
            )


class TestPhase2Exports:
    """Test that all Phase 2 classes are exported correctly."""

    def test_agents_exports(self):
        """All Phase 2 agent classes are importable from fsm_llm.agents."""
        import fsm_llm.agents as m

        assert hasattr(m, "SwarmAgent")
        assert not hasattr(m, "AgentGraph")
        assert not hasattr(m, "AgentGraphBuilder")
        assert hasattr(m, "MCPToolProvider")
        for removed in ("SOPDefinition", "SOPRegistry", "load_builtin_sops"):
            assert not hasattr(
                m, removed
            )  # plan a555dcfe step 22 (D-033): presets by id
        assert hasattr(m, "SemanticToolRegistry")
        assert hasattr(m, "AgentServer")
        assert hasattr(m, "RemoteAgentTool")

    def test_workflows_exports(self):
        """DependencyResolver is importable from fsm_llm.workflows."""
        from fsm_llm.workflows import DependencyResolver

        assert DependencyResolver is not None

    def test_monitor_exports(self):
        """OTELExporter is importable from fsm_llm.monitor."""
        from fsm_llm.monitor import OTELExporter

        assert OTELExporter is not None

    def test_swarm_in_create_agent_patterns(self):
        """SwarmAgent is available via create_agent pattern list."""
        from fsm_llm.agents import create_agent

        with pytest.raises(TypeError):
            # SwarmAgent needs 'agents' kwarg, so this will fail,
            # but it proves the pattern is recognized
            create_agent(pattern="swarm")


class TestTheOldAgentStackIsGone:
    """Plan f2de25c6 step 7.2 (D-046): the base class, its config, result and trace models and the helpers of
    the stack are gone, not aliased; the survivors live where the agents read them. Red on the parent: every
    row below passed the other way round there."""

    @pytest.mark.parametrize(
        "name", ["BaseAgent", "AgentConfig", "AgentResult", "AgentTrace", "AgentStep"]
    )
    def test_a_removed_name_is_not_exported(self, name):
        import fsm_llm.agents as agents

        assert not hasattr(agents, name)
        assert name not in agents.__all__

    @pytest.mark.parametrize("name", ["config_with", "default_agent_config"])
    def test_a_removed_helper_is_not_in_definitions(self, name):
        from fsm_llm.agents import definitions

        assert not hasattr(definitions, name)

    @pytest.mark.parametrize(
        "module", ["fsm_llm.agents.base", "fsm_llm.agents.base.runs"]
    )
    def test_the_base_package_does_not_import(self, module):
        import importlib

        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(module)

    def test_the_settings_record_is_private(self):
        import fsm_llm.agents as agents
        from fsm_llm.agents.settings import AgentSettings

        assert "AgentSettings" not in agents.__all__
        agent = Agent("react", _registry(), model="mock/model", max_iterations=7)
        assert type(agent.config) is AgentSettings and agent.config.max_iterations == 7
        updated = agent.config.updated(timeout_seconds=5)
        assert updated.timeout_seconds == 5 and agent.config.timeout_seconds != 5
        with pytest.raises(ValidationError):
            agent.config.updated(max_iterations=True)

    def test_the_refusals_name_no_removed_class(self):
        from fsm_llm.agents.outcome import adopt_context, reject_misplaced_kwargs
        from fsm_llm.engine.context import RunContext

        with pytest.raises(TypeError, match="MetaBuilderConfig") as raised:
            reject_misplaced_kwargs("MetaBuilderAgent", {"model": "m"})
        assert "AgentConfig" not in str(raised.value)
        with pytest.raises(ValueError, match="set max_iterations") as raised:
            adopt_context(
                Agent("react", _registry(), model="mock/model"),
                RunContext(max_steps=3),
                {},
            )
        assert "AgentConfig" not in str(raised.value)
