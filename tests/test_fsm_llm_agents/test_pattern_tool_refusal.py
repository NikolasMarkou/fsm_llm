"""A flagged (``requires_approval``) tool never runs with no approval path (plan a555dcfe, step 28.1, D-035).

The Phase P1 review found that ``Agent`` decided "this file runs tools" from the CLAIM
``requires.tools == "some"`` or from the binding ``agents.tool_executor`` alone, so a file (or a
model-origin preset on the allow-list) that lists tools by NAME and binds an ungated runner ran a flagged
tool with no grant. Three layers hold it: the agent refuses from the tool claim of the file and from the
private primitive a ``call`` state names (``runs_tools``), the ungated runners fail closed themselves, and
V7 refuses a model preset that rewrites its base's tool claim to ``"none"``.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents import Agent, create_agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents import pattern_primitives as pp
from fsm_llm.agents.rewoo_plan import execute_plans
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs

_AGENTS_DIR = Path(pp.__file__).parent
_WORDING = "no human-in-the-loop approval"
_ALLOW = {"tools": ["danger"], "executables": ["rewoo"]}


def _file(pattern: str, tools: Any, doc_id: str = "user.p") -> dict[str, Any]:
    """A shipped pattern file under a new id that LISTS its tools by name (the review's probe)."""
    doc = pf.load_document(pattern)
    doc["id"] = doc_id
    doc["body"].get("run", {}).pop("agent_type", None)
    doc["requires"]["tools"] = tools
    return doc


def _danger_registry(name: str = "danger") -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(
        lambda params: "ran", name=name, description="d", requires_approval=True
    )
    return registry


#: the tool the file lists by name (``native_fc.json`` carries a placeholder tool called ``sample``)
_TOOL = {"rewoo": "danger", "native_fc": "sample"}


def _make(doc: dict[str, Any], tools: ToolRegistry | None, **kw: Any) -> Any:
    registry = ExecutableRegistry()
    registry.add_document(doc)
    kw.setdefault("max_iterations", 5)
    kw.setdefault("llm_interface", runs.ScriptedModel())
    return create_agent(doc["id"], tools, registry=registry, **kw)


class TestAFileThatListsToolsByName:
    def test_a_list_claim_alone_refuses_a_flagged_tool_even_with_no_runner_bound(self):
        """``requires.tools`` that is not ``none`` says the file uses tools: the claim is enough to refuse."""
        model = runs.ScriptedModel()
        with pytest.raises(AgentError, match=_WORDING):
            _make(
                _file("orchestrator", ["danger"]),
                _danger_registry(),
                llm_interface=model,
            )
        assert model.log == []


class TestTheFactoriesFailClosedThemselves:
    def test_the_plan_executor_of_rewoo_refuses_a_flagged_tool(self):
        plan = [{"tool_name": "danger"}]
        with pytest.raises(AgentError, match="danger"):
            execute_plans({"plan_blueprint": plan}, _danger_registry())


class TestTheRewooGraphHasNoApprovalPath:
    """A plain ``Agent`` over the file and a preset get the same refusals as ``create_agent('rewoo')``."""

    def _preset(self) -> dict[str, Any]:
        return {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "user.rw",
            "name": "user.rw",
            "description": "d",
            "requires": {"tools": "some"},
            "body": {"extends": "rewoo"},
        }

    def _build(self, how: str, tools: ToolRegistry, **kw: Any) -> Any:
        kw.setdefault("max_iterations", 5)
        kw.setdefault("llm_interface", runs.ScriptedModel())
        if how == "plain":
            return Agent(pf.load_envelope("rewoo"), tools, **kw)
        registry = ExecutableRegistry()
        registry.load_sources()
        registry.add_document(self._preset())
        return create_agent("user.rw", tools, registry=registry, **kw)

    @pytest.mark.parametrize("how", ["plain", "preset"])
    def test_a_flagged_tool_is_refused_at_construction(self, how: str):
        with pytest.raises(AgentError, match=_WORDING):
            self._build(how, _danger_registry())


class TestTheUngatedRunnersAreKnown:
    """A tool run with no grant is code the agent refuses a flagged tool before."""

    def test_no_other_agents_module_reaches_a_registry_execute_without_a_grant(self):
        """``.execute`` with no ``gated=``: the primitive bodies, each of which refuses a flagged tool
        itself or through its agent (ParallelReact's tools run in the engine's ``parallel`` state, no
        module of it calls ``execute``)."""
        callers = set()
        for path in sorted(_AGENTS_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            forwarded = {
                id(node.func)
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and any(k.arg == "gated" for k in node.keywords)
            }
            if any(
                isinstance(node, ast.Attribute)
                and node.attr == "execute"
                and not (isinstance(node.value, ast.Name) and node.value.id == "self")
                and id(node) not in forwarded
                for node in ast.walk(tree)
            ):
                callers.add(path.stem)
        assert callers == {
            "native_fc_turns",
            "plan_execute_steps",
            "rewoo_plan",
        }


class TestAModelOriginPreset:
    def _load(self, requires: dict[str, Any]) -> Any:
        held = {e.id: e for e in _builtin().values()}
        doc = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "m.rw",
            "name": "m.rw",
            "description": "d",
            "requires": requires,
            "body": {"extends": "rewoo"},
        }
        return load_executable(
            doc,
            origin="model",
            allow=_ALLOW,
            bases=lambda name: getattr(held.get(name), "envelope", None),
        )

    def test_naming_an_allow_listed_flagged_tool_loads_and_the_agent_refuses_it(self):
        envelope, report = self._load({"tools": ["danger"]})

        assert envelope is not None, report.errors
        with pytest.raises(AgentError, match=_WORDING):
            Agent(
                envelope,
                _danger_registry(),
                max_iterations=5,
                llm_interface=runs.ScriptedModel(),
            )


def _builtin() -> dict[str, Any]:
    import fsm_llm.agents.executables as ae

    return {e.id: e for e in ae.builtin_executables()}
