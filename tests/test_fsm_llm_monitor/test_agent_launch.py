"""Plan 659c07c3 step 4: the monitor launches an agent by executable id (roadmap E4.2).

``agent_type`` of the wire is an id (``react``), matched EXACTLY against the launchable rows; the class
table and the tool-based table are gone. ``create_agent`` gets only ``config``, ``handlers``,
``registry``, a ``context`` that holds the cancel token alone and, when due, ``tools``: no approver,
no flagged stub tool, no grant (HITL census D1).
Doubles only: no model, no network.
"""

from __future__ import annotations

import ast
import json
import re
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import fsm_llm_monitor.instance_manager.agent as agent_src
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.executables import builtin_executables
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.runtime import EventLog
from fsm_llm_monitor.definitions import LaunchAgentRequest, StubToolConfig
from fsm_llm_monitor.instance_manager import InstanceManager
from fsm_llm_monitor.instance_manager import agent as agent_mod
from fsm_llm_monitor.server import app, configure
from tests.test_fsm_llm_monitor.support import _WAIT, QuickAgent, _manager, _Model
from tests.test_fsm_llm_monitor.test_agent_types import LAUNCHABLE
from tests.test_fsm_llm_regression.support import package_dirs

_STUB = StubToolConfig(name="lookup", description="A stub.", stub_response="R")
_SETTINGS = {"model", "max_iterations", "timeout_seconds"}
_ALLOWED = {*_SETTINGS, "event_log", "registry", "tools", "context"}
_GOLDEN = json.loads(
    (Path(__file__).parents[1] / "fixtures" / "agent_preview_golden.json").read_text(
        encoding="utf-8"
    )
)


@pytest.fixture(autouse=True)
def _model(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "stub/double")
    yield
    configure(manager=InstanceManager())


class _Spy:
    """Stands in for ``create_agent`` of the agent module and records every call."""

    def __init__(self):
        self.calls: list[tuple[Any, dict[str, Any]]] = []

    def __call__(self, pattern, **kwargs):
        self.calls.append((pattern, kwargs))
        return QuickAgent()


def _spy(monkeypatch) -> _Spy:
    spy = _Spy()
    monkeypatch.setattr(agent_mod, "create_agent", spy)
    return spy


def _launch(mgr, agent_type, **kwargs):
    kwargs.setdefault("tools_config", [_STUB])
    managed = mgr.launch_agent(agent_type=agent_type, task="t", **kwargs)
    managed.thread.join(10)
    assert not managed.thread.is_alive(), "agent thread did not finish"
    return managed


class TestParityWithTheOldTable:
    """G2: launching by id builds the class and the FSM the class table built."""

    def test_every_launchable_id_constructs_with_the_real_create_agent(
        self, monkeypatch
    ):
        real = agent_mod.create_agent
        done: dict[str, threading.Event] = {}

        def make(pattern, **kwargs):
            agent = real(pattern, **kwargs)
            event = done[pattern]

            def run(task):
                event.set()
                raise RuntimeError("stop after construction")

            agent.run = run
            return agent

        monkeypatch.setattr(agent_mod, "create_agent", make)
        mgr = _manager(max_running_agents=64)
        done.update({name: threading.Event() for name in LAUNCHABLE})
        launched = {
            name: mgr.launch_agent(
                agent_type=name, task="t", tools_config=[_STUB], model="stub/double"
            )
            for name in LAUNCHABLE
        }
        for name, event in done.items():
            assert event.wait(10), f"{name} did not construct: {launched[name].error}"
            assert launched[name].error is None or "stop after" in launched[name].error


class TestTheKwargsOfCreateAgent:
    """H1: exactly the three settings, ``handlers``, ``registry`` and, when due, ``tools``."""

    def test_tools_go_only_to_a_pattern_that_takes_them(self, monkeypatch):
        spy = _spy(monkeypatch)
        mgr = _manager(max_running_agents=64)
        rows = {r["id"]: r for r in mgr.agent_types()}
        for name in LAUNCHABLE:
            _launch(mgr, name)
        for pattern, kwargs in spy.calls:
            assert ("tools" in kwargs) is rows[pattern]["takes_tools"], pattern

    def test_a_pattern_that_takes_no_tools_gets_no_registry_when_tools_come(
        self, monkeypatch
    ):
        spy = _spy(monkeypatch)
        _launch(_manager(), "debate")
        assert "tools" not in spy.calls[0][1]

    def test_a_pattern_with_optional_tools_gets_the_ones_given(self, monkeypatch):
        spy = _spy(monkeypatch)
        _launch(_manager(), "plan_execute")
        assert len(spy.calls[0][1]["tools"].list_tools()) == 1

    def test_no_stub_tool_is_flagged_for_approval(self, monkeypatch):
        spy = _spy(monkeypatch)
        many = [StubToolConfig(name=f"t{i}", description="d") for i in range(3)]
        _launch(_manager(), "react", tools_config=many)
        tools = spy.calls[0][1]["tools"].list_tools()
        assert len(tools) == 3
        assert [t.requires_approval for t in tools] == [False] * 3

    def test_the_agent_writes_a_log_the_monitor_made_and_no_handler(self, monkeypatch):
        spy = _spy(monkeypatch)
        managed = _launch(_manager(), "react")
        kwargs = spy.calls[0][1]
        assert isinstance(kwargs["event_log"], EventLog)
        assert kwargs["event_log"].root is None  # in memory, one per launch
        assert managed.feed is not None
        assert "handlers" not in kwargs

    def test_the_context_holds_the_cancel_token_of_the_instance_and_nothing_else(
        self, monkeypatch
    ):
        spy = _spy(monkeypatch)
        managed = _launch(_manager(), "react")
        kwargs = spy.calls[0][1]
        assert set(kwargs) <= _ALLOWED
        context = kwargs["context"]
        assert context.cancel is managed.cancel
        assert context.llm_interface is None and context.llm_factory is None
        assert context.event_log is None and context.tools is None
        assert context.callables is None and context.budget is None

    def test_a_cancel_stops_the_run_between_steps(self, monkeypatch):
        """Cancel is no longer a flag read after the run: the run itself ends ``cancelled``."""
        model = _Model()
        real = agent_mod.create_agent
        monkeypatch.setattr(
            agent_mod,
            "create_agent",
            lambda pattern, **kw: real(pattern, llm_interface=model, **kw),
        )
        mgr = _manager()
        model.hold()
        managed = mgr.launch_agent(agent_type="react", task="t", tools_config=[_STUB])
        assert model.entered.wait(_WAIT)  # held inside the first model call
        assert mgr.cancel_agent(managed.instance_id) is True
        model.go()
        managed.thread.join(_WAIT)
        assert not managed.thread.is_alive()
        status = mgr.get_agent_status(managed.instance_id)
        assert status["status"] == "cancelled" and status["success"] is False
        assert status["reason"] == "cancelled"  # the engine's stop, not a finished run
        assert model.counts.get("should_terminate", 0) <= 1  # no second think turn

    def test_the_source_builds_no_approver_and_names_no_grant(self):
        """No identifier, keyword or dict key of the agent module names an approver or a grant."""
        tree = ast.parse(Path(agent_src.__file__).read_text(encoding="utf-8"))
        used = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                used.add(node.id)
            elif isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.keyword) and node.arg:
                used.add(node.arg)
            elif isinstance(node, ast.Dict):
                used |= {k.value for k in node.keys if isinstance(k, ast.Constant)}
        assert used.isdisjoint(
            {"HumanInTheLoop", "requires_approval", "hitl", "initial_context"}
        )


class TestTheIdIsMatchedExactly:
    """H2 and H9: no alias, no raw forward, no registry read for an id that is not listed."""

    def test_the_refusal_lists_the_launchable_ids(self):
        with pytest.raises(ValueError) as info:
            _manager().launch_agent(agent_type="nope", task="t")
        assert str(info.value).split("Available: ")[1] == ", ".join(LAUNCHABLE)

    def test_an_agent_that_needs_tools_is_refused_without_any(self, monkeypatch):
        spy = _spy(monkeypatch)
        with pytest.raises(ValueError, match="requires at least one tool"):
            _manager().launch_agent(agent_type="react", task="t")
        assert spy.calls == []

    def test_the_old_tables_are_gone(self):
        assert not hasattr(agent_mod, "_AGENT_CLASSES")
        assert not hasattr(agent_mod, "_TOOL_BASED_AGENTS")
        tree = ast.parse(Path(agent_src.__file__).read_text(encoding="utf-8"))
        named = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "fsm_llm.agents"
            for alias in node.names
        }
        assert named == {"ToolDefinition", "ToolRegistry", "create_agent"}


class TestTheModelIsResolvedFirst:
    """H3: no model is an error before anything is built (D-048 of plan ace7a8c8)."""

    def test_no_model_raises_before_construction(self, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        spy = _spy(monkeypatch)
        mgr = _manager()
        with pytest.raises(ModelNotConfiguredError):
            mgr.launch_agent(task="t", tools_config=[_STUB])
        assert spy.calls == []
        assert mgr.list_instances() == []


class TestUserFiles:
    """A user directory file launches by its id when it meets the rule, and only then."""

    def _registry(self, tmp_path, doc_id="my_react", base="react"):
        doc = pf.load_document(base)
        doc["id"] = doc_id
        doc["body"].get("run", {}).pop("agent_type", None)
        (tmp_path / f"{doc_id}.json").write_text(json.dumps(doc), encoding="utf-8")
        builtins = builtin_executables()
        return load_directory_registry(tmp_path, builtins, prog="t")  # type: ignore[arg-type]

    def test_a_user_file_id_launches_through_the_registry(self, tmp_path, monkeypatch):
        registry = self._registry(tmp_path)
        real = agent_mod.create_agent
        built: list[Any] = []

        def make(pattern, **kwargs):
            built.append(real(pattern, **kwargs))
            return QuickAgent()

        monkeypatch.setattr(agent_mod, "create_agent", make)
        mgr = _manager()
        mgr.attach_executables(registry)
        managed = _launch(mgr, "my_react", model="stub/double")
        assert managed.error is None and managed.status == "completed"
        assert type(built[0]).__name__ == "Agent"

    def test_a_user_file_that_is_not_listed_launchable_is_not_built(
        self, tmp_path, monkeypatch
    ):
        registry = self._registry(tmp_path, "my_eval", "evaluator_optimizer")
        spy = _spy(monkeypatch)
        mgr = _manager()
        mgr.attach_executables(registry)
        with pytest.raises(ValueError, match="Unknown agent type"):
            mgr.launch_agent(agent_type="my_eval", task="t", tools_config=[_STUB])
        assert spy.calls == []

    def _named(self, tmp_path, names, doc_id="named"):
        """A react file under *doc_id* whose ``requires.tools`` is the list *names*."""
        doc = pf.load_document("react")
        doc["id"] = doc_id
        doc["body"].get("run", {}).pop("agent_type", None)
        doc["requires"]["tools"] = names
        (tmp_path / f"{doc_id}.json").write_text(json.dumps(doc), encoding="utf-8")
        builtins = builtin_executables()
        return load_directory_registry(tmp_path, builtins, prog="t")  # type: ignore[arg-type]

    def _tool_names_of(self, tmp_path, monkeypatch, tools):
        """Launch the file naming ``search`` with the form *tools*; the tools the agent got."""
        real = agent_mod.create_agent
        got: list[Any] = []

        def make(pattern, **kwargs):
            real(pattern, **kwargs)  # the real construction checks the named tools
            got.append(kwargs.get("tools"))
            return QuickAgent()

        monkeypatch.setattr(agent_mod, "create_agent", make)
        mgr = _manager()
        mgr.attach_executables(self._named(tmp_path, ["search"]))
        managed = _launch(mgr, "named", model="stub/double", tools_config=tools)
        assert managed.error is None and managed.status == "completed"
        return got[0]

    def test_a_file_that_names_a_tool_gets_its_stub_alone_and_beside_a_form_tool(
        self, tmp_path, monkeypatch
    ):
        """Review of plan 659c07c3 (probe4): the form tools REPLACED the stubs of the named tools,
        so a file naming ``search`` failed as soon as the user added one tool."""
        alone = self._tool_names_of(tmp_path, monkeypatch, [])
        assert alone.tool_names == ["search"]
        beside = self._tool_names_of(tmp_path, monkeypatch, [_STUB])
        assert sorted(beside.tool_names) == ["lookup", "search"]

    def test_a_form_tool_of_the_same_name_wins_over_the_stub(
        self, tmp_path, monkeypatch
    ):
        own = StubToolConfig(name="search", description="mine", stub_response="MINE")
        registry = self._tool_names_of(tmp_path, monkeypatch, [own])
        assert registry.tool_names == ["search"]
        assert registry.get("search").description == "mine"
        assert registry.get("search").execute_fn() == "MINE"

    def test_a_case_only_shadow_of_a_builtin_never_launches_a_different_definition(
        self, tmp_path, monkeypatch
    ):
        """Probe1 of the review: the draw read the user file ``React`` while the launch built the
        built-in; now ``React`` is no row, so it is refused (400) and nothing is built."""
        registry = self._registry(tmp_path, "React", "react")
        spy = _spy(monkeypatch)
        mgr = _manager()
        mgr.attach_executables(registry)
        with pytest.raises(ValueError, match="Unknown agent type"):
            mgr.launch_agent(agent_type="React", task="t", tools_config=[_STUB])
        assert spy.calls == []


class TestTheWire:
    """``agent_type`` is an id in the request, the instance info, the status and the lists."""

    def _client(self, monkeypatch):
        _spy(monkeypatch)
        mgr = _manager(refresh_interval=0.5)
        configure(manager=mgr)
        return TestClient(app), mgr

    def test_the_python_default_id_is_one_value_in_every_place_that_spells_it(self):
        """``react`` is written in four signatures (and once in ``state.js``, pinned by
        ``test_agent_selects``); they are one default, so one of them cannot drift."""
        import inspect

        from fsm_llm_monitor.instance_manager.managed import ManagedAgent
        from fsm_llm_monitor.server import routes_visualize

        defaults = {
            "request": LaunchAgentRequest.model_fields["agent_type"].default,
            "managed": inspect.signature(ManagedAgent).parameters["agent_type"].default,
            "launch": inspect.signature(InstanceManager.launch_agent)
            .parameters["agent_type"]
            .default,
            "draw": inspect.signature(routes_visualize.api_agent_visualize)
            .parameters["agent_type"]
            .default,
        }
        assert set(defaults.values()) == {"react"}, defaults

    def test_launch_answers_the_id_and_every_list_carries_it(self, monkeypatch):
        client, mgr = self._client(monkeypatch)
        resp = client.post(
            "/api/agent/launch",
            json={
                "agent_type": "react",
                "task": "t",
                "tools": [_STUB.model_dump()],
            },
        )
        assert resp.status_code == 200
        info = resp.json()
        assert info["agent_type"] == "react"
        instance_id = info["instance_id"]
        mgr.get_instance(instance_id).thread.join(10)
        listed = client.get("/api/instances").json()
        assert [i["agent_type"] for i in listed] == ["react"]
        assert client.get(f"/api/agent/{instance_id}/status").json()["agent_type"] == (
            "react"
        )
        with client.websocket_connect("/ws") as ws:
            frame = ws.receive_json()
        assert [i["agent_type"] for i in frame["instances"]] == ["react"]

    @pytest.mark.parametrize("length", [65, 5000])
    def test_a_long_id_is_http_400_and_the_whole_id_is_never_echoed(
        self, length, monkeypatch
    ):
        """Was a pydantic 422 (``max_length`` 64) whose body echoed the raw id in ``input``."""
        client, _ = self._client(monkeypatch)
        hostile = "<b>" + "x" * length
        resp = client.post(
            "/api/agent/launch", json={"agent_type": hostile, "task": "t"}
        )
        assert resp.status_code == 400
        assert "Unknown agent type" in resp.json()["detail"]
        assert "x" * 65 not in resp.text

    def test_the_refusal_quotes_the_stripped_id_so_it_cannot_read_as_a_listed_one(self):
        with pytest.raises(ValueError) as info:
            _manager().launch_agent(agent_type="React\x07", task="t")
        assert str(info.value).startswith("Unknown agent type: 'React'. Available: ")

    def test_no_model_is_http_400_and_builds_nothing(self, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        client, _ = self._client(monkeypatch)
        resp = client.post(
            "/api/agent/launch",
            json={"task": "t", "tools": [_STUB.model_dump()]},
        )
        assert resp.status_code == 400
        assert "model" in resp.json()["detail"].lower()
        assert agent_mod.create_agent.calls == []


_RETIRED = (
    "_AGENT_CLASSES",
    "_TOOL_BASED_AGENTS",
    "TOOL_BASED_AGENTS",
    "AGENT_TYPE_MAP",
)
_CODE_SUFFIXES = {".py", ".js", ".mjs", ".html", ".json", ".css", ".md"}


class TestTheRetiredTablesAreGoneFromSource:
    """No source file of the kernel or of a distribution under ``packages/`` names a
    retired launch table.

    A word-bound scan of every code, data and markdown file (a hit in a comment or a doc counts) plus an AST scan
    of every module (a name, an attribute, an import alias or a defined function or class), so
    a table that comes back under its old name, in any language of a package, is red.
    """

    _ROOT = Path(__file__).parent.parent.parent

    def _files(self):
        trees = package_dirs(self._ROOT)
        # the dashboard launches agents: its tree, scripts included, is read
        monitor = trees["fsm_llm_monitor"]
        assert list((monitor / "static").rglob("*.js")) and len(trees) > 1
        files = [
            p
            for tree in trees.values()
            for p in tree.rglob("*")
            if p.suffix in _CODE_SUFFIXES and "__pycache__" not in p.parts
        ]
        assert len(files) > 100
        return files

    def test_no_code_or_data_file_names_a_retired_table(self):
        pattern = re.compile(r"\b(?:" + "|".join(_RETIRED) + r")\b")
        hits = [
            f"{p.relative_to(self._ROOT).as_posix()}: {m.group(0)}"
            for p in self._files()
            for m in pattern.finditer(p.read_text(encoding="utf-8"))
        ]
        assert hits == []

    def test_no_module_binds_a_retired_name(self):
        bound: list[str] = []
        for path in self._files():
            if path.suffix != ".py":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                names: list[str] = []
                if isinstance(node, ast.Name):
                    names = [node.id]
                elif isinstance(node, ast.Attribute):
                    names = [node.attr]
                elif isinstance(node, ast.alias):
                    names = [node.name, node.asname or ""]
                elif isinstance(
                    node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
                ):
                    names = [node.name]
                bound += [f"{path.name}: {n}" for n in names if n in _RETIRED]
        assert bound == []
