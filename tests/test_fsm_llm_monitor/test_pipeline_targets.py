"""Plan 6790f902 step 1 (D-001, D-002, D-003): operator tools, tool presets, the per-run targets.

``fsm-llm-monitor --tools DIR`` loads the operator's tools once. A Steps pipeline is an ordinary FSM
of ``call`` states (``call_chain``); a step with tools targets a code-written preset
``<pipeline>-<step>`` (``extends`` ``react`` or ``orchestrator``, ``requires.tools``), which is no
frame in the shared registry. ``pipeline_targets`` builds, for one run, a NEW registry of configured
agents over the operator tools. The model-origin rows (class ``TestModelOriginRows``) say that no
other path reaches them: ``POST /api/library``, ``workflow_targets`` and the generic launch.

Interface contract of the doubles: ``ScriptedModel`` (``tests.pattern_runs``) answers every field of
a react or orchestrator run by name and counter, so a run needs no network; a tool file writes one
line to ``<name>.calls`` beside itself each time its body runs, so a count is a number of lines.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fsm_llm import API
from fsm_llm.agents import Agent
from fsm_llm.core.definitions.call_chain import ChainStep, call_chain
from fsm_llm.core.executable_library import executables_path, save_executable
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.meta.builders.executables import (
    answer_key,
    compile_workflow,
    default_registry,
    workflow_targets,
)
from fsm_llm.monitor import pipeline
from fsm_llm.monitor.pipeline import (
    TOOL_AGENTS,
    catalog,
    check_preset,
    load_tools,
    pipeline_targets,
    preset_policy,
    tool_preset,
    unresolved_targets,
)
from fsm_llm.monitor.server import app, configure, get_manager
from tests.pattern_runs import ScriptedModel
from tests.test_fsm_llm_monitor.support import _manager, run_main_cli

pytestmark = pytest.mark.usefixtures("reset_app")

_NAME = "pl"
_TOOLS = '''
from pathlib import Path

from fsm_llm.agents import tool


def _note(name):
    with Path(__file__).with_name(name + ".calls").open("a") as handle:
        handle.write("x\\n")


@tool
def lookup(query: str) -> str:
    """Look up the notes."""
    _note("lookup")
    return "notes about " + query


@tool(requires_approval=True)
def send_mail(to: str) -> str:
    """Send a mail."""
    _note("send_mail")
    return "sent"
'''


def _calls(tools_dir: Path, name: str) -> int:
    path = tools_dir / f"{name}.calls"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


@pytest.fixture
def tools_dir(tmp_path) -> Path:
    path = tmp_path / "tools"
    path.mkdir()
    (path / "notes.py").write_text(_TOOLS, encoding="utf-8")
    return path


@pytest.fixture
def tools(tools_dir):
    registry, failed = load_tools(str(tools_dir))
    assert failed == ()
    return registry


def _preset(step: str, base: str, names=("lookup",)) -> dict[str, Any]:
    return tool_preset(_NAME, step, base, names)


def _shared(*presets: dict[str, Any]):
    """A shared registry of the built-ins and the given tool presets (as a library reload gives)."""
    registry = default_registry()
    for doc in presets:
        registry.add_document(doc)
    return registry


def _fsm(*steps: tuple[str, str]) -> dict[str, Any]:
    """The FSM of ``call_chain`` over ``(step id, target)``: each reads its task text, the request
    and the answer of the step before; the first run is started with ``task_<id>`` in the context."""
    chain, previous = [], None
    for step_id, target in steps:
        takes = "problem_statement" if target.startswith("reasoning.") else "task"
        reads = [("Task", f"task_{step_id}"), ("Request", "request")]
        if previous is not None:
            reads.append(("Earlier", answer_key(previous)))
        chain.append(
            ChainStep(step_id, target, {takes: reads}, {answer_key(step_id): "answer"})
        )
        previous = step_id
    return {
        "name": _NAME,
        "description": "a pipeline",
        "persona": "a runner",
        "version": "5.0",
        **call_chain(chain),
    }


_THREE = (
    ("research", f"{_NAME}-research"),
    ("analyse", f"{_NAME}-analyse"),
    ("critique", "reasoning.analytical"),
)


def _context() -> dict[str, Any]:
    return {
        "request": "Which database?",
        **{f"task_{step}": f"do {step}" for step, _ in _THREE},
    }


class TestToolPreset:
    def test_the_preset_is_the_closed_form_with_sorted_unique_tools(self):
        doc = tool_preset("pl", "research", "react", ["lookup", "memo", "lookup"])
        assert doc == {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "pl-research",
            "name": "pl-research",
            "description": "Step research of the pipeline pl: react with its tools",
            "body": {"extends": "react"},
            "requires": {"tools": ["lookup", "memo"]},
        }

    def test_a_base_off_the_two_and_a_step_with_no_tool_are_refused(self):
        assert sorted(TOOL_AGENTS) == ["orchestrator", "react"]
        with pytest.raises(ValueError, match="summarize"):
            tool_preset("pl", "s", "summarize", ["lookup"])
        with pytest.raises(ValueError, match="at least one"):
            tool_preset("pl", "s", "react", [])

    @pytest.mark.parametrize("base", ["react", "orchestrator"])
    def test_v7_accepts_it_with_the_operator_tool_and_the_registry_loads_it_with_no_frame(
        self, base, tools
    ):
        registry = default_registry()
        doc = _preset("a", base)
        report = check_preset(doc, registry, tools)
        assert not report.errors
        loaded = registry.add_document(doc)
        assert loaded.kind == "pattern"
        assert (
            registry.resolve_target("pl-a") is None
        )  # no frame in the shared registry
        assert "pl-a" not in {t.id for t in workflow_targets(registry)}

    def test_it_is_refused_for_a_tool_off_the_source_a_flagged_one_and_an_other_base(
        self, tools
    ):
        registry = default_registry()
        for doc, wanted in (
            (_preset("a", "react", ["nope"]), "'nope'"),
            (_preset("a", "react", ["send_mail"]), "'send_mail'"),
        ):
            errors = [str(e) for e in check_preset(doc, registry, tools).errors]
            assert any(wanted in e and "allow-list" in e for e in errors), errors
        other = {**_preset("a", "react"), "body": {"extends": "summarize"}}
        assert check_preset(other, registry, tools).errors
        assert check_preset(_preset("a", "react"), registry, None).errors  # no source

    def test_the_policy_lists_the_unflagged_tools_only(self, tools):
        policy = preset_policy(default_registry(), tools)
        assert policy["allow"] == {
            "executables": ["react", "orchestrator"],
            "callables": [],
            "tools": ["lookup"],
        }
        assert preset_policy(default_registry(), None)["allow"]["tools"] == []


class TestCatalog:
    def test_the_agent_list_and_the_operator_tools(self, tools):
        listed = catalog(default_registry(), tools)
        by_id = {a["id"]: a for a in listed["agents"]}
        assert by_id["react"]["takes_tools"] and by_id["react"]["group"] == "With tools"
        assert by_id["orchestrator"]["group"] == "Decompose and reason"
        assert by_id["reasoning.analytical"]["group"] == "Reasoning"
        assert by_id["adapt"]["group"] == "Other" and not by_id["adapt"]["takes_tools"]
        assert listed["tools"] == [
            {"name": "lookup", "description": "Look up the notes.", "flagged": False},
            {"name": "send_mail", "description": "Send a mail.", "flagged": True},
        ]
        assert listed["tools_available"] is True

    def test_with_no_tool_source_the_agents_are_listed_and_the_tools_empty(self):
        listed = catalog(default_registry(), None)
        assert listed["tools"] == [] and listed["tools_available"] is False
        assert {"react", "orchestrator"} <= {a["id"] for a in listed["agents"]}


class TestPipelineTargets:
    def _targets(self, model, tools, registry=None, fsm=None, **more):
        return pipeline_targets(
            fsm if fsm is not None else _fsm(*_THREE),
            registry
            or _shared(
                _preset("research", "react"), _preset("analyse", "orchestrator")
            ),
            tools,
            model,
            **{"seconds": 77.0, "max_iterations": 4, **more},
        )

    def test_a_three_step_pipeline_runs_to_done_on_the_api(
        self, tools, tools_dir, monkeypatch
    ):
        model = ScriptedModel(tool="lookup", tool_input={"query": "q"})
        workers = []
        run = Agent.run

        def spy(self, task, *args, **kwargs):
            workers.append(self._agent_type)
            return run(self, task, *args, **kwargs)

        monkeypatch.setattr(Agent, "run", spy)
        api = API.from_definition(
            _fsm(*_THREE),
            llm_interface=model,
            targets=self._targets(model, tools),
        )
        conversation_id, _ = api.start_conversation(_context())
        api.run_until_terminal(conversation_id, max_steps=2000, dwell_steps=None)
        data = api.get_data(conversation_id)
        assert api.get_current_state(conversation_id) == "done"
        records = [data[f"step_{n}_result"] for n in range(3)]
        assert [r["status"] for r in records] == ["ok", "ok", "ok"], records
        assert all(data[answer_key(step)] for step, _ in _THREE)
        # the react step ran the real tool once, each orchestrator worker once more
        assert workers == ["reasoning_react", "reasoning_react"]
        assert _calls(tools_dir, "lookup") == 3
        assert _calls(tools_dir, "send_mail") == 0
        api.end_conversation(conversation_id)

    def test_the_agents_carry_the_clock_and_the_one_interface(self, tools):
        model = ScriptedModel(tool="lookup", tool_input={"query": "q"})
        per_run = self._targets(model, tools, seconds=91.0, max_iterations=6)
        for target in ("pl-research", "pl-analyse"):
            agent = per_run.resolve_target(target).program.agent
            assert agent.config.timeout_seconds == 91.0
            assert agent.config.max_iterations == 6
            assert agent._interface is model
        assert per_run.resolve_target("reasoning.analytical") is not None

    def test_a_tool_free_pattern_becomes_a_configured_agent_for_the_clock(self, tools):
        model = ScriptedModel()
        per_run = self._targets(
            model, tools, fsm=_fsm(("one", "adapt")), seconds=33.0, max_iterations=3
        )
        agent = per_run.resolve_target("adapt").program.agent
        assert agent.config.timeout_seconds == 33.0 and agent._interface is model

    def test_a_graph_a_step_names_brings_the_targets_it_calls(self, tools):
        registry = default_registry()
        flow = compile_workflow(
            "Flow",
            "think twice",
            [{"id": "think", "run": "adapt", "reads": "input"}],
            {"adapt": "task"},
        )
        registry.add_document({**flow, "id": "flow"})
        per_run = self._targets(
            ScriptedModel(), tools, registry, fsm=_fsm(("one", "flow"))
        )
        assert per_run.resolve_target("flow") is not None
        assert per_run.resolve_target("adapt") is not None

    @pytest.mark.parametrize(
        ("fsm", "tools_given", "must_name"),
        [
            (_fsm(("one", "pl-research")), "flagged", ("'one'", "'send_mail'")),
            (_fsm(("one", "pl-research")), "missing", ("'one'", "'ghost'")),
            (_fsm(("one", "pl-research")), "none", ("'one'", "--tools")),
            (_fsm(("one", "no-such-target")), "ok", ("'one'", "'no-such-target'")),
            (_fsm(("one", "react")), "ok", ("'one'", "'react'", "needs tools")),
        ],
    )
    def test_a_refusal_names_the_step_and_the_name_and_no_model_is_called(
        self, fsm, tools_given, must_name, tools, tools_dir
    ):
        model = ScriptedModel()
        names = {"flagged": ["send_mail"], "missing": ["ghost"]}.get(tools_given)
        registry = _shared(_preset("research", "react", names or ["lookup"]))
        with pytest.raises(ValueError) as refused:
            self._targets(
                model, None if tools_given == "none" else tools, registry, fsm
            )
        for text in must_name:
            assert text in str(refused.value)
        assert model.log == []
        assert _calls(tools_dir, "lookup") == _calls(tools_dir, "send_mail") == 0

    def test_unresolved_targets_names_state_and_target_in_state_order(self):
        registry = _shared(_preset("research", "react"))
        fsm = _fsm(("a", "reasoning.analytical"), ("b", "gone"), ("c", "pl-research"))
        # a tool preset resolves to no frame in the shared registry
        assert unresolved_targets(fsm, registry) == [
            ("b", "gone"),
            ("c", "pl-research"),
        ]
        assert unresolved_targets({"states": {}}, registry) == []
        assert unresolved_targets("not a dict", registry) == []


def _library_registry(lib: Path, *directories: Path):
    return load_directory_registry(
        list(directories),
        default_registry().list(),
        prog="t",
        lazy=[executables_path(lib)],
    )


def _serve(lib: Path, tools=None, *, registry: Any = True):
    manager = _manager()
    manager.attach_library(lib)
    manager.attach_executables(_library_registry(lib) if registry is True else registry)
    if tools is not None:
        manager.attach_tools(tools)
    configure(manager=manager, api_key=None)
    return manager, TestClient(app)


def _save_preset(lib: Path, doc: dict[str, Any], tools) -> None:
    """What the Steps save route does: the preset checked against the operator allow-list."""
    save_executable(lib, doc["id"], doc, **preset_policy(default_registry(), tools))


class TestModelOriginRows:
    """D-003: no path other than a Run reaches an operator tool. Each row builds the preset with
    ``tool_preset`` or attaches tools with ``attach_tools``, so it is red on the parent."""

    def test_post_library_refuses_the_preset_whatever_the_manager_holds(
        self, tmp_path, tools
    ):
        lib = tmp_path / "lib"
        _, client = _serve(lib, tools)
        for base in ("react", "orchestrator"):
            reply = client.post(
                "/api/library",
                json={
                    "name": "pl-a",
                    "kind": "agent",
                    "document": _preset("a", base),
                },
            )
            assert reply.status_code == 400, reply.text
            assert not (lib / "executables" / "pl-a.json").exists()

    def test_workflow_targets_never_lists_a_saved_tool_preset(self, tmp_path, tools):
        lib = tmp_path / "lib"
        for base, step in (("react", "a"), ("orchestrator", "b")):
            _save_preset(lib, _preset(step, base), tools)
        manager, _ = _serve(lib, tools)
        registry = manager.executable_registry()
        assert {"pl-a", "pl-b"} <= {e.id for e in registry.list()}
        assert {"pl-a", "pl-b"}.isdisjoint(t.id for t in workflow_targets(registry))
        assert registry.resolve_target("pl-a") is None
        assert registry.resolve_target("pl-b") is None

    def test_the_generic_launch_of_a_pipeline_runs_no_operator_tool(
        self, tmp_path, tools, tools_dir, monkeypatch
    ):
        lib = tmp_path / "lib"
        _save_preset(lib, _preset("research", "react"), tools)
        (lib / "fsms").mkdir()
        fsm = _fsm(("research", "pl-research"))
        (lib / "fsms" / "pl.json").write_text(json.dumps(fsm), encoding="utf-8")
        manager, _ = _serve(lib, tools)

        def never(*args, **kwargs):
            raise AssertionError("the generic launch built per-run targets")

        monkeypatch.setattr(pipeline, "pipeline_targets", never)
        monkeypatch.setattr(Agent, "run", never)
        inst = manager.launch_fsm(library_name="pl", model="mock-model")
        conversation_id, _ = manager.start_conversation(inst.instance_id, _context())
        manager.send_message(inst.instance_id, conversation_id, "go")
        record = inst.api.get_data(conversation_id)["step_0_result"]
        assert record["status"] == "failed"  # the preset is no frame there
        assert _calls(tools_dir, "lookup") == _calls(tools_dir, "send_mail") == 0
        assert inst.api.get_current_state(conversation_id) in {"failed", "research"}
        manager.end_instance(inst.instance_id)


class TestToolsFlag:
    """``--tools DIR`` loads the tool files once, before the server starts."""

    def test_the_directory_is_attached_and_a_bad_file_is_one_warning_and_skipped(
        self, tools_dir, monkeypatch, capsys
    ):
        (tools_dir / "broken.py").write_text(
            "raise RuntimeError('boom')\n", encoding="utf-8"
        )
        assert run_main_cli(monkeypatch, "--tools", str(tools_dir)) == 130
        held = {t.name for t in get_manager().tools.list_tools()}
        assert held == {"lookup", "send_mail"}
        err = capsys.readouterr().err
        assert err.count("warning: --tools") == 1 and "boom" in err

    def test_a_missing_path_and_a_file_are_one_line_and_exit_1(
        self, tmp_path, monkeypatch, capsys
    ):
        assert run_main_cli(monkeypatch, "--tools", str(tmp_path / "nope")) == 1
        stray = tmp_path / "file.py"
        stray.write_text("x = 1\n", encoding="utf-8")
        assert run_main_cli(monkeypatch, "--tools", str(stray)) == 1
        lines = [x for x in capsys.readouterr().err.splitlines() if "--tools" in x]
        assert len(lines) == 2 and all("not a directory" in x for x in lines)

    def test_two_files_that_define_one_tool_are_refused_naming_it(
        self, tools_dir, monkeypatch, capsys
    ):
        (tools_dir / "more.py").write_text(
            _TOOLS.replace("send_mail", "other"), encoding="utf-8"
        )
        assert run_main_cli(monkeypatch, "--tools", str(tools_dir)) == 1
        assert "lookup" in capsys.readouterr().err

    def test_without_the_flag_no_tool_source_is_attached(self, monkeypatch):
        run_main_cli(monkeypatch)
        assert get_manager().tools is None

    def test_attach_tools_takes_a_registry_and_a_successor_carries_it(self, tools):
        manager = _manager()
        with pytest.raises(TypeError, match="ToolRegistry"):
            manager.attach_tools({"lookup": 1})  # type: ignore[arg-type]
        manager.attach_tools(tools)
        assert manager.tools is tools
        assert manager._successor().tools is tools
        assert _manager().tools is None

    def test_only_main_attaches_a_tool_source(self):
        """A request, a document or a model reply never names one (D-003)."""
        root = Path(pipeline.__file__).parent
        callers = sorted(
            str(p.relative_to(root))
            for p in root.rglob("*.py")
            if ".attach_tools(" in p.read_text(encoding="utf-8")
            or "attach_tools(tools)" in p.read_text(encoding="utf-8")
        )
        # the definition (manager), the one flag-driven caller (`_attach_all` of main) and nothing else
        assert callers == ["instance_manager/manager.py"]
        assert "tools=tools" in (root / "__main__.py").read_text(encoding="utf-8")
