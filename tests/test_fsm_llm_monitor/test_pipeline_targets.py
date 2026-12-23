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

from fsm_llm.agents import Agent
from fsm_llm.core.definitions.call_chain import ChainStep, call_chain
from fsm_llm.core.executable_library import executables_path, save_executable
from fsm_llm.engine.executables import default_registry
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.meta.builders.executables import answer_key
from fsm_llm_monitor import pipeline
from fsm_llm_monitor.pipeline import (
    TOOL_AGENTS,
    catalog,
    check_preset,
    compile_pipeline,
    load_tools,
    pipeline_targets,
    preset_policy,
    read_pipeline,
    tool_preset,
)
from fsm_llm_monitor.server import app, configure
from tests.pattern_runs import ScriptedModel
from tests.test_fsm_llm_monitor.support import (
    _NAME,
    _TOOLS,
    _calls,
    _manager,
    run_main_cli,
)

pytestmark = pytest.mark.usefixtures("reset_app")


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
        "version": "6.0",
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
    def test_a_base_off_the_two_and_a_step_with_no_tool_are_refused(self):
        assert sorted(TOOL_AGENTS) == ["orchestrator", "react"]
        with pytest.raises(ValueError, match="summarize"):
            tool_preset("pl", "s", "summarize", ["lookup"])
        with pytest.raises(ValueError, match="at least one"):
            tool_preset("pl", "s", "react", [])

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


class TestCatalog:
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

    def test_the_generic_launch_of_a_pipeline_is_refused_and_runs_no_operator_tool(
        self, tmp_path, tools, tools_dir, monkeypatch
    ):
        # Before plan 6790f902 step 5 this launched and the first step ended
        # `failed/unknown_target` with an empty reply, because the preset is no frame in the
        # shared registry. The cause is the same; the launch now refuses it, by name (D-005).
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
        with pytest.raises(ValueError) as refused:
            manager.launch_fsm(library_name="pl", model="mock-model")
        text = str(refused.value)
        assert "'research'" in text and "'pl-research'" in text
        assert "needs operator tools: run it from the Builder's Steps mode" in text
        assert _calls(tools_dir, "lookup") == _calls(tools_dir, "send_mail") == 0

    def test_an_unknown_target_is_refused_at_launch_naming_state_and_target(
        self, tmp_path
    ):
        lib = tmp_path / "lib"
        (lib / "fsms").mkdir(parents=True)
        fsm = _fsm(("one", "reasoning.analytical"), ("two", "no-such-target"))
        (lib / "fsms" / "gone.json").write_text(json.dumps(fsm), encoding="utf-8")
        manager, _ = _serve(lib)
        with pytest.raises(ValueError) as refused:
            manager.launch_fsm(library_name="gone", model="mock-model")
        text = str(refused.value)
        assert "'two'" in text and "'no-such-target'" in text
        assert "'one'" not in text and "Steps mode" not in text


class TestToolsFlag:
    """``--tools DIR`` loads the tool files once, before the server starts."""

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


def _card(step: str, agent: str, task: str = "", tools=()) -> dict[str, Any]:
    return {
        "id": step,
        "agent": agent,
        "task": task or f"do {step}",
        "tools": list(tools),
    }


def _compile(*cards: dict[str, Any], registry=None):
    return compile_pipeline(
        _NAME, "a pipeline", list(cards), registry or default_registry()
    )


def _read(fsm, presets, registry=None):
    return read_pipeline(
        _NAME, fsm, presets.__getitem__, registry or default_registry()
    )


_FIVE = [
    _card("a", "react", tools=["lookup"]),
    _card("b", "orchestrator", tools=["lookup"]),
    _card("c", "adapt"),
    _card("d", "reasoning.analytical"),
    _card("e", "react", "last one", ["lookup"]),
]


class TestCompileAndRead:
    """Plan 6790f902 step 2: the cards compile to one FSM of ``call`` states and read back whole."""


class TestSaveAndOpen:
    """``save_pipeline`` and ``open_pipeline`` on a manager with a library and an operator source."""

    def _lib(self, tmp_path, tools):
        lib = tmp_path / "lib"
        manager, _ = _serve(lib, tools)
        return lib, manager

    def test_a_tool_step_on_a_monitor_with_no_tool_source_is_refused(self, tmp_path):
        lib = tmp_path / "lib"
        manager, _ = _serve(lib)
        with pytest.raises(ValueError, match="--tools"):
            manager.save_pipeline(_NAME, "d", [_card("a", "react", tools=["lookup"])])
        manager.save_pipeline(_NAME, "d", [_card("a", "adapt")])  # tool-free needs none
        manager.close()

    def test_the_check_and_the_write_are_under_the_one_save_lock(
        self, tmp_path, tools, monkeypatch
    ):
        from fsm_llm_monitor.instance_manager import pipeline as mixin

        _, manager = self._lib(tmp_path, tools)
        held = []
        for name in ("save_fsm", "save_executable", "read_pipeline"):
            real = getattr(mixin, name)

            def spy(*args, _real=real, _name=name, **kwargs):
                held.append((_name, mixin._SAVE_LOCK.locked()))
                return _real(*args, **kwargs)

            monkeypatch.setattr(mixin, name, spy)
        manager.save_pipeline(_NAME, "d", [_card("a", "react", tools=["lookup"])])
        manager.save_pipeline(_NAME, "d", [_card("a", "react", tools=["lookup"])])
        assert {n for n, _ in held} == {"save_fsm", "save_executable", "read_pipeline"}
        assert all(locked for _, locked in held), held
        assert not mixin._SAVE_LOCK.locked()
        manager.close()

    def test_a_saved_pipeline_with_a_flagged_tool_added_later_is_refused_at_check(
        self, tmp_path, tools
    ):
        """V7 judges every preset against the operator allow-list, not only the first refusal."""
        _, manager = self._lib(tmp_path, tools)
        refused = check_preset(
            _preset("a", "react", ["send_mail"]), manager.executable_registry(), tools
        )
        assert refused.errors
        manager.close()
