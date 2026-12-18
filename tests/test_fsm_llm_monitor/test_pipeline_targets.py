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
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.call_chain import ChainStep, call_chain
from fsm_llm.core.executable_library import executables_path, save_executable
from fsm_llm.core.fsm_library import LibraryError, save_fsm
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.meta.builders.executables import (
    answer_key,
    compile_workflow,
    default_registry,
    workflow_targets,
)
from fsm_llm.monitor import pipeline
from fsm_llm.monitor.exceptions import LibraryNotConfiguredError
from fsm_llm.monitor.pipeline import (
    TOOL_AGENTS,
    catalog,
    check_preset,
    check_tool_steps,
    compile_pipeline,
    is_tool_preset,
    load_tools,
    pipeline_targets,
    preset_policy,
    read_pipeline,
    tool_preset,
    unresolved_targets,
)
from fsm_llm.monitor.server import app, configure, get_manager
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

    def test_the_documented_ten_iterations_are_what_a_run_gives_its_agents(
        self, tools, monkeypatch
    ):
        from fsm_llm.monitor.constants import DEFAULT_AGENT_MAX_ITERATIONS
        from fsm_llm.monitor.instance_manager import pipeline as run_module

        assert DEFAULT_AGENT_MAX_ITERATIONS == 10
        root = Path(pipeline.__file__).parent
        readme = (root / "README.md").read_text(encoding="utf-8")
        cli = (root.parents[2] / "docs" / "cli.md").read_text(encoding="utf-8")
        assert f"{DEFAULT_AGENT_MAX_ITERATIONS} per agent step" in readme
        assert f"{DEFAULT_AGENT_MAX_ITERATIONS} iterations per agent step" in cli
        # the one place a run passes the value is the instance manager's `run_pipeline`
        assert run_module.DEFAULT_AGENT_MAX_ITERATIONS == DEFAULT_AGENT_MAX_ITERATIONS
        model = ScriptedModel(tool="lookup", tool_input={"query": "q"})
        per_run = self._targets(
            model, tools, max_iterations=run_module.DEFAULT_AGENT_MAX_ITERATIONS
        )
        for target in ("pl-research", "pl-analyse"):
            agent = per_run.resolve_target(target).program.agent
            assert agent.config.max_iterations == DEFAULT_AGENT_MAX_ITERATIONS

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

    def test_a_resolvable_target_still_launches(self, tmp_path):
        lib = tmp_path / "lib"
        (lib / "fsms").mkdir(parents=True)
        fsm = _fsm(("one", "reasoning.analytical"))
        (lib / "fsms" / "ok.json").write_text(json.dumps(fsm), encoding="utf-8")
        manager, _ = _serve(lib)
        inst = manager.launch_fsm(library_name="ok", model="mock-model")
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

    @pytest.mark.parametrize("count", [1, 5])
    def test_the_cards_read_back_to_themselves(self, count):
        cards = _FIVE[:count]
        fsm, presets = _compile(*cards)
        read = _read(fsm, presets)
        assert read == {"name": _NAME, "description": "a pipeline", "cards": cards}
        assert list(presets) == [f"{_NAME}-{c['id']}" for c in cards if c["tools"]]

    def test_a_reorder_and_a_removal_read_back_the_new_cards(self):
        cards = [_FIVE[4], _FIVE[2], _FIVE[0]]
        fsm, presets = _compile(*cards)
        assert [s for s in fsm["states"] if s not in ("done", "failed")] == [
            "e",
            "c",
            "a",
        ]
        assert _read(fsm, presets)["cards"] == cards
        fsm, presets = _compile(*cards[:2])
        assert _read(fsm, presets)["cards"] == cards[:2]

    def test_every_agent_kind_the_catalog_offers_round_trips(self):
        registry = default_registry()
        offered = [a["id"] for a in catalog(registry, None)["agents"]]
        assert {"react", "orchestrator", "adapt", "reasoning.analytical"} <= set(
            offered
        )
        for agent in offered:
            tools = ["lookup"] if agent in TOOL_AGENTS else []
            fsm, presets = _compile(_card("one", agent, tools=tools))
            assert _read(fsm, presets)["cards"] == [_card("one", agent, tools=tools)], (
                agent
            )

    def test_the_input_joins_the_task_the_request_and_each_earlier_answer(self):
        fsm, _ = _compile(
            _card("a", "adapt", "first"), _card("b", "reasoning.analytical", "second")
        )
        first = fsm["states"]["a"]["call"]
        second = fsm["states"]["b"]["call"]
        assert first["target"] == "adapt" and second["target"] == "reasoning.analytical"
        assert first["inputs"] == {
            "task": {"cat": ["first", "\n\nRequest:\n", {"var": "request"}]}
        }
        assert second["inputs"] == {
            "problem_statement": {
                "cat": [
                    "second",
                    "\n\nRequest:\n",
                    {"var": "request"},
                    "\n\nResult of step a:\n",
                    {"var": answer_key("a")},
                ]
            }
        }
        assert first["returns"] == {answer_key("a"): "answer"}

    def test_the_saved_form_is_an_ordinary_fsm_that_loads_and_checks_clean(self):
        fsm, _ = _compile(*_FIVE)
        FSMDefinition(**fsm)
        assert check_fsm(fsm, inputs=("request",)).errors == []
        kinds = {sid: s.get("call") is not None for sid, s in fsm["states"].items()}
        assert [sid for sid, is_call in kinds.items() if not is_call] == [
            "done",
            "failed",
        ]
        assert json.loads(json.dumps(fsm)) == fsm

    @pytest.mark.parametrize(
        ("mutate", "why"),
        [
            (
                lambda fsm, p: fsm["states"].update(
                    extra=dict(fsm["states"]["done"], id="extra")
                ),
                "step 'extra'",
            ),
            (lambda fsm, p: fsm.update(persona="p"), "FSM is not what"),
            (
                lambda fsm, p: fsm["states"]["a"]["call"].update(max_steps=3),
                "FSM is not what",
            ),
            (lambda fsm, p: p["pl-a"].update(extra=1), "preset is not what"),
            (
                lambda fsm, p: p["pl-a"]["requires"].update(callables=["x"]),
                "preset is not what",
            ),
            (
                lambda fsm, p: p["pl-a"]["body"].update(options={"k": 1}),
                "preset is not what",
            ),
            (
                lambda fsm, p: p["pl-a"].update(body={"extends": "summarize"}),
                "not offered",
            ),
            (lambda fsm, p: p.pop("pl-a"), "not readable"),
            (
                lambda fsm, p: fsm["states"]["b"]["call"]["inputs"].update(task=7),
                "not a step",
            ),
        ],
    )
    def test_a_hand_edit_is_refused_by_the_exact_round_trip(self, mutate, why):
        fsm, presets = _compile(
            _card("a", "react", tools=["lookup"]), _card("b", "adapt")
        )
        mutate(fsm, presets)
        with pytest.raises(ValueError, match=f"not a Steps pipeline: .*({why})"):
            _read(fsm, presets)

    def test_an_fsm_another_tool_wrote_is_not_a_pipeline(self):
        chat_built = _fsm(("one", "adapt"))
        with pytest.raises(ValueError, match="not a Steps pipeline"):
            _read(chat_built, {})
        with pytest.raises(ValueError, match="no states"):
            _read("nope", {})

    @pytest.mark.parametrize(
        ("cards", "why"),
        [
            ([], "at least one step"),
            ([_card("a", "adapt"), _card("a", "adapt")], "used twice"),
            ([_card("done", "adapt")], "'done'"),
            ([_card("failed", "adapt")], "'failed'"),
            ([_card("request", "adapt")], "'request'"),
            ([_card("Two Words", "adapt")], "not usable"),
            ([_card("a-b", "adapt")], "not usable"),
            ([_card("1a", "adapt")], "not usable"),
            ([_card("a", "adapt", "x" * 2001)], "2000 characters"),
            ([_card("a", "no-such-agent")], "not offered"),
            ([_card("a", "adapt", tools=["lookup"])], "takes no tools"),
            ([_card("a", "react")], "at least one"),
            (
                [{"id": "a", "agent": "adapt", "task": "t", "path": "/etc"}],
                "holds only",
            ),
            ([_card("a", f"{_NAME}-a")], "not offered"),
        ],
    )
    def test_the_compiler_refuses_what_it_cannot_write(self, cards, why):
        with pytest.raises(ValueError, match=why):
            compile_pipeline(_NAME, "d", cards, default_registry())

    def test_the_cap_is_inclusive_and_the_description_is_bounded(self):
        _compile(_card("a", "adapt", "x" * 2000))
        with pytest.raises(ValueError, match="description"):
            compile_pipeline(
                _NAME, "d" * 501, [_card("a", "adapt")], default_registry()
            )

    def test_a_preset_id_too_long_for_a_file_name_is_a_bad_name(self):
        with pytest.raises(LibraryError, match="name"):
            compile_pipeline(
                "n" * 60,
                "d",
                [_card("long_step", "react", tools=["lookup"])],
                default_registry(),
            )

    def test_is_tool_preset_is_the_exact_form_only(self):
        doc = _preset("a", "react")
        assert is_tool_preset(doc, _NAME, "a")
        assert not is_tool_preset(doc, _NAME, "b")
        assert not is_tool_preset({**doc, "x": 1}, _NAME, "a")
        assert not is_tool_preset(None, _NAME, "a")
        assert not is_tool_preset(
            {"body": {"extends": []}, "requires": {"tools": 1}}, _NAME, "a"
        )

    def test_check_tool_steps_names_the_step_and_the_tool(self, tools):
        check_tool_steps(
            [_card("a", "react", tools=["lookup"]), _card("b", "adapt")], tools
        )
        for card, wanted in (
            (_card("a", "react", tools=["send_mail"]), "'send_mail'"),
            (_card("a", "orchestrator", tools=["ghost"]), "'ghost'"),
        ):
            with pytest.raises(ValueError, match=f"step 'a'.*{wanted}"):
                check_tool_steps([card], tools)
        with pytest.raises(ValueError, match="--tools"):
            check_tool_steps([_card("a", "react", tools=["lookup"])], None)

    def test_a_compiled_pipeline_runs_to_done_with_the_text_in_each_step(
        self, tools, tools_dir
    ):
        registry = default_registry()
        fsm, presets = _compile(
            _card("research", "react", "find the facts", ["lookup"]),
            _card("analyse", "orchestrator", "weigh them", ["lookup"]),
            _card("critique", "reasoning.analytical", "attack it"),
            registry=registry,
        )
        for doc in presets.values():
            registry.add_document(doc)
        model = ScriptedModel(tool="lookup", tool_input={"query": "q"})
        api = API.from_definition(
            fsm,
            llm_interface=model,
            targets=pipeline_targets(
                fsm, registry, tools, model, seconds=60.0, max_iterations=4
            ),
        )
        conversation_id, _ = api.start_conversation({"request": "Which database?"})
        api.run_until_terminal(conversation_id, max_steps=2000, dwell_steps=None)
        data = api.get_data(conversation_id)
        assert api.get_current_state(conversation_id) == "done", data
        assert [data[f"step_{n}_result"]["status"] for n in range(3)] == ["ok"] * 3
        seen = json.dumps(model.log)
        for text in ("find the facts", "weigh them", "attack it", "Which database?"):
            assert text in seen
        assert "Result of step research" in seen and "Result of step analyse" in seen
        api.end_conversation(conversation_id)


class TestSaveAndOpen:
    """``save_pipeline`` and ``open_pipeline`` on a manager with a library and an operator source."""

    def _lib(self, tmp_path, tools):
        lib = tmp_path / "lib"
        manager, _ = _serve(lib, tools)
        return lib, manager

    def test_a_save_writes_the_presets_and_the_fsm_and_open_reads_them_back(
        self, tmp_path, tools
    ):
        lib, manager = self._lib(tmp_path, tools)
        saved = manager.save_pipeline(_NAME, "a pipeline", _FIVE)
        assert saved["name"] == _NAME and saved["presets"] == ["pl-a", "pl-b", "pl-e"]
        fsm, presets = _compile(*_FIVE)
        assert json.loads((lib / "fsms" / "pl.json").read_text(encoding="utf-8")) == fsm
        for preset_id, doc in presets.items():
            stored = json.loads(
                (lib / "executables" / f"{preset_id}.json").read_text(encoding="utf-8")
            )
            assert stored == doc
        assert manager.open_pipeline(_NAME) == {
            "name": _NAME,
            "description": "a pipeline",
            "cards": _FIVE,
        }
        # the reload ran: a saved preset is in the shared registry and is still no frame
        registry = manager.executable_registry()
        assert (
            registry.get("pl-a") is not None and registry.resolve_target("pl-a") is None
        )
        manager.close()

    def test_the_name_is_normalised_like_every_library_name(self, tmp_path, tools):
        _, manager = self._lib(tmp_path, tools)
        assert (
            manager.save_pipeline("  Pl ", "d", [_card("a", "adapt")])["name"] == "pl"
        )
        manager.close()

    def test_a_pipeline_is_replaced_and_a_removed_card_leaves_its_inert_preset(
        self, tmp_path, tools
    ):
        lib, manager = self._lib(tmp_path, tools)
        manager.save_pipeline(_NAME, "one", _FIVE)
        manager.save_pipeline(_NAME, "two", [_FIVE[2], _FIVE[0]])
        assert manager.open_pipeline(_NAME)["cards"] == [_FIVE[2], _FIVE[0]]
        assert (lib / "executables" / "pl-b.json").exists()  # a named limit: inert
        manager.close()

    def test_a_chat_built_fsm_of_the_same_name_is_never_overwritten(
        self, tmp_path, tools
    ):
        lib, manager = self._lib(tmp_path, tools)
        save_fsm(lib, _NAME, _fsm(("one", "adapt")), inputs=("request",))
        before = (lib / "fsms" / "pl.json").read_bytes()
        with pytest.raises(
            LibraryError, match="cannot be replaced from Steps"
        ) as refused:
            manager.save_pipeline(_NAME, "d", [_card("a", "adapt")])
        assert refused.value.code == "exists"
        assert (lib / "fsms" / "pl.json").read_bytes() == before
        assert not (lib / "executables").exists()
        manager.close()

    def test_a_hand_edited_pipeline_is_no_longer_replaced_or_opened(
        self, tmp_path, tools
    ):
        lib, manager = self._lib(tmp_path, tools)
        manager.save_pipeline(_NAME, "d", _FIVE[:1])
        path = lib / "executables" / "pl-a.json"
        edited = json.loads(path.read_text(encoding="utf-8"))
        edited["requires"]["tools"] = ["lookup", "extra"]
        path.write_text(json.dumps(edited), encoding="utf-8")
        with pytest.raises(ValueError, match="not a Steps pipeline"):
            manager.open_pipeline(_NAME)
        with pytest.raises(LibraryError) as refused:
            manager.save_pipeline(_NAME, "d", _FIVE[:1])
        assert refused.value.code == "exists"
        assert json.loads(path.read_text(encoding="utf-8")) == edited
        manager.close()

    def test_a_foreign_executable_of_a_preset_name_is_not_overwritten(
        self, tmp_path, tools
    ):
        lib, manager = self._lib(tmp_path, tools)
        flow = compile_workflow(
            "Flow",
            "x",
            [{"id": "think", "run": "adapt", "reads": "input"}],
            {"adapt": "task"},
        )
        save_executable(
            lib,
            "pl-a",
            flow,
            allow={"executables": ["adapt"], "callables": [], "tools": []},
            bases=None,
        )
        before = (lib / "executables" / "pl-a.json").read_bytes()
        with pytest.raises(LibraryError, match="not a tool preset") as refused:
            manager.save_pipeline(_NAME, "d", [_card("a", "react", tools=["lookup"])])
        assert refused.value.code == "exists"
        assert (lib / "executables" / "pl-a.json").read_bytes() == before
        assert not (lib / "fsms" / "pl.json").exists()
        manager.close()

    @pytest.mark.parametrize(
        ("card", "wanted"),
        [
            (_card("a", "react", tools=["send_mail"]), "'send_mail'"),
            (_card("a", "orchestrator", tools=["ghost"]), "'ghost'"),
        ],
    )
    def test_a_flagged_or_unknown_tool_is_refused_and_nothing_is_written(
        self, tmp_path, tools, card, wanted
    ):
        lib, manager = self._lib(tmp_path, tools)
        with pytest.raises(ValueError, match=f"step 'a'.*{wanted}"):
            manager.save_pipeline(_NAME, "d", [card])
        assert not (lib / "fsms").exists() and not (lib / "executables").exists()
        manager.close()

    def test_a_tool_step_on_a_monitor_with_no_tool_source_is_refused(self, tmp_path):
        lib = tmp_path / "lib"
        manager, _ = _serve(lib)
        with pytest.raises(ValueError, match="--tools"):
            manager.save_pipeline(_NAME, "d", [_card("a", "react", tools=["lookup"])])
        manager.save_pipeline(_NAME, "d", [_card("a", "adapt")])  # tool-free needs none
        manager.close()

    def test_no_library_is_not_configured(self):
        manager = _manager()
        for call in (
            lambda: manager.save_pipeline(_NAME, "d", [_card("a", "adapt")]),
            lambda: manager.open_pipeline(_NAME),
        ):
            with pytest.raises(LibraryNotConfiguredError):
                call()

    def test_open_of_a_name_that_is_not_there_is_not_found(self, tmp_path, tools):
        _, manager = self._lib(tmp_path, tools)
        with pytest.raises(LibraryError) as missing:
            manager.open_pipeline("ghost")
        assert missing.value.code == "not_found"
        manager.close()

    def test_the_check_and_the_write_are_under_the_one_save_lock(
        self, tmp_path, tools, monkeypatch
    ):
        from fsm_llm.monitor.instance_manager import pipeline as mixin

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
