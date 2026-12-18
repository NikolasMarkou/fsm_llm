"""Plan 6790f902 step 3 (D-004, D-007): a Steps pipeline runs in the background on the manager.

``InstanceManager.run_pipeline`` reads a saved pipeline back (the gate), builds ONE interface and the
per-run targets, registers an FSM instance that hosts a ``PipelineRun`` and starts a daemon thread
that drives the conversation with ``run_until_terminal``. Every row runs on ``_Model``, a
``ScriptedModel`` whose every request can block on an event and call back, so a row decides when a
model call is "in flight" with no sleep and no network.

Interface contract of the double: ``_Model.hold()`` makes the next request wait until ``go()``;
``entered`` is set when a request arrived; ``on_call(n)`` runs inside request ``n`` (before it
answers) on the run thread; a tool file writes one line to ``lookup.calls`` beside itself each
time its body runs.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.llm import ModelNotConfiguredError
from fsm_llm.monitor.exceptions import MonitorCapacityError
from fsm_llm.monitor.instance_manager import pipeline as run_module
from fsm_llm.monitor.pipeline import load_tools
from tests.pattern_runs import ScriptedModel
from tests.test_fsm_llm_monitor.support import _manager

_NAME = "pl"
_TOOLS = '''
from pathlib import Path

from fsm_llm.agents import tool


@tool
def lookup(query: str) -> str:
    """Look up the notes."""
    with Path(__file__).with_name("lookup.calls").open("a") as handle:
        handle.write("x\\n")
    return "notes about " + query
'''
_TWO = [
    {"id": "research", "agent": "react", "task": "find the facts", "tools": ["lookup"]},
    {"id": "critique", "agent": "reasoning.analytical", "task": "weigh them"},
]
_THREE = [
    _TWO[0],
    {
        "id": "analyse",
        "agent": "orchestrator",
        "task": "split it",
        "tools": ["lookup"],
    },
    _TWO[1],
]
_WAIT = 30  # seconds a row waits for a thread: an upper bound, never a delay


class _Model(ScriptedModel):
    """A ``ScriptedModel`` that can hold a request, count it and call back from inside it."""

    def __init__(self) -> None:
        super().__init__(tool="lookup", tool_input={"query": "q"})
        self.entered = threading.Event()
        self._go = threading.Event()
        self._go.set()
        self.on_call: Any = None
        self.seen: list[Any] = []
        self.settings: dict[str, Any] = {}

    def hold(self) -> None:
        self.entered.clear()
        self._go.clear()

    def go(self) -> None:
        self._go.set()

    def _note(self, call: str, request: Any) -> None:
        super()._note(call, request)
        self.entered.set()
        if self.on_call is not None:
            self.on_call(len(self.log))
        assert self._go.wait(_WAIT), "the row never released the model"


@pytest.fixture
def model(monkeypatch):
    """The one interface ``run_pipeline`` builds, replaced by the double (it keeps the settings)."""
    double = _Model()

    def build(**settings):
        double.settings = settings
        return double

    monkeypatch.setattr(run_module, "LiteLLMInterface", build)
    return double


@pytest.fixture
def tools_dir(tmp_path) -> Path:
    path = tmp_path / "tools"
    path.mkdir()
    (path / "notes.py").write_text(_TOOLS, encoding="utf-8")
    return path


def _lookups(tools_dir: Path) -> int:
    path = tools_dir / "lookup.calls"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


@pytest.fixture
def manager(tmp_path, tools_dir):
    found, failed = load_tools(str(tools_dir))
    assert failed == ()
    made = _manager()
    made.attach_library(tmp_path / "lib")
    made.attach_tools(found)
    made.save_pipeline(_NAME, "a pipeline", _THREE)
    yield made
    made.close()


def _start(manager, **more) -> Any:
    settings = {"model": "mock-model", "seconds": 91.0, "max_tokens": 777, **more}
    return manager.run_pipeline(_NAME, "Which database?", **settings)


def _finish(inst) -> None:
    """Wait for the run thread of *inst* to end (the rows never leave one running)."""
    inst.run.thread.join(_WAIT)
    assert not inst.run.thread.is_alive()


def _statuses(manager, inst) -> list[str]:
    return [s["status"] for s in manager.pipeline_status(inst.instance_id)["steps"]]


class TestRun:
    def test_it_returns_before_the_first_model_call_and_the_status_never_waits_on_a_turn(
        self, manager, model
    ):
        model.hold()
        inst = _start(manager)
        # returned while the thread is (or will be) held inside the first request
        assert model.entered.wait(_WAIT)
        seen = manager.pipeline_status(inst.instance_id)  # a turn is in flight: no wait
        assert seen["status"] == "running" and inst.status == "running"
        assert [s["status"] for s in seen["steps"]] == ["running", "pending", "pending"]
        assert seen["name"] == _NAME and seen["answer"] is None
        assert inst.source == f"pipeline:{_NAME}"
        model.go()
        _finish(inst)

    def test_each_step_goes_pending_running_ok_and_the_run_completes_with_the_answers(
        self, manager, model, tools_dir
    ):
        ladder: list[list[str]] = []

        def note(n: int) -> None:
            now = _statuses(manager, inst_holder[0])
            if not ladder or ladder[-1] != now:
                ladder.append(now)

        inst_holder: list[Any] = []
        model.on_call = note
        model.hold()
        inst = _start(manager)
        inst_holder.append(inst)
        assert model.entered.wait(_WAIT)
        model.go()
        _finish(inst)
        done = manager.pipeline_status(inst.instance_id)
        assert done["status"] == "completed" and done["error"] is None
        assert [s["status"] for s in done["steps"]] == ["ok", "ok", "ok"]
        assert all(s["reason"] is None and s["answer"] for s in done["steps"])
        assert done["answer"] == done["steps"][-1]["answer"]
        assert ["running", "pending", "pending"] in ladder
        assert ["ok", "running", "pending"] in ladder
        assert ["ok", "ok", "running"] in ladder
        # the instance is over and keeps its conversation on view
        assert inst.status == "completed"
        assert inst.conversation_ids and set(inst.conversation_ids) == set(
            inst.ended_conversation_ids
        )
        assert _lookups(tools_dir) >= 1
        # each step got the request and every earlier answer, under labels
        seen = " ".join(str(item) for item in model.log)
        assert "Which database?" in seen and "Result of step research" in seen

    def test_the_bounds_are_the_ones_the_page_gave(self, manager, model, monkeypatch):
        spied: dict[str, Any] = {}
        run = API.run_until_terminal

        def spy(self, conversation_id, **kwargs):
            spied.update(kwargs)
            return run(self, conversation_id, **kwargs)

        monkeypatch.setattr(API, "run_until_terminal", spy)
        inst = _start(manager)
        _finish(inst)
        assert model.settings["max_tokens"] == 777 and model.settings["model"]
        assert spied["dwell_steps"] is None
        assert spied["max_steps"] == run_module.PIPELINE_MAX_STEPS
        assert spied["max_seconds"] == 91.0 * 3 + run_module.PIPELINE_SLACK_SECONDS
        assert callable(spied["before_step"])

    def test_a_spent_step_budget_is_stopped_with_the_budget_named(
        self, manager, model, monkeypatch
    ):
        monkeypatch.setattr(run_module, "PIPELINE_MAX_STEPS", 2)
        inst = _start(manager)
        _finish(inst)
        done = manager.pipeline_status(inst.instance_id)
        assert done["status"] == "stopped" and done["budget"] == "steps"
        assert "steps" in done["error"]
        assert inst.status == "failed"  # an ended instance: it can be evicted
        assert set(inst.conversation_ids) == set(inst.ended_conversation_ids)
        ended = [s["status"] for s in done["steps"]]
        assert "pending" in ended and ended[-1] != "ok"

    def test_a_failure_in_a_step_is_failed_with_the_error_and_the_step_aborted(
        self, manager, model
    ):
        def boom(n: int) -> None:
            if n >= 3:
                raise RuntimeError("the model server fell over")

        model.on_call = boom
        inst = _start(manager)
        _finish(inst)
        done = manager.pipeline_status(inst.instance_id)
        assert done["status"] == "failed"
        assert "fell over" in done["error"]
        assert done["steps"][0]["status"] in ("aborted", "failed")
        assert done["steps"][2]["status"] == "pending"
        assert inst.status == "failed"
        assert set(inst.conversation_ids) == set(inst.ended_conversation_ids)

    def test_a_cancel_stops_before_the_next_step_and_leaves_no_frame_behind(
        self, manager, model, tools_dir
    ):
        model.hold()
        inst = _start(manager)
        assert model.entered.wait(
            _WAIT
        )  # held inside the first request: a frame is pushed
        assert manager.cancel_pipeline(inst.instance_id) is True
        assert manager.cancel_pipeline(inst.instance_id) is False  # already set
        model.go()
        _finish(inst)
        done = manager.pipeline_status(inst.instance_id)
        assert done["status"] == "cancelled" and done["error"] is None
        assert [s["status"] for s in done["steps"]] == ["aborted", "pending", "pending"]
        assert done["steps"][0]["reason"] == "cancelled"
        assert inst.status == "cancelled"
        # the frame was ended with its conversation, not left refusing
        assert inst.api.list_active_conversations() == []
        assert set(inst.conversation_ids) == set(inst.ended_conversation_ids)
        # the step that was reached never got to its tool, and no later step ran
        assert _lookups(tools_dir) == 0
        assert manager.cancel_pipeline(inst.instance_id) is False  # over

    def test_a_cancel_after_a_finished_step_keeps_it_ok_and_the_rest_pending(
        self, manager, model
    ):
        inst_holder: list[Any] = []

        def cancel_in_step_two(n: int) -> None:
            if inst_holder and _statuses(manager, inst_holder[0])[:2] == [
                "ok",
                "running",
            ]:
                manager.cancel_pipeline(inst_holder[0].instance_id)

        model.hold()
        inst = _start(manager)
        inst_holder.append(inst)
        model.on_call = cancel_in_step_two
        assert model.entered.wait(_WAIT)
        model.go()
        _finish(inst)
        done = manager.pipeline_status(inst.instance_id)
        assert done["status"] == "cancelled"
        assert [s["status"] for s in done["steps"]] == ["ok", "aborted", "pending"]
        assert done["steps"][0]["answer"]

    def test_ending_the_instance_cancels_the_run_first(self, manager, model):
        model.hold()
        inst = _start(manager)
        assert model.entered.wait(_WAIT)
        run = inst.run
        threading.Timer(0.3, model.go).start()  # the call in flight ends meanwhile
        manager.end_instance(inst.instance_id)
        assert run.cancel.is_set()
        run.thread.join(_WAIT)
        assert not run.thread.is_alive()
        assert run.status == "cancelled"
        assert manager.get_instance(inst.instance_id) is None


class TestRefusals:
    def test_a_hand_edited_pipeline_never_runs(self, manager, model, tmp_path):
        path = tmp_path / "lib" / "fsms" / f"{_NAME}.json"
        text = path.read_text(encoding="utf-8")
        path.write_text(text.replace('"failed"', '"failed2"', 1), encoding="utf-8")
        with pytest.raises(ValueError, match="not a Steps pipeline"):
            _start(manager)
        assert manager.list_instances() == [] and model.log == []

    def test_no_model_no_library_and_a_blank_request_are_refused_before_anything_runs(
        self, manager, model, monkeypatch
    ):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        with pytest.raises(ModelNotConfiguredError):
            _start(manager, model=None)
        with pytest.raises(ValueError, match="request"):
            manager.run_pipeline(_NAME, "  ", model="m", seconds=5.0, max_tokens=50)
        with pytest.raises(Exception, match="library"):
            _manager().run_pipeline(_NAME, "x", model="m", seconds=5.0, max_tokens=50)
        assert manager.list_instances() == [] and model.log == []

    def test_a_tool_the_source_lost_is_refused_naming_it_with_no_model_call(
        self, tmp_path, tools_dir, model
    ):
        # the operator restarted without --tools: the saved pipeline cannot run
        found, _ = load_tools(str(tools_dir))
        first = _manager()
        first.attach_library(tmp_path / "lib")
        first.attach_tools(found)
        first.save_pipeline(_NAME, "d", _TWO)
        first.close()
        second = _manager()
        second.attach_library(tmp_path / "lib")
        with pytest.raises(ValueError, match="--tools"):
            _start(second)
        assert model.log == [] and second.list_instances() == []
        second.close()

    def test_status_and_cancel_know_only_a_pipeline_instance(self, manager, model):
        with pytest.raises(KeyError):
            manager.pipeline_status("nope")
        plain = manager.launch_fsm(
            fsm_json={
                "name": "x",
                "description": "d",
                "initial_state": "a",
                "states": {
                    "a": {
                        "id": "a",
                        "description": "d",
                        "purpose": "p",
                        "response_instructions": "hi",
                    }
                },
            },
            model="mock-model",
        )
        with pytest.raises(TypeError):
            manager.pipeline_status(plain.instance_id)
        with pytest.raises(TypeError):
            manager.cancel_pipeline(plain.instance_id)


class TestCapacity:
    def test_a_running_pipeline_is_never_evicted_and_a_full_manager_refuses(
        self, tmp_path, tools_dir, model
    ):
        found, _ = load_tools(str(tools_dir))
        manager = _manager(max_instances=1)
        manager.attach_library(tmp_path / "lib")
        manager.attach_tools(found)
        manager.save_pipeline(_NAME, "d", _TWO)
        model.hold()
        first = _start(manager)
        assert model.entered.wait(_WAIT)
        with pytest.raises(MonitorCapacityError):
            _start(manager)
        assert manager.get_instance(first.instance_id) is first
        assert first.status == "running"
        model.go()
        _finish(first)
        # a finished one makes room: the next run evicts it
        second = _start(manager)
        _finish(second)
        assert manager.get_instance(first.instance_id) is None
        manager.close()

    def test_runs_count_against_the_running_agent_cap(self, tmp_path, tools_dir, model):
        found, _ = load_tools(str(tools_dir))
        manager = _manager(max_running_agents=1)
        manager.attach_library(tmp_path / "lib")
        manager.attach_tools(found)
        manager.save_pipeline(_NAME, "d", _TWO)
        model.hold()
        first = _start(manager)
        assert model.entered.wait(_WAIT)
        with pytest.raises(MonitorCapacityError, match="running"):
            _start(manager)
        assert len(manager.list_instances()) == 1
        model.go()
        _finish(first)
        _finish(_start(manager))  # over: room again
        manager.close()

    def test_a_thread_that_cannot_start_leaves_no_ghost_instance(
        self, manager, model, monkeypatch
    ):
        def refuse(self):
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(threading.Thread, "start", refuse)
        with pytest.raises(RuntimeError, match="new thread"):
            _start(manager)
        assert manager.list_instances() == []
