from __future__ import annotations

"""Tests for fsm_llm.monitor.instance_manager."""

import threading
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest

from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult
from fsm_llm.monitor.collector import EventCollector, redact_context
from fsm_llm.monitor.definitions import MonitorConfig, StubToolConfig
from fsm_llm.monitor.exceptions import MonitorCapacityError
from fsm_llm.monitor.instance_manager import (
    InstanceManager,
    ManagedAgent,
    ManagedFSM,
    snapshot_from_api,
)
from fsm_llm.monitor.instance_manager import agent as agent_mod
from tests.test_fsm_llm_monitor.support import QuickAgent, _manager


class TestManagedClasses:
    """Test the Managed* classes have correct defaults and UTC datetimes."""


class TestInstanceManager:
    """Test InstanceManager core methods."""

    def _make_manager(self) -> InstanceManager:
        mgr = InstanceManager(config=MonitorConfig())
        # Clean up loguru sink to avoid test pollution
        mgr.global_collector.cleanup()
        return mgr

    def test_list_instances_empty(self):
        mgr = self._make_manager()
        assert mgr.list_instances() == []

    def test_get_metrics_empty(self):
        mgr = self._make_manager()
        metrics = mgr.get_metrics()
        assert metrics.total_events == 0

    def test_get_events_empty(self):
        mgr = self._make_manager()
        assert mgr.get_events() == []

    def test_end_instance_nonexistent_raises(self):
        mgr = self._make_manager()
        import pytest

        with pytest.raises(KeyError):
            mgr.end_instance("nonexistent")

    def test_get_fsm_raises_for_missing(self):
        mgr = self._make_manager()
        import pytest

        with pytest.raises(KeyError):
            mgr._get_fsm("nonexistent")

    def test_get_agent_raises_for_missing(self):
        mgr = self._make_manager()
        import pytest

        with pytest.raises(KeyError):
            mgr._get_agent("nonexistent")

    def test_resolve_fsm_data_none(self):
        mgr = self._make_manager()
        assert mgr._resolve_fsm_data(None, None) is None

    def test_resolve_fsm_data_invalid_preset(self):
        mgr = self._make_manager()
        import pytest

        with pytest.raises(ValueError):
            mgr._resolve_fsm_data("../../../etc/passwd", None)

    def test_get_type_raises_for_wrong_type(self):
        mgr = self._make_manager()
        import pytest

        # Manually inject an agent instance
        agent = ManagedAgent(instance_id="ag1")
        with mgr._lock:
            mgr._instances["ag1"] = agent

        with pytest.raises(TypeError):
            mgr._get_fsm("ag1")


def _api_with_conversations(collected_data=None):
    """A mock API with two active conversations sitting in state ``greeting``."""
    api = MagicMock()
    api.list_active_conversations.return_value = ["c1", "c2"]
    api.get_stack_depth.return_value = 1
    api.fsm_manager.get_complete_conversation.return_value = {
        "current_state": {
            "id": "greeting",
            "description": "Greet user",
            "is_terminal": False,
        },
        "collected_data": collected_data or {"name": "Alice"},
        "conversation_history": [{"user": "Hi"}, {"system": "Hello!"}],
        "last_extraction_response": None,
        "last_transition_decision": None,
        "last_response_generation": None,
    }
    return api


class TestAttachApi:
    """`InstanceManager.attach_api`: show an API the caller created."""

    def _manager(self, **config):
        mgr = InstanceManager(config=MonitorConfig(**config))
        mgr.global_collector.cleanup()
        return mgr

    def test_listing_failure_of_the_attached_api_is_not_raised(self):
        api = _api_with_conversations()
        api.list_active_conversations.side_effect = RuntimeError("boom")
        mgr = self._manager()
        mgr.attach_api(api)
        assert mgr.get_active_conversations() == []

    def test_snapshot_failure_of_the_attached_api_is_none(self):
        api = _api_with_conversations()
        api.fsm_manager.get_complete_conversation.side_effect = RuntimeError("fail")
        mgr = self._manager()
        mgr.attach_api(api)
        assert mgr.get_conversation_snapshot("c1") is None

    def test_failed_registration_raises_and_keeps_the_previous_api(self):
        import pytest

        from fsm_llm.monitor.exceptions import MonitorConnectionError

        mgr = self._manager()
        mgr.attach_api(_api_with_conversations())
        broken = _api_with_conversations()
        broken.list_active_conversations.return_value = ["other"]
        broken.register_handler.side_effect = RuntimeError("no handlers here")

        with pytest.raises(MonitorConnectionError, match="no handlers here"):
            mgr.attach_api(broken)
        assert mgr.get_active_conversations() == ["c1", "c2"]


class TestSnapshotInternalKeyHiding:
    """`show_internal_keys=False` must actually hide the whole internal class.

    Pins step 3 of plan-2026-07-20T040150-876e7164 (F-13). This was the
    CONFIRMED leak: the dashboard's "hide internal keys" knob used a
    case-sensitive `k.startswith("_")` check, so `system_`/`internal_`/`__`
    keys were rendered in `ConversationSnapshot.context_data` regardless.
    """

    @staticmethod
    def _api_with_context(context_data):
        api = MagicMock()
        api.fsm_manager.get_complete_conversation.return_value = {
            "current_state": {"id": "collect", "description": "Collecting"},
            "collected_data": context_data,
            "conversation_history": [],
            "last_extraction_response": None,
            "last_transition_decision": None,
            "last_response_generation": None,
        }
        api.get_stack_depth.return_value = 0
        return api

    _MIXED_CONTEXT: ClassVar[dict[str, str]] = {
        "order_id": "A-1",
        "_private": "no",
        "system_password": "hunter2",
        "internal_token": "tok",
        "__dunder": "no",
        "System_Password": "hunter2",
        "Internal_token": "tok",
        "SYSTEM_secret": "shh",
    }


class TestConversationCaching:
    """Test ended conversation cache behavior."""


class TestInstanceManagerListFilter:
    """Test list_instances with type filtering."""

    def test_get_active_conversations_empty(self):
        mgr = InstanceManager(config=MonitorConfig())
        mgr.global_collector.cleanup()
        assert mgr.get_active_conversations() == []


class TestDestroyInstance:
    """Test instance destruction behavior."""

    def test_end_instance_agent_cancels(self):
        mgr = InstanceManager(config=MonitorConfig())
        mgr.global_collector.cleanup()

        agent = ManagedAgent(instance_id="ag1")
        from fsm_llm.monitor.collector import EventCollector

        collector = EventCollector()
        with mgr._lock:
            mgr._instances["ag1"] = agent
            mgr._collectors["ag1"] = collector

        mgr.end_instance("ag1")
        assert agent.status == "cancelled"
        assert agent.cancel_event.is_set()
        # Instance should be removed
        assert mgr.get_instance("ag1") is None


class TestActivitySnapshots:
    """Tests for the unified activity snapshot aggregation."""

    def test_empty_activity(self):
        mgr = InstanceManager()
        mgr.global_collector.cleanup()
        items = mgr.get_all_activity_snapshots()
        assert items == []


class TestFindExamplesDir:
    """``find_examples_dir`` counts directories from the file that performs the
    read (``instance_manager/examples.py``, four below the repo root); a wrong
    depth does not raise, it returns ``None`` and the dashboard lists no
    presets (plan d454fd62 step 93)."""

    @staticmethod
    def _module_file():
        import inspect
        from pathlib import Path

        from fsm_llm.monitor.instance_manager import find_examples_dir

        return Path(inspect.getsourcefile(find_examples_dir)).resolve()

    @staticmethod
    def _load_copy_at(path):
        """Load a copy of the real module from ``path`` (so its ``__file__`` is
        ``path``) and return its ``find_examples_dir``."""
        import importlib.util

        source = TestFindExamplesDir._module_file().read_text(encoding="utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("_zz_examples_probe", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.find_examples_dir

    def test_the_directory_found_is_a_real_non_empty_examples_tree(self):
        from fsm_llm.monitor.instance_manager import find_examples_dir

        found = find_examples_dir()
        assert found is not None and found.is_dir()
        assert (found / "basic").is_dir()
        assert list(found.glob("*/*/fsm.json")), "examples/ holds no FSM presets"

    def test_a_layout_with_no_examples_dir_returns_none_without_raising(self, tmp_path):
        # The installed (wheel) layout: nothing named ``examples`` is there.
        probe = (
            tmp_path.resolve()
            / "lib"
            / "site-packages"
            / "fsm_llm"
            / "monitor"
            / "instance_manager"
            / "examples.py"
        )
        assert self._load_copy_at(probe)() is None

    def test_load_preset_json_with_no_examples_dir_raises_file_not_found(
        self, monkeypatch
    ):
        from fsm_llm.monitor.instance_manager import examples

        monkeypatch.setattr(examples, "find_examples_dir", lambda: None)
        with pytest.raises(FileNotFoundError, match="Examples directory not found"):
            examples.load_preset_json("basic/form_filling/fsm.json")


class TestDisabledAgentTypes:
    """A type that a form cannot supply (a Python object, two strings, a chain) or that
    cannot work is not launchable: the rule of D-006 of plan 659c07c3 decides, never a table."""

    def _make_manager(self) -> InstanceManager:
        mgr = InstanceManager(config=MonitorConfig())
        mgr.global_collector.cleanup()
        return mgr


class TestAgentConcurrencyHardening:
    """Snapshot-under-lock + dead-thread resolution (plan Step 4, D-003)."""

    def _make_manager(self) -> InstanceManager:
        mgr = InstanceManager(config=MonitorConfig())
        mgr.global_collector.cleanup()
        return mgr

    def _inject_agent(self, mgr, inst):
        from fsm_llm.monitor.collector import EventCollector

        with mgr._lock:
            mgr._instances[inst.instance_id] = inst
            mgr._collectors[inst.instance_id] = EventCollector()

    def test_dead_cancelling_thread_resolves_to_cancelled(self):
        mgr = self._make_manager()
        inst = ManagedAgent(instance_id="a1")
        inst.status = "cancelling"
        inst.cancel_event.set()
        inst.thread = MagicMock()
        inst.thread.is_alive.return_value = False
        self._inject_agent(mgr, inst)

        status = mgr.get_agent_status("a1")
        assert status["status"] == "cancelled"

    def test_dead_running_thread_without_result_is_failed(self):
        mgr = self._make_manager()
        inst = ManagedAgent(instance_id="a2")
        inst.status = "running"
        inst.thread = MagicMock()
        inst.thread.is_alive.return_value = False
        self._inject_agent(mgr, inst)

        status = mgr.get_agent_status("a2")
        assert status["status"] == "failed"

    def test_get_agent_result_distinguishes_failed_from_running(self):
        mgr = self._make_manager()
        failed = ManagedAgent(instance_id="f1")
        failed.status = "failed"
        failed.error = "boom"
        self._inject_agent(mgr, failed)
        running = ManagedAgent(instance_id="r1")
        running.status = "running"
        self._inject_agent(mgr, running)

        fr = mgr.get_agent_result("f1")
        rr = mgr.get_agent_result("r1")
        assert fr["status"] == "failed"
        assert fr["error"] == "boom"
        assert rr["status"] == "running"
        assert rr["error"] == "Agent has not completed yet"

    def test_dashboard_config_version_increments_under_lock(self):
        from fsm_llm.monitor.definitions import DashboardConfig

        mgr = self._make_manager()
        v0 = mgr.dashboard_config_version
        mgr.dashboard_config = DashboardConfig()
        assert mgr.dashboard_config_version == v0 + 1


class TestStubToolExecution:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-024 (review W5): the stub
    tools a launched agent gets (``stub_fn(**kwargs)``, no schema) must run."""


# should_terminate is grounded only by the tool observation, so the scripted
# run is: think (pick the tool), act (run it), think (conclude), conclude.
_REACT_FACTS: dict = {
    "tool_name": ("lookup", "capital"),
    "tool_input": ({"query": "capital of France"}, "capital"),
    "should_terminate": (True, "is Paris"),
}
_REACT_TASK = "What is the capital of France?"
_REACT_ANSWER = "The capital of France is Paris."

_CHAT_FSM: dict = {
    "name": "NameCapture",
    "description": "Ask for a name, then greet",
    "initial_state": "ask",
    "persona": "A friendly assistant",
    "states": {
        "ask": {
            "id": "ask",
            "description": "Ask for the name",
            "purpose": "Learn the user's name",
            "response_instructions": "Ask for the user's name",
            "required_context_keys": ["name"],
            "transitions": [
                {
                    "target_state": "greet",
                    "description": "The name is known",
                    "conditions": [
                        {
                            "description": "name was given",
                            "requires_context_keys": ["name"],
                            "logic": {"!!": [{"var": "name"}]},
                        }
                    ],
                }
            ],
        },
        "greet": {
            "id": "greet",
            "description": "Greet by name",
            "purpose": "Greet the user",
            "response_instructions": "Greet the user by name",
        },
    },
}


def _event_path(collector) -> list[str]:
    """Event kinds oldest first; a transition as ``kind:source>target``."""
    return [
        f"{e.event_type}:{e.source_state}>{e.target_state}"
        if e.event_type == "state_transition"
        else e.event_type
        for e in reversed(collector.get_events(limit=0))
    ]


class TestAgentRunEventsOnTheCoreLoop:
    """plan-2026-09-30T062855-07ad3f8c step 14: a launched agent runs on
    core's bounded run (no user turns); the priority-9999 observers injected
    through ``handlers=`` still see one event per timing per step. The pinned
    sequence is the one the same scripted run produced at d4b1626, where the
    agent sent a "Continue." turn per step. The FSM chat path stays on
    ``converse``."""

    def _launch(self, monkeypatch):
        import pytest

        pytest.importorskip("fsm_llm.agents")
        from fsm_llm.monitor.definitions import StubToolConfig
        from fsm_llm.monitor.instance_manager import agent as agent_mod
        from fsm_llm.testing import PromptGroundedLLM

        llm = PromptGroundedLLM(facts=_REACT_FACTS, default_response=_REACT_ANSWER)
        real = agent_mod.create_agent
        monkeypatch.setattr(
            agent_mod, "create_agent", lambda p, **kw: real(p, llm_interface=llm, **kw)
        )
        mgr = InstanceManager(config=MonitorConfig())
        mgr.global_collector.cleanup()
        managed = mgr.launch_agent(
            agent_type="react",
            task=_REACT_TASK,
            tools_config=[
                StubToolConfig(
                    name="lookup",
                    description="Look up a fact",
                    stub_response=_REACT_ANSWER,
                )
            ],
        )
        managed.thread.join(10)
        assert not managed.thread.is_alive(), "agent thread did not finish"
        return mgr, managed, llm


class TestDestroyClosesBeforeUnregister:
    """F-MO-01: the manager closes a managed FSM's API while the global
    collector's handlers are still active, so END_CONVERSATION reaches it."""

    def _live_manager(self, monkeypatch):
        from fsm_llm import API
        from fsm_llm.monitor.instance_manager import fsm as fsm_mod
        from fsm_llm.testing import MockLLM2Interface

        llm = MockLLM2Interface(response_text="What is your name?")
        real_from_definition = API.from_definition

        def _from_definition(definition, **kwargs):
            return real_from_definition(definition, llm_interface=llm)

        monkeypatch.setattr(fsm_mod.API, "from_definition", _from_definition)
        mgr = InstanceManager(config=MonitorConfig())
        mgr.global_collector.cleanup()
        inst = mgr.launch_fsm(fsm_json=_CHAT_FSM)
        conv_id, _ = mgr.start_conversation(inst.instance_id)
        return mgr, inst, conv_id


class _Secretive:
    def __str__(self) -> str:
        return "password=hunter2"


def _snapshot_api(collected: dict[str, Any], extraction: Any = None) -> MagicMock:
    api = MagicMock()
    api.fsm_manager.get_complete_conversation.return_value = {
        "current_state": {"id": "s", "description": "", "is_terminal": False},
        "collected_data": collected,
        "conversation_history": [],
        "last_extraction_response": extraction,
        "last_transition_decision": None,
        "last_response_generation": None,
    }
    api.get_stack_depth.return_value = 1
    return api


class TestRedaction:
    def test_snapshot_context_drops_secrets_and_never_calls_str(self):
        out = EventCollector.snapshot_context(
            {
                "answer": "42",
                "password": "hunter2",
                "api_key": "sk-abcdefghijklmnopqrstuvwxyz0123",
                "obj": _Secretive(),
                "nested": {"token": "abc123secretvalue", "ok": 1},
            }
        )
        assert out["answer"] == "42"
        assert "password" not in out
        assert "api_key" not in out
        assert "hunter2" not in out.get("obj", "")
        assert out["obj"] == "<redacted:_Secretive>"
        assert "abc123secretvalue" not in out["nested"]

    def test_redact_context_nested_internal_and_secret(self):
        data = {"user": {"system_flag": "x", "name": "Ada", "password": "p"}}
        assert redact_context(data) == {"user": {"name": "Ada"}}
        assert redact_context(data, drop_internal=False) == {
            "user": {"system_flag": "x", "name": "Ada"}
        }

    def test_snapshot_redacts_nested_values_and_last_extraction(self):
        snap = snapshot_from_api(
            _snapshot_api(
                {"profile": {"password": "p", "city": "Oslo"}},
                extraction={"extracted_data": {"api_key": "sk-1234567890abcdef"}},
            ),
            "c1",
        )
        assert snap.context_data == {"profile": {"city": "Oslo"}}
        assert "api_key" not in snap.last_extraction["extracted_data"]

    def test_agent_result_redacts_final_context_and_tool_params(self):
        mgr = _manager()
        agent = ManagedAgent("a1")
        agent.result = RunResult(
            status=Status.OK,
            answer="ok",
            outputs={"answer": "ok", "api_key": "sk-1234567890abcdef"},
            detail={
                "iterations_used": 1,
                "trace": {
                    "tool_calls": [
                        {
                            "tool_name": "login",
                            "parameters": {"user": "ada", "password": "p"},
                        }
                    ],
                    "total_iterations": 1,
                },
            },
        )
        agent.status = "completed"
        mgr._instances["a1"] = agent
        result = mgr.get_agent_result("a1")
        assert "api_key" not in result["final_context"]
        assert result["tools_used"][0]["parameters"] == {"user": "ada"}

    def test_get_agent_result_has_no_trace_steps_key(self):
        """A finished run's result carries what the drawer reads (answer, success,
        tools_used, final_context) and no ``trace_steps``: the trace has no
        steps, so the key was an always-empty list nothing read (plan 9283c1fd
        step 5)."""
        mgr = _manager()
        agent = ManagedAgent("a1")
        agent.result = RunResult(
            status=Status.OK,
            answer="ok",
            outputs={"answer": "ok"},
            detail={
                "iterations_used": 1,
                "trace": {
                    "tool_calls": [{"tool_name": "lookup", "parameters": {"q": "x"}}],
                    "total_iterations": 1,
                },
            },
        )
        agent.status = "completed"
        mgr._instances["a1"] = agent
        result = mgr.get_agent_result("a1")
        assert "trace_steps" not in result
        assert result["answer"] == "ok" and result["success"] is True
        assert result["total_iterations"] == 1
        assert result["tools_used"] == [
            {"tool_name": "lookup", "parameters": {"q": "x"}}
        ]
        assert result["final_context"] == {"answer": "ok"}

    def test_no_trace_steps_reader_in_the_monitor_tree(self):
        """Nothing under ``fsm_llm/monitor`` (python, js, html, css, md) names
        ``trace_steps``: the producer and its one reader went together."""
        from pathlib import Path

        import fsm_llm.monitor as monitor_pkg

        root = Path(monitor_pkg.__file__).parent
        hits = [
            path.relative_to(root).as_posix()
            for path in root.rglob("*")
            if path.is_file()
            and path.suffix in {".py", ".js", ".html", ".css", ".md"}
            and "trace_steps" in path.read_text(encoding="utf-8")
        ]
        assert hits == []


class TestCancelAgent:
    def test_cancel_after_completion_is_noop(self):
        mgr = _manager()
        agent = ManagedAgent("a1")
        agent.status = "completed"
        agent.result = MagicMock(answer="done", success=True, final_context={})
        mgr._instances["a1"] = agent
        assert mgr.cancel_agent("a1") is False
        assert mgr.get_agent_status("a1")["status"] == "completed"
        assert mgr.get_agent_result("a1")["answer"] == "done"

    def test_cancel_running_agent_emits_once(self):
        mgr = _manager()
        agent = ManagedAgent("a1")
        release = threading.Event()
        agent.thread = threading.Thread(target=release.wait, daemon=True)
        agent.thread.start()
        mgr._instances["a1"] = agent
        assert mgr.cancel_agent("a1") is True
        assert mgr.cancel_agent("a1") is False
        release.set()
        cancelled = mgr.get_metrics().events_per_type.get("agent_cancelled", 0)
        assert cancelled == 1
        mgr.global_collector.cleanup()


def _fsm(mgr: InstanceManager, iid: str, api: Any = None) -> ManagedFSM:
    inst = ManagedFSM(iid, api or MagicMock())
    mgr._instances[iid] = inst
    return inst


class TestFSMLifecycle:
    def test_end_unknown_conversation_is_key_error(self):
        mgr = _manager()
        _fsm(mgr, "f1")
        with pytest.raises(KeyError):
            mgr.end_conversation("f1", "nope")

    def test_capacity_error_when_everything_is_active(self):
        mgr = InstanceManager(config=MonitorConfig(max_instances=1))
        mgr.global_collector.cleanup()
        _fsm(mgr, "live")
        with pytest.raises(MonitorCapacityError):
            mgr._make_room()


_STUB = StubToolConfig(name="lookup", description="d", stub_response="R")


def _patch_agent(monkeypatch, cls) -> None:
    """The monitor builds ``cls`` (a double taking the launch kwargs) for every id."""
    monkeypatch.setattr(agent_mod, "create_agent", lambda pattern, **kw: cls(**kw))


def _finished_fsm(mgr: InstanceManager, instance_id: str = "old") -> ManagedFSM:
    inst = ManagedFSM(instance_id=instance_id, api=MagicMock())
    inst.status = "completed"
    mgr._instances[instance_id] = inst
    return inst


class _BlockingAgent:
    release = threading.Event()

    def __init__(self, **kwargs):
        pass

    def run(self, task):
        _BlockingAgent.release.wait(5)
        return SimpleNamespace(success=True, answer="", trace=None, final_context={})


class TestFailedLaunchKeepsFinishedInstance:
    """F-MI-01: eviction runs only after everything that can fail."""

    def test_invalid_fsm_launch_evicts_nothing(self):
        mgr = _manager(max_instances=1)
        _finished_fsm(mgr)
        with pytest.raises(ValueError):
            mgr.launch_fsm(fsm_json={"bad": 1})
        assert [i.instance_id for i in mgr.list_instances()] == ["old"]

    def test_invalid_agent_config_evicts_nothing(self):
        mgr = _manager(max_instances=1)
        _finished_fsm(mgr)
        with pytest.raises(ValueError):
            mgr.launch_agent(task="t", tools_config=[_STUB], max_iterations=0)
        assert [i.instance_id for i in mgr.list_instances()] == ["old"]


class TestTerminalSendKeepsTheConversationOpenWhenEndFails:
    """F-MI-05: a conversation counts as ended only after the core ended it."""

    def _fsm_with_failing_end(self, mgr: InstanceManager) -> ManagedFSM:
        inst = ManagedFSM(instance_id="f1", api=MagicMock())
        inst.api.converse.return_value = "bye"
        inst.api.get_current_state.return_value = "end"
        inst.api.has_conversation_ended.return_value = True
        inst.api.end_conversation.side_effect = RuntimeError("busy")
        inst.conversation_ids = ["c1"]
        mgr._instances["f1"] = inst
        return inst

    def test_end_conversation_raises_and_does_not_mark_it_either(self):
        mgr = _manager()
        inst = self._fsm_with_failing_end(mgr)
        with pytest.raises(RuntimeError):
            mgr.end_conversation("f1", "c1")
        assert inst.ended_conversation_ids == set()


class TestAnEndHandlerErrorAfterTheTeardownStillMarksTheConversationEnded:
    """A2 caller verdict (plan d8354ea3): ``API.end_conversation`` raises an END handler error
    AFTER the teardown. The conversation is gone, so the monitor records it as ended and
    completes the instance; the error still reaches the caller."""

    def _fsm(self, mgr: InstanceManager, *, still_active: bool) -> ManagedFSM:
        from fsm_llm.handlers import HandlerExecutionError

        inst = ManagedFSM(instance_id="f1", api=MagicMock())
        inst.api.end_conversation.side_effect = HandlerExecutionError(
            "end_boom", RuntimeError("boom")
        )
        inst.api.list_active_conversations.return_value = ["c1"] if still_active else []
        inst.conversation_ids = ["c1"]
        mgr._instances["f1"] = inst
        return inst

    def test_the_conversation_is_marked_ended_and_the_error_is_raised(self):
        from fsm_llm.handlers import HandlerExecutionError

        mgr = _manager()
        inst = self._fsm(mgr, still_active=False)
        with pytest.raises(HandlerExecutionError):
            mgr.end_conversation("f1", "c1")
        assert inst.ended_conversation_ids == {"c1"}
        assert inst.status == "completed"
        assert inst.ending_conversation_ids == set()


class TestOtelReenableDoesNotExportTwice:
    """F-MI-09: a wrapper another exporter has superseded stays inert."""


class TestInstanceEventFeed:
    """F-MI-10: an instance's own collector sees its lifecycle events."""


class TestCloseTearsDownEveryInstanceType:
    """F-MI-13: close() does what end_instance() does for agents, not only
    for FSMs."""

    def test_close_sets_the_agent_cancel_flag(self, monkeypatch):
        _BlockingAgent.release.clear()
        _patch_agent(monkeypatch, _BlockingAgent)
        mgr = _manager()
        managed = mgr.launch_agent(task="t", tools_config=[_STUB])
        try:
            mgr.close()
            assert managed.cancel_event.is_set()
        finally:
            _BlockingAgent.release.set()
            managed.thread.join(5)


_PACKAGE = "fsm_llm.monitor.instance_manager"

#: public name -> the module of the package that defines it (plan d454fd62 step 93)
_MODULE_OF = {
    "InstanceManager": "manager",
    "ManagedAgent": "managed",
    "ManagedFSM": "managed",
    "find_examples_dir": "examples",
    "load_preset_json": "examples",
    "monitor_handlers_on": "handlers",
    "read_json_file": "examples",
    "register_monitor_handlers": "handlers",
    "snapshot_from_api": "snapshots",
    "unregister_monitor_handlers": "handlers",
    "validate_preset_id": "examples",
}

#: every method and property of the old single-module ``InstanceManager``, plus the ones
#: added since (a new one is added here and owned by one mixin or the shell)
_OLD_MEMBERS = frozenset(
    {
        "__init__",
        "_active_owners",
        "_agent_catalog",
        "_attach_all",
        "_cache_ended_conversation",
        "_catalog_held",
        "_check_agent_capacity",
        "_check_instance_room",
        "_close_fsm_api",
        "_copy_progress",
        "_emit_agent_run_events",
        "_emit_event",
        "_ended_snapshot",
        "_evict_retired_roles",
        "_finish_conversation",
        "_get_agent",
        "_get_fsm",
        "_library_root",
        "_get_typed",
        "_held_by_instance",
        "_make_room",
        "_mark_conversation_ended",
        "_new_collector",
        "_owner_snapshot",
        "_reconcile_agent",
        "_record_event",
        "_register_fsm",
        "_register_instance",
        "_resolve_fsm_data",
        "_run_agent",
        "_run_of",
        "_run_pipeline",
        "_setup_loguru_sink",
        "_snapshot_from_api",
        "_successor",
        "_teardown",
        "_usage_found",
        "_usage_total",
        "agent_preview",
        "agent_progress",
        "agent_types",
        "attach_api",
        "attach_event_log",
        "attach_executables",
        "attach_library",
        "attach_okf",
        "attach_roles",
        "attach_skills",
        "attach_tools",
        "cancel_agent",
        "cancel_pipeline",
        "close",
        "closed",
        "config",
        "dashboard_config",
        "dashboard_config_version",
        "end_conversation",
        "end_instance",
        "event_log",
        "executable_registry",
        "executables",
        "get_active_conversations",
        "get_agent_result",
        "get_agent_status",
        "get_all_activity_snapshots",
        "get_all_conversation_snapshots",
        "get_capabilities",
        "get_conversation_snapshot",
        "get_events",
        "get_fsm_conversations",
        "get_instance",
        "get_instance_collector",
        "get_metrics",
        "global_collector",
        "launch_agent",
        "launch_fsm",
        "library",
        "library_reserved_ids",
        "list_instances",
        "okf_root",
        "open_pipeline",
        "pipeline_status",
        "reload_executables",
        "roles",
        "run_pipeline",
        "save_pipeline",
        "send_message",
        "skills_root",
        "start_conversation",
        "tools",
    }
)


def _package_dir():
    from pathlib import Path

    import fsm_llm.monitor.instance_manager as facade

    return Path(facade.__file__).parent


class TestInstanceManagerPackageLayout:
    """``monitor/instance_manager.py`` is a package at the same dotted path:
    ``InstanceManager`` is a shell over five mixins, the ``Managed*`` classes
    sit in one module, a private name lives in its defining module."""

    def test_every_decision_anchor_sits_with_the_code_it_constrains(self):
        # token -> module -> count
        expected = {
            "plan-2026-11-25T145435-659c07c3/D-009": {"agent": 1},
            "plan_2026-05-29_0c00a594/D-003": {"agent": 2, "manager": 1},
            "plan-2026-07-20T040150-876e7164/D-003": {"snapshots": 1},
            "plan-2026-09-12T065608-089d0ec7/D-007": {"lifecycle": 1},
            "plan-2026-09-12T135914-45a654de/D-017": {"snapshots": 1},
            "plan-2026-09-28T090000-3c9e41d2/D-002": {"snapshots": 1},
            "plan-2026-09-28T090000-3c9e41d2/D-003": {"handlers": 1},
            "plan-2026-11-05T134105-5ed71cf2/D-015": {"lifecycle": 1},
            "plan-2026-11-05T185903-5980fbb7/D-005": {"lifecycle": 1},
        }
        texts = {
            path.stem: path.read_text(encoding="utf-8")
            for path in _package_dir().glob("*.py")
        }
        for token, where in expected.items():
            found = {stem: text.count(token) for stem, text in texts.items()}
            assert {s: n for s, n in found.items() if n} == where, token

    def test_a_log_record_is_named_after_the_module_that_logs_it(self):
        from loguru import logger

        records: list[tuple[str, str, str]] = []
        logger.enable("fsm_llm")
        sink = logger.add(
            lambda m: records.append(
                (m.record["name"], m.record["module"], m.record["message"])
            ),
            level="DEBUG",
            format="{message}",
        )
        try:
            # lifecycle: a managed FSM whose API fails to list its conversations
            mgr = _manager()
            api = MagicMock()
            api.list_active_conversations.side_effect = RuntimeError("closed")
            _fsm(mgr, "f1", api)
            mgr.end_instance("f1")
            # snapshots: the attached API fails to list its conversations
            mgr = _manager()
            attached = MagicMock()
            attached.list_active_conversations.side_effect = RuntimeError("gone")
            mgr._attached_api = attached
            mgr.get_active_conversations()
            # fsm: the conversation ends but its end is refused
            mgr = _manager()
            inst = ManagedFSM(instance_id="f2", api=MagicMock())
            inst.api.has_conversation_ended.return_value = True
            inst.api.end_conversation.side_effect = RuntimeError("busy")
            inst.conversation_ids = ["c1"]
            mgr._instances["f2"] = inst
            mgr.send_message("f2", "c1", "hi")
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")

        def logged_by(prefix: str) -> tuple[str, str]:
            return next((n, m) for n, m, text in records if text.startswith(prefix))

        assert logged_by("Failed to close FSM API of instance") == (
            f"{_PACKAGE}.lifecycle",
            "lifecycle",
        )
        assert logged_by("Failed to list attached API conversations") == (
            f"{_PACKAGE}.snapshots",
            "snapshots",
        )
        assert logged_by("Failed to end terminal conversation") == (
            f"{_PACKAGE}.fsm",
            "fsm",
        )


class TestInstanceManagerEdgesOfTheSplit:
    """Edges of ``InstanceManager`` that no test pinned before the split and
    that the mutation proof of step 93 reached (D-001)."""

    def test_a_lexical_dot_dot_in_a_preset_id_is_refused_even_inside_the_tree(self):
        # ``sub/../x`` resolves INSIDE the examples directory: only the lexical
        # pre-check refuses it, not the confinement test.
        from fsm_llm.monitor.instance_manager import (
            find_examples_dir,
            validate_preset_id,
        )

        base = find_examples_dir()
        for preset_id in (
            "basic/../basic/form_filling/fsm.json",
            "../examples/basic/form_filling/fsm.json",
            "/etc/passwd",
        ):
            with pytest.raises(ValueError, match="Invalid preset ID"):
                validate_preset_id(preset_id, base)
        assert validate_preset_id("basic/form_filling/fsm.json", base).is_file()

    def test_ending_a_running_agent_marks_it_cancelled_and_destroyed(self):
        mgr = _manager()
        agent = ManagedAgent(instance_id="a_run")
        mgr._instances["a_run"] = agent
        mgr._collectors["a_run"] = EventCollector()
        mgr.end_instance("a_run")
        assert agent.status == "cancelled"
        assert agent.cancel_event.is_set()
        assert mgr.get_instance("a_run") is None

    def test_a_cancelled_but_running_agent_is_cancelling_and_holds_its_slot(self):
        mgr = _manager(max_running_agents=1)
        agent = ManagedAgent("a1")
        release = threading.Event()
        agent.thread = threading.Thread(target=release.wait, daemon=True)
        agent.thread.start()
        mgr._instances["a1"] = agent
        try:
            assert mgr.cancel_agent("a1") is True
            assert agent.status == "cancelling"
            assert agent.cancel_event.is_set()
            assert mgr.get_agent_status("a1")["status"] == "cancelling"
            with pytest.raises(MonitorCapacityError, match="1 agents are already"):
                mgr.launch_agent(task="t", tools_config=[_STUB])
        finally:
            release.set()
            agent.thread.join(5)

    def test_the_agent_limit_is_reached_at_exactly_the_maximum(self, monkeypatch):
        _patch_agent(monkeypatch, QuickAgent)
        mgr = _manager(max_running_agents=2)
        for name in ("a1", "a2"):
            mgr._instances[name] = ManagedAgent(name)
        with pytest.raises(MonitorCapacityError, match="2 agents are already running"):
            mgr.launch_agent(task="t", tools_config=[_STUB])
        del mgr._instances["a2"]
        managed = mgr.launch_agent(task="t", tools_config=[_STUB])
        managed.thread.join(5)
        assert managed.status == "completed"


class TestSnapshotAndActivityEdges:
    def test_the_snapshot_default_hides_internal_keys_and_secrets(self):
        # D-017: the default is fail-closed; a caller that forgets the
        # parameter must not leak internal keys into the dashboard.
        api = _snapshot_api(
            {"city": "Oslo", "_internal": 1, "system_x": 2, "password": "hunter2"}
        )
        snap = snapshot_from_api(api, "c1")
        assert snap is not None
        assert snap.context_data == {"city": "Oslo"}
        shown = snapshot_from_api(api, "c1", show_internal_keys=True)
        assert shown is not None
        assert shown.context_data == {"city": "Oslo", "_internal": 1, "system_x": 2}


def _chat_api(llm_text: str = "What is your name?"):
    """A real ``API`` on a scripted interface, as a caller would attach."""
    from fsm_llm import API
    from fsm_llm.testing import MockLLM2Interface

    return API.from_definition(
        _CHAT_FSM, llm_interface=MockLLM2Interface(response_text=llm_text)
    )


class TestManagerCloseIsIdempotent:
    """F6 (monitor audit 1.3): ``close()`` runs once; the server's shutdown
    and a caller's own ``close()`` may both reach it."""


class TestAttachApiForgetsThePreviousApisConversations:
    """F6 (monitor audit 1.6): switching the attached API leaves no live
    conversation of the old one counted as active on the global collector."""


class TestARefusedFsmLaunchClosesItsApi:
    """D-005 of plan 1f0925d2 keeps ``_register_instance`` as it is: the launch closes
    the API it built when the registration is refused."""

    def test_the_api_is_closed_once_and_the_refusal_is_unchanged(self, monkeypatch):
        from fsm_llm import API
        from fsm_llm.monitor.instance_manager import fsm as fsm_mod
        from fsm_llm.testing import MockLLM2Interface

        built: list[API] = []
        real_from_definition = API.from_definition

        def _from_definition(definition, **kwargs):
            api = real_from_definition(definition, llm_interface=MockLLM2Interface())
            built.append(api)
            return api

        monkeypatch.setattr(fsm_mod.API, "from_definition", _from_definition)
        mgr = _manager(max_instances=1)
        mgr.launch_fsm(fsm_json=_CHAT_FSM)
        closed: list[API] = []
        real_close = API.close

        def _close(self):
            closed.append(self)
            return real_close(self)

        monkeypatch.setattr(API, "close", _close)

        with pytest.raises(MonitorCapacityError) as refused:
            mgr.launch_fsm(fsm_json=_CHAT_FSM)

        assert closed == [built[1]]  # the refused one, once, and not the first
        assert str(refused.value) == (
            "1 instances are active (max_instances=1); destroy one first"
        )
        assert [i.instance_id for i in mgr.list_instances()] == [
            next(iter(mgr._instances))
        ]
