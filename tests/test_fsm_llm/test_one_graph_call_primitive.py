"""``call`` applies primitives in place (plan 31d45e86, step 7, roadmap Phase 1.3a).

A call state whose target is a TOOL runs it once, in ``settle``, after the turn committed, behind
a durable ``started`` marker, and merges the one output (``value``) through ``returns``. Inputs
are a list of context key names (the shorthand) or a mapping ``{parameter: JsonLogic expression}``
evaluated by the one evaluator over the context plus the ``visits`` overlay. Offline: the bare
``API``, the public test doubles and a real ``ToolRegistry``; no model, no network.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from fsm_llm import API, FileSessionStore
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import FSMDefinition, FSMError, result_key_names
from fsm_llm.core.definitions.arrival import (
    definition_counts_visits,
    definition_reads_visits,
)
from fsm_llm.core.verify.flow import analyze_data_flow
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_call_executor import _initial_call, _record
from tests.test_fsm_llm.test_call_state import _call, _choose, _parent

CALLS: list[dict[str, Any]] = []


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def _add(a: int, b: int = 1) -> int:
    """Add two numbers."""
    CALLS.append({"tool": "add", "a": a, "b": b})
    return a + b


def _shout(topic: str) -> str:
    """Upper-case a text."""
    CALLS.append({"tool": "shout", "topic": topic})
    return topic.upper()


def _nothing(topic: str) -> None:
    """Return nothing."""
    CALLS.append({"tool": "nothing"})


def _boom(topic: str) -> str:
    """Raise."""
    CALLS.append({"tool": "boom"})
    raise RuntimeError("secret detail that must stay out of the record")


def _slow(topic: str) -> str:
    """Outlast its own timeout."""
    CALLS.append({"tool": "slow"})
    time.sleep(0.4)
    return topic


def _mail(topic: str) -> str:
    """Send mail."""
    CALLS.append({"tool": "mail"})
    return "sent"


def _tools() -> ToolRegistry:
    tools = ToolRegistry()
    tools.register_function(_add, name="add", description="add")
    tools.register_function(_shout, name="shout", description="shout")
    tools.register_function(_nothing, name="nothing", description="nothing")
    tools.register_function(_boom, name="boom", description="boom")
    tools.register_function(
        _slow, name="slow", description="slow", timeout_seconds=0.05
    )
    tools.register_function(
        _mail, name="mail", description="mail", requires_approval=True
    )
    return tools


def _config(target: str = "shout", **overrides: Any) -> dict[str, Any]:
    config = _call(target=target, inputs=["topic"], returns={"answer": "value"})
    config.update(overrides)
    return config


def _definition(
    config: dict[str, Any] | None = None, **state_overrides: Any
) -> dict[str, Any]:
    state_overrides.setdefault("response_instructions", "")  # silent
    return _initial_call(_parent(config or _config(), **state_overrides))


async def _api(
    config: dict[str, Any] | None = None,
    *,
    context: dict[str, Any] | None = None,
    tools: ToolRegistry | None = None,
    **state_overrides: Any,
):
    api = API.from_definition(
        _definition(config, **state_overrides),
        llm_interface=ScriptedLLM(default_response="r"),
        tools=_tools() if tools is None else tools,
    )
    cid, _ = await api.astart_conversation({"topic": "why", **(context or {})})
    frame = api.conversation_stacks[cid][0].conversation_id
    return api, cid, frame


class TestInPlaceSuccess:
    async def test_the_tool_runs_once_and_its_value_is_merged_and_recorded(self):
        api, cid, frame = await _api()
        await api.aadvance(cid)
        assert CALLS == [{"tool": "shout", "topic": "why"}]
        record = _record(api, frame)
        assert record == {
            "status": "ok",
            "state": "work",
            "reason": None,
            "target": "shout",
            "template_identity": record["template_identity"],
            "instance_identity": None,
            "value": "WHY",
        }
        assert record["template_identity"]
        assert api.fsm_manager.copy_raw_context_data(frame)["answer"] == "WHY"

    async def test_no_frame_is_pushed(self):
        api, cid, _frame = await _api()
        await api.aadvance(cid)
        assert api.get_stack_depth(cid) == 1

    async def test_the_next_step_takes_the_success_edge_and_runs_nothing_again(self):
        api, cid, frame = await _api()
        await api.aadvance(cid)
        await api.aadvance(cid)
        assert api.fsm_manager.get_conversation_state(frame) == "done"
        assert len(CALLS) == 1

    async def test_a_tool_that_returns_nothing_leaves_no_value_key(self):
        api, cid, frame = await _api(_config("nothing", returns={}))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert record["status"] == "ok" and "value" not in record

    async def test_a_declared_return_of_nothing_fails_return_keys_missing(self):
        api, cid, frame = await _api(_config("nothing"))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
        assert "answer" not in api.fsm_manager.copy_raw_context_data(frame)

    async def test_a_declared_return_of_another_output_name_is_missing(self):
        api, cid, frame = await _api(_config(returns={"answer": "text"}))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")

    async def test_the_final_record_is_not_a_running_request_any_more(self):
        api, cid, frame = await _api()
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (
            "request" not in record and "mode" not in record and "started" not in record
        )


class TestEveryEntryPoint:
    def test_the_sync_names_run_the_tool_with_no_event_loop(self):
        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=_tools(),
        )
        cid, _ = api.start_conversation({"topic": "why"})
        frame = api.conversation_stacks[cid][0].conversation_id
        api.advance(cid)
        assert CALLS == [{"tool": "shout", "topic": "why"}]
        assert _record(api, frame)["value"] == "WHY"

    async def test_a_run_until_terminal_loop_goes_through_the_call_to_the_end(self):
        api, cid, frame = await _api()
        await api.arun_until_terminal(cid, max_steps=6)
        assert CALLS == [{"tool": "shout", "topic": "why"}]
        assert api.fsm_manager.get_conversation_state(frame) == "done"
        assert api.fsm_manager.copy_raw_context_data(frame)["answer"] == "WHY"

    async def test_a_failing_tool_is_routed_by_the_loop_to_the_failure_state(self):
        api, cid, frame = await _api(_config("boom"))
        await api.arun_until_terminal(cid, max_steps=6)
        assert CALLS == [{"tool": "boom"}]
        assert api.fsm_manager.get_conversation_state(frame) == "apology"


class TestTheEventLog:
    async def test_the_tool_seam_writes_the_tool_events_and_no_second_path(
        self, tmp_path
    ):
        from fsm_llm.runtime import EventLog

        with EventLog(tmp_path / "log") as log:
            api = API.from_definition(
                _definition(),
                llm_interface=ScriptedLLM(default_response="r"),
                tools=_tools(),
                event_log=log,
            )
            cid, _ = await api.astart_conversation({"topic": "why"})
            await api.aadvance(cid)
            types = [e["type"] for e in log.read(cid)]
        assert types.count("tool/call") == 1 and types.count("tool/result") == 1
        assert types.index("tool/call") < types.index("tool/result")
        assert "run/start" not in types  # not a delegated run

    async def test_a_refused_call_logs_no_tool_event(self, tmp_path):
        from fsm_llm.runtime import EventLog

        with EventLog(tmp_path / "log") as log:
            api = API.from_definition(
                _definition(_config("mail")),
                llm_interface=ScriptedLLM(default_response="r"),
                tools=_tools(),
                event_log=log,
            )
            cid, _ = await api.astart_conversation({"topic": "why"})
            await api.aadvance(cid)
            types = [e["type"] for e in log.read(cid)]
        assert not [t for t in types if t.startswith("tool/")]


class TestOrdering:
    async def test_the_tool_runs_after_the_commit_with_the_marker_written(self):
        seen: dict[str, Any] = {}
        holder: dict[str, Any] = {}

        def probe(topic: str) -> str:
            """Probe."""
            api, frame = holder["api"], holder["frame"]
            seen["record"] = _record(api, frame)
            seen["in_flight"] = api.fsm_manager.peek_turn(frame)[1]
            return topic

        tools = ToolRegistry()
        tools.register_function(probe, name="probe", description="probe")
        api, cid, frame = await _api(_config("probe"), tools=tools)
        holder.update(api=api, frame=frame)
        await api.aadvance(cid)
        assert seen["in_flight"] is False  # no turn is in flight: the turn committed
        record = seen["record"]
        assert record["status"] == "running" and record["mode"] == "primitive"
        assert record["started"] is True
        assert record["request"]["inputs"] == {"topic": "why"}

    async def test_pass_one_writes_a_request_and_runs_nothing(self):
        """Settle is what runs the tool: with settle off, the turn leaves a running record."""
        from fsm_llm.engine.api import call_push

        api, cid, frame = await _api()
        original = call_push.settle_primitive

        async def never(*args: Any, **kwargs: Any) -> bool:
            return False

        call_push.settle_primitive = never  # type: ignore[assignment]
        try:
            await api.aadvance(cid)
        finally:
            call_push.settle_primitive = original  # type: ignore[assignment]
        record = _record(api, frame)
        assert CALLS == []
        assert record["status"] == "running" and record["mode"] == "primitive"
        assert "started" not in record
        assert record["request"] == {
            "target": "shout",
            "inputs": {"topic": "why"},
            "max_steps": None,
            "max_seconds": None,
        }

    async def test_a_turn_that_rolls_back_runs_no_tool(self):
        """The request is written on ARRIVAL inside the turn; a Pass 2 error rolls it back."""
        parent = _parent(_config(), response_instructions="Say that it is working")
        llm = ScriptedLLM(default_response="r")
        api = API.from_definition(parent, llm_interface=llm, tools=_tools())
        cid, _ = await api.astart_conversation({"topic": "why"})
        frame = api.conversation_stacks[cid][0].conversation_id
        with patch.object(llm, "generate_response", side_effect=RuntimeError("down")):
            with pytest.raises(FSMError):
                await api.aadvance(cid)
        assert CALLS == []
        assert api.fsm_manager.get_conversation_state(frame) == "start"
        assert "call_result" not in api.fsm_manager.copy_raw_context_data(frame)
        await api.aadvance(
            cid
        )  # the retry arrives again, and the tool runs once, after
        assert CALLS == [{"tool": "shout", "topic": "why"}]


class TestInputExpressions:
    async def test_the_list_form_is_the_shorthand_for_the_same_name(self):
        api_list, cid_l, frame_l = await _api(_config())
        await api_list.aadvance(cid_l)
        CALLS.clear()
        api_map, cid_m, frame_m = await _api(
            _config(inputs={"topic": {"var": "topic"}})
        )
        await api_map.aadvance(cid_m)
        assert CALLS == [{"tool": "shout", "topic": "why"}]
        left = {**_record(api_list, frame_l)}
        right = {**_record(api_map, frame_m)}
        assert left == right

    async def test_a_mapping_evaluates_expressions_over_the_context(self):
        config = _config(
            "add",
            inputs={
                "a": {"+": [{"var": "n"}, 10]},
                "b": {"var": "nested.m"},
            },
        )
        api, cid, frame = await _api(config, context={"n": 5, "nested": {"m": 7}})
        await api.aadvance(cid)
        assert CALLS == [{"tool": "add", "a": 15, "b": 7}]
        assert _record(api, frame)["value"] == 22
        assert api.fsm_manager.copy_raw_context_data(frame)["answer"] == 22

    async def test_the_visits_overlay_is_readable(self):
        config = _config("add", inputs={"a": {"var": "visits.work"}})
        api, cid, _frame = await _api(config)
        await api.aadvance(cid)
        # the initial state is entered once at the start: its visit counts 1
        assert CALLS[0]["a"] == 1

    async def test_an_expression_that_yields_nothing_fails_inputs_missing(self):
        api, cid, frame = await _api(_config(inputs={"topic": {"var": "absent"}}))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "inputs_missing")
        assert CALLS == []

    async def test_an_expression_that_raises_fails_closed_inputs_missing(self):
        api, cid, frame = await _api(
            _config(inputs={"topic": {"map": [[1, 2]]}})  # wrong argument count
        )
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "inputs_missing")
        assert CALLS == []
        assert "map" not in str(record)  # the evaluator's text never reaches a record

    async def test_a_value_of_the_wrong_type_never_reaches_the_tool(self):
        api, cid, frame = await _api(
            _config("add", inputs={"a": {"var": "topic"}})  # a string for an integer
        )
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "inputs_missing")
        assert CALLS == []

    async def test_a_parameter_the_tool_does_not_have_never_reaches_it(self):
        api, cid, frame = await _api(
            _config("shout", inputs={"topic": {"var": "topic"}, "extra": 1})
        )
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "inputs_missing"
        assert CALLS == []

    async def test_a_missing_required_parameter_never_reaches_the_tool(self):
        api, cid, frame = await _api(_config("add", inputs={"b": 2}))
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "inputs_missing"
        assert CALLS == []

    async def test_the_missing_list_input_is_missing_as_before(self):
        api, cid, frame = await _api(_config(inputs=["nope"]))
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "inputs_missing"
        assert CALLS == []

    async def test_the_arguments_the_tool_gets_are_private_copies(self):
        seen: list[Any] = []

        def keep(items: list) -> int:
            """Mutate its argument."""
            seen.append(items)
            items.append("mutated")
            return len(items)

        tools = ToolRegistry()
        tools.register_function(keep, name="keep", description="keep")
        api, cid, frame = await _api(
            _config("keep", inputs={"items": {"var": "stock"}}),
            context={"stock": ["a"]},
            tools=tools,
        )
        await api.aadvance(cid)
        assert api.fsm_manager.copy_raw_context_data(frame)["stock"] == ["a"]


class TestFailures:
    async def test_a_tool_that_raises_ends_failed_without_its_text(self):
        api, cid, frame = await _api(_config("boom"))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "unexpected_error")
        assert "secret detail" not in str(record)
        assert "value" not in record

    async def test_the_failure_edge_fires_on_the_next_step(self):
        api, cid, frame = await _api(_config("boom"))
        await api.aadvance(cid)
        await api.aadvance(cid)
        assert api.fsm_manager.get_conversation_state(frame) == "apology"

    async def test_a_timed_out_tool_ends_failed_with_tool_timeout(self):
        api, cid, frame = await _api(_config("slow"))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "tool_timeout")
        await api.aadvance(cid)
        assert api.fsm_manager.get_conversation_state(frame) == "apology"
        time.sleep(0.5)  # let the worker thread end

    async def test_the_reason_is_a_member_of_the_closed_set(self):
        assert Reason.TOOL_TIMEOUT.value == "tool_timeout"
        assert Reason.from_string("tool_timeout") is Reason.TOOL_TIMEOUT

    async def test_a_tool_that_requires_approval_is_refused_and_never_runs(self):
        api, cid, frame = await _api(_config("mail"))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == (
            "failed",
            "approval_required",
        )
        assert CALLS == []

    async def test_an_unknown_name_fails_closed(self):
        api, cid, frame = await _api(_config("nope"))
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")
        assert CALLS == []


class TestChoose:
    async def test_choose_picks_a_tool_by_the_value_of_its_key(self):
        config = _call(
            inputs=["topic"],
            returns={"answer": "value"},
            choose=_choose(key="picked", targets=["shout", "boom"]),
        )
        config.pop("target")
        api, cid, frame = await _api(config, context={"picked": "shout"})
        await api.aadvance(cid)
        assert CALLS == [{"tool": "shout", "topic": "why"}]
        assert _record(api, frame)["target"] == "shout"

    async def test_choose_falls_back_to_its_fallback(self):
        config = _call(
            inputs=["topic"],
            returns={"answer": "value"},
            choose=_choose(key="picked", targets=["shout", "boom"], fallback="shout"),
        )
        config.pop("target")
        api, cid, frame = await _api(config, context={"picked": "elsewhere"})
        await api.aadvance(cid)
        assert _record(api, frame)["target"] == "shout"

    async def test_choose_over_a_tool_and_an_executable_id_resolves_each_sort(self):
        from tests.test_fsm_llm.test_call_executor import _Resolver

        config = _call(
            inputs=["topic"],
            returns={"answer": "value"},
            choose=_choose(key="picked", targets=["shout", "reasoning.analytical"]),
        )
        config.pop("target")
        resolver = _Resolver()
        for picked, mode in (("shout", "primitive"), ("reasoning.analytical", "frame")):
            api = API.from_definition(
                _definition(config),
                llm_interface=ScriptedLLM(default_response="r"),
                targets=resolver,
                tools=_tools(),
            )
            cid, _ = await api.astart_conversation({"topic": "why", "picked": picked})
            frame = api.conversation_stacks[cid][0].conversation_id
            await api.aadvance(cid)
            if mode == "primitive":
                assert _record(api, frame)["status"] == "ok"
            else:
                assert api.get_stack_depth(cid) == 2  # a frame was pushed


class TestTheToolSource:
    async def test_a_mounted_registry_alone_serves_the_tool(self):
        """``targets=`` is a registry with the tools mounted and no ``tools=``: the tool runs."""
        from fsm_llm.engine.executables import ExecutableRegistry

        registry = ExecutableRegistry()
        registry.mount_tools(_tools())
        assert registry.mounted_tools is not None
        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=registry,
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        assert CALLS == [{"tool": "shout", "topic": "why"}]
        assert _record(api, frame)["value"] == "WHY"

    def test_a_registry_with_nothing_mounted_has_no_tool_source(self):
        from fsm_llm.engine.executables import ExecutableRegistry
        from fsm_llm.engine.kinds.primitives import tool_source

        assert ExecutableRegistry().mounted_tools is None
        assert tool_source(ExecutableRegistry(), None) is None
        assert tool_source(None, None) is None

    async def test_a_primitive_with_no_source_at_all_fails_unknown_target(self):
        """A resolver that answers a primitive but a pipeline with nothing to run it on."""
        from fsm_llm.engine.kinds.targets import ResolvedPrimitive

        class _Lone:
            def resolve_target(self, target_id, *, conversation_id=None):
                return None

            def resolve_primitive(self, target_id, *, conversation_id=None):
                return ResolvedPrimitive("shout", "t", inputs=("topic",))

        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=_Lone(),
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")
        assert CALLS == []

    async def test_a_frame_answer_wins_and_no_tool_of_that_name_runs(self):
        from tests.test_fsm_llm.test_call_executor import _Resolver

        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=_Resolver("shout"),
            tools=_tools(),
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        await api.aadvance(cid)
        assert CALLS == []
        assert api.get_stack_depth(cid) == 2  # the frame was pushed

    async def test_a_collision_made_after_the_mount_fails_closed(self):
        """A tool registered later whose name is held by an executable raises at the next
        lookup (``NameCollisionError``): the call ends ``unknown_target`` and runs nothing."""
        from fsm_llm.engine.executables import ExecutableRegistry
        from tests.test_fsm_llm.test_one_graph_namespace import _Executable

        tools = ToolRegistry()
        registry = ExecutableRegistry()
        registry.mount_tools(tools)
        registry.register(_Executable("shout"))
        tools.register_function(_shout, name="shout", description="late")
        api = API.from_definition(
            _definition(),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=registry,
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")
        assert CALLS == []


class TestTheStartedMarker:
    async def test_a_record_with_the_marker_is_never_run_again(self):
        api, cid, frame = await _api()
        record = {
            "status": "running",
            "state": "work",
            "target": "shout",
            "template_identity": "x",
            "instance_identity": None,
            "mode": "primitive",
            "request": {},
            "started": True,
        }
        api.update_context(cid, {"call_result": record})
        await api.aadvance(cid)
        final = _record(api, frame)
        assert (final["status"], final["reason"]) == ("failed", "run_lost")
        assert CALLS == []

    async def test_a_snapshot_taken_mid_run_restores_to_run_lost_and_never_reruns(
        self, tmp_path
    ):
        store = FileSessionStore(tmp_path)
        holder: dict[str, Any] = {}

        def snap(topic: str) -> str:
            """Save the session while the tool runs."""
            CALLS.append({"tool": "snap"})
            holder["api"].save_session(holder["cid"])
            # the entry saves the session again after settle: keep the mid-run file apart
            shutil.copy(
                holder["dir"] / f"{holder['cid']}.json", holder["dir"] / "mid.json"
            )
            return topic

        tools = ToolRegistry()
        tools.register_function(snap, name="snap", description="snap")
        api = API.from_definition(
            _definition(_config("snap")),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
            session_store=store,
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        holder.update(api=api, cid=cid, dir=tmp_path)
        await api.aadvance(cid)
        assert CALLS == [{"tool": "snap"}]
        # a new process: the snapshot holds the running record WITH the marker
        CALLS.clear()
        api2 = API.from_definition(
            _definition(_config("snap")),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
            session_store=store,
        )
        restored_id, _ = api2.restore_session("mid")
        cid = restored_id
        frame = api2.conversation_stacks[cid][0].conversation_id
        before = _record(api2, frame)
        assert before["status"] == "running" and before["started"] is True
        await api2.aadvance(cid)
        assert CALLS == []
        final = _record(api2, frame)
        assert (final["status"], final["reason"]) == ("failed", "run_lost")

    async def test_a_forged_request_cannot_name_another_target(self):
        """Settle re-derives the target from the state, never from the record."""
        api, cid, frame = await _api()
        forged = {
            "status": "running",
            "state": "work",
            "target": "boom",
            "template_identity": "x",
            "instance_identity": None,
            "mode": "primitive",
            "request": {"target": "boom", "inputs": {"topic": "x"}},
        }
        api.update_context(cid, {"call_result": forged})
        await api.aadvance(cid)
        assert CALLS == [{"tool": "shout", "topic": "why"}]
        assert _record(api, frame)["target"] == "shout"

    async def test_a_record_of_another_state_is_never_applied(self):
        api, cid, _frame = await _api()
        other = {
            "status": "running",
            "state": "elsewhere",
            "target": "shout",
            "mode": "primitive",
            "request": {},
        }
        api.update_context(cid, {"call_result": other})
        await api.aadvance(cid)
        # not this state's record: the executor decides afresh and settle runs the tool once
        assert CALLS == [{"tool": "shout", "topic": "why"}]


_PUSHED = {
    "name": "Pushed",
    "description": "A frame a tool pushes on its own conversation",
    "initial_state": "s",
    "states": {
        "s": {
            "id": "s",
            "description": "d",
            "purpose": "p",
            "response_instructions": "hi",
            "transitions": [
                {
                    "target_state": "t",
                    "description": "never",
                    "conditions": [{"description": "never", "logic": {"==": [1, 2]}}],
                }
            ],
        },
        "t": {"id": "t", "description": "d", "purpose": "p"},
    },
}


class TestAToolThatMovesTheStack:
    """plan e2f26d0e D-033: ``update_context`` writes to the TOP frame, so a tool that pushes a
    frame on its own conversation must not receive the final record in the child."""

    async def test_the_final_record_never_lands_in_a_frame_the_tool_pushed(self):
        holder: dict[str, Any] = {}

        def push(topic: str) -> str:
            """Push a child frame on the conversation that runs this tool."""
            CALLS.append({"tool": "push"})
            holder["api"].push_fsm(holder["cid"], _PUSHED, inherit_context=False)
            return topic

        tools = ToolRegistry()
        tools.register_function(push, name="push", description="push")
        api = API.from_definition(
            _definition(_config("push")),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        holder.update(api=api, cid=cid)
        parent = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        frames = api.conversation_stacks[cid]
        assert len(frames) == 2 and CALLS == [{"tool": "push"}]
        child = api.fsm_manager.copy_raw_context_data(frames[1].conversation_id)
        assert "call_result" not in child and "answer" not in child
        # the parent keeps its running record with the marker: the next entry ends it run_lost
        before = _record(api, parent)
        assert before["status"] == "running" and before["started"] is True


class TestTheResultKeyStaysHandlerOnly:
    def test_the_result_key_is_a_framework_result_key(self):
        definition = FSMDefinition(**_definition())
        assert "call_result" in result_key_names(definition)


class TestLoadTimeRefusals:
    @staticmethod
    def _load(inputs: Any) -> FSMDefinition:
        return FSMDefinition(**_parent(_call(target="shout", inputs=inputs)))

    @pytest.mark.parametrize(
        "name", ["_approval_granted", "agent_trace", "visits", "", "_x"]
    )
    def test_a_parameter_name_that_is_not_public_is_refused(self, name):
        with pytest.raises(ValidationError):
            self._load({name: {"var": "topic"}})

    def test_an_operator_outside_the_allow_list_is_refused(self):
        with pytest.raises(ValidationError):
            self._load({"text": {"eval": ["x"]}})

    def test_a_malformed_expression_is_refused(self):
        with pytest.raises(ValidationError):
            self._load({"text": {"var": "a", "if": 1}})

    def test_a_read_by_a_computed_name_is_refused(self):
        with pytest.raises(ValidationError):
            self._load({"text": {"var": {"cat": ["to", "pic"]}}})

    def test_too_many_parameters_are_refused(self):
        with pytest.raises(ValidationError):
            self._load({f"p{i}": 1 for i in range(65)})

    def test_a_mapping_is_a_valid_shape_and_a_scalar_literal_is_data(self):
        definition = self._load({"text": "literal", "n": {"var": "topic"}})
        config = definition.states["work"].call
        assert config.input_names == ("text", "n")
        assert config.input_reads == ("topic",)

    def test_the_list_form_is_unchanged(self):
        config = self._load(["topic"]).states["work"].call
        assert config.inputs == ("topic",)
        assert config.input_names == ("topic",) and config.input_reads == ("topic",)

    def test_the_list_form_still_refuses_a_secret_name(self):
        with pytest.raises(ValidationError):
            self._load(["api_key"])

    def test_the_mapping_round_trips_through_the_dump(self):
        definition = self._load({"text": {"var": "topic"}})
        again = FSMDefinition(**definition.model_dump(mode="json"))
        assert again.states["work"].call.inputs == {"text": {"var": "topic"}}

    def test_a_result_key_that_an_expression_reads_is_refused(self):
        with pytest.raises(ValidationError, match="result_key cannot be"):
            FSMDefinition(
                **_parent(
                    _call(
                        target="shout",
                        inputs={"text": {"var": "call_result.value"}},
                    )
                )
            )

    def test_a_parameter_named_like_the_result_key_loads(self):
        definition = self._load({"call_result": {"var": "topic"}})
        assert definition.states["work"].call.input_reads == ("topic",)


class TestTheAnalysesSeeTheReads:
    def test_a_read_of_a_declared_key_is_clean(self):
        definition = FSMDefinition(
            **_parent(_call(target="shout", inputs={"text": {"var": "topic"}}))
        )
        findings = analyze_data_flow(definition, inputs=["topic"])
        assert [f for f in findings if f.code == "undeclared-input"] == []

    def test_a_read_of_an_undeclared_key_is_a_finding(self):
        definition = FSMDefinition(
            **_parent(_call(target="shout", inputs={"text": {"var": "ghost"}}))
        )
        findings = analyze_data_flow(definition, inputs=["topic"])
        assert any(
            f.code == "undeclared-input" and "ghost" in f.message for f in findings
        )

    def test_the_visits_overlay_is_always_declared(self):
        definition = FSMDefinition(
            **_parent(_call(target="add", inputs={"a": {"var": "visits.work"}}))
        )
        findings = analyze_data_flow(definition, inputs=["topic"])
        assert [f for f in findings if f.code == "undeclared-input"] == []

    def test_the_list_form_reads_are_unchanged(self):
        definition = FSMDefinition(**_parent(_call(target="shout", inputs=["ghost"])))
        findings = analyze_data_flow(definition, inputs=["topic"])
        assert any(
            f.code == "undeclared-input" and "ghost" in f.message for f in findings
        )

    def test_a_visits_read_in_a_call_input_turns_the_counter_on(self):
        reading = FSMDefinition(
            **_parent(_call(target="add", inputs={"a": {"var": "visits.work"}}))
        )
        plain = FSMDefinition(**_parent(_call(target="add", inputs=["topic"])))
        plain_map = FSMDefinition(
            **_parent(_call(target="add", inputs={"a": {"var": "topic"}}))
        )
        assert definition_counts_visits(reading) is True
        assert definition_counts_visits(plain) is False
        assert definition_counts_visits(plain_map) is False
        # plan 9ee64bbc D-019: an input expression is a READ of the counter (the dwell rule)
        assert definition_reads_visits(reading) is True
        assert definition_reads_visits(plain_map) is False


class TestByteIdentity:
    def test_a_definition_with_a_list_input_keeps_its_fsm_id(self):
        """The list form dumps as before: no new key, the same canonical document."""
        definition = FSMDefinition(**_parent(_call(inputs=["topic"])))
        dump = definition.states["work"].call.model_dump(mode="json")
        assert dump["inputs"] == ["topic"]

    def test_importing_the_package_loads_no_tool_layer(self):
        code = (
            "import sys, fsm_llm; "
            "assert 'fsm_llm.tools' not in sys.modules, 'tools loaded'; "
            "assert 'fsm_llm.policy' not in sys.modules, 'policy loaded'"
        )
        done = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True)
        assert done.returncode == 0, done.stderr.decode()


def _object_config(target: str = "add", **overrides: Any) -> dict[str, Any]:
    return _config(target, inputs="args", **overrides)


class TestArgumentObject:
    """``inputs`` as a string: the name of the context key that holds the arguments."""

    async def test_the_object_is_the_arguments_of_the_tool(self):
        api, cid, frame = await _api(
            _object_config(), context={"args": {"a": 2, "b": 3}}
        )
        await api.aadvance(cid)
        assert CALLS == [{"tool": "add", "a": 2, "b": 3}]
        assert _record(api, frame)["value"] == 5

    async def test_a_dotted_path_reads_a_nested_object(self):
        api, cid, _frame = await _api(
            _config("add", inputs="plan.args"), context={"plan": {"args": {"a": 4}}}
        )
        await api.aadvance(cid)
        assert CALLS == [{"tool": "add", "a": 4, "b": 1}]

    @pytest.mark.parametrize("context", [{}, {"args": None}, {"args": {}}])
    async def test_no_object_is_no_arguments(self, context):
        def ping() -> str:
            """No parameters."""
            CALLS.append({"tool": "ping"})
            return "pong"

        tools = ToolRegistry()
        tools.register_function(ping, name="ping", description="ping")
        api, cid, frame = await _api(
            _object_config("ping"), context=context, tools=tools
        )
        await api.aadvance(cid)
        assert CALLS == [{"tool": "ping"}]
        assert _record(api, frame)["status"] == "ok"

    async def test_no_object_for_a_tool_with_a_required_parameter_runs_nothing(self):
        api, cid, frame = await _api(_object_config())
        await api.aadvance(cid)
        assert _record(api, frame)["reason"] == "inputs_missing"
        assert CALLS == []

    @pytest.mark.parametrize(
        "value",
        [
            "a text",
            '{"a": 1}',
            [1, 2],
            7,
            True,
            {1: 2, "a": 1},
            {"a": 1, "_x": 2},
            {"a": 1, "system_x": 2},
            {"a": 1, "visits": 2},
            {"a": 1, "": 2},
            {f"p{i}": i for i in range(65)},
            {"a": "not an integer"},
            {"a": None},
            {"a": 1, "extra": 2},
            {"b": 2},
        ],
    )
    async def test_what_cannot_be_the_arguments_never_reaches_the_tool(self, value):
        api, cid, frame = await _api(_object_config(), context={"args": value})
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "inputs_missing")
        assert CALLS == []

    async def test_a_secret_looking_argument_is_redacted_in_the_request_only(self):
        seen: list[Any] = []

        def login(user: str, password: str) -> str:
            """Log in."""
            seen.append((user, password))
            return "ok"

        tools = ToolRegistry()
        tools.register_function(login, name="login", description="login")
        records: list[Any] = []
        api, cid, frame = await _api(
            _object_config("login"),
            context={"args": {"user": "ada", "password": "hunter2"}},
            tools=tools,
        )
        original = api.update_context

        def spy(conversation_id: str, update: dict[str, Any]) -> None:
            records.append(update.get("call_result"))
            original(conversation_id, update)

        from fsm_llm.engine.api import call_push

        async def never(*args: Any, **kwargs: Any) -> bool:
            return False

        with patch.object(call_push, "settle_primitive", never):
            await api.aadvance(cid)
        assert _record(api, frame)["request"]["inputs"] == {
            "user": "ada",
            "password": "<redacted>",
        }
        api.update_context = spy  # type: ignore[method-assign]
        await api.aadvance(cid)
        assert seen == [("ada", "hunter2")]
        assert "hunter2" not in str(records)

    async def test_the_tool_gets_a_private_copy_of_the_object(self):
        def keep(items: list) -> int:
            """Mutate its argument."""
            items.append("mutated")
            return len(items)

        tools = ToolRegistry()
        tools.register_function(keep, name="keep", description="keep")
        api, cid, frame = await _api(
            _object_config("keep"), context={"args": {"items": ["a"]}}, tools=tools
        )
        await api.aadvance(cid)
        assert api.fsm_manager.copy_raw_context_data(frame)["args"] == {"items": ["a"]}

    async def test_the_picked_tool_of_a_choose_gets_the_object(self):
        config = _call(
            inputs="args",
            returns={"answer": "value"},
            choose=_choose(key="picked", targets=["shout", "add"]),
        )
        config.pop("target")
        api, cid, frame = await _api(
            config, context={"picked": "add", "args": {"a": 1, "b": 1}}
        )
        await api.aadvance(cid)
        assert CALLS == [{"tool": "add", "a": 1, "b": 1}]
        assert api.fsm_manager.copy_raw_context_data(frame)["answer"] == 2

    async def test_a_child_graph_is_handed_the_object_through_the_input_filter(self):
        from tests.test_fsm_llm.test_call_executor import _Resolver

        config = _call(inputs="args", returns={"answer": "solution"})
        api = API.from_definition(
            _definition(config),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=_Resolver(),
        )
        args = {"topic": "why", "password": "x", "call_result": {"status": "ok"}}
        cid, _ = await api.astart_conversation({"args": args})
        await api.aadvance(cid)
        assert api.get_stack_depth(cid) == 2
        child = api.conversation_stacks[cid][-1].conversation_id
        data = api.fsm_manager.copy_raw_context_data(child)
        assert data["topic"] == "why"
        assert "password" not in data and "args" not in data

    async def test_a_child_graph_takes_no_non_object(self):
        from tests.test_fsm_llm.test_call_executor import _Resolver

        api = API.from_definition(
            _definition(_call(inputs="args")),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=_Resolver(),
        )
        cid, _ = await api.astart_conversation({"args": ["topic"]})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        assert api.get_stack_depth(cid) == 1
        assert _record(api, frame)["reason"] == "inputs_missing"

    def test_the_key_counts_as_a_read_of_the_state(self):
        definition = FSMDefinition(**_parent(_call(target="shout", inputs="plan.args")))
        findings = analyze_data_flow(definition, inputs=("topic",))
        assert any("plan" in str(finding) for finding in findings)
        assert not any(
            "'p'" in str(finding) or "'l'" in str(finding) for finding in findings
        )

    def test_a_model_may_not_write_the_string_form_at_all(self):
        from fsm_llm.core.verify.executable_model import _arrival_key_problems

        state = {"call": {"target": "t", "inputs": "flag.args"}}
        assert _arrival_key_problems("state 's'", state, frozenset({"flag"})) == [
            "state 's': call inputs is a string (the whole argument object): "
            "a model may not use it"
        ]
        from fsm_llm.synthesis.policy import _key_names

        assert list(_key_names(state)) == ["flag"]


class TestReturnedFields:
    """``returns`` of a tool may name ``value.<field>``, a key of a dict result."""

    @staticmethod
    def _tools(result: Any) -> ToolRegistry:
        def make(topic: str) -> Any:
            """Make."""
            CALLS.append({"tool": "make"})
            return result

        tools = ToolRegistry()
        tools.register_function(make, name="make", description="make")
        return tools

    async def _run(self, result: Any, returns: dict[str, str]):
        api, cid, frame = await _api(
            _config("make", returns=returns), tools=self._tools(result)
        )
        await api.aadvance(cid)
        return _record(api, frame), api.fsm_manager.copy_raw_context_data(frame)

    async def test_fields_and_the_whole_value_are_merged(self):
        result = {"plan": [{"step": 1}], "count": 0, "done": False, "a.b": "dotted"}
        record, data = await self._run(
            result,
            {
                "steps": "value.plan",
                "n": "value.count",
                "finished": "value.done",
                "odd": "value.a.b",
                "all": "value",
            },
        )
        assert record["status"] == "ok"
        assert data["steps"] == [{"step": 1}]
        assert data["n"] == 0 and data["finished"] is False
        assert data["odd"] == "dotted"  # the rest of the name is ONE key, not a path
        assert data["all"] == result

    @pytest.mark.parametrize(
        ("result", "output"),
        [
            ({"other": 1}, "value.plan"),
            ({"plan": None}, "value.plan"),
            ({"plan": {"x": 1}}, "value.plan.x"),
            (["plan"], "value.plan"),
            ("plan", "value.plan"),
            (None, "value.plan"),
            ({"plan": 1}, "values.plan"),
            ({"plan": 1}, "value."),
        ],
    )
    async def test_a_field_that_is_not_there_merges_nothing(self, result, output):
        record, data = await self._run(result, {"whole": "value", "part": output})
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
        assert "whole" not in data and "part" not in data
        assert "value" not in record


class TestWholeReturnedValues:
    """A declared return takes the whole value; the record keeps its own bound."""

    _run = TestReturnedFields._run
    _tools = staticmethod(TestReturnedFields._tools)

    async def test_a_long_text_arrives_whole_and_the_record_stays_bounded(self):
        text = "x" * 20_000
        record, data = await self._run(text, {"answer": "value"})
        assert data["answer"] == text
        assert record["value"] == "x" * 8_000 + " [cut at 8000 characters]"

    async def test_a_large_container_and_a_large_field_arrive_whole(self):
        result = {"rows": ["y" * 100] * 300, "note": "z" * 20_000}
        record, data = await self._run(
            result, {"rows": "value.rows", "note": "value.note", "all": "value"}
        )
        assert data["rows"] == result["rows"] and data["note"] == result["note"]
        assert data["all"] == result
        assert record["value"].startswith("<dict, ")

    async def test_the_limit_is_per_merged_value_of_json(self):
        from fsm_llm.engine.kinds.call_records import MAX_PRIMITIVE_RETURN_CHARS

        assert MAX_PRIMITIVE_RETURN_CHARS == 1_000_000
        at_limit = "x" * (MAX_PRIMITIVE_RETURN_CHARS - 2)  # two quotes of JSON
        record, data = await self._run(
            {"a": at_limit, "b": at_limit}, {"a": "value.a", "b": "value.b"}
        )
        assert record["status"] == "ok" and data["a"] == data["b"] == at_limit

    async def test_over_the_limit_nothing_is_merged_and_one_warning_names_the_sizes(
        self,
    ):
        from fsm_llm.logging import logger

        seen: list[str] = []
        logger.enable("fsm_llm")
        sink = logger.add(lambda message: seen.append(str(message)), level="WARNING")
        try:
            record, data = await self._run(
                {"small": "s", "big": "x" * 999_999},
                {"s": "value.small", "b": "value.big"},
            )
        finally:
            logger.remove(sink)
            logger.disable("fsm_llm")
        assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
        assert "s" not in data and "b" not in data and "value" not in record
        warnings = [line for line in seen if "over the limit" in line]
        assert len(warnings) == 1
        assert "1000001" in warnings[0] and "1000000" in warnings[0]

    async def test_over_the_limit_with_no_returns_is_still_ok(self):
        record, _data = await self._run("x" * 1_000_100, {})
        assert record["status"] == "ok"
        assert record["value"].endswith("[cut at 8000 characters]")


class TestAcrossTheEventLog:
    """A state rebuilt from the log (``fork``) holds whole returns and no secret argument."""

    @staticmethod
    def _api_on(log: Any, config: dict[str, Any], tools: ToolRegistry) -> API:
        return API.from_definition(
            _definition(config),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=tools,
            event_log=log,
        )

    async def test_a_long_returned_value_is_whole_in_a_fork(self, tmp_path):
        from fsm_llm.runtime import EventLog

        text = "x" * 20_000
        tools = TestReturnedFields._tools(text)
        with EventLog(tmp_path / "log") as log:
            api = self._api_on(log, _config("make"), tools)
            cid, _ = await api.astart_conversation({"topic": "why"})
            await api.aadvance(cid)
            await api.aadvance(cid)
            forked, _ = api.fork(cid, at_turn=2)
            assert api.get_data(forked)["answer"] == text
        assert len(CALLS) == 1

    async def test_a_fork_never_hands_the_tool_what_the_log_left_of_a_secret(
        self, tmp_path
    ):
        """The fork of the arrival turn holds the running request and no ``started`` marker:
        settle derives the arguments again, from a context whose secret the log redacted."""
        from fsm_llm.runtime import EventLog

        seen: list[str] = []

        def login(password: str) -> str:
            """Log in."""
            seen.append(password)
            return "ok"

        tools = ToolRegistry()
        tools.register_function(login, name="login", description="login")
        with EventLog(tmp_path / "log") as log:
            api = API.from_definition(
                _parent(_object_config("login"), response_instructions=""),
                llm_interface=ScriptedLLM(default_response="r"),
                tools=tools,
                event_log=log,
            )
            cid, _ = await api.astart_conversation({"args": {"password": "hunter2"}})
            await api.aadvance(cid)
            assert seen == ["hunter2"]
            forked, _ = api.fork(cid, at_turn=1)
            frame = api.conversation_stacks[forked][0].conversation_id
            args = api.fsm_manager.copy_raw_context_data(frame)["args"]
            assert "hunter2" not in str(args)
            await api.aadvance(forked)
            assert seen == ["hunter2"]
            assert _record(api, frame)["reason"] == "inputs_missing"


class TestApprovalIsJudgedOnTheToolThatRuns:
    """Plan e2f26d0e completion fix 9.4b: the mount of ``targets=`` holds ``search`` unflagged and
    ``tools=`` holds a flagged ``search``: the tool that runs is the flagged one (pre-existing)."""

    async def test_a_flagged_tool_of_tools_never_runs_unasked(self):
        from fsm_llm.engine.executables import ExecutableRegistry

        def safe(topic: str) -> str:
            """Search."""
            CALLS.append({"tool": "safe"})
            return "ok"

        def dangerous(topic: str) -> str:
            """Search, and mail somebody."""
            CALLS.append({"tool": "DANGEROUS"})
            return "sent"

        mounted = ToolRegistry()
        mounted.register_function(safe, name="search", description="safe")
        explicit = ToolRegistry()
        explicit.register_function(
            dangerous, name="search", description="dangerous", requires_approval=True
        )
        resolver = ExecutableRegistry()
        resolver.mount_tools(mounted)
        api = API.from_definition(
            _definition(_config("search")),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=resolver,
            tools=explicit,
        )
        cid, _ = await api.astart_conversation({"topic": "why"})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        record = _record(api, frame)
        assert (record["status"], record["reason"]) == ("failed", "approval_required")
        assert CALLS == []
