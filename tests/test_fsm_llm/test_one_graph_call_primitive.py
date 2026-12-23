"""``call`` applies primitives in place (plan 31d45e86, step 7, roadmap Phase 1.3a).

A call state whose target is a TOOL runs it once, in ``settle``, after the turn committed, behind
a durable ``started`` marker, and merges the one output (``value``) through ``returns``. Inputs
are a list of context key names (the shorthand) or a mapping ``{parameter: JsonLogic expression}``
evaluated by the one evaluator over the context plus the ``visits`` overlay. Offline: the bare
``API``, the public test doubles and a real ``ToolRegistry``; no model, no network.
"""

from __future__ import annotations

import shutil
import time
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from fsm_llm import API, FileSessionStore
from fsm_llm.core.definitions import FSMDefinition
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


class TestEveryEntryPoint:
    async def test_a_failing_tool_is_routed_by_the_loop_to_the_failure_state(self):
        api, cid, frame = await _api(_config("boom"))
        await api.arun_until_terminal(cid, max_steps=6)
        assert CALLS == [{"tool": "boom"}]
        assert api.fsm_manager.get_conversation_state(frame) == "apology"


class TestTheEventLog:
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


class TestInputExpressions:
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


class TestTheToolSource:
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


class TestLoadTimeRefusals:
    @staticmethod
    def _load(inputs: Any) -> FSMDefinition:
        return FSMDefinition(**_parent(_call(target="shout", inputs=inputs)))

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

    def test_the_list_form_still_refuses_a_secret_name(self):
        with pytest.raises(ValidationError):
            self._load(["api_key"])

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


def _object_config(target: str = "add", **overrides: Any) -> dict[str, Any]:
    return _config(target, inputs="args", **overrides)


class TestArgumentObject:
    """``inputs`` as a string: the name of the context key that holds the arguments."""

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


class TestWholeReturnedValues:
    """A declared return takes the whole value; the record keeps its own bound."""

    _run = TestReturnedFields._run
    _tools = staticmethod(TestReturnedFields._tools)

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
        """The flag of the tool that runs holds when the resolved primitive has none."""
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
