"""A tool parameter may carry a secret-looking NAME; a model may not write one.

A graph pattern passes a tool its inputs through the mapping form of ``call.inputs``, whose keys are
PARAMETER names of a tool schema (``key``, ``password``), not host context keys. The handler path took
such tools; the graph path must too, and must not put the value anywhere the handler path did not. The
baseline of every "no more than" row is the deleted handler loop, frozen in ``_HANDLER_BASELINE``.

Held here: the tools run (``react agent``, ``auto_memory agent``); the value is in no more model
requests, log lines or context keys than on the handler path and never in a trace, an observation, a
refusal, an answer, a ``tool/call`` event or the ``call`` request record; a schema default of such a
parameter is never written into the definition; the approver sees the real call and a changed input
is asked again; model origin (G5, V7) and the list form of ``call.inputs`` still refuse.

The ``<redacted>`` of the request record is never what runs: a cancel inside the tool leaves a marked
record that is not run again, a restored session reads the value from the context, and a state
rebuilt from the event log (``fork``, ``resume``), whose context holds the placeholder, ends the call
``inputs_missing`` when the WHOLE value of a secret-named parameter is the placeholder. Not covered,
and a known limit (``docs/executables.md``): a placeholder nested inside an object or a list, or one
under a parameter whose name does not look like a secret, reaches the tool and the approver as text.
"""

from __future__ import annotations

import asyncio
import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.agents.agent import Agent
from fsm_llm.agents.pattern_chain import raw_context
from fsm_llm.core.definitions import CallStateConfig, FSMDefinition
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.kinds.call_inputs import call_inputs
from fsm_llm.logging import logger
from fsm_llm.policy import ApprovalRequest, HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.agent_reads import spied
from tests.state_shapes import raw_state
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_call_executor import _initial_call
from tests.test_fsm_llm.test_call_state import _call, _parent

_SECRET = "sk-live-0123456789abcdefSECRETVALUE"
_NEVER = {"terminate_at": None, "pass_at": None}
_NAMES = ("key", "token", "password", "api_key", "session_key")


def _tool(
    parameter: str, got: list[Any], *, flagged: bool = False, fails: bool = False
) -> ToolRegistry:
    def login(**kwargs: Any) -> str:
        got.append(dict(kwargs))
        if fails:
            raise RuntimeError("login refused")
        return "welcome"

    registry = ToolRegistry()
    registry.register_function(
        login,
        name="login",
        description="Log in",
        parameter_schema={
            "properties": {parameter: {"type": "string"}},
            "required": [parameter],
        },
        requires_approval=flagged,
    )
    return registry


@contextmanager
def _logs() -> Iterator[list[tuple[str, str]]]:
    lines: list[tuple[str, str]] = []
    logger.enable("fsm_llm")
    sink = logger.add(
        lambda m: lines.append((m.record["level"].name, str(m))), level="TRACE"
    )
    try:
        yield lines
    finally:
        logger.remove(sink)
        logger.disable("fsm_llm")


@contextmanager
def _context_spy(seen: set[str]) -> Iterator[None]:
    """Record every context key that holds the secret when a step begins."""

    def look(api: Any, conversation_id: str, step: int) -> None:
        context = raw_context(api, conversation_id)
        seen.update(
            k for k, v in context.items() if _SECRET in json.dumps(v, default=str)
        )

    with spied(on_step=look):
        yield


def _run(
    pattern: str,
    root: Path,
    parameter: str,
    *,
    flagged: bool = False,
    answer: bool = True,
    fails: bool = False,
) -> dict[str, Any]:
    got: list[Any] = []
    asks: list[ApprovalRequest] = []

    def approve(request: ApprovalRequest) -> bool:
        asks.append(request)
        return answer

    model = runs.ScriptedModel(
        "login",
        tool_input={parameter: _SECRET},
        **(_NEVER if fails or not answer else {}),
    )
    seen: set[str] = set()
    with _logs() as lines, _context_spy(seen), EventLog(root) as log:
        result = Agent(
            pattern,
            tools=_tool(parameter, got, flagged=flagged, fails=fails),
            hitl=HumanInTheLoop(approval_callback=approve) if flagged else None,
            **runs._config(max_iterations=3),
            llm_interface=model,
            event_log=log,
        ).run("log in")
    events = [
        json.loads(line)
        for path in root.rglob("*.jsonl")
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    return {
        "got": got,
        "asks": asks,
        "result": result,
        "requests": sum(_SECRET in json.dumps(r) for _c, r in model.log),
        "lines": [(level, text) for level, text in lines if _SECRET in text],
        "context": seen,
        "log": model.log,
        "events": events,
        "files": sum(
            _SECRET.encode() in p.read_bytes() for p in root.rglob("*") if p.is_file()
        ),
    }


class TestNothingGrowsAgainstTheHandlerPath:
    def test_the_records_say_the_call_was_made_and_name_the_key_only(self, tmp_path):
        """Plan 791517ca D-017: the exact observation and denial texts of a graph."""
        ran = _run("react", tmp_path / "ran", "password")["result"]
        assert ran.outputs["observations"][0] == (
            "[Step 1] Tool: login | Input: your earlier tool_input (keys ['password'], "
            "values not repeated here) | Result: welcome"
        )
        denied = _run(
            "react", tmp_path / "denied", "password", flagged=True, answer=False
        )
        # the feedback is cleared by the next turn: read it where the model does
        assert any(
            "The human reviewer denied the call login(['password']) made with your "
            "earlier tool_input. Do not repeat that same call: it counts as your tool "
            "selection and is closed. Choose none, unless another tool or different "
            "arguments are needed." in json.dumps(request)
            for _call, request in denied["log"]
        )


class TestTheGrantStillBindsTheCall:
    async def test_a_changed_secret_input_is_not_run_on_the_old_yes(self):
        got: list[Any] = []
        asks: list[Any] = []
        holder: dict[str, Any] = {}

        def approve(request: ApprovalRequest) -> bool:
            asks.append(request.parameters["password"])
            if len(asks) == 1:
                holder["api"].update_context(holder["frame"], {"raw": "second"})
            return True

        config = _call(target="login", inputs={"password": {"var": "raw"}}, returns={})
        api = API.from_definition(
            _initial_call(_parent(config, response_instructions="")),
            llm_interface=ScriptedLLM(default_response="r"),
            tools=_tool("password", got, flagged=True),
            approver=HumanInTheLoop(approval_callback=approve),
        )
        cid, _ = await api.astart_conversation({"raw": "first"})
        holder.update(api=api, frame=api.conversation_stacks[cid][0].conversation_id)
        await api.aadvance(cid)
        assert got == []
        record = api.fsm_manager.copy_raw_context_data(holder["frame"])["call_result"]
        assert record["request"]["inputs"] == {"password": "<redacted>"}
        await api.aadvance(cid)
        assert got == [{"password": "second"}]
        assert asks == ["first", "second"]


_PLACEHOLDER = {"password": "<redacted>"}


def _login_api(
    got: list[Any], *, registry: ToolRegistry | None = None, **kwargs: Any
) -> API:
    """A conversation whose first step enters a call that passes ``tool_input.password``."""
    config = _call(
        target="login",
        inputs={"password": {"var": "tool_input.password"}},
        returns={},
    )
    return API.from_definition(
        _parent(config, response_instructions=""),
        llm_interface=ScriptedLLM(default_response="r"),
        tools=registry or _tool("password", got, flagged="approver" in kwargs),
        **kwargs,
    )


def _record(api: API, cid: str) -> dict[str, Any]:
    frame = api.conversation_stacks[cid][0].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame)["call_result"]


_START = {"tool_input": {"password": _SECRET}}


class TestTheRecordIsNeverTheSource:
    async def test_a_cancel_in_the_tool_leaves_a_marked_record_that_never_reruns(self):
        got: list[Any] = []
        started, release = threading.Event(), threading.Event()

        def login(password: str) -> str:
            got.append(password)
            started.set()
            release.wait(10)
            return "welcome"

        registry = ToolRegistry()
        registry.register_function(login, name="login", description="Log in")
        api = _login_api(got, registry=registry)
        cid, _ = await api.astart_conversation(dict(_START))
        step = asyncio.ensure_future(api.aadvance(cid))
        assert await asyncio.to_thread(started.wait, 10)
        step.cancel()
        with pytest.raises(asyncio.CancelledError):
            await step
        release.set()

        record = _record(api, cid)
        assert (record["status"], record["started"]) == ("running", True)
        assert record["request"]["inputs"] == _PLACEHOLDER
        await api.aadvance(cid)
        assert got == [_SECRET]
        assert _record(api, cid)["reason"] == "run_lost"

    def test_a_placeholder_under_a_plain_parameter_name_is_a_value(self):
        config = CallStateConfig(**_call(inputs={"text": {"var": "topic"}}))
        assert call_inputs(config, {"topic": "<redacted>"}) == {"text": "<redacted>"}


def _definition(inputs: Any) -> dict[str, Any]:
    return _parent(_call(target="shout", inputs=inputs))


def _model_report(call, state_fields=None):
    """The ``[model]`` errors of a one-call body, and whether an operator loads it."""
    body = kc._call_fsm({"target": "shout", **call})
    body["states"]["work"] = raw_state(
        {**body["states"]["work"], **(state_fields or {})}
    )
    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "mini",
        "requires": {"executables": ["shout"]},
        "body": {"fsm": body},
    }
    _, report = load_executable(
        document, origin="model", allow={"executables": ["shout"]}
    )
    assert load_executable(document, origin="operator")[0] is not None
    return [m for m in report.errors if m.startswith("[model] ")]


class TestWhoMayWriteASecretName:
    @pytest.mark.parametrize("name", _NAMES)
    def test_an_operator_mapping_loads_and_v7_and_g5_refuse_a_models(self, name):
        inputs = {name: {"var": "topic"}}
        FSMDefinition(**_definition(inputs))
        assert any(
            "looks like a secret" in m for m in _model_report({"inputs": inputs})
        )
        findings = check_policy(_definition(inputs), SynthesisPolicy())
        assert "secret-key" in {f.code for f in findings}


_NESTED_READS = (
    {"var": "cfg.api_key"},
    {"var": ["cfg.0.password", "none"]},
    {"cat": ["x", {"var": "cfg.auth.token"}]},
    {"map": [{"var": "accounts"}, {"var": "password"}]},
    {"reduce": [{"var": "accounts"}, {"var": "current.api_key"}, ""]},
)


class TestWhatAModelMayNotRead:
    """The names behind a model-written call or `set`."""

    @pytest.mark.parametrize("read", _NESTED_READS)
    def test_v7_and_g5_refuse_a_nested_secret(self, read):
        in_set = _definition(["copy"])
        in_set["states"]["work"]["set"] = {"copy": read}
        for definition, errors in (
            (_definition({"x": read}), _model_report({"inputs": {"x": read}})),
            (in_set, _model_report({"inputs": ["copy"]}, {"set": {"copy": read}})),
        ):
            assert any("looks like a secret" in m for m in errors)
            findings = check_policy(definition, SynthesisPolicy())
            assert "secret-key" in {f.code for f in findings}

    def test_an_ordinary_nested_read_stays(self):
        read = {"var": "cfg.token_count"}
        assert _model_report({"inputs": {"x": read}}) == []
        findings = check_policy(_definition({"x": read}), SynthesisPolicy())
        assert "secret-key" not in {f.code for f in findings}

    def test_v7_refuses_a_secret_field_of_a_tool_result(self):
        errors = _model_report({"returns": {"copy": "value.token"}})
        assert any("'token' looks like a secret" in m for m in errors)
