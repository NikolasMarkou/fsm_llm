"""The three seams a graph run needs from ``GraphExecutable``.

A pattern written as a plain graph (no handler, no hook) runs through the executable adapter, so the
adapter has to carry three things the handler path got from the code around it:

- ``GraphExecutable(approver=)``: the host's ``HumanInTheLoop`` reaches the run's own ``API``, so a
  ``call`` state that applies a flagged tool asks it. It is host authority bound to the EXECUTABLE:
  never a field of ``RunContext`` (a context carries no approver and no grant, pinned by
  ``test_run_context_adoption.py`` and ``test_one_graph_hitl.py``) and never read from the document.
- the ``result`` of the terminal state (``State.result``) is the ``status`` and ``reason`` of the
  ``RunResult``; a terminal state that declares none still reports ``ok``.
- ``GraphExecutable(tools=)``: the PRIVATE primitives of the executable (what a handler did before),
  bound by code at registration and never by the document, served to the run's ``API`` beside the
  tools of the context, and to its frame when a ``call`` state names the executable. A name that exists on both sides is a ``NameCollisionError``, and a tool
  registered later under a private name never takes its place.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions.executable import (
    parse_executable,
)
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.adapters import GraphExecutable
from fsm_llm.engine.executables.registry import ExecutableRegistry
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm import test_one_graph_hitl as hitl


def _envelope(fsm: dict[str, Any], *, tools: bool = False) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "seam",
        "contract": {"inputs": ["topic"], "outputs": []},
        "body": {"fsm": fsm},
    }
    if tools:
        document["requires"] = {"tools": "some"}
    return document


def _executable(
    fsm: dict[str, Any], *, tools: bool = False, **kwargs: Any
) -> GraphExecutable:
    exe = ExecutableRegistry().add_document(_envelope(fsm, tools=tools))
    assert isinstance(exe, GraphExecutable)
    if kwargs:
        exe = GraphExecutable(exe.envelope, **kwargs)
    return exe


def _two_ends(result: dict[str, Any] | None) -> dict[str, Any]:
    """``a`` goes at once to the terminal state ``b``, which declares *result* (or none)."""
    end: dict[str, Any] = {"response_instructions": ""}
    if result is not None:
        end["result"] = result
    return kc._fsm(
        "Ends",
        "a",
        kc._state("a", response_instructions="", transitions=[kc._go("b")]),
        kc._state("b", **end),
    )


def _run(exe: GraphExecutable, **context: Any):
    return exe.instantiate().run(
        {"topic": "why"},
        context=RunContext(llm_interface=ScriptedLLM(default_response="r"), **context),
    )


class TestTheTerminalResultIsTheRunResult:
    def test_a_failed_result_is_not_a_success(self):
        result = _run(_executable(_two_ends({"status": "failed"})))
        assert result.success is False


def _flagged_call_body() -> dict[str, Any]:
    return hitl._definition()


def _run_flagged(approver: Any):
    hitl.CALLS.clear()
    tools = hitl._tools()
    exe = _executable(_flagged_call_body(), tools=True, approver=approver)
    result = exe.instantiate().run(
        {"topic": "why"},
        context=RunContext(
            llm_interface=ScriptedLLM(default_response="r"), tools=tools
        ),
    )
    return result, tools


class TestTheApproverReachesTheRunsApi:
    def test_an_approver_that_says_yes_lets_the_flagged_tool_run(self):
        approver = hitl._Approver(True)
        _result, tools = _run_flagged(approver.hitl)
        assert len(approver.asks) == 1
        assert hitl.CALLS == [("mail", "why")]
        assert tools.seen[0][0] == "mail"

    def test_an_approver_that_says_no_stops_the_tool(self):
        approver = hitl._Approver(False)
        _result, tools = _run_flagged(approver.hitl)
        assert len(approver.asks) == 1
        assert hitl.CALLS == [] and tools.seen == []

    def test_no_approver_refuses_the_flagged_tool(self):
        _result, tools = _run_flagged(None)
        assert hitl.CALLS == [] and tools.seen == []

    def test_a_run_context_still_carries_no_approver_and_no_grant(self):
        members = {f.name for f in dataclasses.fields(RunContext)}
        assert not any("approv" in m or "grant" in m for m in members)

    def test_the_approver_is_checked_when_the_executable_is_built(self):
        with pytest.raises(TypeError):
            _executable(_two_ends(None), approver="yes")

    def test_the_executable_with_no_approver_keeps_none(self):
        assert _executable(_two_ends(None)).approver is None


# --------------------------------------------------------------
# GraphExecutable(tools=): private primitives
# --------------------------------------------------------------


def _registry_of(*names: str, seen: list[str] | None = None) -> ToolRegistry:
    """A registry whose tool *name* answers ``<name>:<topic>`` and notes itself in *seen*."""
    tools = ToolRegistry()
    for name in names:

        def run(topic: str, *, _name: str = name) -> str:
            if seen is not None:
                seen.append(_name)
            return f"{_name}:{topic}"

        tools.register_function(run, name=name, description=name)
    return tools


def _applies(*targets: str) -> dict[str, Any]:
    """One silent ``call`` state per target, in order; ``out_<target>`` takes each result."""
    ids = [f"apply_{n}" for n in range(len(targets))] + ["done"]
    states = [
        kc._state(
            ids[n],
            response_instructions="",
            call={
                "target": target,
                "inputs": ["topic"],
                "returns": {f"out_{target}": "value"},
                "on_failure": ids[n + 1],
                "result_key": f"record_{n}",
            },
            transitions=[
                kc._go(
                    ids[n + 1],
                    conditions=kc._when(
                        f"record_{n}",
                        {
                            "in": [
                                {"var": f"record_{n}.status"},
                                ["ok", "failed", "aborted"],
                            ]
                        },
                    ),
                )
            ],
        )
        for n, target in enumerate(targets)
    ]
    states.append(kc._state("done", response_instructions=""))
    return kc._fsm("Applies", ids[0], *states)


def _applying(
    *targets: str, private: ToolRegistry | None, outputs: tuple[str, ...] | None = None
) -> GraphExecutable:
    document = _envelope(_applies(*targets))
    document["contract"]["outputs"] = list(
        outputs if outputs is not None else (f"out_{t}" for t in targets)
    )
    return GraphExecutable(parse_executable(document), tools=private)


class TestPrivatePrimitives:
    def test_a_name_on_both_sides_is_refused_before_anything_runs(self, subtests):
        for where in ["context", "executable"]:
            with subtests.test(where=where):
                seen: list[str] = []
                exe = _applying("hidden", private=_registry_of("hidden", seen=seen))
                registry = ExecutableRegistry()
                other: dict[str, Any] = {"registry": registry}
                if where == "context":
                    other = {"tools": _registry_of("hidden", seen=seen)}
                else:
                    registry.add_document(
                        {**_envelope(_two_ends(None)), "id": "hidden"}
                    )
                with pytest.raises(NameCollisionError, match="hidden"):
                    _run(exe, **other)
                assert seen == []


# --------------------------------------------------------------
# The same executable as the target of a `call` state
# --------------------------------------------------------------


def _calling(target: str, *, inputs: Any = ("topic",)) -> dict[str, Any]:
    """A graph whose one ``call`` state names *target* and takes its ``out``."""
    status = {"var": "called.status"}
    return kc._fsm(
        "Caller",
        "go",
        kc._state(
            "go",
            response_instructions="",
            call={
                "target": target,
                "inputs": list(inputs),
                "returns": {"out": "out_hidden"},
                "on_failure": "broken",
                "result_key": "called",
            },
            transitions=[
                kc._go(
                    "done",
                    priority=1,
                    conditions=kc._when("called", {"==": [status, "ok"]}),
                ),
                kc._go(
                    "broken",
                    priority=2,
                    conditions=kc._when(
                        "called", {"in": [status, ["failed", "aborted"]]}
                    ),
                ),
            ],
        ),
        kc._state("done", response_instructions=""),
        kc._state("broken", response_instructions="", result={"status": "failed"}),
    )


def _call(exe: GraphExecutable, **api_kwargs: Any) -> tuple[Any, Any]:
    """``(data, called)`` of one run of a graph that calls *exe*."""
    registry = ExecutableRegistry()
    registry.register(exe)
    api = API.from_definition(
        _calling(exe.id),
        llm_interface=ScriptedLLM(),
        targets=registry,
        **api_kwargs,
    )
    conversation_id, _ = api.start_conversation({"topic": "tides"})
    api.run_until_terminal(conversation_id, max_steps=20)
    data = api.get_data(conversation_id)
    return data, (data["called"]["status"], data["called"]["reason"])


def _waiting(private: ToolRegistry, description: str = "") -> GraphExecutable:
    """``hold`` waits for a notice, then ``apply_0`` applies the private tool ``hidden``."""
    fsm = _applies("hidden")
    status = {"var": "wait_result.status"}
    hold = kc._state(
        "hold",
        response_instructions="",
        wait={"notice": "go", "on_failure": "done"},
        transitions=[
            kc._go(
                "apply_0",
                priority=1,
                conditions=kc._when("wait_result", {"==": [status, "ok"]}),
            ),
            kc._go(
                "done",
                priority=2,
                conditions=kc._when(
                    "wait_result", {"in": [status, ["failed", "aborted"]]}
                ),
            ),
        ],
    )
    fsm = {**fsm, "initial_state": "hold", "states": {**fsm["states"], "hold": hold}}
    document = _envelope(fsm)
    document["contract"]["outputs"] = ["out_hidden"]
    document["description"] = description
    return GraphExecutable(parse_executable(document), tools=private)


class TestACalledExecutableKeepsWhatItsCodeOwns:
    def test_its_private_tool_runs_and_is_no_tool_of_the_caller(self) -> None:
        seen: list[str] = []
        exe = _applying("hidden", private=_registry_of("hidden", seen=seen))
        data, called = _call(exe)
        assert (called, data["out"], seen) == (("ok", None), "hidden:tides", ["hidden"])
        # the caller names the private tool itself: it is nobody else's
        registry = ExecutableRegistry()
        registry.register(exe)
        api = API.from_definition(
            _calling("hidden"), llm_interface=ScriptedLLM(), targets=registry
        )
        conversation_id, _ = api.start_conversation({"topic": "tides"})
        api.run_until_terminal(conversation_id, max_steps=20)
        assert api.get_data(conversation_id)["called"]["reason"] == "unknown_target"

    def test_the_tools_of_the_host_stay_beside_them(self) -> None:
        seen: list[str] = []
        exe = _applying("hidden", "shared", private=_registry_of("hidden", seen=seen))
        _data, called = _call(exe, tools=_registry_of("shared", seen=seen))
        assert (called, seen) == (("ok", None), ["hidden", "shared"])

    def test_its_own_tool_wins_over_one_of_the_host_with_that_name(self) -> None:
        own: list[str] = []
        host: list[str] = []
        exe = _applying("hidden", private=_registry_of("hidden", seen=own))
        _data, called = _call(exe, tools=_registry_of("hidden", seen=host))
        assert (called, own, host) == (("ok", None), ["hidden"], [])

    @pytest.mark.parametrize("who", ["executable", "host"])
    def test_its_own_approver_and_the_hosts_must_both_agree(self, who: str) -> None:
        asked: list[str] = []

        def approver(name: str) -> HumanInTheLoop:
            def ask(request: Any) -> bool:
                asked.append(name)
                return name != who

            return HumanInTheLoop(
                approval_policy=lambda call, context: True, approval_callback=ask
            )

        seen: list[str] = []
        plain = _applying("hidden", private=_registry_of("hidden", seen=seen))
        exe = GraphExecutable(
            plain.envelope, tools=plain.tools, approver=approver("executable")
        )
        data, _called = _call(exe, approver=approver("host"))
        assert seen == [] and "out" not in data
        assert asked == (["host"] if who == "host" else ["host", "executable"])

    @pytest.mark.parametrize("registered", ["the same", "another", None])
    def test_a_restart_at_a_wait_finds_them_again_or_ends_the_call(
        self, tmp_path: Any, registered: str | None
    ) -> None:
        first: list[str] = []
        second: list[str] = []

        def api_over(log: EventLog, seen: list[str], held: str | None) -> API:
            registry = ExecutableRegistry()
            if held is not None:
                registry.register(_waiting(_registry_of("hidden", seen=seen), held))
            return API.from_definition(
                _calling("seam"),
                llm_interface=ScriptedLLM(),
                targets=registry,
                event_log=log,
            )

        with EventLog(tmp_path) as log:
            api = api_over(log, first, "the same")
            conversation_id, _ = api.start_conversation({"topic": "tides"})
            api.run_until_terminal(conversation_id, max_steps=20)
            assert api.get_suspension(conversation_id) is not None
            api.detach(conversation_id)
        with EventLog(tmp_path) as log:
            api = api_over(log, second, registered)
            api.resume(conversation_id)
            api.notify(conversation_id, "go", None)
            api.run_until_terminal(conversation_id, max_steps=20)
            data = api.get_data(conversation_id)
        assert first == []
        if registered == "the same":
            assert (data["out"], second) == ("hidden:tides", ["hidden"])
        else:
            assert data["called"]["reason"] == "run_lost" and second == []
