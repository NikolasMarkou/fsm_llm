"""The two seams a graph run needs from ``FsmBodyExecutable`` (plan 31d45e86, step 10).

A pattern written as a plain graph (no handler, no hook) runs through the executable adapter, so the
adapter has to carry two things the handler path got from the agent classes:

- ``FsmBodyExecutable(approver=)``: the host's ``HumanInTheLoop`` reaches the run's own ``API``, so a
  ``call`` state that applies a flagged tool asks it. It is host authority bound to the EXECUTABLE:
  never a field of ``RunContext`` (a context carries no approver and no grant, pinned by
  ``test_run_context_adoption.py`` and ``test_one_graph_hitl.py``) and never read from the document.
- the ``result`` of the terminal state (``State.result``) is the ``status`` and ``reason`` of the
  ``RunResult``; a terminal state that declares none still reports ``ok``.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from fsm_llm.core.codes import Reason, Status
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.adapters import FsmBodyExecutable
from fsm_llm.engine.executables.registry import ExecutableRegistry
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm import test_one_graph_hitl as hitl


def _envelope(fsm: dict[str, Any], *, tools: bool = False) -> dict[str, Any]:
    document: dict[str, Any] = {
        "schema": "fsm-llm/executable",
        "kind": "fsm",
        "id": "seam",
        "contract": {"inputs": ["topic"], "outputs": []},
        "body": {"fsm": fsm},
    }
    if tools:
        document["requires"] = {"tools": "some"}
    return document


def _executable(
    fsm: dict[str, Any], *, tools: bool = False, **kwargs: Any
) -> FsmBodyExecutable:
    exe = ExecutableRegistry().add_document(_envelope(fsm, tools=tools))
    assert isinstance(exe, FsmBodyExecutable)
    if kwargs:
        exe = FsmBodyExecutable(exe.envelope, **kwargs)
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


def _run(exe: FsmBodyExecutable, **context: Any):
    return exe.instantiate().run(
        {"topic": "why"},
        context=RunContext(llm_interface=ScriptedLLM(default_response="r"), **context),
    )


class TestTheTerminalResultIsTheRunResult:
    @pytest.mark.parametrize(
        ("declared", "status", "reason"),
        [
            ({"status": "ok"}, Status.OK, None),
            ({"status": "failed"}, Status.FAILED, None),
            (
                {"status": "aborted", "reason": "budget_spent"},
                Status.ABORTED,
                Reason.BUDGET_SPENT,
            ),
            (
                {"status": "failed", "reason": "provider_error"},
                Status.FAILED,
                Reason.PROVIDER_ERROR,
            ),
        ],
    )
    def test_the_declared_result_is_projected(self, declared, status, reason):
        result = _run(_executable(_two_ends(declared)))
        assert (result.status, result.reason) == (status, reason)

    def test_a_terminal_state_with_no_result_is_ok(self):
        result = _run(_executable(_two_ends(None)))
        assert (result.status, result.reason, result.success) == (
            Status.OK,
            None,
            True,
        )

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
