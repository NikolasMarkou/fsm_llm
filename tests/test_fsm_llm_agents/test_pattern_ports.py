"""Why the four fan-out patterns keep their private tools (plan b437dce8 step 18).

``orchestrator``, ``adapt``, ``self_consistency`` and ``parallel_react`` each fan work out through a
private tool module. Each row here makes the port that would delete it: the shipped file with its
fan-out state rewritten into a ``parallel`` state whose branch is a run, loaded, and run by plain
``Agent.run`` on the scripted model of that pattern's request-byte golden row.

Two facts are measured per pattern. A run branch is a spawned run and needs the ``Runner`` that
holds its parent; an ``Agent`` run has none, even when its ``context=`` carries one (an agent takes
the interface, log, token and ledger of a context and nothing else), so the state ends
``failed/push_failed``. And the golden row moves: the requests of the fan-out are not sent. A change
that closes the blocker turns a row red and reopens the port.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any
from unittest import mock

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.self_consistency_steps import SAMPLE_FSM
from fsm_llm.core.codes import Reason
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.api import parallel_spawn
from fsm_llm.engine.context import RunContext
from tests import pattern_runs as runs
from tests.executables_corpus import GRAPH_REQUEST_BYTES_PATH, REQUEST_BYTES_PATH


class _Host:
    """Stands where a ``Runner`` would: records every run it is asked to start."""

    def __init__(self) -> None:
        self.asked: list[Any] = []

    async def aspawn_all(
        self, parent: str, requests: list[Any], **_: Any
    ) -> list[None]:
        self.asked.extend(requests)
        return [None] * len(requests)


def _child(**call: Any) -> dict[str, Any]:
    """A child graph of one speaking state, or of one ``call`` state when *call* is given."""
    if not call:
        return SAMPLE_FSM
    done = {
        "id": "done",
        "description": "Done",
        "purpose": "End",
        "response_instructions": "",
    }
    status = {"var": "call_result.status"}
    edge = {
        "target_state": "done",
        "description": "The call is over",
        "conditions": [
            {
                "description": "The call is over",
                "logic": {"in": [status, ["ok", "failed", "aborted"]]},
            }
        ],
    }
    work = {
        "id": "work",
        "description": "Apply the tool",
        "purpose": "Apply the tool",
        "response_instructions": "",
        "call": {**call, "on_failure": "done"},
        "transitions": [edge],
    }
    return {
        "name": "child",
        "description": "One tool call",
        "initial_state": "work",
        "states": {"work": work, "done": done},
    }


def _ported(
    pattern: str,
    state_id: str,
    returns: dict[str, str],
    fsm: dict[str, Any] | None = None,
) -> Any:
    """The shipped file *pattern* with *state_id* fanning out to one run of *fsm*."""
    document = json.loads(
        (runs.TEMPLATES / f"{pattern}.json").read_text(encoding="utf-8")
    )
    state = document["body"]["fsm"]["states"][state_id]
    old = state.pop("call", None) or state.pop("parallel")
    state["parallel"] = {
        "branches": [{"graph": {"fsm": fsm or _child()}}],
        "returns": returns,
        "on_failure": old["on_failure"],
    }
    state["transitions"] = json.loads(
        json.dumps(state["transitions"]).replace("call_result.", "parallel_result.")
    )
    envelope, report = load_executable(document)
    assert envelope is not None and report.is_valid, report.errors
    return envelope


@pytest.fixture
def fan_outs(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    """``(state id, reason)`` of every record a fan-out of runs refused itself with."""
    seen: list[tuple[str, Any]] = []
    real = parallel_spawn.form_record

    def spy(state_id: str, status: Any, reason: Any = None, **extra: Any) -> Any:
        seen.append((state_id, reason))
        return real(state_id, status, reason, **extra)

    monkeypatch.setattr(parallel_spawn, "form_record", spy)
    return seen


def _run(envelope: Any, host: _Host, tools: Any = None) -> list[dict[str, str]]:
    """The requests of one plain ``Agent.run`` of *envelope*, its ``context=`` offering *host*."""
    case = runs.Case(
        lambda m: Agent(envelope, tools, context=RunContext(runner=host), **runs._kw(m))
    )
    return runs._run(case)["requests"]  # type: ignore[no-any-return]


def _asked_with_a_runner(envelope: Any, tools: Any = None) -> list[Any]:
    """The control: what the same run asks of its host when the run context is made to hold one.
    A port that asked nothing here would be a broken rewrite, not a measured blocker."""
    host = _Host()
    real = Agent._run_context

    def holding(self: Agent, *args: Any) -> RunContext:
        return dataclasses.replace(real(self, *args), runner=host)

    with mock.patch.object(Agent, "_run_context", holding):
        _run(envelope, _Host(), tools)
    return [request["site"] for request in host.asked]


def _golden(row: str) -> list[dict[str, str]]:
    path = REQUEST_BYTES_PATH if row == "parallel_react" else GRAPH_REQUEST_BYTES_PATH
    return json.loads(path.read_text(encoding="utf-8"))[row]["requests"]  # type: ignore[no-any-return]


def _labels(requests: list[dict[str, str]]) -> list[str]:
    return [request["label"] for request in requests]


def test_orchestrator_cannot_delegate_to_run_branches(fan_outs):
    host = _Host()
    envelope = _ported("orchestrator", "delegate", {"worker_results": "value"})
    requests = _run(envelope, host)

    assert ("delegate", Reason.PUSH_FAILED) in fan_outs
    assert host.asked == []
    golden = _golden("orchestrator")
    assert requests != golden
    # the golden run reviews what its workers returned; the port never reaches that review
    assert "field:all_collected" in _labels(golden)
    assert "field:all_collected" not in _labels(requests)
    assert _asked_with_a_runner(envelope) == [{"state": "delegate", "branch": 0}]


def test_adapt_cannot_run_its_subtasks_as_run_branches(fan_outs):
    host = _Host()
    envelope = _ported("adapt", "run_subtasks", {"subtask_results": "value"})
    requests = _run(envelope, host)

    assert ("run_subtasks", Reason.PUSH_FAILED) in fan_outs
    assert host.asked == []
    golden = _golden("adapt")
    assert requests != golden
    # every sub-run attempts its subtask; the port makes the parent's one attempt only
    assert _labels(golden).count("field:attempt_result") > 1
    assert _labels(requests).count("field:attempt_result") == 1
    assert _asked_with_a_runner(envelope) == [{"state": "run_subtasks", "branch": 0}]


def test_self_consistency_cannot_sample_in_run_branches(fan_outs):
    host = _Host()
    envelope = _ported("self_consistency", "sample_all", {"sample_entries": "value"})
    requests = _run(envelope, host)

    assert ("sample_all", Reason.PUSH_FAILED) in fan_outs
    assert host.asked == []
    # the golden run is its samples and nothing else; the port takes none
    assert _labels(_golden("self_consistency")) == ["reply"] * 3
    assert requests == []
    assert _asked_with_a_runner(envelope) == [{"state": "sample_all", "branch": 0}]


def test_parallel_react_cannot_run_its_batch_as_run_branches(fan_outs):
    host = _Host()
    ran: list[str] = []
    tools = runs._tools(many=True)
    real = tools.execute

    def execute(call: Any, **kwargs: Any) -> Any:
        ran.append(call.tool_name)
        return real(call, **kwargs)

    tools.execute = execute  # type: ignore[method-assign]
    child = _child(target="search", inputs={"x": "1"})
    envelope = _ported("parallel_react", "act", {"batch_results": "value"}, child)
    requests = _run(envelope, host, tools)

    assert ("act", Reason.PUSH_FAILED) in fan_outs
    assert host.asked == [] and ran == []
    # the golden's later requests read the observation of the batch; no batch ran here
    assert requests != _golden("parallel_react")
    asked = _asked_with_a_runner(envelope, runs._tools(many=True))
    assert asked[:1] == [{"state": "act", "branch": 0}] and ran == []
