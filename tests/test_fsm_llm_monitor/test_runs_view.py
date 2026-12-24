"""The runs view of the monitor (epic item 7.1).

``GET /api/runs`` reads an event log that real ``Runner`` runs wrote (scripted doubles, no model):
a run that waits for a notice, a run that ended, a run that spawned another and chats. The view is
read only, holds names, ids, codes and counts, and answers 404 with no event log. The second half
is the other bullet of 7.1: an FSM with a ``call`` state launches when the monitor was given a
registry and keeps its refusal without one.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm_monitor.server import app, configure, get_manager
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm import spawn_support as spawn
from tests.test_fsm_llm import test_team_primitives as team_rows
from tests.test_fsm_llm.test_executable_adapters import _doc
from tests.test_fsm_llm.test_wait_engine import _definition
from tests.test_fsm_llm_monitor.support import _manager


def _pay() -> dict[str, Any]:
    fsm = _definition(returns={"receipt": "value.receipt"})
    return _doc(fsm=fsm, ident="pay", inputs=(), outputs=("receipt",))


def _serve(root: Path | None, *, api_key: str | None = None) -> TestClient:
    mgr = _manager()
    if root is not None:
        mgr.attach_event_log(EventLog(root))
    configure(manager=mgr, api_key=api_key)
    return TestClient(app)


def _rows(client: TestClient) -> dict[str, dict[str, Any]]:
    response = client.get("/api/runs")
    assert response.status_code == 200, response.text
    return {row["handle"]: row for row in response.json()["runs"]}


@pytest.fixture
def recorded(tmp_path: Path) -> SimpleNamespace:
    """A log root with four runs: one waits for ``paid``, one took it and ended, ``boss`` chats
    after spawning ``worker``, and ``worker`` ended."""
    boss = spawn.boss(**{"as": "scout"})
    registry = spawn.registry(_pay(), spawn.worker(), boss)
    with EventLog(tmp_path) as log:
        runner = spawn.runner_of(registry, log, spawn.Gated(block=None))
        waiting = runner.start("pay").handle
        done = runner.start("pay").handle
        assert done is not None
        ended = runner.notify(done, "paid", {"receipt": "hunter2 receipt text"})
        assert ended is not None and ended.status.value == "ok"
        parent = runner.start("boss").handle
        assert runner.drain(spawn.BOUND)
        child = next(
            h for h in log.conversation_ids() if h not in {waiting, done, parent}
        )
        runner.close()
    return SimpleNamespace(
        root=tmp_path, waiting=waiting, done=done, parent=parent, child=child
    )


class TestRunsView:
    def test_each_run_shows_its_status_its_wait_its_notices_and_its_kin(
        self, recorded: Any
    ) -> None:
        rows = _rows(_serve(recorded.root))
        waiting, done = rows[recorded.waiting], rows[recorded.done]
        assert (waiting["executable"], waiting["status"], waiting["waiting"]) == (
            "pay",
            "open",
            "awaiting_notice",
        )
        assert (done["status"], done["waiting"]) == ("ok", None)
        assert done["notices"] == [
            {"notice": "paid", "source": "user", "sent": 1, "delivered": 1}
        ]
        parent, child = rows[recorded.parent], rows[recorded.child]
        assert (parent["children"], parent["members"]) == ([recorded.child], ["scout"])
        assert (child["parent"], child["status"]) == (recorded.parent, "ok")

    def test_no_payload_value_or_reference_leaves(self, recorded: Any) -> None:
        text = _serve(recorded.root).get("/api/runs").text
        for hidden in ("hunter2", "child-done", "_ref", "sha256"):
            assert hidden not in text

    def test_a_team_shows_member_and_key_names_and_no_value_or_claim(
        self, tmp_path: Path
    ) -> None:
        registry = spawn.registry(team_rows.crew(), spawn.worker(hold=True))
        with EventLog(tmp_path) as log:
            runner = team_rows.team_runner(registry, log)
            root = runner.start("crew").handle
            assert root is not None
            spawn.wait_children(runner)
            for entry in ("plan", "api_key"):
                team_rows.use(
                    runner, root, "team_remember", entry=entry, value="hunter2"
                )
            team_rows.use(runner, root, "team_claim", entry="job1")
            runner.close()
        client = _serve(tmp_path)
        row = _rows(client)[root]
        assert (row["members"], row["memory"]) == (["scout"], {"core": ["plan"]})
        text = client.get("/api/runs").text
        for hidden in ("hunter2", "job1", "api_key"):
            assert hidden not in text


# ---- a `call` state in an FSM launch -------------------------------------------------------------


def _host() -> dict[str, Any]:
    status = {"var": "call_result.status"}
    return kc._fsm(
        "Host",
        "hello",
        kc._state("hello", response_instructions="Hello.", transitions=[kc._go("run")]),
        kc._state(
            "run",
            call={"target": "kid", "returns": {"out": "result"}, "on_failure": "sorry"},
            transitions=[
                kc._go(
                    "done",
                    priority=1,
                    conditions=kc._when("call_result", {"==": [status, "ok"]}),
                ),
                kc._go(
                    "sorry",
                    priority=2,
                    conditions=kc._when(
                        "call_result", {"in": [status, ["failed", "aborted"]]}
                    ),
                ),
            ],
        ),
        kc._state("done", response_instructions="Done."),
        kc._state("sorry", response_instructions="Sorry."),
    )


@pytest.fixture
def scripted(monkeypatch: pytest.MonkeyPatch) -> ScriptedLLM:
    """The model of every launched FSM: a double in place of the interface ``API`` builds."""
    from fsm_llm.engine.api import conversation

    llm = ScriptedLLM(default_response="r")
    monkeypatch.setattr(conversation, "LiteLLMInterface", lambda **kwargs: llm)
    return llm


def _launch(client: TestClient) -> Any:
    return client.post("/api/fsm/launch", json={"fsm_json": _host(), "model": "m"})


class TestACallStateLaunches:
    def test_with_no_flag_only_a_built_in_target_launches(
        self, scripted: ScriptedLLM
    ) -> None:
        client = _serve(None)
        response = _launch(client)
        assert response.status_code == 400
        assert "the call state 'run' targets 'kid'" in response.json()["detail"]
        assert get_manager().list_instances(None) == []
        host = _host()
        host["states"]["run"]["call"] = {
            "target": "reasoning.deductive",
            "inputs": {"problem": "What follows?"},
            "on_failure": "sorry",
        }
        body = {"fsm_json": host, "model": "m"}
        assert client.post("/api/fsm/launch", json=body).status_code == 200
