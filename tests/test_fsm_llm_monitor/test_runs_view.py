"""The runs view of the monitor (plan b437dce8 step 31, epic item 7.1).

``GET /api/runs`` reads an event log that real ``Runner`` runs wrote (scripted doubles, no model):
a run that waits for a notice, a run that ended, a run that spawned another and chats. The view is
read only, holds names, ids, codes and counts, and answers 404 with no event log. The second half
is the other bullet of 7.1: an FSM with a ``call`` state launches when the monitor was given a
registry and keeps its refusal without one.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from fsm_llm.engine.api.team_memory import load_team_memory, save_team_memory
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.monitor import eventlog
from fsm_llm.monitor.server import app, configure, get_manager
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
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
    def test_it_is_a_404_without_an_event_log(self) -> None:
        response = _serve(None).get("/api/runs")
        assert response.status_code == 404
        assert response.json() == {"detail": "no event log"}

    def test_it_is_gated_by_the_api_key(self, tmp_path: Path) -> None:
        client = _serve(tmp_path, api_key="k")
        assert client.get("/api/runs").status_code == 401
        ok = client.get("/api/runs", headers={"X-API-Key": "k"})
        assert ok.status_code == 200 and ok.json() == {"runs": [], "truncated": False}

    def test_an_open_run_shows_what_it_waits_for(self, recorded: Any) -> None:
        row = _rows(_serve(recorded.root))[recorded.waiting]
        assert (row["executable"], row["status"], row["waiting"], row["state"]) == (
            "pay",
            "open",
            "awaiting_notice",
            "hold",
        )
        assert row["notices"] == [] and row["parent"] is None and not row["damaged"]

    def test_an_ended_run_shows_its_status_and_its_notices(self, recorded: Any) -> None:
        row = _rows(_serve(recorded.root))[recorded.done]
        assert (row["status"], row["waiting"]) == ("ok", None)
        assert row["notices"] == [
            {"notice": "paid", "source": "user", "sent": 1, "delivered": 1}
        ]

    def test_spawned_runs_are_linked_both_ways(self, recorded: Any) -> None:
        rows = _rows(_serve(recorded.root))
        assert rows[recorded.parent]["children"] == [recorded.child]
        assert rows[recorded.child]["parent"] == recorded.parent
        assert rows[recorded.child]["executable"] == "worker"
        assert rows[recorded.child]["status"] == "ok"

    def test_the_roster_shows_the_member_name(self, recorded: Any) -> None:
        rows = _rows(_serve(recorded.root))
        assert rows[recorded.parent]["members"] == ["scout"]
        assert rows[recorded.waiting]["members"] == []

    def test_open_runs_come_first(self, recorded: Any) -> None:
        response = _serve(recorded.root).get("/api/runs")
        statuses = [row["status"] for row in response.json()["runs"]]
        assert statuses == ["open", "open", "ok", "ok"]

    def test_no_payload_value_or_reference_leaves(self, recorded: Any) -> None:
        text = _serve(recorded.root).get("/api/runs").text
        for hidden in ("hunter2", "child-done", "_ref", "sha256"):
            assert hidden not in text

    def test_reading_writes_nothing(self, recorded: Any) -> None:
        def tree() -> dict[str, bytes]:
            return {
                str(p.relative_to(recorded.root)): p.read_bytes()
                for p in recorded.root.rglob("*")
                if p.is_file()
            }

        client = _serve(recorded.root)
        before = tree()
        _rows(client)
        assert tree() == before

    @pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
    def test_there_is_no_write_route(self, recorded: Any, method: str) -> None:
        client = _serve(recorded.root)
        assert client.request(method, "/api/runs").status_code == 405

    def test_a_log_with_no_run_is_no_row(self, tmp_path: Path) -> None:
        with EventLog(tmp_path) as log:
            log.append("abc", "turn/end", outcome="committed")
        assert _rows(_serve(tmp_path)) == {}

    def test_a_shape_log_shows_names_only(self, tmp_path: Path) -> None:
        with EventLog(tmp_path, privacy="shape") as log:
            log.append("abc", "run/start", target="pay", source="user")
        row = _rows(_serve(tmp_path))["abc"]
        assert (row["executable"], row["status"]) == ("pay", "open")
        assert (row["waiting"], row["members"], row["memory"]) == (None, [], {})

    def test_an_unchanged_log_is_read_once(self, recorded: Any) -> None:
        client = _serve(recorded.root)
        eventlog._RUN_CACHE.clear()
        first = _rows(client)
        reads: list[str] = []
        real = eventlog._read_run

        def counting(log: Any, conversation_id: str) -> Any:
            reads.append(conversation_id)
            return real(log, conversation_id)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(eventlog, "_read_run", counting)
            assert _rows(client) == first
        assert reads == []


class TestTheTeamView:
    """What leaves of the memory of a ``Runner(team=True)`` tree, read from its ``team-<root>``
    stream: roster names and key names, never a value, a handle or anything else."""

    @pytest.fixture
    def team(self, tmp_path: Path) -> SimpleNamespace:
        registry = spawn.registry(team_rows.crew(), spawn.worker(hold=True))
        with EventLog(tmp_path) as log:
            runner = team_rows.team_runner(registry, log)
            root = runner.start("crew").handle
            assert root is not None
            spawn.wait_children(runner)
            scout = runner._board.roster(root)["scout"]
            use = team_rows.use
            use(runner, root, "team_remember", entry="plan", value="hunter2")
            use(runner, scout, "team_remember", entry="owner", value="hunter2")
            use(runner, root, "team_remember", entry="api_key", value="hunter2")
            use(runner, root, "team_claim", entry="job1")
            runner.close()
        return SimpleNamespace(root_dir=tmp_path, root=root, scout=scout)

    def test_the_root_shows_its_roster_and_the_key_names(self, team: Any) -> None:
        row = _rows(_serve(team.root_dir))[team.root]
        assert row["members"] == ["scout"]
        assert row["memory"] == {"core": ["owner", "plan"]}

    def test_no_value_and_no_claim_leaves(self, team: Any) -> None:
        text = _serve(team.root_dir).get("/api/runs").text
        for hidden in ("hunter2", "job1", "api_key"):
            assert hidden not in text

    def test_a_member_row_carries_no_team_memory(self, team: Any) -> None:
        row = _rows(_serve(team.root_dir))[team.scout]
        assert (row["members"], row["memory"]) == ([], {})

    def test_a_change_of_the_memory_shows_without_a_change_of_the_run_log(
        self, team: Any
    ) -> None:
        client = _serve(team.root_dir)
        _rows(client)
        with EventLog(team.root_dir) as log:
            memory = load_team_memory(log, team.root)
            memory.set("core", "deadline", "friday")
            save_team_memory(log, team.root, memory)
        assert "deadline" in _rows(client)[team.root]["memory"]["core"]


def test_the_page_has_the_panel_the_action_and_the_module() -> None:
    from fsm_llm.monitor.server import STATIC_DIR, TEMPLATE_DIR

    html = (TEMPLATE_DIR / "index.html").read_text(encoding="utf-8")
    app_js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert 'id="runs-panel"' in html and 'data-action="refresh-runs"' in html
    assert "'refresh-runs'" in app_js and "./pages/runs.js" in app_js
    assert (STATIC_DIR / "pages" / "runs.js").is_file()


# ---- a `call` state in an FSM launch -------------------------------------------------------------


def _kid() -> dict[str, Any]:
    fsm = kc._fsm(
        "Kid",
        "c1",
        kc._state("c1", response_instructions="C1.", transitions=[kc._go("c2")]),
        kc._state("c2", set={"result": "child-done"}, response_instructions="C2."),
    )
    return spawn.envelope("kid", fsm, outputs=("result",))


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
    def test_without_a_registry_the_refusal_stays(self, scripted: ScriptedLLM) -> None:
        client = _serve(None)
        response = _launch(client)
        assert response.status_code == 400
        assert "'call' state ('run')" in response.json()["detail"]
        assert "fsm-llm-run" in response.json()["detail"]
        assert get_manager().list_instances(None) == []

    def test_with_executables_the_frame_runs_and_the_caller_answers(
        self, scripted: ScriptedLLM
    ) -> None:
        registry = ExecutableRegistry()
        registry.add_document(_kid())
        mgr = _manager()
        mgr.attach_executables(registry)
        configure(manager=mgr)
        client = TestClient(app)
        response = _launch(client)
        assert response.status_code == 200, response.text
        instance = response.json()["instance_id"]
        started = client.post(f"/api/fsm/{instance}/start", json={})
        assert started.status_code == 200, started.text
        conversation = started.json()["conversation_id"]
        reply = client.post(
            f"/api/fsm/{instance}/converse",
            json={"message": "hi", "conversation_id": conversation},
        )
        assert reply.status_code == 200, reply.text
        assert (reply.json()["current_state"], reply.json()["is_terminal"]) == (
            "done",
            True,
        )

    def test_with_a_library_the_target_is_a_saved_executable(
        self, scripted: ScriptedLLM, tmp_path: Path
    ) -> None:
        folder = tmp_path / "executables"
        folder.mkdir()
        doc = {**_kid(), "lifecycle": "draft"}
        (folder / "kid.json").write_text(json.dumps(doc), encoding="utf-8")
        mgr = _manager()
        mgr.attach_library(tmp_path)
        configure(manager=mgr)
        client = TestClient(app)
        response = _launch(client)
        assert response.status_code == 200, response.text
        instance = response.json()["instance_id"]
        conversation = client.post(f"/api/fsm/{instance}/start", json={}).json()[
            "conversation_id"
        ]
        reply = client.post(
            f"/api/fsm/{instance}/converse",
            json={"message": "hi", "conversation_id": conversation},
        )
        assert reply.json()["current_state"] == "done", reply.text
