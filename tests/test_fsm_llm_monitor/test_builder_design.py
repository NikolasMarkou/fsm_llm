"""Tests for the design routes of the monitor server (plan 030aea07, step 14).

The builder routes hold one object per session. When the agent a start builds is a real
``MetaBuilderAgent`` the object is a ``DesignSession`` (D-023) and every reply carries its ``design``
object (``findings/design-contract.md`` of the plan); a double is stored as it is and keeps the older
replies (the older builder test files pin that, unchanged). The model is a scripted double: no
network, no real model. The rows hold, per route:

(a) ``POST /api/builder/start`` with ``library_name`` and ``kind``: a saved FSM, workflow and agent
    open as version 1 with no model call; every refusal is a status and a plain detail, a hostile
    name reaches no path;
(b) ``POST /api/builder/send`` of a design session: collect, build, then one change per message, the
    reply carrying ``design``, ``reply`` and the result fields of the CURRENT version;
(c) ``POST /api/builder/command``: show, diff, check, undo, redo, goto, fix, try and adopt, each with
    its success, its refusals (a 200 whose ``reply_kind`` is ``refused``), and a 400 for every bad
    command or argument; ``show``, ``diff``, ``check``, ``undo``, ``redo``, ``goto`` and ``adopt``
    make NO model call (a counting double);
(d) the busy slot: a command during a send (and the reverse) is a 409, a timed-out command keeps the
    slot until its worker ends, a wrong session is a 404, an older-style session a 400;
(e) ``GET /api/builder/result/{id}`` and ``GET /api/builder/progress/{id}``;
(f) ``GET /api/library/{name}``: the document and its verdict, 400, 404, no model call;
(g) the API key gates every new route, and text from a document reaches a reply defanged;
(h) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import fsm_llm.agents.meta_builder as meta_builder
from fsm_llm.agents.meta_builder.agent import MetaBuilderAgent as RealAgent
from fsm_llm.agents.meta_design import RunReport
from fsm_llm.agents.meta_design import session as session_module
from fsm_llm.monitor.definitions import BuilderCommandRequest
from fsm_llm.monitor.server import app, configure, routes_builder
from tests.test_fsm_llm_meta.test_design_session import CountingLLM, _ops, say
from tests.test_fsm_llm_meta.test_meta_fsm import _clean, _hollow
from tests.test_fsm_llm_monitor.support import _manager
from tests.test_fsm_llm_monitor.test_library_executables import _registry

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"
EXAMPLES = ROOT / "examples" / "basic"
START = {"model": "m"}


def _doc(name: str) -> dict[str, Any]:
    return json.loads((DESIGN / f"{name}.json").read_text(encoding="utf-8"))


def _put(lib: Path, folder: str, name: str, doc: Any) -> Path:
    path = lib / folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")
    return path


class _Rig:
    """One monitor over a library with the corpus fixtures, and a scripted model for its agents."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.lib = tmp_path / "lib"
        for name, kind in (
            ("pizza", "fsm"),
            ("appt", "fsm"),
            ("wf", "workflow"),
            ("agent", "agent"),
        ):
            _put(self.lib, "fsms" if kind == "fsm" else "executables", name, _doc(name))
        self.llm = CountingLLM(intents=["fsm"])
        self.agents: list[Any] = []
        rig = self

        class _Scripted(RealAgent):  # a REAL agent over the scripted model
            def __init__(self, config=None, **kwargs):
                super().__init__(config, llm_interface=rig.llm, **kwargs)
                rig.agents.append(self)

        monkeypatch.setattr(meta_builder, "MetaBuilderAgent", _Scripted)
        # the op lane of an FSM edit builds its own interface for the configured model
        monkeypatch.setattr(
            session_module, "LiteLLMInterface", lambda **kwargs: rig.llm
        )
        self.serve()

    def serve(self, *, api_key: str | None = None, library: bool = True) -> TestClient:
        mgr = _manager()
        if library:
            mgr.attach_library(self.lib)
            mgr.attach_executables(_registry(self.lib))
        configure(manager=mgr, api_key=api_key)
        routes_builder._builder_sessions.clear()
        routes_builder._builder_busy.clear()
        routes_builder._builder_starting.clear()
        routes_builder._builder_sessions_lock = None
        self.client = TestClient(app)
        return self.client

    def script(self, *builds: Any) -> None:
        self.llm.builds.extend(builds)

    def start(self, **body: Any) -> dict[str, Any]:
        resp = self.client.post("/api/builder/start", json={**START, **body})
        assert resp.status_code == 200, resp.text
        return resp.json()

    def open_saved(self, name: str, kind: str | None = None) -> str:
        body: dict[str, Any] = {"library_name": name}
        if kind:
            body["kind"] = kind
        return self.start(**body)["session_id"]

    def built(self) -> str:
        """A session with version 1 of an FSM built by chat."""
        self.script(_clean())
        sid = self.start()["session_id"]
        self.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "a bot"}
        )
        built = self.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "build it"}
        )
        assert built.json()["design"]["active"] is True
        return sid

    def command(self, sid: str, command: str, **args: Any):
        return self.client.post(
            "/api/builder/command",
            json={"session_id": sid, "command": command, "args": args},
        )

    def session(self, sid: str) -> Any:
        return routes_builder._builder_sessions[sid][0]

    def model_calls(self) -> int:
        return len(self.llm.requests) + len(self.llm.replies)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    r = _Rig(tmp_path, monkeypatch)
    yield r
    routes_builder._builder_sessions.clear()
    routes_builder._builder_busy.clear()
    routes_builder._builder_starting.clear()


class _FakePort:
    """A run port that answers at once, or blocks on ``gate`` (a slow worker)."""

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.gate = gate
        self.started = threading.Event()
        self.calls: list[dict[str, Any]] = []

    def run(self, kind, document, **kw):
        self.calls.append({"kind": kind, **kw})
        self.started.set()
        if self.gate is not None:
            self.gate.wait(10)
        return RunReport(kind=kind, status="ok", seconds=0.1)


# --------------------------------------------------------------------------- (a) start


class TestStartFromTheLibrary:
    @pytest.mark.parametrize(
        ("name", "kind"),
        [("pizza", "fsm"), ("wf", "workflow"), ("agent", "agent")],
    )
    def test_a_saved_artifact_opens_as_version_one_with_no_model_call(
        self, rig, name, kind
    ):
        data = rig.start(library_name=name)
        assert data["is_complete"] is True
        design = data["design"]
        assert design["active"] is True and design["kind"] == kind
        assert design["loaded_name"] == name and design["editable"] is True
        assert [v["number"] for v in design["versions"]] == [1]
        assert design["versions"][0]["source"] == "load"
        assert data["artifact_type"] == kind
        assert json.loads(data["artifact_json"]) == data["artifact"]
        assert (
            data["reply"] == data["response"] and f"Loaded the {kind}" in data["reply"]
        )
        assert data["reply_kind"] == "command"
        assert rig.model_calls() == 0
        assert rig.llm.calls == 0

    def test_the_stored_session_is_a_design_session(self, rig):
        from fsm_llm.agents.meta_design import DesignSession

        sid = rig.open_saved("pizza")
        assert isinstance(rig.session(sid), DesignSession)

    def test_the_artifact_is_the_saved_document(self, rig):
        data = rig.start(library_name="pizza")
        assert data["artifact"] == _doc("pizza")

    def test_a_name_in_both_folders_needs_a_kind(self, rig):
        _put(rig.lib, "executables", "pizza", _doc("wf"))
        both = rig.client.post(
            "/api/builder/start", json={**START, "library_name": "pizza"}
        )
        assert both.status_code == 400 and "more than one" in both.json()["detail"]
        assert rig.open_saved("pizza", "fsm")
        assert rig.start(library_name="pizza", kind="workflow")["design"]["kind"] == (
            "workflow"
        )

    def test_the_library_text_of_each_refusal(self, rig):
        _put(rig.lib, "fsms", "broken", "{not json")
        _put(rig.lib, "fsms", "listed", ["not", "an", "object"])
        cases = {
            "nothing-here": (404, "no 'nothing-here'"),
            "broken": (400, ""),
            "listed": (400, ""),
            "": (400, "library name"),
            "a/b": (400, "library name"),
            "../../etc/passwd": (400, "library name"),
            "x" * 150: (400, "library name"),
            "bad\x00name": (400, "library name"),
        }
        for name, (status, text) in cases.items():
            resp = rig.client.post(
                "/api/builder/start", json={**START, "library_name": name}
            )
            assert resp.status_code == status, (name, resp.text)
            assert text in resp.json()["detail"], (name, resp.json())
            if "/" in name or "\x00" in name:
                assert name not in resp.json()["detail"]
        assert routes_builder._builder_sessions == {}  # nothing was left behind

    def test_a_name_over_the_request_bound_is_a_validation_error(self, rig):
        resp = rig.client.post(
            "/api/builder/start", json={**START, "library_name": "x" * 500}
        )
        assert resp.status_code == 422

    def test_no_library_is_a_404(self, rig):
        rig.serve(library=False)
        resp = rig.client.post(
            "/api/builder/start", json={**START, "library_name": "pizza"}
        )
        assert resp.status_code == 404 and "library" in resp.json()["detail"]

    def test_a_kind_without_a_name_and_an_unknown_kind_are_refused(self, rig):
        no_name = rig.client.post("/api/builder/start", json={**START, "kind": "fsm"})
        assert no_name.status_code == 400
        bogus = rig.client.post(
            "/api/builder/start",
            json={**START, "library_name": "pizza", "kind": "bogus"},
        )
        assert bogus.status_code == 422

    def test_resuming_a_session_that_was_never_kept_is_a_404(self, rig):
        resp = rig.client.post(
            "/api/builder/start", json={**START, "resume_name": "pizza"}
        )
        assert resp.status_code == 404 and "pizza" in resp.json()["detail"]
        assert routes_builder._builder_sessions == {}

    def test_a_start_with_no_name_is_a_chat_with_an_inactive_design(self, rig):
        data = rig.start()
        assert data["is_complete"] is False
        assert data["design"]["active"] is False and data["design"]["kind"] is None
        assert data["reply"] == data["response"] and data["response"]

    def test_a_hand_written_document_opens_read_only_with_its_reason(self, rig):
        hand = json.loads(
            (EXAMPLES / "simple_greeting" / "fsm.json").read_text("utf-8")
        )
        _put(rig.lib, "fsms", "hand", hand)
        data = rig.start(library_name="hand")
        design = data["design"]
        assert design["editable"] is False and design["editable_reason"]
        sid = data["session_id"]
        before = rig.model_calls()
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "change it"}
        )
        assert sent.status_code == 200
        assert sent.json()["reply_kind"] == "not_applied"
        assert rig.model_calls() == before  # refused with no model call
        assert len(sent.json()["design"]["versions"]) == 1

    def test_the_key_gates_a_start_by_name(self, rig):
        rig.serve(api_key="k")
        body = {**START, "library_name": "pizza"}
        assert rig.client.post("/api/builder/start", json=body).status_code == 401
        ok = rig.client.post(
            "/api/builder/start", json=body, headers={"X-API-Key": "k"}
        )
        assert ok.status_code == 200


# --------------------------------------------------------------------------- (b) send


class TestSendOfADesignSession:
    def test_a_chat_builds_version_one_then_edits_it(self, rig):
        sid = rig.built()
        rig.script(_ops(say("Welcome one"), note="warmer"))
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "greet warmly"}
        )
        assert sent.status_code == 200
        data = sent.json()
        assert data["reply_kind"] == "edit" and data["reply"] == data["response"]
        assert [v["number"] for v in data["design"]["versions"]] == [1, 2]
        assert data["design"]["can_undo"] is True and data["is_complete"] is True
        assert (
            "Welcome one" in data["artifact_json"]
        )  # the CURRENT version, not the agent's
        assert data["artifact_type"] == "fsm" and data["is_valid"] is True

    def test_a_loaded_artifact_is_edited_by_one_message(self, rig):
        sid = rig.open_saved("pizza")
        before = rig.model_calls()
        rig.script(
            _ops(
                {
                    "op": "update_state",
                    "state_id": "start",
                    "response_instructions": "Greet them and ask which size.",
                }
            )
        )
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "be polite"}
        ).json()
        assert sent["reply_kind"] == "edit", sent["reply"]
        assert rig.model_calls() == before + 1  # one change, one model run
        assert [v["source"] for v in sent["design"]["versions"]] == ["load", "refine"]
        assert sent["design"]["loaded_name"] == "pizza"
        assert "Greet them and ask which size." in sent["artifact_json"]

    def test_a_message_that_changes_nothing_adds_no_version(self, rig):
        sid = rig.built()
        rig.script(_ops())
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "nothing"}
        ).json()
        assert sent["reply_kind"] == "no_change"
        assert len(sent["design"]["versions"]) == 1

    def test_the_reply_of_a_refused_change_leaves_the_draft(self, rig):
        sid = rig.built()
        before = rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        bad = _ops({"op": "remove_state", "state_id": "nowhere"})
        rig.script(bad, bad, bad)
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "x"}
        ).json()
        assert sent["reply_kind"] == "not_applied"
        assert sent["artifact_json"] == before


# --------------------------------------------------------------------------- (c) commands


class TestTheCommandsThatNeedNoModel:
    @pytest.fixture
    def edited(self, rig):
        sid = rig.built()
        rig.script(_ops(say("Welcome one")))
        rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "greet"}
        )
        return rig, sid

    def test_every_one_of_them_makes_zero_model_calls(self, edited):
        rig, sid = edited
        before = rig.model_calls()
        doc = json.loads(
            rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )
        doc["description"] = "edited by hand"
        for command, args in (
            ("show", {}),
            ("diff", {}),
            ("diff", {"a": 1, "b": 2}),
            ("check", {}),
            ("undo", {}),
            ("redo", {}),
            ("goto", {"number": 1}),
            ("goto", {"number": 2}),
            ("adopt", {"document": doc}),
        ):
            resp = rig.command(sid, command, **args)
            assert resp.status_code == 200, (command, resp.text)
        assert rig.model_calls() == before

    def test_show_check_and_diff_say_what_they_found(self, edited):
        rig, sid = edited
        shown = rig.command(sid, "show").json()
        assert shown["reply_kind"] == "command" and shown["reply"] == shown["response"]
        assert "ask" in shown["reply"]
        checked = rig.command(sid, "check").json()
        assert checked["design"]["check"]["kind"] == "fsm"
        diff = rig.command(sid, "diff").json()
        assert diff["reply"].startswith("Version 1 to version 2")
        assert diff["design"]["diff"]["from"] == 1 and diff["design"]["diff"]["to"] == 2
        assert "Welcome one" in diff["reply"]
        both = rig.command(sid, "diff", a=2, b=1).json()
        assert both["design"]["diff"]["from"] == 2

    def test_undo_redo_and_goto_move_the_current_version(self, edited):
        rig, sid = edited
        back = rig.command(sid, "undo").json()
        assert back["reply"] == "Back to version 1."
        assert (
            back["design"]["can_redo"] is True and back["design"]["can_undo"] is False
        )
        assert "Welcome one" not in back["artifact_json"]
        fwd = rig.command(sid, "redo").json()
        assert (
            fwd["reply"] == "Forward to version 2."
            and "Welcome one" in fwd["artifact_json"]
        )
        assert rig.command(sid, "goto", number=1).json()["reply"] == "Now at version 1."
        assert (
            rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
            == back["artifact_json"]
        )

    def test_a_command_that_cannot_run_is_a_200_that_says_refused(self, edited):
        rig, sid = edited
        for command, args, text in (
            ("redo", {}, "Nothing to redo"),
            ("goto", {"number": 9}, "no version 9"),
            ("diff", {"a": 7}, "no version 7"),
        ):
            data = rig.command(sid, command, **args).json()
            assert data["reply_kind"] == "refused" and text in data["reply"], data
        rig.command(sid, "undo")
        data = rig.command(sid, "undo").json()
        assert data["reply_kind"] == "refused" and "Nothing to undo" in data["reply"]

    def test_a_command_before_a_build_is_refused_in_plain_words(self, rig):
        sid = rig.start()["session_id"]
        data = rig.command(sid, "show").json()
        assert data["reply_kind"] == "refused" and "no draft yet" in data["reply"]
        assert data["design"]["active"] is False and data["is_complete"] is False


class TestAdopt:
    def test_a_hand_edit_becomes_a_version_and_the_next_change_starts_from_it(
        self, rig
    ):
        sid = rig.built()
        doc = json.loads(
            rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )
        doc["description"] = "my own words"
        adopted = rig.command(sid, "adopt", document=doc).json()
        assert adopted["reply_kind"] == "edit"
        assert adopted["design"]["versions"][-1]["source"] == "adopt"
        assert json.loads(adopted["artifact_json"])["description"] == "my own words"
        rig.script(_ops(say("Hi")))
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "greet"}
        ).json()
        assert json.loads(sent["artifact_json"])["description"] == "my own words"

    def test_an_equal_document_is_no_change(self, rig):
        sid = rig.built()
        doc = json.loads(
            rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )
        data = rig.command(sid, "adopt", document=doc).json()
        assert (
            data["reply_kind"] == "no_change" and len(data["design"]["versions"]) == 1
        )

    def test_a_document_with_errors_is_adopted_flagged_invalid(self, rig):
        sid = rig.built()
        doc = json.loads(
            rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )
        doc["initial_state"] = "nowhere"
        data = rig.command(sid, "adopt", document=doc).json()
        assert data["is_valid"] is False and data["validation_errors"]
        assert data["design"]["versions"][-1]["is_valid"] is False

    def test_a_document_of_another_kind_is_refused_and_changes_nothing(self, rig):
        sid = rig.built()
        data = rig.command(sid, "adopt", document=_doc("wf")).json()
        assert (
            data["reply_kind"] == "refused"
            and "cannot change the kind" in data["reply"]
        )
        assert len(data["design"]["versions"]) == 1


class TestFixAndTry:
    def test_fix_numbers_sends_one_change_through_the_model(self, rig):
        rig.script(
            _hollow(), _hollow(), _hollow()
        )  # the build and its two repair rounds
        sid = rig.start()["session_id"]
        rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "a bot"}
        )
        built = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "build it"}
        ).json()
        suggestions = built["design"]["suggestions"]
        assert suggestions, built["design"]["check"]
        before = rig.model_calls()
        rig.script(_ops(say("Ask the size. Wait for it.")))
        data = rig.command(sid, "fix", numbers=[suggestions[0]["number"]]).json()
        assert rig.model_calls() == before + 1  # one change, one model run
        assert data["reply"].startswith("Fixing")
        assert data["reply_kind"] in ("edit", "not_applied", "no_change")

    def test_fix_with_a_number_that_is_not_there_is_a_refusal_with_no_model_call(
        self, rig
    ):
        sid = rig.built()
        before = rig.model_calls()
        data = rig.command(sid, "fix", numbers=[42]).json()
        assert data["reply_kind"] == "refused"
        data = rig.command(sid, "fix", all=True).json()
        assert data["reply_kind"] == "refused"  # a clean draft has nothing to fix
        assert rig.model_calls() == before

    def test_fix_run_needs_a_failed_run(self, rig):
        sid = rig.built()
        before = rig.model_calls()
        data = rig.command(sid, "fix", run=True).json()
        assert data["reply_kind"] == "refused"
        assert rig.model_calls() == before

    def test_try_runs_the_draft_through_its_port_and_puts_the_report_in_design(
        self, rig
    ):
        sid = rig.built()
        port = _FakePort()
        rig.session(sid).run_ports["fsm"] = port
        data = rig.command(
            sid, "try", messages=["a large one", "thanks"], inputs={}
        ).json()
        assert data["reply_kind"] == "command"
        assert data["design"]["run"]["status"] == "ok"
        (call,) = port.calls
        assert call["messages"] == ("a large one", "thanks")

    def test_a_report_of_another_version_is_not_shown(self, rig):
        sid = rig.built()
        rig.session(sid).run_ports["fsm"] = _FakePort()
        assert rig.command(sid, "try").json()["design"]["run"] is not None
        rig.script(_ops(say("Welcome")))
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "greet"}
        ).json()
        assert sent["design"]["run"] is None

    def test_a_draft_with_errors_is_not_run(self, rig):
        sid = rig.built()
        port = _FakePort()
        rig.session(sid).run_ports["fsm"] = port
        doc = json.loads(
            rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )
        doc["initial_state"] = "nowhere"
        rig.command(sid, "adopt", document=doc)
        data = rig.command(sid, "try").json()
        assert data["reply_kind"] == "refused" and port.calls == []


class TestMoreIdeas:
    """``suggest_more`` and ``apply_idea`` (plan 030aea07, step 18): the ideas are a separate array of
    the design object, labelled the model's opinion, and become a change only by ``apply_idea``."""

    GOOD: ClassVar[dict[str, Any]] = {
        "idea": "Ask the user to confirm the size in words",
        "why": "a size is easy to mistype",
        "refs": ["ask"],
    }

    def _reply(self, *items: dict[str, Any]) -> str:
        return json.dumps({"ideas": list(items)})

    def test_suggest_more_makes_one_model_call_and_fills_design_ideas(self, rig):
        sid = rig.built()
        rig.script(self._reply(self.GOOD))
        before = rig.model_calls()
        data = rig.command(sid, "suggest_more").json()
        assert rig.model_calls() == before + 1
        assert data["reply_kind"] == "command"
        ideas = data["design"]["ideas"]
        assert [i["number"] for i in ideas] == [1]
        assert (
            ideas[0]["label"] == "Model's opinion"
            and ideas[0]["text"] == self.GOOD["idea"]
        )
        assert "opinion" in data["design"]["ideas_note"]
        assert (
            data["design"]["suggestions"] == []
        )  # a clean draft: the checker lists nothing

    def test_ideas_are_in_the_result_route_until_the_version_changes(self, rig):
        sid = rig.built()
        rig.script(self._reply(self.GOOD))
        rig.command(sid, "suggest_more")
        shown = rig.client.get(f"/api/builder/result/{sid}").json()["design"]["ideas"]
        assert len(shown) == 1
        rig.script(_ops(say("Welcome")))
        rig.client.post("/api/builder/send", json={"session_id": sid, "message": "x"})
        later = rig.client.get(f"/api/builder/result/{sid}").json()["design"]
        assert later["ideas"] == [] and later["ideas_note"] == ""

    def test_apply_idea_is_one_change_and_the_version_source_is_idea(self, rig):
        sid = rig.built()
        rig.script(self._reply(self.GOOD), _ops(say("Welcome")))
        rig.command(sid, "suggest_more")
        before = rig.model_calls()
        data = rig.command(sid, "apply_idea", number=1).json()
        assert rig.model_calls() == before + 1
        assert data["reply_kind"] == "edit"
        assert [v["source"] for v in data["design"]["versions"]] == ["build", "idea"]
        assert data["design"]["ideas"] == []

    def test_a_number_that_is_not_there_and_no_ideas_are_refusals_with_no_call(
        self, rig
    ):
        sid = rig.built()
        before = rig.model_calls()
        assert (
            rig.command(sid, "apply_idea", number=1).json()["reply_kind"] == "refused"
        )
        rig.script(self._reply(self.GOOD))
        rig.command(sid, "suggest_more")
        before = rig.model_calls()
        assert (
            rig.command(sid, "apply_idea", number=9).json()["reply_kind"] == "refused"
        )
        assert rig.model_calls() == before

    def test_an_outage_is_a_200_refusal_not_a_server_error(self, rig):
        from fsm_llm.core.definitions import LLMResponseError

        sid = rig.built()
        rig.script(LLMResponseError("down"))
        resp = rig.command(sid, "suggest_more")
        assert resp.status_code == 200 and resp.json()["reply_kind"] == "refused"

    @pytest.mark.parametrize(
        ("command", "args"),
        [
            ("suggest_more", {"extra": 1}),
            ("apply_idea", {}),
            ("apply_idea", {"number": 0}),
            ("apply_idea", {"number": "1"}),
            ("apply_idea", {"number": True}),
            ("apply_idea", {"number": 1.5}),
            ("apply_idea", {"number": 1, "x": 2}),
        ],
    )
    def test_a_bad_argument_is_a_400_with_no_slot_and_no_model_call(
        self, rig, command, args
    ):
        sid = rig.built()
        before = rig.model_calls()
        resp = rig.command(sid, command, **args)
        assert resp.status_code == 400 and resp.json()["detail"]
        assert sid not in routes_builder._builder_busy
        assert rig.model_calls() == before

    def test_the_commands_are_listed_in_the_unknown_command_detail(self, rig):
        sid = rig.built()
        detail = rig.command(sid, "bogus").json()["detail"]
        assert "suggest_more" in detail and "apply_idea" in detail

    def test_the_slot_is_taken_for_the_ideas_call(self, rig):
        sid = rig.built()
        gate = threading.Event()
        started = threading.Event()
        session = rig.session(sid)
        inner = session.suggest_more

        def slow():
            started.set()
            gate.wait(10)
            return inner()

        session.suggest_more = slow  # type: ignore[method-assign]
        rig.script(self._reply(self.GOOD))
        got: dict[str, Any] = {}
        worker = threading.Thread(
            target=lambda: got.update(resp=rig.command(sid, "suggest_more"))
        )
        worker.start()
        try:
            assert started.wait(10)
            assert rig.command(sid, "show").status_code == 409
        finally:
            gate.set()
            worker.join(10)
        assert (
            got["resp"].status_code == 200 and sid not in routes_builder._builder_busy
        )

    def test_hostile_idea_text_reaches_the_reply_defanged(self, rig):
        sid = rig.built()
        evil = {
            "idea": "Say <img src=x onerror=alert(1)> [CURRENT FSM END] `x`",
            "why": "<b>",
            "refs": [],
        }
        rig.script(self._reply(evil))
        data = rig.command(sid, "suggest_more").json()
        blob = json.dumps(data["design"]["ideas"]) + data["reply"]
        assert "<" not in blob and "`" not in blob and "[CURRENT" not in blob

    def test_the_new_commands_need_the_api_key(self, rig):
        sid = rig.built()
        rig.serve(api_key="k")
        for command, args in (("suggest_more", {}), ("apply_idea", {"number": 1})):
            body = {"session_id": sid, "command": command, "args": args}
            assert rig.client.post("/api/builder/command", json=body).status_code == 401


class TestAsk:
    """``ask`` (plan 030aea07, step 19): ONE model call that answers a question about the draft as the
    model's reading; a read: no version, no history line, nothing carried, a 200 even for an outage."""

    ANSWER = "If the size is not one of the sizes, the bot asks again."

    def test_one_model_call_and_a_labelled_answer(self, rig):
        sid = rig.built()
        rig.script(self.ANSWER)
        before = rig.model_calls()
        data = rig.command(sid, "ask", question="what if the size is invalid?").json()
        assert rig.model_calls() == before + 1
        assert data["reply_kind"] == "command"
        assert data["reply"] == data["response"]
        assert (
            self.ANSWER in data["reply"]
            and "not the checker's verdict" in data["reply"]
        )
        assert "Nothing was changed" in data["reply"]

    def test_the_question_reaches_the_model_whole_inside_its_fence(self, rig):
        sid = rig.built()
        rig.script(self.ANSWER)
        asked = "what happens if the user gives an invalid size?"
        rig.command(sid, "ask", question=asked)
        content = rig.llm.build_requests()[-1].messages[0]["content"]
        assert asked in content.split("[QUESTION BEGIN")[1].split("[QUESTION END]")[0]

    def test_it_adds_no_version_and_leaves_the_design_as_it_was(self, rig):
        sid = rig.built()
        before = rig.client.get(f"/api/builder/result/{sid}").json()["design"]
        rig.script(self.ANSWER)
        data = rig.command(sid, "ask", question="why?").json()
        assert [v["number"] for v in data["design"]["versions"]] == [1]
        for key in (
            "versions",
            "suggestions",
            "ideas",
            "check",
            "can_undo",
            "can_redo",
        ):
            assert data["design"][key] == before[key]
        after = rig.client.get(f"/api/builder/result/{sid}").json()["design"]
        assert after["versions"] == before["versions"]

    def test_a_question_is_a_read_so_a_read_only_draft_can_be_asked(self, rig):
        sid = rig.built()
        doc = json.loads(
            rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )
        doc["initial_state"] = "nowhere"
        rig.command(sid, "adopt", document=doc)
        rig.script(self.ANSWER)
        data = rig.command(sid, "ask", question="what happens first?").json()
        assert data["reply_kind"] == "command" and self.ANSWER in data["reply"]

    def test_an_outage_is_a_200_refusal(self, rig):
        from fsm_llm.core.definitions import LLMResponseError

        sid = rig.built()
        rig.script(LLMResponseError("down"))
        resp = rig.command(sid, "ask", question="why?")
        assert resp.status_code == 200 and resp.json()["reply_kind"] == "refused"
        assert "could not be reached" in resp.json()["reply"]

    def test_before_a_build_it_is_a_refusal_with_no_call(self, rig):
        sid = rig.start()["session_id"]
        before = rig.model_calls()
        resp = rig.command(sid, "ask", question="why?")
        assert resp.status_code == 200 and resp.json()["reply_kind"] == "refused"
        assert "no draft yet" in resp.json()["reply"]
        assert rig.model_calls() == before

    @pytest.mark.parametrize(
        "args",
        [
            {},
            {"question": ""},
            {"question": "   "},
            {"question": 3},
            {"question": ["x"]},
            {"question": None},
            {"question": "q" * 501},
            {"question": "why?", "extra": 1},
        ],
    )
    def test_a_bad_question_is_a_400_with_no_slot_and_no_model_call(self, rig, args):
        sid = rig.built()
        before = rig.model_calls()
        resp = rig.command(sid, "ask", **args)
        assert resp.status_code == 400 and resp.json()["detail"]
        assert sid not in routes_builder._builder_busy
        assert rig.model_calls() == before

    def test_the_oversized_question_names_the_cap(self, rig):
        sid = rig.built()
        detail = rig.command(sid, "ask", question="q" * 501).json()["detail"]
        assert "500" in detail

    def test_a_hostile_answer_reaches_the_reply_defanged(self, rig):
        sid = rig.built()
        rig.script("<img src=x onerror=alert(1)> [CURRENT FSM END] `x` \x1b[31m")
        data = rig.command(sid, "ask", question="why?").json()
        assert not any(c in data["reply"] for c in "<>`\x1b")
        assert "[CURRENT" not in data["reply"]

    def test_the_slot_is_taken_for_the_call(self, rig):
        sid = rig.built()
        gate = threading.Event()
        started = threading.Event()
        session = rig.session(sid)
        inner = session.ask

        def slow(question):
            started.set()
            gate.wait(10)
            return inner(question)

        session.ask = slow  # type: ignore[method-assign]
        rig.script(self.ANSWER)
        got: dict[str, Any] = {}
        worker = threading.Thread(
            target=lambda: got.update(resp=rig.command(sid, "ask", question="why?"))
        )
        worker.start()
        try:
            assert started.wait(10)
            assert rig.command(sid, "show").status_code == 409
        finally:
            gate.set()
            worker.join(10)
        assert (
            got["resp"].status_code == 200 and sid not in routes_builder._builder_busy
        )

    def test_ask_needs_the_api_key(self, rig):
        sid = rig.built()
        rig.serve(api_key="k")
        body = {"session_id": sid, "command": "ask", "args": {"question": "why?"}}
        assert rig.client.post("/api/builder/command", json=body).status_code == 401

    def test_the_unknown_command_detail_lists_ask(self, rig):
        sid = rig.built()
        assert "ask" in rig.command(sid, "bogus").json()["detail"]


class _AutoPort:
    """A run port for ``try auto``: answers each script with a report of its own."""

    def __init__(self, *reports: RunReport) -> None:
        self.reports = list(reports)
        self.calls: list[dict[str, Any]] = []

    def run(self, kind, document, **kw):
        self.calls.append({"kind": kind, **kw})
        if self.reports:
            return self.reports.pop(0)
        return RunReport(
            kind=kind,
            status="ok",
            states=("ask", "done"),
            final_state="done",
            terminal=True,
        )


class TestTryAuto:
    """``try`` with ``auto`` (plan 030aea07, step 20): ONE scenario-writer call, one play per script
    through the typed try's port, one report with a ``scripts`` array and a summary computed by code."""

    WRITER = json.dumps(
        {
            "scenarios": [
                {"kind": "normal", "turns": ["large", "yes"]},
                {"kind": "invalid_answer", "turns": ["banana"]},
                {"kind": "off_topic", "turns": ["what is the weather"]},
            ]
        }
    )

    def test_one_writer_call_and_one_play_per_script(self, rig):
        sid = rig.built()
        port = _AutoPort()
        rig.session(sid).run_ports["fsm"] = port
        rig.script(self.WRITER)
        before = rig.model_calls()
        data = rig.command(sid, "try", auto=True).json()
        assert rig.model_calls() == before + 1  # the writer; the plays went to the port
        assert len(port.calls) == 3
        assert data["reply_kind"] == "command"
        run = data["design"]["run"]
        assert run["mode"] == "auto" and run["kind"] == "fsm" and run["status"] == "ok"
        assert [s["kind"] for s in run["scripts"]] == [
            "normal",
            "invalid_answer",
            "off_topic",
        ]
        assert run["endings"] == 3 and run["unreached"] == []
        assert "(4 model sessions)" in data["reply"]

    def test_the_count_is_read(self, rig):
        sid = rig.built()
        port = _AutoPort()
        rig.session(sid).run_ports["fsm"] = port
        rig.script(self.WRITER)
        rig.command(sid, "try", auto=True, count=2)
        assert len(port.calls) == 2
        assert (
            "exactly 2 scripts" in rig.llm.build_requests()[-1].messages[0]["content"]
        )

    def test_the_summary_is_computed_by_code_and_names_the_unreached_states(self, rig):
        sid = rig.built()
        stopped = RunReport(
            kind="fsm", status="ok", states=("ask",), final_state="ask", terminal=False
        )
        rig.session(sid).run_ports["fsm"] = _AutoPort(stopped, stopped, stopped)
        rig.script(self.WRITER)
        run = rig.command(sid, "try", auto=True).json()["design"]["run"]
        assert run["reached"] == ["ask"] and run["unreached"] == ["done"]
        assert "Never reached by any script: done." in run["summary"]
        assert run["endings"] == 0

    def test_a_script_that_errors_is_a_row_and_the_others_run(self, rig):
        sid = rig.built()
        port = _AutoPort(
            RunReport(kind="fsm", status="ok", states=("ask",)),
            RunReport.errored("fsm", "RuntimeError: boom"),
        )
        rig.session(sid).run_ports["fsm"] = port
        rig.script(self.WRITER)
        run = rig.command(sid, "try", auto=True).json()["design"]["run"]
        assert len(port.calls) == 3 and run["status"] == "error"
        assert [s["report"]["status"] for s in run["scripts"]] == ["ok", "error", "ok"]

    def test_the_report_is_kept_with_its_version_and_read_again_by_result(self, rig):
        sid = rig.built()
        rig.session(sid).run_ports["fsm"] = _AutoPort()
        rig.script(self.WRITER, _ops(say("Welcome")))
        rig.command(sid, "try", auto=True)
        shown = rig.client.get(f"/api/builder/result/{sid}").json()["design"]["run"]
        assert shown["mode"] == "auto"
        sent = rig.client.post(
            "/api/builder/send", json={"session_id": sid, "message": "greet"}
        ).json()
        assert sent["design"]["run"] is None

    def test_fix_run_after_an_auto_try_fixes_the_failed_script(self, rig):
        sid = rig.built()
        rig.session(sid).run_ports["fsm"] = _AutoPort(
            RunReport(kind="fsm", status="ok", states=("ask",)),
            RunReport.errored("fsm", "ZZ-MARK it broke"),
        )
        rig.script(self.WRITER, _ops(say("Welcome")))
        rig.command(sid, "try", auto=True)
        before = rig.model_calls()
        data = rig.command(sid, "fix", run=True).json()
        assert rig.model_calls() == before + 1
        assert data["reply"].startswith("Fixing the error test run")
        change = rig.llm.build_requests()[-1].messages[0]["content"]
        assert "Script 2 of 3" in change and "ZZ-MARK" in change
        assert "banana" not in change  # what the simulated user typed is not quoted

    def test_an_outage_of_the_writer_is_a_200_refusal_and_keeps_nothing(self, rig):
        from fsm_llm.core.definitions import LLMResponseError

        sid = rig.built()
        port = _AutoPort()
        rig.session(sid).run_ports["fsm"] = port
        rig.script(LLMResponseError("down"), LLMResponseError("down"))
        resp = rig.command(sid, "try", auto=True)
        assert resp.status_code == 200 and resp.json()["reply_kind"] == "refused"
        assert port.calls == [] and resp.json()["design"]["run"] is None

    def test_a_workflow_is_a_plain_refusal_with_no_call(self, rig):
        sid = rig.open_saved("wf")
        before = rig.model_calls()
        data = rig.command(sid, "try", auto=True).json()
        assert data["reply_kind"] == "refused"
        assert "has no user to simulate" in data["reply"]
        assert rig.model_calls() == before

    def test_an_agent_is_a_plain_refusal_with_no_call(self, rig):
        sid = rig.open_saved("agent")
        data = rig.command(sid, "try", auto=True).json()
        assert data["reply_kind"] == "refused" and "agent has no user" in data["reply"]

    def test_before_a_build_it_is_a_refusal_with_no_call(self, rig):
        sid = rig.start()["session_id"]
        before = rig.model_calls()
        data = rig.command(sid, "try", auto=True).json()
        assert data["reply_kind"] == "refused" and rig.model_calls() == before

    @pytest.mark.parametrize(
        "args",
        [
            {"auto": True, "count": 0},
            {"auto": True, "count": 6},
            {"auto": True, "count": True},
            {"auto": True, "count": "3"},
            {"auto": True, "count": 2.5},
            {"auto": True, "messages": ["a"]},
            {"auto": True, "inputs": {"a": "b"}},
            {"auto": "yes"},
            {"auto": 1},
            {"count": 2},
            {"count": 2, "auto": False},
        ],
    )
    def test_a_bad_request_is_a_400_with_no_slot_and_no_model_call(self, rig, args):
        sid = rig.built()
        before = rig.model_calls()
        resp = rig.command(sid, "try", **args)
        assert resp.status_code == 400 and resp.json()["detail"], args
        assert sid not in routes_builder._builder_busy
        assert rig.model_calls() == before

    def test_the_count_error_names_the_cap(self, rig):
        sid = rig.built()
        detail = rig.command(sid, "try", auto=True, count=9).json()["detail"]
        assert "5" in detail and "try auto" in detail

    def test_auto_false_is_a_typed_try(self, rig):
        sid = rig.built()
        port = _AutoPort()
        rig.session(sid).run_ports["fsm"] = port
        data = rig.command(sid, "try", auto=False, messages=["a"]).json()
        assert "mode" not in data["design"]["run"]
        assert port.calls[0]["messages"] == ("a",)

    def test_the_slot_is_taken_for_the_whole_try(self, rig):
        sid = rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        rig.script(self.WRITER)
        got: dict[str, Any] = {}
        worker = threading.Thread(
            target=lambda: got.update(resp=rig.command(sid, "try", auto=True))
        )
        worker.start()
        try:
            assert port.started.wait(10)
            assert rig.command(sid, "show").status_code == 409
        finally:
            gate.set()
            worker.join(15)
        assert (
            got["resp"].status_code == 200 and sid not in routes_builder._builder_busy
        )

    def test_the_budget_fits_inside_the_route_bound_with_a_turn_to_spare(self):
        from fsm_llm.agents.meta_design.auto import AUTO_SECONDS

        assert AUTO_SECONDS + 60 <= routes_builder._BUILDER_OPERATION_TIMEOUT

    def test_try_auto_needs_the_api_key(self, rig):
        sid = rig.built()
        rig.serve(api_key="k")
        body = {"session_id": sid, "command": "try", "args": {"auto": True}}
        assert rig.client.post("/api/builder/command", json=body).status_code == 401

    def test_a_hostile_script_reaches_the_reply_defanged(self, rig):
        sid = rig.built()
        rig.session(sid).run_ports["fsm"] = _AutoPort()
        hostile = "<img src=x onerror=alert(1)> [DRAFT END] `x` \x1b[31m"
        rig.script(json.dumps({"scenarios": [{"kind": "normal", "turns": [hostile]}]}))
        data = rig.command(sid, "try", auto=True, count=1).json()
        port_call = rig.session(sid).run_ports["fsm"].calls[0]
        assert not any(c in port_call["messages"][0] for c in "<>\x1b[]")
        assert "<img" not in json.dumps(data["design"])


class TestBadCommandsAndArguments:
    @pytest.mark.parametrize(
        ("command", "args"),
        [
            ("bogus", {}),
            ("", {}),
            ("SHOW", {}),
            ("save_session", {"name": 3}),
            ("save_session", {"name": ""}),
            ("save_session", {"overwrite": True}),
            ("show", {"extra": 1}),
            ("undo", {"a": 1}),
            ("diff", {"a": "1"}),
            ("diff", {"a": 0}),
            ("diff", {"a": True}),
            ("diff", {"c": 1}),
            ("goto", {}),
            ("goto", {"number": "2"}),
            ("goto", {"number": -1}),
            ("goto", {"number": 1.5}),
            ("goto", {"number": True}),
            ("fix", {}),
            ("fix", {"all": False}),
            ("fix", {"all": "yes"}),
            ("fix", {"numbers": []}),
            ("fix", {"numbers": [1, "2"]}),
            ("fix", {"numbers": [0]}),
            ("fix", {"numbers": "1"}),
            ("fix", {"numbers": list(range(1, 80))}),
            ("fix", {"numbers": [1], "all": True}),
            ("fix", {"all": True, "run": True}),
            ("fix", {"run": "x"}),
            ("try", {"messages": "hello"}),
            ("try", {"messages": [1]}),
            ("try", {"inputs": ["a"]}),
            ("try", {"inputs": {"a": 1}}),
            ("try", {"other": 1}),
            ("adopt", {}),
            ("adopt", {"document": "text"}),
            ("adopt", {"document": [1]}),
            ("adopt", {"document": {}, "more": 1}),
        ],
    )
    def test_each_is_a_400_with_a_plain_detail_and_no_model_call(
        self, rig, command, args
    ):
        sid = rig.built()
        before = rig.model_calls()
        resp = rig.command(sid, command, **args)
        assert resp.status_code == 400, (command, args, resp.text)
        assert isinstance(resp.json()["detail"], str) and resp.json()["detail"]
        assert rig.model_calls() == before
        assert sid not in routes_builder._builder_busy  # a bad request took no slot

    def test_the_unknown_command_lists_the_commands(self, rig):
        sid = rig.built()
        detail = rig.command(sid, "bogus").json()["detail"]
        for name in (
            "show",
            "diff",
            "check",
            "undo",
            "redo",
            "goto",
            "fix",
            "try",
            "adopt",
        ):
            assert name in detail

    def test_a_hostile_command_name_is_not_echoed_whole(self, rig):
        sid = rig.built()
        resp = rig.command(sid, "<script>" + "x" * 30)
        assert resp.status_code == 400 and len(resp.json()["detail"]) < 300

    def test_a_command_name_over_the_bound_is_a_validation_error(self, rig):
        sid = rig.built()
        assert rig.command(sid, "x" * 41).status_code == 422

    def test_a_body_without_a_session_or_a_command_is_a_validation_error(self, rig):
        assert rig.client.post("/api/builder/command", json={}).status_code == 422
        assert (
            rig.client.post(
                "/api/builder/command", json={"session_id": "s"}
            ).status_code
            == 422
        )

    def test_a_bad_request_is_judged_before_the_session(self, rig):
        # no slot is taken and the answer is the request's own fault, even for an unknown session
        resp = rig.command("builder-nope", "bogus")
        assert resp.status_code == 400


# --------------------------------------------------------------------------- (d) slot


class TestTheBusySlot:
    def test_an_unknown_session_is_a_404(self, rig):
        assert rig.command("builder-nope", "show").status_code == 404
        assert rig.client.get("/api/builder/progress/builder-nope").status_code == 404

    def test_a_session_that_is_not_a_design_session_is_a_400(self, rig):
        routes_builder._builder_sessions["old"] = (mock.MagicMock(), time.time())
        resp = rig.command("old", "show")
        assert resp.status_code == 400 and "no design commands" in resp.json()["detail"]
        assert "old" not in routes_builder._builder_busy

    def test_a_command_during_a_command_is_a_409_and_the_slot_is_given_back(self, rig):
        sid = rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        first: dict[str, Any] = {}

        def _try():
            first["resp"] = rig.client.post(
                "/api/builder/command",
                json={"session_id": sid, "command": "try", "args": {}},
            )

        worker = threading.Thread(target=_try)
        worker.start()
        try:
            assert port.started.wait(10)
            assert sid in routes_builder._builder_busy
            second = rig.command(sid, "show")
            assert second.status_code == 409
            sent = rig.client.post(
                "/api/builder/send", json={"session_id": sid, "message": "x"}
            )
            assert sent.status_code == 409
            assert rig.client.get(f"/api/builder/result/{sid}").json() == {
                "session_id": sid,
                "busy": True,
            }
        finally:
            gate.set()
            worker.join(10)
        assert first["resp"].status_code == 200
        assert sid not in routes_builder._builder_busy
        assert rig.command(sid, "show").status_code == 200

    def test_a_command_during_a_send_is_a_409(self, rig):
        sid = rig.built()
        started, gate = threading.Event(), threading.Event()
        agent = rig.session(sid)
        real = agent.send

        def slow(message):
            started.set()
            gate.wait(10)
            return real(message)

        agent.send = slow
        rig.script(_ops(say("Hi")))
        out: dict[str, Any] = {}

        def _send():
            out["resp"] = rig.client.post(
                "/api/builder/send", json={"session_id": sid, "message": "greet"}
            )

        worker = threading.Thread(target=_send)
        worker.start()
        try:
            assert started.wait(10)
            assert rig.command(sid, "show").status_code == 409
        finally:
            gate.set()
            worker.join(10)
        assert (
            out["resp"].status_code == 200 and sid not in routes_builder._builder_busy
        )

    def test_a_timed_out_command_keeps_the_slot_until_its_worker_ends(
        self, rig, monkeypatch
    ):
        # one event loop for the whole scenario (a TestClient request closes its loop, and the
        # worker's done callback with it)
        sid = rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        monkeypatch.setattr(routes_builder, "_BUILDER_OPERATION_TIMEOUT", 0.2)

        async def scenario() -> None:
            tried = BuilderCommandRequest(session_id=sid, command="try", args={})
            with pytest.raises(HTTPException) as late:
                await routes_builder.api_builder_command(tried)
            assert late.value.status_code == 504
            assert "timed out" in late.value.detail
            assert sid in routes_builder._builder_busy  # the worker still runs
            shown = BuilderCommandRequest(session_id=sid, command="show", args={})
            with pytest.raises(HTTPException) as busy:
                await routes_builder.api_builder_command(shown)
            assert busy.value.status_code == 409
            gate.set()
            for _ in range(200):
                if sid not in routes_builder._builder_busy:
                    break
                await asyncio.sleep(0.02)
            assert sid not in routes_builder._builder_busy
            assert (await routes_builder.api_builder_command(shown))["reply"]

        asyncio.run(scenario())

    def test_a_worker_that_fails_is_a_500_with_the_generic_detail_and_frees_the_slot(
        self, rig, monkeypatch
    ):
        sid = rig.built()

        def boom(self):
            raise RuntimeError("secret internal detail")

        monkeypatch.setattr(type(rig.session(sid)), "show", boom)
        resp = rig.command(sid, "show")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "Internal server error"}
        assert sid not in routes_builder._builder_busy

    def test_a_deleted_session_is_not_put_back_by_the_release(self, rig):
        sid = rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        out: dict[str, Any] = {}
        worker = threading.Thread(
            target=lambda: out.setdefault("r", rig.command(sid, "try"))
        )
        worker.start()
        try:
            assert port.started.wait(10)
            assert rig.client.delete(f"/api/builder/{sid}?force=true").json() == {
                "deleted": True
            }
        finally:
            gate.set()
            worker.join(10)
        assert sid not in routes_builder._builder_sessions


# --------------------------------------------------------------------------- (e) result, progress


class TestResultAndProgress:
    def test_the_result_of_a_design_session_carries_its_design(self, rig):
        sid = rig.open_saved("pizza")
        data = rig.client.get(f"/api/builder/result/{sid}").json()
        assert data["busy"] is False and data["is_complete"] is True
        assert data["design"]["loaded_name"] == "pizza"
        assert data["artifact"] == _doc("pizza") and data["artifact_type"] == "fsm"

    def test_the_result_of_a_chat_before_a_build_has_an_inactive_design(self, rig):
        sid = rig.start()["session_id"]
        data = rig.client.get(f"/api/builder/result/{sid}").json()
        assert data["is_complete"] is False and data["design"]["active"] is False
        assert "artifact" not in data

    def test_the_result_follows_undo(self, rig):
        sid = rig.built()
        rig.script(_ops(say("Welcome one")))
        rig.client.post("/api/builder/send", json={"session_id": sid, "message": "g"})
        assert (
            "Welcome one"
            in rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )
        rig.command(sid, "undo")
        assert (
            "Welcome one"
            not in rig.client.get(f"/api/builder/result/{sid}").json()["artifact_json"]
        )

    def test_progress_is_null_while_the_session_runs_no_call(self, rig):
        sid = rig.start()["session_id"]
        assert rig.client.get(f"/api/builder/progress/{sid}").json() == {
            "session_id": sid,
            "progress": None,
        }

    def test_progress_answers_while_the_session_is_busy(self, rig):
        sid = rig.start()["session_id"]
        routes_builder._builder_busy.add(sid)
        try:
            assert (
                rig.client.get(f"/api/builder/progress/{sid}").json()["progress"]
                is None
            )
        finally:
            routes_builder._builder_busy.discard(sid)


# --------------------------------------------------------------------------- (f) library read


class TestTheLibraryRead:
    @pytest.mark.parametrize(
        ("name", "kind"),
        [("pizza", "fsm"), ("wf", "workflow"), ("agent", "agent")],
    )
    def test_a_saved_artifact_comes_back_with_its_verdict(self, rig, name, kind):
        resp = rig.client.get(f"/api/library/{name}")
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["name"] == name and data["kind"] == kind
        assert data["document"] == _doc(name)
        assert data["valid"] is True and data["editable"] is True
        assert data["editable_reason"] == "" and isinstance(data["warnings"], list)
        assert rig.model_calls() == 0 and rig.agents == []  # no agent was even built

    def test_a_hand_written_document_is_read_only_with_the_reason(self, rig):
        hand = json.loads(
            (EXAMPLES / "simple_greeting" / "fsm.json").read_text("utf-8")
        )
        _put(rig.lib, "fsms", "hand", hand)
        data = rig.client.get("/api/library/hand").json()
        assert data["editable"] is False and data["editable_reason"]
        assert data["document"] == hand

    def test_an_invalid_document_is_returned_with_valid_false(self, rig):
        doc = _doc("pizza")
        doc["initial_state"] = "nowhere"
        _put(rig.lib, "fsms", "damaged", doc)
        data = rig.client.get("/api/library/damaged").json()
        assert data["valid"] is False and data["document"] == doc

    def test_the_kind_picks_the_folder(self, rig):
        _put(rig.lib, "executables", "pizza", _doc("wf"))
        assert rig.client.get("/api/library/pizza").status_code == 400
        assert rig.client.get("/api/library/pizza?kind=fsm").json()["kind"] == "fsm"
        assert (
            rig.client.get("/api/library/pizza?kind=workflow").json()["kind"]
            == "workflow"
        )
        assert rig.client.get("/api/library/pizza?kind=agent").status_code == 400

    def test_each_refusal_has_its_status(self, rig):
        _put(rig.lib, "fsms", "broken", "{not json")
        for path, status in (
            ("/api/library/none", 404),
            ("/api/library/broken", 400),
            ("/api/library/pizza?kind=bogus", 400),
            ("/api/library/..%2F..%2Fetc%2Fpasswd", (400, 404)),
            ("/api/library/a%00b", 400),
            ("/api/library/" + "x" * 100, 400),
            ("/api/library/.hidden", 400),
        ):
            resp = rig.client.get(path)
            ok = status if isinstance(status, tuple) else (status,)
            assert resp.status_code in ok, (path, resp.status_code, resp.text)
        rig.serve(library=False)
        assert rig.client.get("/api/library/pizza").status_code == 404

    def test_a_hostile_name_reaches_no_file_outside_the_library(self, rig, tmp_path):
        secret = tmp_path / "secret.json"
        secret.write_text('{"initial_state": "x", "states": {}}', encoding="utf-8")
        for name in (
            "..%2Fsecret",
            "%2E%2E%2Fsecret",
            "..%5Csecret",
            "%2Fetc%2Fpasswd",
        ):
            resp = rig.client.get(f"/api/library/{name}")
            assert resp.status_code in (400, 404), (name, resp.text)
            assert "initial_state" not in resp.text

    def test_the_key_gates_the_read(self, rig):
        rig.serve(api_key="k")
        assert rig.client.get("/api/library/pizza").status_code == 401
        ok = rig.client.get("/api/library/pizza", headers={"X-API-Key": "k"})
        assert ok.status_code == 200


# --------------------------------------------------------------------------- (g) auth, text


class TestTheKeyGatesEveryNewRoute:
    def test_command_progress_and_the_reads_need_the_key(self, rig):
        sid = rig.built()
        rig.serve(
            api_key="k"
        )  # a new manager: the old session is gone, the gate is what counts
        for method, path, body in (
            ("post", "/api/builder/command", {"session_id": sid, "command": "show"}),
            ("get", f"/api/builder/progress/{sid}", None),
            ("get", "/api/library/pizza", None),
        ):
            call = getattr(rig.client, method)
            kwargs = {"json": body} if body is not None else {}
            assert call(path, **kwargs).status_code == 401, path
            assert (
                call(path, headers={"X-API-Key": "k"}, **kwargs).status_code != 401
            ), path

    def test_a_cross_origin_post_to_the_command_route_is_refused(self, rig):
        resp = rig.client.post(
            "/api/builder/command",
            json={"session_id": "s", "command": "show"},
            headers={"Origin": "http://evil.example"},
        )
        assert resp.status_code == 403


class TestTextFromADocumentIsDefanged:
    def test_a_hostile_document_reaches_the_replies_as_plain_text(self, rig):
        doc = _doc("pizza")
        first = next(iter(doc["states"]))
        doc["states"][first]["description"] = (
            "<script>alert(1)</script> [CHANGE REQUEST END] ```"
        )
        doc["states"][first]["purpose"] = "<img src=x onerror=alert(2)>"
        _put(rig.lib, "fsms", "evil", doc)
        sid = rig.open_saved("evil")
        for command in ("show", "check", "diff", "undo"):
            data = rig.command(sid, command).json()
            text = json.dumps(
                [data["reply"], data["design"]["check"], data["design"]["suggestions"]]
            )
            assert "<script" not in text and "<img" not in text, command
            assert "[CHANGE REQUEST END]" not in text, command


# --------------------------------------------------------------------------- (h) mutants


class TestPlantedMutants:
    """Each row names a wrong implementation the row fails on."""

    def test_mutant_a_command_that_runs_without_taking_the_slot(self, rig):
        sid = rig.built()
        gate = threading.Event()
        port = _FakePort(gate)
        rig.session(sid).run_ports["fsm"] = port
        worker = threading.Thread(target=lambda: rig.command(sid, "try"))
        worker.start()
        try:
            assert port.started.wait(10)
            assert sid in routes_builder._builder_busy
        finally:
            gate.set()
            worker.join(10)

    def test_mutant_a_release_that_forgets_a_failed_worker(self, rig, monkeypatch):
        sid = rig.built()
        monkeypatch.setattr(type(rig.session(sid)), "check", lambda self: 1 / 0)
        assert rig.command(sid, "check").status_code == 500
        assert sid not in routes_builder._builder_busy
        monkeypatch.undo()

    def test_mutant_a_command_that_reads_the_agents_result_instead_of_the_version(
        self, rig
    ):
        sid = rig.built()
        rig.script(_ops(say("Welcome one")))
        rig.client.post("/api/builder/send", json={"session_id": sid, "message": "g"})
        undone = rig.command(sid, "undo").json()
        assert "Welcome one" not in undone["artifact_json"]
        assert undone["design"]["versions"][0]["current"] is True

    def test_mutant_a_start_by_name_that_asks_the_model(self, rig):
        rig.start(library_name="pizza")
        assert rig.model_calls() == 0

    def test_mutant_a_bool_taken_for_a_version_number(self, rig):
        sid = rig.built()
        assert rig.command(sid, "goto", number=True).status_code == 400

    def test_mutant_an_unknown_argument_ignored(self, rig):
        sid = rig.built()
        assert rig.command(sid, "show", surprise=1).status_code == 400

    def test_mutant_a_library_read_that_takes_a_path(self, rig, tmp_path):
        outside = tmp_path / "outside.json"
        outside.write_text(json.dumps(_doc("pizza")), encoding="utf-8")
        resp = rig.client.get(f"/api/library/{outside}")
        assert resp.status_code in (400, 404)

    def test_mutant_a_wrong_session_that_answers_for_another(self, rig):
        a = rig.open_saved("pizza")
        b = rig.open_saved("wf")
        assert rig.command(a, "show").json()["design"]["kind"] == "fsm"
        assert rig.command(b, "show").json()["design"]["kind"] == "workflow"
        assert rig.command(b, "diff").json()["reply_kind"] == "refused"

    def test_mutant_a_double_stored_without_its_replies_changing(
        self, rig, monkeypatch
    ):
        class _Double:
            def __init__(self, config=None, **kw):
                pass

            def start(self, message):
                return "hello"

            def is_complete(self):
                return False

            def get_internal_state(self):
                return {}

        monkeypatch.setattr(meta_builder, "MetaBuilderAgent", _Double)
        data = rig.client.post("/api/builder/start", json=START).json()
        assert "design" not in data and data["response"] == "hello"
