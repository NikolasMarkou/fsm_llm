"""Tests for the monitor side of the review round, part A (plan 030aea07, step 24).

Two server changes: the library listing says which saved documents a design session can edit (the
rows were silent about it), and the page's Save goes through the session as the command ``save``, so
the rules of ``DesignSession.save`` (a draft with errors is refused unless ``allow_invalid``, a name the
session does not own is refused, a library entry changed since it was loaded is not replaced, D-048)
apply on the page too. The model is a scripted double: no network. The rows hold:

(a) ``GET /api/library``: every row carries ``editable`` and ``editable_reason``, the other keys stay;
(b) the command ``save``: the plain ``invalid`` refusal and the "save anyway" retry, the owner rule, a
    changed entry, bad arguments, no absolute path in a reply, no model call.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm.monitor.server import routes_builder

from .test_builder_design import _doc, _put, _Rig

_FSM_KEYS = {"name", "states", "valid", "mtime", "description"}
_EXE_KEYS = {"name", "kind", "valid", "mtime", "description"}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    r = _Rig(tmp_path, monkeypatch)
    yield r
    routes_builder._builder_sessions.clear()
    routes_builder._builder_busy.clear()
    routes_builder._builder_starting.clear()


# --------------------------------------------------------------------------- (a) the listing


class TestTheLibraryRowsSayWhetherTheyAreEditable:
    def test_every_row_has_the_two_keys_and_keeps_the_others(self, rig):
        listing = rig.client.get("/api/library").json()
        assert listing["fsms"] and listing["executables"]
        for row in listing["fsms"]:
            assert _FSM_KEYS <= set(row) and {"editable", "editable_reason"} <= set(row)
            assert set(row) == _FSM_KEYS | {"editable", "editable_reason"}
        for row in listing["executables"]:
            assert _EXE_KEYS <= set(row)
            assert set(row) == _EXE_KEYS | {"editable", "editable_reason"}

    def test_the_corpus_fixtures_are_editable_with_no_reason(self, rig):
        listing = rig.client.get("/api/library").json()
        rows = {r["name"]: r for r in [*listing["fsms"], *listing["executables"]]}
        for name in ("pizza", "wf", "agent"):
            assert (
                rows[name]["editable"] is True and rows[name]["editable_reason"] == ""
            )

    def test_a_document_the_builder_cannot_write_is_listed_read_only_with_the_reason(
        self, rig
    ):
        gated = _doc("pizza")
        gated["handler_only_keys"] = ["size"]
        _put(rig.lib, "fsms", "gated", gated)
        row = next(
            r
            for r in rig.client.get("/api/library").json()["fsms"]
            if r["name"] == "gated"
        )
        assert row["editable"] is False
        assert "handler_only_keys" in row["editable_reason"]

    def test_the_answer_of_the_row_is_the_answer_of_the_open_route(self, rig):
        gated = _doc("pizza")
        gated["handler_only_keys"] = ["size"]
        _put(rig.lib, "fsms", "gated", gated)
        row = next(
            r
            for r in rig.client.get("/api/library").json()["fsms"]
            if r["name"] == "gated"
        )
        opened = rig.client.get("/api/library/gated").json()
        assert (row["editable"], row["editable_reason"]) == (
            opened["editable"],
            opened["editable_reason"],
        )

    def test_a_file_that_is_not_an_fsm_is_listed_not_editable_and_never_breaks_the_list(
        self, rig
    ):
        (rig.lib / "fsms" / "junk.json").write_text("{{{", encoding="utf-8")
        listing = rig.client.get("/api/library")
        assert listing.status_code == 200
        row = next(r for r in listing.json()["fsms"] if r["name"] == "junk")
        assert row["editable"] is False and row["valid"] is False


# --------------------------------------------------------------------------- (b) the command save


def _flawed(rig: _Rig) -> str:
    """A session on ``pizza`` whose hand edit gates an edge on a key nothing collects: one flow
    error. It still loads, so the library takes it when the user confirms (a draft that does not
    load is refused by the library whatever the flag says)."""
    sid = rig.open_saved("pizza")
    doc = _doc("pizza")
    gate = doc["states"]["start"]["transitions"][0]["conditions"][0]
    gate["logic"] = {"==": [{"var": "ghost"}, "x"]}
    reply = rig.command(sid, "adopt", document=doc)
    assert reply.status_code == 200 and reply.json()["design"]["check"]["errors"]
    return sid


def _written(rig: _Rig, name: str) -> bool:
    return (rig.lib / "fsms" / f"{name}.json").exists()


class TestTheSaveCommand:
    def test_a_valid_draft_is_saved_under_a_new_name_and_names_no_absolute_path(
        self, rig
    ):
        sid = rig.open_saved("pizza")
        calls = rig.model_calls()
        data = rig.command(sid, "save", name="copy").json()
        assert data["reply_kind"] == "command" and "reason" not in data
        assert "fsms/copy.json" in data["reply"]
        assert (
            str(rig.lib) not in data["reply"]
            and str(rig.lib.resolve()) not in data["reply"]
        )
        assert _written(rig, "copy") and rig.model_calls() == calls

    def test_a_draft_with_errors_is_refused_with_the_plain_reason_and_nothing_is_written(
        self, rig
    ):
        sid = _flawed(rig)
        resp = rig.command(sid, "save", name="copy")
        data = resp.json()
        assert resp.status_code == 200 and data["reply_kind"] == "refused"
        assert data["reason"] == "invalid" and not _written(rig, "copy")
        assert "save it anyway" in data["reply"]

    def test_the_same_draft_is_saved_when_the_page_confirms_save_anyway(self, rig):
        sid = _flawed(rig)
        data = rig.command(sid, "save", name="copy", allow_invalid=True).json()
        assert data["reply_kind"] == "command" and _written(rig, "copy")
        assert "still has 1 error" in data["reply"]
        assert (
            data["is_valid"] is False
        )  # the draft itself is not made valid by saving it

    def test_a_name_the_session_did_not_make_is_refused_with_its_reason(self, rig):
        sid = rig.open_saved("pizza")
        before = (rig.lib / "fsms" / "appt.json").read_text(encoding="utf-8")
        data = rig.command(sid, "save", name="appt").json()
        assert data["reply_kind"] == "refused" and data["reason"] == "exists"
        assert (rig.lib / "fsms" / "appt.json").read_text(encoding="utf-8") == before

    def test_the_loaded_name_is_the_default_and_a_changed_entry_is_not_replaced(
        self, rig
    ):
        sid = rig.open_saved("pizza")
        other = _doc("pizza")
        other["description"] = "EDITED BY SOMEONE ELSE"
        (rig.lib / "fsms" / "pizza.json").write_text(
            json.dumps(other), encoding="utf-8"
        )
        data = rig.command(sid, "save").json()
        assert data["reply_kind"] == "refused" and data["reason"] == "changed"
        assert "EDITED BY SOMEONE ELSE" in (rig.lib / "fsms" / "pizza.json").read_text(
            encoding="utf-8"
        )

    def test_the_loaded_name_is_replaced_when_nobody_changed_it(self, rig):
        sid = rig.open_saved("pizza")
        data = rig.command(sid, "save").json()
        assert data["reply_kind"] == "command" and "fsms/pizza.json" in data["reply"]

    @pytest.mark.parametrize(
        "args",
        [
            {"name": ""},
            {"name": "x" * 500},
            {"name": 5},
            {"allow_invalid": "yes"},
            {"allow_invalid": 1},
            {"overwrite": True},
            {"name": "a", "extra": 1},
        ],
    )
    def test_bad_arguments_are_a_400_before_any_slot(self, rig, args):
        sid = rig.open_saved("pizza")
        resp = rig.command(sid, "save", **args)
        assert resp.status_code == 400, resp.text
        assert not _written(rig, "a")
        # the slot is free: the next command runs
        assert rig.command(sid, "check").status_code == 200

    def test_no_draft_is_a_refusal_not_a_failure(self, rig):
        sid = rig.start()["session_id"]
        resp = rig.command(sid, "save", name="copy")
        assert resp.status_code == 200 and resp.json()["reply_kind"] == "refused"

    def test_a_workflow_is_saved_into_the_executables_folder(self, rig):
        sid = rig.open_saved("wf")
        data = rig.command(sid, "save", name="wf-copy").json()
        assert (
            data["reply_kind"] == "command"
            and "executables/wf-copy.json" in data["reply"]
        )
        assert (rig.lib / "executables" / "wf-copy.json").exists()


def test_the_command_is_listed():
    from fsm_llm.monitor.server.design_wire import COMMANDS

    assert "save" in COMMANDS and "save_session" in COMMANDS


def test_the_fix_run_refusal_for_a_time_bound_reaches_the_page_as_a_reason(rig):
    """``reason`` rides on every refused reply that has one, not only on a save."""
    from fsm_llm.agents.meta_design import DesignReply, ReplyKind
    from fsm_llm.monitor.server.design_wire import design_body

    sid = rig.open_saved("pizza")
    session: Any = rig.session(sid)
    reply = DesignReply(
        "x", ReplyKind.REFUSED, session.snapshot().as_dict(), 1, "bound"
    )
    assert design_body(session, reply, {})["reason"] == "bound"
    plain = DesignReply("x", ReplyKind.REFUSED, session.snapshot().as_dict(), 1)
    assert "reason" not in design_body(session, plain, {})
