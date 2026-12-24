"""Tests for the monitor side of the review round, part A."""

from __future__ import annotations

from typing import Any

from .test_builder_design import _doc, _Rig

# --------------------------------------------------------------------------- (a) the listing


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
    def test_a_draft_with_errors_is_refused_with_the_plain_reason_and_nothing_is_written(
        self, rig
    ):
        sid = _flawed(rig)
        resp = rig.command(sid, "save", name="copy")
        data = resp.json()
        assert resp.status_code == 200 and data["reply_kind"] == "refused"
        assert data["reason"] == "invalid" and not _written(rig, "copy")
        assert "save it anyway" in data["reply"]

    def test_a_name_the_session_did_not_make_is_refused_with_its_reason(self, rig):
        sid = rig.open_saved("pizza")
        before = (rig.lib / "fsms" / "appt.json").read_text(encoding="utf-8")
        data = rig.command(sid, "save", name="appt").json()
        assert data["reply_kind"] == "refused" and data["reason"] == "exists"
        assert (rig.lib / "fsms" / "appt.json").read_text(encoding="utf-8") == before

    def test_no_draft_is_a_refusal_not_a_failure(self, rig):
        sid = rig.start()["session_id"]
        resp = rig.command(sid, "save", name="copy")
        assert resp.status_code == 200 and resp.json()["reply_kind"] == "refused"


def test_the_fix_run_refusal_for_a_time_bound_reaches_the_page_as_a_reason(rig):
    """``reason`` rides on every refused reply that has one, not only on a save."""
    from fsm_llm_design import DesignReply, ReplyKind
    from fsm_llm_monitor.server.design_wire import design_body

    sid = rig.open_saved("pizza")
    session: Any = rig.session(sid)
    reply = DesignReply(
        "x", ReplyKind.REFUSED, session.snapshot().as_dict(), 1, "bound"
    )
    assert design_body(session, reply, {})["reason"] == "bound"
    plain = DesignReply("x", ReplyKind.REFUSED, session.snapshot().as_dict(), 1)
    assert "reason" not in design_body(session, plain, {})
