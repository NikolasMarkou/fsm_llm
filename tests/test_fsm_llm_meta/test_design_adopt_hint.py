"""What ``adopt_document`` tells the user after a hand edit with errors (plan 030aea07, step 14).

The live reading of the monitor routes adopted an FSM whose initial state names no state: the reply said
``/fix all asks the builder to repair the errors`` and the next ``/fix all`` was refused, because the
builder edits only a draft it can read back as its own spec and a draft with that error cannot be read.
The hint now follows ``editable``: a draft the builder can edit points to ``/fix all``, one it cannot
points to the hand edit and the earlier versions, and says why. No model call either way.
"""

from __future__ import annotations

import copy

from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.meta_design import DesignSession, ReplyKind

from .conftest import ScriptedMetaLLM
from .test_meta_fsm import _clean


def _built() -> DesignSession:
    llm = ScriptedMetaLLM(intents=["fsm"], builds=[_clean()])
    session = DesignSession(
        llm, config=MetaBuilderConfig(model="m", max_repair_rounds=0)
    )
    session.start("a bot")
    assert session.send("build it").kind is ReplyKind.BUILD
    return session


class TestTheHintAfterAnInvalidHandEdit:
    def test_a_draft_the_builder_cannot_read_does_not_promise_a_fix(self):
        session = _built()
        doc = copy.deepcopy(session.current.artifact)  # type: ignore[union-attr]
        doc["initial_state"] = "nowhere"
        reply = session.adopt_document(doc)
        assert reply.kind is ReplyKind.EDIT and not session.current.is_valid  # type: ignore[union-attr]
        assert reply.design["editable"] is False
        assert "/fix all asks the builder" not in reply.text
        assert (
            "correct the JSON by hand" in reply.text and "earlier version" in reply.text
        )

    def test_a_draft_the_builder_can_edit_still_points_to_fix_all(self, monkeypatch):
        session = _built()
        monkeypatch.setattr(session, "_editable_of", lambda version: (True, ""))
        doc = copy.deepcopy(session.current.artifact)  # type: ignore[union-attr]
        doc["initial_state"] = "nowhere"
        reply = session.adopt_document(doc)
        assert not session.current.is_valid  # type: ignore[union-attr]
        assert "/fix all asks the builder to repair the errors." in reply.text
        assert "cannot edit" not in reply.text

    def test_a_valid_edit_has_no_hint(self):
        session = _built()
        doc = copy.deepcopy(session.current.artifact)  # type: ignore[union-attr]
        doc["description"] = "by hand"
        reply = session.adopt_document(doc)
        assert "/fix all" not in reply.text and "correct the JSON" not in reply.text
