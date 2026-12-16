from __future__ import annotations

"""Tests for meta-agent prompt builders (hybrid architecture)."""

from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_prompts import (
    build_review_presentation,
    build_welcome_message,
)

from .conftest import assemble_reply


class TestWelcomeMessage:
    def test_not_empty(self):
        assert len(build_welcome_message()) > 20


class TestReviewPresentation:
    def test_valid_artifact(self):
        _, _, draft = assemble_reply(
            ArtifactType.FSM,
            '{"name": "Bot", "description": "A bot", "states": '
            '[{"state_id": "s1", "description": "State 1", "purpose": "Purpose"}]}',
        )

        msg = build_review_presentation(draft, ArtifactType.FSM)
        assert "FSM" in msg
        assert "Bot" in msg
        assert "approve" in msg.lower() or "changes" in msg.lower()

    def test_invalid_artifact_shows_errors(self):
        _, _, draft = assemble_reply(ArtifactType.FSM, "{}")
        msg = build_review_presentation(draft, ArtifactType.FSM)
        assert "error" in msg.lower()
