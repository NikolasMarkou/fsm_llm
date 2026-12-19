from __future__ import annotations

"""Tests for meta-agent prompt builders (hybrid architecture)."""

from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.prompts import (
    build_review_presentation,
    build_welcome_message,
)

from .conftest import assemble_reply


class TestWelcomeMessage:
    def test_not_empty(self):
        assert len(build_welcome_message()) > 20


class TestReviewPresentation:
    def test_invalid_artifact_shows_errors(self):
        _, _, draft = assemble_reply(ArtifactType.FSM, "{}")
        msg = build_review_presentation(draft, ArtifactType.FSM)
        assert "error" in msg.lower()
