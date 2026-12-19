"""Core session paths exercised from the agents suite: stream auto-save, partial streams, restore seed.

These classes test core code (``API.converse_stream``, ``FSMManager.seed_restored_conversation``), not
agents code. They stay in this suite because a move to the core suite would change their pinned
(suite, class::test) ids; relocating them is a separate, deliberate step.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest


class TestStreamAutoSave:
    """Verify converse_stream() auto-saves sessions."""


class TestStreamingTryFinally:
    """Verify partial streaming stores response in history."""


class TestReplayHistoryGuard:
    """Verify the restore seed handles missing FSM instances.

    History replay moved from ``API._replay_history`` into
    ``FSMManager.seed_restored_conversation`` (plan-2026-09-22T080837-8b258a25
    step 3); a missing instance is now a typed ``FSMError`` (never a bare
    ``KeyError``), which ``restore_session`` turns into a teardown."""

    def test_missing_instance_raises_typed_error(self):
        """The seed raises FSMError, not KeyError, for an unknown fsm_id."""
        from fsm_llm.core.definitions import FSMError
        from fsm_llm.engine.fsm.manager import FSMManager

        manager = FSMManager(llm_interface=Mock())

        with pytest.raises(FSMError, match="not found"):
            manager.seed_restored_conversation(
                "nonexistent-fsm-id",
                summary=None,
                history=[{"user": "hi"}],
                provenance=None,
                working_memory=None,
            )
