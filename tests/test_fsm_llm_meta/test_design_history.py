"""Tests for the draft version list (``fsm_llm.meta.design.history``): no model call."""

from __future__ import annotations

import pytest

from fsm_llm.meta.design import DraftHistory, DraftVersion


def _add(history: DraftHistory, tag: str, **kw) -> DraftVersion:
    kw.setdefault("kind", "fsm")
    kw.setdefault("artifact", {"name": tag})
    kw.setdefault("change", f"change {tag}")
    return history.append(**kw)


def _names(history: DraftHistory) -> list[str]:
    return [v.artifact["name"] for v in history.versions]


class TestEmptyAndAppend:
    def test_empty_history(self):
        h = DraftHistory()
        assert h.current is None
        assert len(h) == 0
        assert not h.can_undo and not h.can_redo
        assert h.undo() is None and h.redo() is None
        assert h.render() == "No versions yet."
        assert h.entries() == ()

    def test_bad_arguments_are_refused(self):
        h = DraftHistory()
        with pytest.raises(ValueError):
            h.append(kind="html", artifact={})
        with pytest.raises(ValueError):
            h.append(kind="fsm", artifact={}, source="guess")
        with pytest.raises(ValueError):
            h.append(kind="fsm", artifact=["not", "a", "dict"])  # type: ignore[arg-type]
        for bad in (0, -1, True, 2.5):
            with pytest.raises(ValueError):
                DraftHistory(cap=bad)  # type: ignore[arg-type]


class TestGoto:
    """``goto`` moves the cursor to a kept version number and never edits the list."""

    def test_a_number_that_is_not_kept_is_none_and_no_move(self):
        h = DraftHistory()
        _add(h, "a")
        _add(h, "b")
        for bad in (0, 3, -1, True, 1.0, "1", None):
            assert h.goto(bad) is None  # type: ignore[arg-type]
        assert h.current is not None and h.current.number == 2
