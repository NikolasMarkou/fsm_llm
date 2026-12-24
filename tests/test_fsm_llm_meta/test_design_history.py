"""Tests for the draft version list (``fsm_llm_design.history``): no model call."""

from __future__ import annotations

import pytest

from fsm_llm_design import DraftHistory, DraftVersion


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


class TestCap:
    def test_the_oldest_versions_are_dropped_and_the_rest_keep_their_numbers(self):
        h = DraftHistory(cap=3)
        for i in range(5):
            _add(h, str(i))
        assert _names(h) == ["2", "3", "4"]
        assert [v.number for v in h.versions] == [3, 4, 5]

    def test_a_change_after_an_undo_drops_the_redo_branch(self):
        h = DraftHistory(cap=3)
        for i in range(3):
            _add(h, str(i))
        h.undo()
        _add(h, "new")
        assert _names(h) == ["0", "1", "new"]
        assert not h.can_redo


class TestGoto:
    """``goto`` moves the cursor to a kept version number and never edits the list."""

    def test_a_number_that_is_not_kept_is_none_and_no_move(self):
        h = DraftHistory()
        _add(h, "a")
        _add(h, "b")
        for bad in (0, 3, -1, True, 1.0, "1", None):
            assert h.goto(bad) is None  # type: ignore[arg-type]
        assert h.current is not None and h.current.number == 2
