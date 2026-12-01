"""Tests for the draft version list (``fsm_llm.agents.meta_design.history``): no model call."""

from __future__ import annotations

import dataclasses

import pytest

from fsm_llm.agents.meta_design import HISTORY_CAP, DraftHistory, DraftVersion
from fsm_llm.agents.meta_design.history import KINDS, SOURCES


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

    def test_first_version_is_number_one_and_current(self):
        h = DraftHistory(clock=lambda: 12.5)
        v = _add(h, "a", spec="spec text", requirements=["r1", "r2"], source="build")
        assert v.number == 1
        assert h.current is v
        assert v.created == 12.5
        assert v.spec == "spec text"
        assert v.requirements == ("r1", "r2")
        assert v.is_valid is True
        assert not h.can_undo and not h.can_redo

    def test_numbers_are_consecutive(self):
        h = DraftHistory()
        assert [_add(h, str(i)).number for i in range(5)] == [1, 2, 3, 4, 5]

    def test_default_cap_is_twenty(self):
        assert HISTORY_CAP == 20
        assert DraftHistory().cap == 20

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

    def test_every_declared_kind_and_source_is_accepted(self):
        h = DraftHistory(cap=100)
        for kind in KINDS:
            for source in SOURCES:
                _add(h, "x", kind=kind, source=source)
        assert len(h) == len(KINDS) * len(SOURCES)


class TestCap:
    def test_cap_keeps_the_newest_versions(self):
        h = DraftHistory()
        for i in range(HISTORY_CAP + 5):
            _add(h, str(i))
        assert len(h) == HISTORY_CAP
        # the oldest five dropped; the rest keep the numbers they had
        assert [v.number for v in h.versions] == list(range(6, 6 + HISTORY_CAP))
        assert h.current is not None and h.current.number == HISTORY_CAP + 5
        assert _names(h)[0] == "5"

    def test_cap_of_exactly_cap_drops_nothing(self):
        h = DraftHistory(cap=3)
        for i in range(3):
            _add(h, str(i))
        assert len(h) == 3
        assert [v.number for v in h.versions] == [1, 2, 3]

    def test_cap_after_undo_drops_the_branch_first(self):
        h = DraftHistory(cap=3)
        for i in range(3):
            _add(h, str(i))
        h.undo()
        _add(h, "new")
        assert _names(h) == ["0", "1", "new"]

    def test_can_undo_back_to_the_oldest_kept_only(self):
        h = DraftHistory(cap=3)
        for i in range(6):
            _add(h, str(i))
        assert h.undo() is not None
        assert h.undo() is not None
        assert h.undo() is None
        assert h.current is not None and h.current.number == 4


class TestUndoRedo:
    def test_undo_then_redo_walks_the_cursor(self):
        h = DraftHistory()
        for tag in "abc":
            _add(h, tag)
        assert h.can_undo and not h.can_redo
        v = h.undo()
        assert v is not None and v.artifact["name"] == "b"
        assert h.can_undo and h.can_redo
        v = h.undo()
        assert v is not None and v.artifact["name"] == "a"
        assert not h.can_undo and h.can_redo
        assert h.undo() is None
        assert h.current is not None and h.current.artifact["name"] == "a"
        v = h.redo()
        assert v is not None and v.artifact["name"] == "b"
        v = h.redo()
        assert v is not None and v.artifact["name"] == "c"
        assert h.redo() is None
        assert not h.can_redo

    def test_undo_at_version_one_changes_nothing(self):
        h = DraftHistory()
        _add(h, "only")
        assert h.undo() is None
        assert h.current is not None and h.current.number == 1
        assert len(h) == 1

    def test_undo_after_an_undo(self):
        h = DraftHistory()
        for tag in "abcd":
            _add(h, tag)
        h.undo()
        h.undo()
        assert h.current is not None and h.current.artifact["name"] == "b"
        assert len(h) == 4  # nothing is dropped by undo

    def test_append_after_undo_drops_the_redo_branch(self):
        h = DraftHistory()
        for tag in "abc":
            _add(h, tag)
        h.undo()
        h.undo()
        v = _add(h, "x")
        assert _names(h) == ["a", "x"]
        assert v.number == 2  # one more than the version it follows
        assert not h.can_redo
        assert h.redo() is None
        assert h.can_undo

    def test_append_at_the_end_keeps_everything(self):
        h = DraftHistory()
        for tag in "abc":
            _add(h, tag)
        assert _names(h) == ["a", "b", "c"]

    def test_get_by_number(self):
        h = DraftHistory(cap=2)
        for tag in "abc":
            _add(h, tag)
        assert h.get(1) is None  # dropped by the cap
        found = h.get(2)
        assert found is not None and found.artifact["name"] == "b"
        assert h.get(99) is None

    def test_reset_forgets_everything(self):
        h = DraftHistory()
        for tag in "abc":
            _add(h, tag)
        h.undo()
        h.reset()
        assert len(h) == 0 and h.current is None
        assert not h.can_undo and not h.can_redo
        assert _add(h, "fresh").number == 1


class TestListing:
    def test_entries_mark_the_current_version(self):
        h = DraftHistory(clock=lambda: 1.0)
        _add(h, "a", source="build")
        _add(h, "b", source="refine", is_valid=False)
        h.undo()
        rows = h.entries()
        assert [(r.number, r.source, r.is_valid, r.is_current) for r in rows] == [
            (1, "build", True, True),
            (2, "refine", False, False),
        ]

    def test_render_has_one_line_per_version_and_a_star_on_current(self):
        h = DraftHistory()
        _add(h, "a", source="build", change="first draft")
        _add(h, "b", source="refine", change="add a phone state", is_valid=False)
        lines = h.render().splitlines()
        assert len(lines) == 2
        assert lines[0].startswith("  ") and "first draft" in lines[0]
        assert lines[1].startswith("*") and "invalid" in lines[1]
        assert "refine" in lines[1]

    def test_change_text_is_one_safe_line(self):
        h = DraftHistory()
        _add(h, "a", change="line one\nline two \x1b[31m<script>[x]" + "y" * 200)
        row = h.entries()[0]
        assert "\n" not in row.change and "\x1b" not in row.change
        assert "<" not in row.change and "[" not in row.change
        assert len(row.change) <= 60
        assert "\n" not in h.render()


class TestImmutability:
    def test_the_dict_handed_in_is_copied(self):
        h = DraftHistory()
        doc = {"name": "a", "states": {"s": {"description": "d"}}}
        _add(h, "a", artifact=doc)
        doc["states"]["s"]["description"] = "changed after the fact"
        doc["name"] = "other"
        cur = h.current
        assert cur is not None
        assert cur.artifact == {"name": "a", "states": {"s": {"description": "d"}}}

    def test_the_dict_read_out_is_a_copy(self):
        h = DraftHistory()
        _add(h, "a", artifact={"name": "a", "states": {"s": {"description": "d"}}})
        cur = h.current
        assert cur is not None
        first = cur.artifact
        first["states"]["s"]["description"] = "mutated by a reader"
        first["extra"] = 1
        assert cur.artifact == {"name": "a", "states": {"s": {"description": "d"}}}
        assert cur.artifact is not cur.artifact

    def test_fields_cannot_be_assigned_or_deleted(self):
        h = DraftHistory()
        v = _add(h, "a", requirements=["r"], warnings=["w"])
        for name in (
            "number",
            "kind",
            "change",
            "is_valid",
            "requirements",
            "artifact",
        ):
            with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
                setattr(v, name, "x")
        with pytest.raises(dataclasses.FrozenInstanceError):
            del v.change
        with pytest.raises(AttributeError):
            v.extra = 1  # type: ignore[attr-defined]

    def test_sequences_are_tuples_and_a_source_list_is_copied(self):
        h = DraftHistory()
        reqs = ["one", "two"]
        v = _add(h, "a", requirements=reqs, warnings=["w"])
        reqs.append("three")
        assert v.requirements == ("one", "two")
        assert v.warnings == ("w",)

    def test_versions_property_is_a_snapshot(self):
        h = DraftHistory()
        _add(h, "a")
        snapshot = h.versions
        _add(h, "b")
        assert len(snapshot) == 1 and len(h.versions) == 2

    def test_equal_versions_compare_equal(self):
        kw = dict(number=1, kind="fsm", artifact={"a": 1}, created=1.0)
        assert DraftVersion(**kw) == DraftVersion(**kw)  # type: ignore[arg-type]
        assert DraftVersion(**kw) != DraftVersion(**{**kw, "artifact": {"a": 2}})  # type: ignore[arg-type]


class TestGoto:
    """``goto`` moves the cursor to a kept version number and never edits the list."""

    def test_moves_to_a_kept_number_and_keeps_the_list(self):
        h = DraftHistory()
        for name in "abc":
            _add(h, name)
        got = h.goto(1)
        assert got is not None and got.number == 1 and h.current == got
        assert len(h) == 3 and h.can_redo and not h.can_undo
        assert h.redo() is not None and h.current is not None and h.current.number == 2

    def test_a_number_that_is_not_kept_is_none_and_no_move(self):
        h = DraftHistory()
        _add(h, "a")
        _add(h, "b")
        for bad in (0, 3, -1, True, 1.0, "1", None):
            assert h.goto(bad) is None  # type: ignore[arg-type]
        assert h.current is not None and h.current.number == 2

    def test_a_number_dropped_by_the_cap_is_gone(self):
        h = DraftHistory(cap=2)
        for name in "abc":
            _add(h, name)
        assert h.goto(1) is None and h.goto(2) is not None

    def test_an_append_after_goto_drops_the_branch(self):
        h = DraftHistory()
        for name in "abc":
            _add(h, name)
        h.goto(1)
        v = _add(h, "d")
        assert v.number == 2 and len(h) == 2 and not h.can_redo
