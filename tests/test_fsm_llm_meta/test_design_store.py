"""Tests for the design session file: ``core.design_library`` and ``meta.design.store`` (plan 030aea07, step 22).

The file is DATA FROM DISK, as a library document is. The rows hold, no model and no network:

(a) ``core.design_library``: the confined path, the exclusive create, the atomic replace, the size caps, a
    symlink anywhere on the path, a path-like or NUL name, a deep nest, listing;
(b) ``store.encode_design`` and ``decode_design``: the round trip, what is never stored, and the strict
    refusal of every wrong tag, version, type, count, number and source in one plain sentence;
(c) HOSTILE FILES: a prompt marker in a request line, a spec that is not JSON or that spells a marker, a
    path-like name, a forged digest, NaN and huge times, an oversized file, a huge version list;
(d) ``find_design`` and ``list_saved_sessions``;
(e) ``DraftHistory.revision`` and ``restore``;
(f) ``core.fsm_library`` reads a file nested too deep as ``invalid`` (it raised ``RecursionError``);
(g) the planted mutants of this step are run by a script against the rows of this file and of
    ``test_design_resume.py``, ``test_design_resume_cli.py`` and the monitor and page rows (see
    ``findings/live-step22.md`` of the plan).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core import design_library
from fsm_llm.core.design_library import (
    MAX_DESIGN_BYTES,
    list_designs,
    load_design,
    save_design,
)
from fsm_llm.core.fsm_library import LibraryError, load_fsm
from fsm_llm_design import DraftHistory, DraftVersion
from fsm_llm_design.store import (
    decode_design,
    encode_design,
    find_design,
    list_saved_sessions,
)
from tests.conftest import symlink_or_skip

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"
_HEX = "ab" * 32


def _pizza() -> dict[str, Any]:
    return json.loads((DESIGN / "pizza.json").read_text(encoding="utf-8"))


def _version(number: int = 1, **kw: Any) -> DraftVersion:
    fields: dict[str, Any] = {
        "number": number,
        "kind": "fsm",
        "document": _pizza(),
        "spec": None,
        "requirements": ("a pizza bot",),
        "change": f"change {number}",
        "source": "build" if number == 1 else "refine",
        "created": 1000.0 + number,
    }
    fields.update(kw)
    return DraftVersion(**fields)


def _doc(count: int = 2, **kw: Any) -> dict[str, Any]:
    document = encode_design(
        kind="fsm",
        versions=[_version(i) for i in range(1, count + 1)],
        current=count,
        loaded_name="pizza",
        last_saved="pizza",
        owned=[("fsms", "pizza", _HEX)],
        saved_at=5000.0,
    )
    document.update(kw)
    return document


def _refused(document: Any, **kw: Any) -> str:
    with pytest.raises(LibraryError) as info:
        decode_design(document, name="x", **kw)
    assert info.value.code == "invalid"
    text = str(info.value)
    assert text.startswith("that design session cannot be read: ")
    return text


# --------------------------------------------------------------------------- (a) the file store


class TestDesignLibrary:
    def test_no_temp_file_is_left_after_a_save(self, tmp_path):
        save_design(tmp_path, "d", {"v": 1})
        save_design(tmp_path, "d", {"v": 2}, overwrite=True)
        assert sorted(p.name for p in (tmp_path / "design").iterdir()) == ["d.json"]

    def test_a_failed_replace_leaves_the_old_file_whole(self, tmp_path, monkeypatch):
        save_design(tmp_path, "d", {"v": 1})

        def boom(*a: Any, **k: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(os, "replace", boom)
        with pytest.raises(LibraryError) as info:
            save_design(tmp_path, "d", {"v": 2}, overwrite=True)
        assert info.value.code == "io"
        monkeypatch.undo()
        assert load_design(tmp_path, "d") == {"v": 1}
        assert sorted(p.name for p in (tmp_path / "design").iterdir()) == ["d.json"]

    def test_text_over_the_cap_is_refused_and_nothing_is_written(self, tmp_path):
        big = {"x": "a" * (MAX_DESIGN_BYTES + 1)}
        with pytest.raises(LibraryError) as info:
            save_design(tmp_path, "big", big)
        assert info.value.code == "invalid" and "at most" in str(info.value)
        assert not (tmp_path / "design").exists()

    def test_a_file_over_the_cap_is_invalid_on_load(self, tmp_path):
        folder = tmp_path / "design"
        folder.mkdir()
        (folder / "big.json").write_text(
            '{"x": "' + "a" * (MAX_DESIGN_BYTES + 5) + '"}', encoding="utf-8"
        )
        with pytest.raises(LibraryError) as info:
            load_design(tmp_path, "big")
        assert info.value.code == "invalid"

    def test_a_missing_file_is_not_found(self, tmp_path):
        with pytest.raises(LibraryError) as info:
            load_design(tmp_path, "nope")
        assert info.value.code == "not_found"

    def test_a_file_nested_too_deep_is_invalid_not_a_crash(self, tmp_path):
        folder = tmp_path / "design"
        folder.mkdir()
        (folder / "d.json").write_text("[" * 200000 + "]" * 200000, encoding="utf-8")
        with pytest.raises(LibraryError) as info:
            load_design(tmp_path, "d")
        assert info.value.code == "invalid"

    def test_a_file_that_is_not_utf8_is_invalid(self, tmp_path):
        folder = tmp_path / "design"
        folder.mkdir()
        (folder / "d.json").write_bytes(b'{"a": "\xff\xfe"}')
        with pytest.raises(LibraryError) as info:
            load_design(tmp_path, "d")
        assert info.value.code == "invalid"

    def test_a_symlinked_file_is_refused(self, tmp_path):
        outside = tmp_path / "outside.json"
        outside.write_text('{"a": 1}', encoding="utf-8")
        lib = tmp_path / "lib"
        (lib / "design").mkdir(parents=True)
        symlink_or_skip(lib / "design" / "d.json", outside)
        with pytest.raises(LibraryError) as info:
            load_design(lib, "d")
        assert info.value.code == "unsafe_path"
        with pytest.raises(LibraryError) as info2:
            save_design(lib, "d", {"a": 2}, overwrite=True)
        assert info2.value.code == "unsafe_path"
        assert outside.read_text(encoding="utf-8") == '{"a": 1}'

    def test_a_symlinked_design_folder_is_refused(self, tmp_path):
        outside = tmp_path / "elsewhere"
        outside.mkdir()
        lib = tmp_path / "lib"
        lib.mkdir()
        symlink_or_skip(lib / "design", outside, target_is_directory=True)
        with pytest.raises(LibraryError) as info:
            save_design(lib, "d", {"a": 1})
        assert info.value.code == "unsafe_path"
        assert list(outside.iterdir()) == []
        with pytest.raises(LibraryError):
            list_designs(lib)

    def test_listing_is_empty_with_no_folder_and_capped(self, tmp_path, monkeypatch):
        assert list_designs(tmp_path) == []
        monkeypatch.setattr(design_library, "MAX_DESIGNS_LISTED", 3)
        for i in range(6):
            path = save_design(tmp_path, f"d{i}", {"i": i})
            os.utime(path, (1_000 + i, 1_000 + i))
        # the NEWEST three, listed by name (S-8: a name order dropped the newest file)
        assert [n for n, _, _ in list_designs(tmp_path)] == ["d3", "d4", "d5"]


# --------------------------------------------------------------------------- (b) the format


class TestStrictRefusals:
    def test_a_foreign_or_missing_format_tag(self, subtests):
        for tag in [None, "fsm-llm/other", 1, "", ["x"]]:
            with subtests.test(tag=tag):
                document = _doc()
                document["format"] = tag
                assert "not a design session file" in _refused(document)

    def test_another_format_version_is_refused_never_upgraded(self, subtests):
        for version in [None, 0, 2, 99, "1", 1.5, True, [1]]:
            with subtests.test(version=version):
                document = _doc()
                document["format_version"] = version
                assert "this build reads version 1" in _refused(document)

    def test_an_unknown_kind(self, subtests):
        for kind in [None, "robot", "", 3, ["fsm"]]:
            with subtests.test(kind=kind):
                document = _doc()
                document["kind"] = kind
                assert "its kind is" in _refused(document)

    def test_a_huge_version_list_is_refused_before_it_is_read(self):
        document = _doc(1)
        document["versions"] = document["versions"] * 5000
        assert "5000 versions" in _refused(document)

    def test_an_unknown_source(self, subtests):
        for source in [None, "hack", "", 3, ["build"]]:
            with subtests.test(source=source):
                document = _doc(1)
                document["versions"][0]["source"] = source
                assert "has the source" in _refused(document)

    def test_a_source_of_an_older_release_still_loads(self):
        document = _doc(2)
        document["versions"][1]["source"] = "idea"
        assert decode_design(document, name="s").versions[1].source == "idea"

    def test_every_refusal_is_one_plain_line(self):
        for mutate in (
            lambda d: d.update(format="x"),
            lambda d: d.update(versions=[]),
            lambda d: d.update(kind="no"),
        ):
            document = _doc()
            mutate(document)
            text = _refused(document)
            assert "\n" not in text and "Traceback" not in text

    def test_a_recursion_error_inside_the_decode_is_one_plain_refusal(
        self, monkeypatch
    ):
        from fsm_llm_design import store as store_module

        def deep(document: Any, name: str, cap: int) -> Any:
            raise RecursionError("too deep")

        monkeypatch.setattr(store_module, "_decode", deep)
        assert "nested too deep" in _refused(_doc())

    def test_a_nest_too_deep_for_the_decoder_is_a_refusal_not_a_crash(self):
        deep: Any = []
        for _ in range(100000):
            deep = [deep]
        document = _doc(1)
        document["versions"][0]["requirements"] = deep
        with pytest.raises(LibraryError):
            decode_design(document, name="x")


# --------------------------------------------------------------------------- (c) hostile files


class TestHostileFiles:
    def test_an_empty_request_line_after_cleaning_is_dropped(self):
        document = _doc(1)
        document["versions"][0]["requirements"] = ["\x00\x1b", "real"]
        assert decode_design(document, name="x").versions[0].requirements == ("real",)


# --------------------------------------------------------------------------- (d) find and list


def _put(root: Path, name: str, document: Any) -> None:
    folder = root / "design"
    folder.mkdir(parents=True, exist_ok=True)
    text = document if isinstance(document, str) else json.dumps(document)
    (folder / f"{name}.json").write_text(text, encoding="utf-8")


class TestFindAndList:
    def test_find_design_refusals_carry_the_library_code(self, tmp_path):
        for name, code in (("../x", "bad_name"), ("gone", "not_found")):
            with pytest.raises(LibraryError) as info:
                find_design(tmp_path, name)
            assert info.value.code == code
        _put(tmp_path, "tagless", {"versions": []})
        with pytest.raises(LibraryError) as info:
            find_design(tmp_path, "tagless")
        assert info.value.code == "invalid"

    def test_a_file_the_format_refuses_is_not_listed(self, tmp_path):
        save_design(tmp_path, "ok", _doc(1))
        _put(tmp_path, "foreign", {"format": "other"})
        _put(tmp_path, "garbage", "{{{")
        bad = _doc(1)
        bad["versions"][0]["source"] = "evil"
        _put(tmp_path, "wrong-source", bad)
        assert [r["name"] for r in list_saved_sessions(tmp_path)] == ["ok"]

    def test_the_list_without_a_folder_or_with_a_linked_one_is_empty(self, tmp_path):
        assert list_saved_sessions(tmp_path) == []
        outside = tmp_path / "out"
        outside.mkdir()
        lib = tmp_path / "lib"
        lib.mkdir()
        symlink_or_skip(lib / "design", outside, target_is_directory=True)
        assert list_saved_sessions(lib) == []

    def test_a_time_missing_from_the_file_falls_back_to_the_modified_time(
        self, tmp_path
    ):
        document = _doc(1)
        document["saved_at"] = "soon"
        save_design(tmp_path, "d", document)
        (row,) = list_saved_sessions(tmp_path)
        assert row["saved_at"].endswith("Z") and row["saved_at"] > "2020"


# --------------------------------------------------------------------------- (e) the history


class TestHistoryRevisionAndRestore:
    def _history(self) -> DraftHistory:
        history = DraftHistory(5)
        for i in range(3):
            history.append(kind="fsm", artifact={"i": i}, change=str(i))
        return history

    def test_a_refused_move_does_not_move_the_revision(self):
        history = self._history()
        before = history.revision
        assert history.redo() is None and history.goto(99) is None
        history.goto(1)
        assert history.undo() is None
        assert history.revision == before + 1  # only the goto that moved

    def test_restore_replaces_the_list_and_the_cursor(self):
        history = self._history()
        versions = [_version(n) for n in (4, 5, 6)]
        before = history.revision
        history.restore(versions, 5)
        assert [v.number for v in history.versions] == [4, 5, 6]
        current = history.current
        assert current is not None and current.number == 5
        assert history.can_undo and history.can_redo
        assert history.revision > before

    def test_restore_refuses_a_bad_list_and_changes_nothing(self, subtests):
        for case_id, numbers in zip(
            ["empty", "gap", "backward", "over the cap"],
            [[], [1, 3], [3, 2], [1, 2, 3, 4, 5, 6]],
            strict=True,
        ):
            with subtests.test(msg=case_id, numbers=numbers):
                history = self._history()
                keep = history.versions
                revision = history.revision
                with pytest.raises(ValueError):
                    history.restore(
                        [_version(n) for n in numbers], numbers[0] if numbers else 1
                    )
                assert history.versions == keep and history.revision == revision

    def test_restore_refuses_a_cursor_that_is_not_a_version_and_a_non_version(self):
        history = self._history()
        with pytest.raises(ValueError):
            history.restore([_version(1), _version(2)], 9)
        with pytest.raises(ValueError):
            history.restore([{"number": 1}], 1)  # type: ignore[list-item]
        assert len(history) == 3


# --------------------------------------------------------------------------- (f) the shared reader


class TestSharedLibraryReader:
    def test_an_fsm_file_nested_too_deep_is_invalid(self, tmp_path):
        folder = tmp_path / "fsms"
        folder.mkdir()
        (folder / "deep.json").write_text("[" * 200000, encoding="utf-8")
        with pytest.raises(LibraryError) as info:
            load_fsm(tmp_path, "deep")
        assert info.value.code == "invalid"
