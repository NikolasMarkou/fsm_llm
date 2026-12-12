"""The executable library (``core/executable_library.py``): ``<root>/executables/<name>.json``.

Plan 276ef57a iteration 2, step 13 (D-037). A save is origin ``model``: V1 to V7 plus the workflow
data-flow rule run BEFORE the file exists, because the directory registry that loads the file later
is operator origin and never applies V7. The confinement, the name rule, the exclusive create and
the object reader are ``core.fsm_library``'s own functions, so these rows cover the new file's
rules (the id comes from the name, a built-in id is reserved in any case, a list row is valid only
when the file loads) and one row per shared guard on the NEW directory.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.executable_library import (
    executable_path,
    list_executables,
    load_executable_doc,
    save_executable,
)
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.engine.executables import ExecutableRegistry
from tests.conftest import posix_only, skip_if_root, symlink_or_skip
from tests.test_fsm_llm.test_executable_load import _fsm
from tests.test_fsm_llm.test_workflow_flow import _ALLOW, _chain

_RESERVED = ("react", "debate", "reasoning.analytical")


def _good(**fields: Any) -> dict[str, Any]:
    doc = _chain("executable_first_answer")
    doc.update(fields)
    return doc


def _save(root: Path, name: str = "pipeline", doc: Any = None, **kw: Any) -> Any:
    kw.setdefault("allow", _ALLOW)
    return save_executable(root, name, _good() if doc is None else doc, **kw)


def _code(exc: pytest.ExceptionInfo[LibraryError]) -> str:
    return exc.value.code


class TestSave:
    def test_a_save_creates_executables_and_round_trips(self, tmp_path: Path) -> None:
        root = tmp_path / "lib"  # does not exist yet
        result = _save(root, "Review Pipeline")

        assert result.name == "review-pipeline"
        assert result.path == root.resolve() / "executables" / "review-pipeline.json"
        assert result.warnings == []
        stored = load_executable_doc(root, "review pipeline")
        assert stored == {**_good(), "id": "review-pipeline"}
        assert [p.name for p in (root / "executables").iterdir()] == [
            "review-pipeline.json"
        ]
        assert not (root / "fsms").exists()

    def test_the_id_is_the_library_name_and_never_the_documents_own(
        self, tmp_path: Path
    ) -> None:
        doc = _good(id="react")  # a model's id that would shadow a built-in
        before = json.dumps(doc, sort_keys=True)

        _save(tmp_path, "mine", doc)

        assert load_executable_doc(tmp_path, "mine")["id"] == "mine"
        assert (
            json.dumps(doc, sort_keys=True) == before
        )  # the caller's dict is untouched

    def test_a_saved_workflow_loads_in_a_directory_registry(
        self, tmp_path: Path
    ) -> None:
        import fsm_llm.workflows.executable  # noqa: F401  registers the kind

        _save(tmp_path, "pipeline")
        registry = ExecutableRegistry([tmp_path / "executables"])
        report = registry.reload()

        assert report.failed == {}
        assert registry.get("pipeline").id == "pipeline"

    def test_the_second_create_is_refused_and_keeps_the_first(
        self, tmp_path: Path
    ) -> None:
        _save(tmp_path, "x", _good(description="first"))
        with pytest.raises(LibraryError, match="an executable named x exists") as exc:
            _save(tmp_path, "x", _good(description="second"))

        assert _code(exc) == "exists"
        assert load_executable_doc(tmp_path, "x")["description"] == "first"

    def test_overwrite_replaces_and_leaves_no_temp_file(self, tmp_path: Path) -> None:
        _save(tmp_path, "x", _good(description="first"))
        _save(tmp_path, "x", _good(description="second"), overwrite=True)

        assert load_executable_doc(tmp_path, "x")["description"] == "second"
        assert [p.name for p in (tmp_path / "executables").iterdir()] == ["x.json"]

    def test_concurrent_creates_have_exactly_one_winner(self, tmp_path: Path) -> None:
        count, outcomes, causes = 8, [], []
        barrier = threading.Barrier(count)

        def attempt(i: int) -> None:
            barrier.wait()
            try:
                _save(tmp_path, "x", _good(description=str(i)))
                outcomes.append("ok")
            except LibraryError as exc:
                outcomes.append(exc.code)
                causes.append(f"{exc.code}: {exc!s} <- {exc.__cause__!r}")

        threads = [threading.Thread(target=attempt, args=(i,)) for i in range(count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert sorted(outcomes) == ["exists"] * (count - 1) + ["ok"], causes
        assert [p.name for p in (tmp_path / "executables").iterdir()] == ["x.json"]

    @posix_only("file modes are POSIX")
    def test_the_file_mode_follows_the_umask(self, tmp_path: Path) -> None:
        skip_if_root()
        old = os.umask(0o022)
        try:
            result = _save(tmp_path, "x")
        finally:
            os.umask(old)

        assert result.path.stat().st_mode & 0o777 == 0o644


class TestARefusedSaveWritesNothing:
    def _refused(
        self, tmp_path: Path, doc: Any, needle: str, **kw: Any
    ) -> LibraryError:
        with pytest.raises(LibraryError) as exc:
            _save(tmp_path, "x", doc, **kw)
        assert _code(exc) == "invalid"
        assert needle in str(exc.value), str(exc.value)
        assert not (tmp_path / "executables").exists()
        return exc.value

    def test_a_dangling_key_is_refused_with_the_line_to_repair(
        self, tmp_path: Path
    ) -> None:
        error = self._refused(
            tmp_path,
            _chain("executable_tool.one_answer"),
            "does not load: step 'second' reads",
        )

        assert any(
            "use 'executable_first_answer'" in m for m in error.details["errors"]
        )

    def test_an_executable_off_the_allow_list_is_refused(self, tmp_path: Path) -> None:
        self._refused(
            tmp_path, _good(), "not on the allow-list", allow={"executables": []}
        )

    def test_a_claim_of_a_trusted_lifecycle_is_refused(self, tmp_path: Path) -> None:
        self._refused(tmp_path, _good(lifecycle="trusted"), "only 'draft'")

    def test_an_fsm_body_that_writes_roles_is_refused_and_nothing_is_stored(
        self, tmp_path: Path
    ) -> None:
        """Roles per phase (plan 32019baf step 5): the save is origin `model`, so V7 refuses a
        `roles` table and a state `role` before the file exists."""
        fsm = _fsm(role="r")
        fsm["roles"] = {"r": {"persona": "a careful reviewer"}}
        doc = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "pipeline",
            "body": {"fsm": fsm},
        }

        error = self._refused(tmp_path, doc, "sets a roles table")

        assert any("names a role" in m for m in error.details["errors"])

    def test_a_step_type_off_the_closed_list_is_refused(self, tmp_path: Path) -> None:
        doc = _good()
        doc["body"]["steps"]["done"] = {
            "type": "LLMStep",
            "step_id": "done",
            "name": "done",
        }
        self._refused(tmp_path, doc, "not a step type a model may write")

    def test_a_document_that_is_no_object_is_refused(self, tmp_path: Path) -> None:
        self._refused(tmp_path, ["not", "an", "object"], "must be a JSON object")

    def test_an_unreadable_document_is_refused(self, tmp_path: Path) -> None:
        self._refused(tmp_path, {"kind": "workflow"}, "does not load")

    def test_a_document_that_is_not_json_is_refused(self, tmp_path: Path) -> None:
        doc = _good()
        doc["body"]["steps"]["done"]["note"] = {1, 2}  # V1 reads no step field; no JSON

        with pytest.raises(LibraryError) as exc:
            _save(tmp_path, "x", doc)
        assert _code(exc) in ("invalid",)
        assert not (tmp_path / "executables").exists()

    def test_the_errors_count_says_how_many_more(self, tmp_path: Path) -> None:
        doc = _chain("a_dead_key")
        doc["lifecycle"] = "trusted"

        error = self._refused(tmp_path, doc, "(and 1 more)")

        assert len(error.details["errors"]) == 2

    def test_a_warning_is_returned_and_never_refuses(self, tmp_path: Path) -> None:
        doc = _good()
        doc["requires"]["executables"].append("tool.three")  # claimed, used by no step
        allow = {"executables": ["tool.one", "tool.two", "tool.three"]}

        result = _save(tmp_path, "x", doc, allow=allow)

        assert any(
            "requires.executables names 'tool.three'" in w for w in result.warnings
        )
        assert (tmp_path / "executables" / "x.json").is_file()

    def test_the_stored_file_is_what_the_registry_would_have_refused_to_check(
        self, tmp_path: Path
    ) -> None:
        # a hand-placed file loads (operator origin: no allow-list) and the same text saved through
        # the library is refused: V7 can only run at save
        import fsm_llm.workflows.executable  # noqa: F401

        doc = {**_good(), "id": "hand"}
        (tmp_path / "executables").mkdir()
        (tmp_path / "executables" / "hand.json").write_text(json.dumps(doc), "utf-8")
        registry = ExecutableRegistry([tmp_path / "executables"])

        assert registry.reload().failed == {}
        assert registry.get("hand").id == "hand"
        with pytest.raises(LibraryError, match="not on the allow-list"):
            _save(tmp_path, "other", doc, allow={"executables": []})


class TestBuiltInIdsAreReserved:
    @pytest.mark.parametrize("name", ["react", "React", "REACT", " react "])
    def test_a_name_equal_to_a_built_in_in_any_case_is_refused(
        self, tmp_path: Path, name: str
    ) -> None:
        with pytest.raises(LibraryError, match="built-in") as exc:
            _save(tmp_path, name, reserved=_RESERVED)

        assert _code(exc) == "bad_name"
        assert not (tmp_path / "executables").exists()

    def test_the_reserved_ids_are_compared_in_any_case_too(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(LibraryError) as exc:
            _save(tmp_path, "debate", reserved=("Debate",))

        assert _code(exc) == "bad_name"

    def test_another_name_is_saved(self, tmp_path: Path) -> None:
        assert _save(tmp_path, "reacts", reserved=_RESERVED).name == "reacts"

    def test_no_reserved_ids_means_no_collision_check(self, tmp_path: Path) -> None:
        assert _save(tmp_path, "react").name == "react"


class TestConfinement:
    def test_path_is_under_root_executables(self, tmp_path: Path) -> None:
        assert (
            executable_path(tmp_path, "Pipe")
            == tmp_path.resolve() / "executables" / "pipe.json"
        )

    @pytest.mark.parametrize("name", ["../x", "a/b", "a.json", "", "x" * 65, "ä"])
    def test_a_bad_name_is_refused_and_nothing_is_created(
        self, tmp_path: Path, name: str
    ) -> None:
        with pytest.raises(LibraryError) as exc:
            _save(tmp_path, name)

        assert _code(exc) == "bad_name"
        assert list(tmp_path.iterdir()) == []

    def test_a_symlinked_executables_directory_is_refused(self, tmp_path: Path) -> None:
        root, outside = tmp_path / "root", tmp_path / "outside"
        root.mkdir()
        outside.mkdir()
        symlink_or_skip(root / "executables", outside, target_is_directory=True)
        for call in (
            lambda: _save(root, "x"),
            lambda: list_executables(root),
            lambda: load_executable_doc(root, "x"),
        ):
            with pytest.raises(LibraryError) as exc:
                call()
            assert _code(exc) == "unsafe_path"
        assert list(outside.iterdir()) == []

    def test_a_symlinked_file_is_refused_and_its_target_never_written(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "executables").mkdir()
        target = tmp_path / "secret.json"
        target.write_text("keep", encoding="utf-8")
        symlink_or_skip(tmp_path / "executables" / "x.json", target)
        for call in (
            lambda: load_executable_doc(tmp_path, "x"),
            lambda: _save(tmp_path, "x", overwrite=True),
            lambda: _save(tmp_path, "x"),
        ):
            with pytest.raises(LibraryError) as exc:
                call()
            assert _code(exc) == "unsafe_path"
        assert target.read_text(encoding="utf-8") == "keep"

    def test_a_check_failure_does_not_pass_through_a_symlink_either(
        self, tmp_path: Path
    ) -> None:
        # confinement is judged BEFORE the document: a symlinked directory is unsafe_path even for
        # a document the check would refuse
        outside = tmp_path / "outside"
        outside.mkdir()
        symlink_or_skip(tmp_path / "executables", outside, target_is_directory=True)

        with pytest.raises(LibraryError) as exc:
            _save(tmp_path, "x", _chain("nothing"))

        assert _code(exc) == "unsafe_path"


class TestLoadAndList:
    def test_a_missing_name_says_executable(self, tmp_path: Path) -> None:
        with pytest.raises(LibraryError, match="no executable named nope") as exc:
            load_executable_doc(tmp_path, "nope")

        assert _code(exc) == "not_found"

    def test_a_file_that_is_no_object_is_invalid(self, tmp_path: Path) -> None:
        (tmp_path / "executables").mkdir()
        (tmp_path / "executables" / "x.json").write_text("[1]", encoding="utf-8")

        with pytest.raises(LibraryError) as exc:
            load_executable_doc(tmp_path, "x")

        assert _code(exc) == "invalid"

    def test_an_empty_library_lists_nothing(self, tmp_path: Path) -> None:
        assert list_executables(tmp_path) == []
        assert list_executables(tmp_path / "missing") == []

    def test_list_is_sorted_and_a_broken_file_is_never_valid(
        self, tmp_path: Path
    ) -> None:
        _save(tmp_path, "zeta", _good(description="The last"))
        _save(tmp_path, "alpha", _good())
        folder = tmp_path / "executables"
        broken = {**_good(), "id": "broken"}
        broken["body"]["initial_step_id"] = "missing"
        (folder / "broken.json").write_text(json.dumps(broken), encoding="utf-8")
        (folder / "garbage.json").write_text("not json {", encoding="utf-8")
        (folder / "Not A Name.json").write_text("{}", encoding="utf-8")
        (folder / "dir.json").mkdir()
        (folder / "note.txt").write_text("x", encoding="utf-8")
        symlink_or_skip(folder / "link.json", folder / "alpha.json")

        rows = list_executables(tmp_path)

        assert [r["name"] for r in rows] == ["alpha", "broken", "garbage", "zeta"]
        by_name = {r["name"]: r for r in rows}
        assert [by_name[n]["valid"] for n in by_name] == [True, False, False, True]
        assert [by_name[n]["kind"] for n in by_name] == [
            "workflow",
            "workflow",
            "",
            "workflow",
        ]
        assert by_name["zeta"]["description"] == "The last"
        assert set(rows[0]) == {"name", "kind", "valid", "mtime", "description"}
        assert all(isinstance(r["mtime"], float) for r in rows)

    def test_a_hand_edited_file_with_a_dangling_key_is_listed_invalid(
        self, tmp_path: Path
    ) -> None:
        _save(tmp_path, "x")
        path = tmp_path / "executables" / "x.json"
        path.write_text(
            path.read_text("utf-8").replace("executable_first_answer", "gone"),
            encoding="utf-8",
        )

        (row,) = list_executables(tmp_path)

        assert row["valid"] is False and row["kind"] == "workflow"

    def test_a_description_is_capped_and_control_stripped(self, tmp_path: Path) -> None:
        _save(tmp_path, "x", _good(description="a\x1b[31m" + "b" * 500))

        (row,) = list_executables(tmp_path)

        assert len(row["description"]) <= 200 and "\x1b" not in row["description"]

    def test_the_list_marks_an_off_list_document_valid_as_the_registry_does(
        self, tmp_path: Path
    ) -> None:
        # a row is "loads as an operator document": V7 is a save-time gate, not a list-time one
        doc = {**_good(), "id": "hand"}
        (tmp_path / "executables").mkdir()
        (tmp_path / "executables" / "hand.json").write_text(json.dumps(doc), "utf-8")

        (row,) = list_executables(tmp_path)

        assert row["valid"] is True


class TestTheSharedHelpersStillSpeakForTheFsmLibrary:
    def test_the_fsm_library_messages_are_unchanged(self, tmp_path: Path) -> None:
        from fsm_llm.core.fsm_library import load_fsm, save_fsm
        from tests.test_fsm_llm.test_check_fsm import _clean

        save_fsm(tmp_path, "x", _clean())
        with pytest.raises(LibraryError, match="an FSM named x exists"):
            save_fsm(tmp_path, "x", _clean())
        with pytest.raises(LibraryError, match="no FSM named nope"):
            load_fsm(tmp_path, "nope")


class TestAPresetIsStoredWithItsBases:
    def test_an_agent_preset_round_trips_and_its_id_is_the_name(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.engine.executables.namespaces import namespace_resolver
        from tests.test_fsm_llm.test_check_executable import (
            TestAPresetNeedsItsBases as P,
        )

        result = save_executable(
            tmp_path,
            "complaint-helper",
            P._preset(),
            allow={"executables": ["summarize"]},
            bases=P._bases(),
            resolver=namespace_resolver(),
            reserved=_RESERVED,
        )

        assert result.name == "complaint-helper"  # the base's own warnings come back
        stored = load_executable_doc(tmp_path, "complaint-helper")
        assert stored["id"] == "complaint-helper" and stored["body"] == {
            "extends": "summarize"
        }
        (row,) = list_executables(
            tmp_path, bases=P._bases(), resolver=namespace_resolver()
        )
        assert (row["kind"], row["valid"]) == ("pattern", True)

    def test_a_preset_saved_without_bases_is_refused(self, tmp_path: Path) -> None:
        from tests.test_fsm_llm.test_check_executable import (
            TestAPresetNeedsItsBases as P,
        )

        with pytest.raises(LibraryError) as exc:
            save_executable(
                tmp_path, "helper", P._preset(), allow={"executables": ["summarize"]}
            )

        assert _code(exc) == "invalid" and not (tmp_path / "executables").exists()


class TestTheMonitorRegistryRules:
    """Plan 276ef57a step 16.1 (D-058): ``executables_path``, a lazy registry directory and
    ``ExecutableRegistry.source_of``, the three small pieces the monitor composes its registry from."""

    @staticmethod
    def _doc(ident: str) -> dict[str, Any]:
        from tests.test_fsm_llm.test_check_executable import (
            TestAPresetNeedsItsBases as P,
        )

        return {**P._preset(), "id": ident}

    def test_executables_path_is_the_confined_directory_whether_or_not_it_exists(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.core.executable_library import executables_dir, executables_path

        root = tmp_path / "lib"
        assert executables_path(root) == (root / "executables").resolve()
        assert not root.exists() and executables_dir(root) is None
        (root / "executables").mkdir(parents=True)
        assert executables_dir(root) == executables_path(root)

    def test_a_symlinked_executables_path_is_unsafe(self, tmp_path: Path) -> None:
        from fsm_llm.core.executable_library import executables_path

        outside = tmp_path / "outside"
        outside.mkdir()
        (tmp_path / "lib").mkdir()
        symlink_or_skip(
            tmp_path / "lib" / "executables", outside, target_is_directory=True
        )
        with pytest.raises(LibraryError) as exc:
            executables_path(tmp_path / "lib")
        assert exc.value.code == "unsafe_path"

    def test_a_lazy_directory_contributes_nothing_until_it_exists(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.core.executable_library import executables_path
        from fsm_llm.engine.executables.directory import load_directory_registry

        lib = tmp_path / "lib"
        registry = load_directory_registry(
            [], [], prog="t", lazy=[executables_path(lib)]
        )
        assert registry.list() == []
        (lib / "executables").mkdir(parents=True)
        (lib / "executables" / "x.json").write_text(
            json.dumps(_good(id="x")), encoding="utf-8"
        )
        assert registry.reload().failed == {}
        assert [e.id for e in registry.list()] == ["x"]

    def test_a_directory_that_is_not_lazy_must_exist(self, tmp_path: Path) -> None:
        from fsm_llm.engine.executables.directory import load_directory_registry

        with pytest.raises(FileNotFoundError):
            load_directory_registry([tmp_path / "none"], [], prog="t")

    def test_the_directory_comes_before_the_lazy_one_on_a_shared_id(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.engine.executables.directory import load_directory_registry

        first, lazy = tmp_path / "first", tmp_path / "lazy"
        for folder, text in ((first, "from first"), (lazy, "from lazy")):
            folder.mkdir()
            (folder / "x.json").write_text(
                json.dumps(_good(id="x", description=text)), encoding="utf-8"
            )
        registry = load_directory_registry([first], [], prog="t", lazy=[lazy])
        assert registry.source_of("x") == str(first.resolve() / "x.json")

    def test_source_of_names_the_file_and_is_none_for_a_registered_entry(
        self, tmp_path: Path
    ) -> None:
        from fsm_llm.agents.meta_builders.executables import default_registry
        from fsm_llm.engine.executables.directory import load_directory_registry

        folder = tmp_path / "own"
        folder.mkdir()
        (folder / "mine.json").write_text(
            json.dumps(_good(id="mine")), encoding="utf-8"
        )
        registry = load_directory_registry(
            [folder], default_registry().list(), prog="t"
        )
        assert registry.source_of("mine") == str(folder.resolve() / "mine.json")
        assert registry.source_of("react") is None
        assert registry.source_of("no-such-id") is None
