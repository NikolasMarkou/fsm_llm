"""The FSM library (``core/fsm_library.py``) and ``fsm-llm --library``: names, confinement,
the create-only atomic save, validation split, listing, and the CLI list and run.

Plan 276ef57a step 4 (D-015). Nothing here touches a network: the CLI run uses a scripted
``LLMInterface`` double through a replaced ``API`` of the runner.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from typing import Any

import pytest

from fsm_llm import runner
from fsm_llm.__main__ import main_cli
from fsm_llm.core.fsm_library import (
    LIBRARY_CODES,
    LibraryError,
    fsm_path,
    list_fsms,
    load_fsm,
    safe_name,
    save_fsm,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.testing import ScriptedLLM
from tests.conftest import posix_only, skip_if_root, symlink_or_skip
from tests.test_fsm_llm.test_check_fsm import (
    _COLOR_IS_RED,
    _clean,
    _edge,
    _fsm,
    _state,
)


def _code(exc: pytest.ExceptionInfo[LibraryError]) -> str:
    return exc.value.code


def _single(description: str = "A bot") -> dict[str, Any]:
    return _fsm(_state("start", reply="Say hello"), description=description)


def _flow_error_fsm() -> dict[str, Any]:
    """Loads and passes the validator; the flow analysis calls its gate an error."""
    return _fsm(
        _state("ask", edges=[_edge("done", "size", logic=_COLOR_IS_RED)]),
        _state("done"),
    )


class TestSafeName:
    def test_ordinary_names_are_normalised(self, subtests):
        for given, kept in [
            ("pizza", "pizza"),
            ("Pizza Bot", "pizza-bot"),
            ("  My   FSM\t2 ", "my-fsm-2"),
            ("a_b-c", "a_b-c"),
            ("9lives", "9lives"),
            ("a" * 64, "a" * 64),
        ]:
            with subtests.test(given=given, kept=kept):
                assert safe_name(given) == kept

    @pytest.mark.parametrize(
        "given",
        [
            "",
            "   ",
            "../x",
            "..",
            "a/b",
            "a\\b",
            "/etc/passwd",
            "C:\\x",
            "x\0y",
            "a" * 65,
            ".hidden",
            "-x",
            "_x",
            "x.json",
            "naïve",
            "pizza!",
            5,
            None,
        ],
    )
    def test_a_hostile_or_odd_name_is_refused_not_rewritten(self, given):
        with pytest.raises(LibraryError) as exc:
            safe_name(given)
        assert _code(exc) == "bad_name"

    def test_error_codes_are_a_closed_set_and_a_subclass_of_both_bases(self):
        from fsm_llm.core.definitions import FSMError

        assert set(LIBRARY_CODES) == {
            "bad_name",
            "exists",
            "not_found",
            "invalid",
            "io",
            "unsafe_path",
        }
        err = LibraryError("x", code="exists")
        assert isinstance(err, FSMError) and isinstance(err, ValueError)
        with pytest.raises(ValueError):
            LibraryError("x", code="other")


class TestConfinement:
    def test_path_is_under_root_fsms(self, tmp_path):
        assert fsm_path(tmp_path, "Pizza") == tmp_path.resolve() / "fsms" / "pizza.json"

    def test_a_symlinked_fsms_directory_outside_the_root_is_refused(self, tmp_path):
        root, outside = tmp_path / "root", tmp_path / "outside"
        root.mkdir()
        outside.mkdir()
        symlink_or_skip(root / "fsms", outside, target_is_directory=True)
        for call in (
            lambda: save_fsm(root, "x", _single()),
            lambda: list_fsms(root),
            lambda: load_fsm(root, "x"),
        ):
            with pytest.raises(LibraryError) as exc:
                call()
            assert _code(exc) == "unsafe_path"
        assert list(outside.iterdir()) == []

    def test_a_symlinked_fsms_directory_inside_the_root_is_refused_too(self, tmp_path):
        (tmp_path / "real").mkdir()
        symlink_or_skip(tmp_path / "fsms", tmp_path / "real", target_is_directory=True)
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "x", _single())
        assert _code(exc) == "unsafe_path"
        assert list((tmp_path / "real").iterdir()) == []

    def test_a_symlinked_file_is_refused_and_its_target_never_written(self, tmp_path):
        (tmp_path / "fsms").mkdir()
        target = tmp_path / "secret.json"
        target.write_text("keep", encoding="utf-8")
        symlink_or_skip(tmp_path / "fsms" / "x.json", target)
        for call in (
            lambda: load_fsm(tmp_path, "x"),
            lambda: save_fsm(tmp_path, "x", _single(), overwrite=True),
            lambda: save_fsm(tmp_path, "x", _single()),
        ):
            with pytest.raises(LibraryError) as exc:
                call()
            assert _code(exc) == "unsafe_path"
        assert target.read_text(encoding="utf-8") == "keep"

    def test_a_dangling_symlink_blocks_a_create(self, tmp_path):
        (tmp_path / "fsms").mkdir()
        symlink_or_skip(tmp_path / "fsms" / "x.json", tmp_path / "nowhere.json")
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "x", _single())
        assert _code(exc) == "unsafe_path"
        assert not (tmp_path / "nowhere.json").exists()


class TestSave:
    def test_a_save_creates_fsms_and_round_trips(self, tmp_path):
        root = tmp_path / "lib"  # does not exist yet
        result = save_fsm(root, "Pizza Bot", _clean())
        assert result.name == "pizza-bot"
        assert result.path == root.resolve() / "fsms" / "pizza-bot.json"
        assert result.warnings == []
        assert load_fsm(root, "pizza bot") == _clean()
        assert [p.name for p in (root / "fsms").iterdir()] == ["pizza-bot.json"]

    def test_the_second_create_is_refused_and_keeps_the_first(self, tmp_path):
        save_fsm(tmp_path, "x", _single("first"))
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "x", _single("second"))
        assert _code(exc) == "exists"
        assert load_fsm(tmp_path, "x")["description"] == "first"

    def test_overwrite_replaces_and_leaves_no_temp_file(self, tmp_path):
        save_fsm(tmp_path, "x", _single("first"))
        save_fsm(tmp_path, "x", _single("second"), overwrite=True)
        assert load_fsm(tmp_path, "x")["description"] == "second"
        assert [p.name for p in (tmp_path / "fsms").iterdir()] == ["x.json"]

    def test_a_failed_create_leaves_no_temp_file(self, tmp_path):
        save_fsm(tmp_path, "x", _single())
        with pytest.raises(LibraryError):
            save_fsm(tmp_path, "x", _single())
        assert [p.name for p in (tmp_path / "fsms").iterdir()] == ["x.json"]

    def test_concurrent_creates_have_exactly_one_winner(self, tmp_path):
        count = 8
        barrier = threading.Barrier(count)
        outcomes: list[str] = []
        causes: list[str] = []

        def attempt(i: int) -> None:
            barrier.wait()
            try:
                save_fsm(tmp_path, "race", _single(f"writer-{i}"))
                outcomes.append("won")
            except LibraryError as exc:
                outcomes.append(exc.code)
                causes.append(f"{exc.code}: {exc!s} <- {exc.__cause__!r}")

        threads = [threading.Thread(target=attempt, args=(i,)) for i in range(count)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sorted(outcomes) == ["exists"] * (count - 1) + ["won"], causes
        assert [p.name for p in (tmp_path / "fsms").iterdir()] == ["race.json"]
        assert load_fsm(tmp_path, "race")["description"].startswith("writer-")

    @pytest.mark.parametrize(
        "data",
        [
            "text",
            [],
            {"name": "x"},
            {**_clean(), "initial_state": "missing"},
        ],
    )
    def test_a_definition_the_loader_refuses_is_not_written(self, tmp_path, data):
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "bad", data)
        assert _code(exc) == "invalid"
        assert not (tmp_path / "fsms" / "bad.json").exists()

    def test_a_validator_error_is_refused_and_not_written(self, tmp_path):
        broken = _clean()
        broken["states"]["ask"]["id"] = "other"  # the id must equal its key
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "bad", broken)
        assert _code(exc) == "invalid"
        assert "other" in str(exc.value)
        assert list(tmp_path.glob("fsms/*")) == []

    def test_a_non_json_value_is_refused(self, tmp_path):
        data = _clean()
        data["metadata"] = {"x": object()}
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "bad", data)
        assert _code(exc) == "invalid"
        assert list(tmp_path.glob("fsms/*")) == []

    def test_the_refusal_texts(self, tmp_path):
        broken = _clean()
        broken["states"]["ask"]["id"] = "other"
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "bad", broken)
        errors = exc.value.details["errors"]
        more = f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""
        assert str(exc.value) == f"the FSM does not load: {errors[0]}{more}"
        data = {**_clean(), "metadata": {"x": {1}}}
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "bad", data)
        cause = exc.value.__cause__
        assert isinstance(cause, TypeError)
        assert str(exc.value) == f"the FSM is not JSON: {cause}"

    def test_a_flow_error_saves_with_a_warning_not_a_refusal(self, tmp_path):
        from fsm_llm.core.verify.check import check_fsm

        data = _flow_error_fsm()
        report = check_fsm(data)
        assert not report.is_valid and report.load_errors == []
        result = save_fsm(tmp_path, "flow", data)
        assert result.warnings and result.warnings[0] in report.errors
        assert load_fsm(tmp_path, "flow") == data

    def test_inputs_reach_the_check_so_a_host_key_is_not_an_undeclared_read(
        self, tmp_path
    ):
        data = _flow_error_fsm()
        assert save_fsm(tmp_path, "bare", data).warnings
        assert save_fsm(tmp_path, "fed", data, inputs=("color",)).warnings == []

    def test_a_hollow_fsm_saves_with_its_warnings(self, tmp_path):
        data = _fsm(_state("ask", keys=("k",), edges=[_edge("done")]), _state("done"))
        result = save_fsm(tmp_path, "hollow", data)
        assert any("required_context_keys" in w for w in result.warnings)

    def test_a_bad_name_writes_nothing(self, tmp_path):
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "../x", _single())
        assert _code(exc) == "bad_name"
        assert list(tmp_path.iterdir()) == []

    @posix_only("file modes are POSIX")
    @pytest.mark.parametrize(("umask", "mode"), [(0o022, 0o644), (0o002, 0o664)])
    def test_the_file_mode_follows_the_umask(self, tmp_path, umask, mode):
        skip_if_root()
        old = os.umask(umask)
        try:
            result = save_fsm(tmp_path, "x", _single())
        finally:
            os.umask(old)
        assert result.path.stat().st_mode & 0o777 == mode


class TestLoadAndList:
    def test_a_missing_name_is_not_found(self, tmp_path):
        with pytest.raises(LibraryError) as exc:
            load_fsm(tmp_path, "nope")
        assert _code(exc) == "not_found"

    def test_a_file_that_is_no_object_is_invalid(self, tmp_path):
        (tmp_path / "fsms").mkdir()
        (tmp_path / "fsms" / "x.json").write_text("[1]", encoding="utf-8")
        with pytest.raises(LibraryError) as exc:
            load_fsm(tmp_path, "x")
        assert _code(exc) == "invalid"

    def test_a_file_over_the_cap_says_it_is_too_large_not_that_it_is_no_object(
        self, tmp_path
    ):
        from fsm_llm.core import fsm_library

        (tmp_path / "fsms").mkdir()
        big = tmp_path / "fsms" / "huge.json"
        big.write_text('{"pad": "' + "x" * fsm_library.MAX_FSM_BYTES + '"}', "utf-8")
        with pytest.raises(LibraryError, match="larger than 2 MB") as exc:
            load_fsm(tmp_path, "huge")
        assert _code(exc) == "invalid" and "not a JSON object" not in str(exc.value)
        (row,) = list_fsms(tmp_path)  # still listed, still marked broken
        assert (row["name"], row["valid"], row["states"]) == ("huge", False, 0)

    def test_an_empty_library_lists_nothing(self, tmp_path):
        assert list_fsms(tmp_path) == []
        assert list_fsms(tmp_path / "missing") == []

    def test_list_is_sorted_and_marks_a_broken_file_invalid(self, tmp_path):
        save_fsm(tmp_path, "zeta", _single("The last"))
        save_fsm(tmp_path, "alpha", _clean())
        folder = tmp_path / "fsms"
        broken = _clean()
        broken["initial_state"] = "missing"
        (folder / "broken.json").write_text(json.dumps(broken), encoding="utf-8")
        (folder / "garbage.json").write_text("not json {", encoding="utf-8")
        (folder / "Not A Name.json").write_text("{}", encoding="utf-8")
        (folder / "dir.json").mkdir()
        (folder / "note.txt").write_text("x", encoding="utf-8")
        symlink_or_skip(folder / "link.json", folder / "alpha.json")
        rows = list_fsms(tmp_path)
        assert [r["name"] for r in rows] == ["alpha", "broken", "garbage", "zeta"]
        by_name = {r["name"]: r for r in rows}
        assert [
            by_name[n]["valid"] for n in ("alpha", "broken", "garbage", "zeta")
        ] == [
            True,
            False,
            False,
            True,
        ]
        assert by_name["alpha"]["states"] == 2
        assert by_name["garbage"]["states"] == 0
        assert by_name["zeta"]["description"] == "The last"
        assert all(
            set(r) == {"name", "states", "valid", "mtime", "description"} for r in rows
        )
        assert all(isinstance(r["mtime"], float) for r in rows)

    def test_a_flow_error_fsm_is_listed_valid(self, tmp_path):
        save_fsm(tmp_path, "flow", _flow_error_fsm())
        assert list_fsms(tmp_path)[0]["valid"] is True

    def test_a_long_description_is_capped_and_one_line(self, tmp_path):
        save_fsm(tmp_path, "x", _single("line one\nline two " + "z" * 500))
        description = list_fsms(tmp_path)[0]["description"]
        assert len(description) <= 200 and "\n" not in description


class TestCli:
    @pytest.fixture(autouse=True)
    def _isolated(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)  # the REPL writes logs/ in the working directory
        monkeypatch.setenv("LLM_MODEL", "scripted")
        self.lib = tmp_path / "lib"

    def _run(self, monkeypatch, *argv: str) -> int:
        monkeypatch.setattr(sys, "argv", ["fsm-llm", *argv])
        return main_cli()

    def test_list_prints_one_json_array_and_nothing_else(self, monkeypatch, capsys):
        save_fsm(self.lib, "b-bot", _single())
        save_fsm(self.lib, "a-bot", _clean())
        assert self._run(monkeypatch, "--library", str(self.lib), "--list") == 0
        out, err = capsys.readouterr()
        rows = json.loads(out)
        assert [r["name"] for r in rows] == ["a-bot", "b-bot"]
        assert err == ""

    def test_list_of_an_empty_library_is_an_empty_array(self, monkeypatch, capsys):
        assert self._run(monkeypatch, "--library", str(self.lib), "--list") == 0
        assert json.loads(capsys.readouterr().out) == []

    @pytest.mark.parametrize("flag", [["--list"], ["--name", "x"]])
    def test_list_or_name_without_library_is_one_line_exit_1(
        self, monkeypatch, capsys, flag
    ):
        assert self._run(monkeypatch, *flag) == 1
        out, err = capsys.readouterr()
        assert out == "" and len(err.strip().splitlines()) == 1
        assert err.startswith("Error:") and "--library" in err

    def test_a_wrong_name_is_one_line_exit_1(self, monkeypatch, capsys):
        assert self._run(monkeypatch, "--library", str(self.lib), "--name", "nope") == 1
        out, err = capsys.readouterr()
        assert out == "" and len(err.strip().splitlines()) == 1
        assert "nope" in err and "Traceback" not in err

    def test_a_hostile_name_is_one_line_exit_1(self, monkeypatch, capsys):
        assert self._run(monkeypatch, "--library", str(self.lib), "--name", "../x") == 1
        assert len(capsys.readouterr().err.strip().splitlines()) == 1

    @pytest.mark.parametrize("text", ["[1]", "not json", '{"name": "x"}'])
    def test_a_wrong_shaped_file_is_one_line_exit_1(self, monkeypatch, capsys, text):
        (self.lib / "fsms").mkdir(parents=True)
        (self.lib / "fsms" / "bad.json").write_text(text, encoding="utf-8")
        assert self._run(monkeypatch, "--library", str(self.lib), "--name", "bad") == 1
        out, err = capsys.readouterr()
        assert out == "" and len(err.strip().splitlines()) == 1
        assert err.startswith("Error:") and "Traceback" not in err

    def test_a_file_over_the_cap_is_one_line_that_says_so(self, monkeypatch, capsys):
        (self.lib / "fsms").mkdir(parents=True)
        pad = "x" * (2 * 2**20)
        (self.lib / "fsms" / "huge.json").write_text(f'{{"p": "{pad}"}}', "utf-8")
        assert self._run(monkeypatch, "--library", str(self.lib), "--name", "huge") == 1
        err = capsys.readouterr().err
        assert len(err.strip().splitlines()) == 1 and "larger than 2 MB" in err

    @pytest.mark.parametrize(
        "argv",
        [
            ["--library", "L", "--name", "x", "--fsm", "f.json"],
            ["--library", "L", "--list", "--fsm", "f.json"],
            ["--library", "L", "--list", "--name", "x"],
            ["--library", "L"],
        ],
    )
    def test_a_senseless_combination_is_a_usage_error(self, monkeypatch, capsys, argv):
        with pytest.raises(SystemExit) as exc:
            self._run(monkeypatch, *argv)
        assert exc.value.code == 2

    def test_name_runs_the_repl_on_the_library_file(self, monkeypatch, capsys):
        saved = save_fsm(self.lib, "Hello Bot", _single())
        llm = ScriptedLLM(default_response="Hello from the library")
        seen: list[str] = []

        class _ScriptedApi:
            @staticmethod
            def from_file(path, *, model, temperature, max_tokens, **rest):
                seen.append(str(path))
                return API.from_file(path, llm_interface=llm, **rest)

        monkeypatch.setattr(runner, "API", _ScriptedApi)
        assert (
            self._run(monkeypatch, "--library", str(self.lib), "--name", "HELLO bot")
            == 0
        )
        out = capsys.readouterr().out
        assert "System: Hello from the library" in out
        assert seen == [str(saved.path)]

    def test_name_with_validate_mode_uses_the_library_file(self, monkeypatch, capsys):
        save_fsm(self.lib, "ok", _clean())
        code = self._run(
            monkeypatch,
            "--library",
            str(self.lib),
            "--name",
            "ok",
            "--mode",
            "validate",
        )
        assert code == 0
        assert "Bot" in capsys.readouterr().out


class TestAResolveRefusedForAMoment:
    """Windows refuses to resolve a name while another thread creates that file (a sharing
    violation): it is not a link, so the library waits and asks again, and a refusal that
    never lifts is an I/O failure, not an unsafe path."""

    def test_a_passing_refusal_is_waited_out(self, tmp_path, monkeypatch):
        import fsm_llm.core.fsm_library as lib

        real = lib.resolve_within
        calls = {"n": 0}

        def flaky(root, rel):
            calls["n"] += 1
            if calls["n"] <= 3:
                raise PermissionError("sharing violation")
            return real(root, rel)

        monkeypatch.setattr(lib, "resolve_within", flaky)
        monkeypatch.setattr(lib, "_RESOLVE_PAUSE_SECONDS", 0)
        save_fsm(tmp_path, "waited", _single())
        assert calls["n"] >= 4
        assert (tmp_path / "fsms" / "waited.json").is_file()

    def test_a_refusal_that_never_lifts_is_an_io_failure(self, tmp_path, monkeypatch):
        import fsm_llm.core.fsm_library as lib

        def always(root, rel):
            raise PermissionError("denied")

        monkeypatch.setattr(lib, "resolve_within", always)
        monkeypatch.setattr(lib, "_RESOLVE_PAUSE_SECONDS", 0)
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "never", _single())
        assert _code(exc) == "io"

    def test_another_os_error_is_still_an_unsafe_path(self, tmp_path, monkeypatch):
        import fsm_llm.core.fsm_library as lib

        def loop(root, rel):
            raise OSError("symlink loop")

        monkeypatch.setattr(lib, "resolve_within", loop)
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "looped", _single())
        assert _code(exc) == "unsafe_path"

    def test_a_passing_mismatch_is_waited_out(self, tmp_path, monkeypatch):
        """Windows only (plan d8354ea3 B2.3): the retry of a mismatch is gated on win32, so the
        platform is patched; the Windows behaviour is proven only by the CI legs."""
        import fsm_llm.core.fsm_library as lib

        monkeypatch.setattr(sys, "platform", "win32")
        real = lib.resolve_within
        calls = {"n": 0}

        def odd(root, rel):
            calls["n"] += 1
            if calls["n"] <= 3:
                return None if calls["n"] == 1 else root / "elsewhere.json"
            return real(root, rel)

        monkeypatch.setattr(lib, "resolve_within", odd)
        monkeypatch.setattr(lib, "_RESOLVE_PAUSE_SECONDS", 0)
        save_fsm(tmp_path, "settled", _single())
        assert calls["n"] >= 4
        assert (tmp_path / "fsms" / "settled.json").is_file()

    def test_a_mismatch_that_never_lifts_is_still_an_unsafe_path(
        self, tmp_path, monkeypatch
    ):
        import fsm_llm.core.fsm_library as lib

        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(lib, "resolve_within", lambda root, rel: None)
        monkeypatch.setattr(lib, "_RESOLVE_PAUSE_SECONDS", 0)
        with pytest.raises(LibraryError) as exc:
            save_fsm(tmp_path, "stuck", _single())
        assert _code(exc) == "unsafe_path"

    @posix_only("the no-retry branch is the POSIX one")
    def test_on_posix_a_symlinked_folder_fails_at_once_with_no_sleep(
        self, tmp_path, monkeypatch
    ):
        """A mismatch on POSIX is a link, not a transient: no 19 sleeps of 25 ms (plan d8354ea3
        B2.3). The sleeps are counted through the module's own binding."""
        import fsm_llm.core.fsm_library as lib

        sleeps: list[float] = []
        monkeypatch.setattr(lib.time, "sleep", sleeps.append)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        root = tmp_path / "root"
        root.mkdir()
        symlink_or_skip(root / "fsms", elsewhere)
        with pytest.raises(LibraryError) as exc:
            save_fsm(root, "linked", _single())
        assert _code(exc) == "unsafe_path"
        assert sleeps == []
        assert list(elsewhere.iterdir()) == []
