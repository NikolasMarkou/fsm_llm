"""Tests for ``fsm-llm-okf`` (``fsm_llm_okf.cli``): commands, exit codes, wiring."""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

import fsm_llm_okf as okf_module
import fsm_llm_okf.cli as okf_cli
import fsm_llm_okf.loader as loader_module
from fsm_llm_okf.cli import main
from fsm_llm_okf.constants import (
    OKF_LIST_MAX_ITEMS,
)
from tests.conftest import write_if_creatable
from tests.test_fsm_llm.test_okf import (
    _FakeClock,
    _use_clock,
)

_REPO = Path(__file__).resolve().parents[2]
_ESC = "\x1b"


def _write(root: Path, files: dict[str, str]) -> Path:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return root


def _doc(type_: str = "Note", body: str = "text\n", **keys: str) -> str:
    front = "".join(f"{k}: {v}\n" for k, v in keys.items())
    return f"---\ntype: {type_}\n{front}---\n{body}"


def _run(capsys: pytest.CaptureFixture[str], *argv: str | Path) -> tuple[int, str, str]:
    code = main([str(a) for a in argv])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


@pytest.fixture
def clean_bundle(tmp_path: Path) -> Path:
    return _write(
        tmp_path / "kb",
        {
            "orders.md": _doc("Dataset", "Orders live here.\n", title="Orders"),
            "guides/setup.md": _doc("Guide", "Install it.\n", title="Setup"),
        },
    )


# --------------------------------------------------------------
# validate
# --------------------------------------------------------------


class TestValidate:
    def test_an_error_issue_exits_1_and_is_printed_as_four_fields(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root = _write(tmp_path / "kb", {"bad.md": "no frontmatter at all\n"})

        code, out, _ = _run(capsys, "validate", root)

        assert code == 1
        line = out.splitlines()[0]
        severity, issue_code, where, message = line.split(" ", 3)
        assert severity == "error"
        assert issue_code and where and message

    def test_strict_does_not_fail_on_info_only(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root = _write(
            tmp_path / "kb", {"a.md": _doc(body="[gone](/missing.md)\n", title="A")}
        )

        code, out, _ = _run(capsys, "validate", root, "--strict")

        assert out.startswith("info ")
        assert code == 0

    def test_hostile_text_in_issues_is_stripped(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root = _write(
            tmp_path / "kb",
            {"y\u202e.md": "x", "ok.md": _doc(title="fine")},  # a legal name everywhere
        )
        # NTFS cannot hold an ESC in a name: written only where the file system takes it
        write_if_creatable(root / f"x{_ESC}[31m.md")

        _, out, err = _run(capsys, "validate", root)

        assert "id-unsafe" in out  # the hostile names are reported ...
        assert _ESC not in out + err and "\u202e" not in out + err  # ... stripped

    def test_a_missing_root_is_exit_1_with_one_stderr_line_no_traceback(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, out, err = _run(capsys, "validate", tmp_path / "nope")

        assert code == 1
        assert out == ""
        assert err.startswith("fsm-llm-okf: error: ")
        assert len(err.strip().splitlines()) == 1
        assert "Traceback" not in err


# --------------------------------------------------------------
# list and search
# --------------------------------------------------------------


class TestList:
    def test_a_missing_root_is_exit_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, _, err = _run(capsys, "list", tmp_path / "nope")

        assert code == 1
        assert "Traceback" not in err


class TestSearch:
    def test_limit_is_clamped_to_one_and_to_the_list_cap(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        total = OKF_LIST_MAX_ITEMS + 5
        root = _write(
            tmp_path / "kb",
            {f"c{i:03d}.md": _doc(title="shared word") for i in range(total)},
        )

        _, one, _ = _run(capsys, "search", root, "shared", "--limit", "0")
        _, many, _ = _run(capsys, "search", root, "shared", "--limit", "9999")

        assert len(one.splitlines()) == 1
        assert len(many.splitlines()) == OKF_LIST_MAX_ITEMS

    def test_a_missing_root_is_exit_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert _run(capsys, "search", tmp_path / "nope", "x")[0] == 1


# --------------------------------------------------------------
# show
# --------------------------------------------------------------


class TestShow:
    def test_unknown_id_is_exit_1_with_at_most_five_close_matches(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        root = _write(
            tmp_path / "kb", {f"orders{i}.md": _doc(title=f"O{i}") for i in range(8)}
        )

        code, out, err = _run(capsys, "show", root, "orders")

        assert code == 1
        assert out == ""
        lines = err.splitlines()
        assert "no concept with id 'orders'" in lines[0]
        suggestions = lines[1].removeprefix("did you mean: ").split(", ")
        assert lines[1].startswith("did you mean: ")
        assert 1 <= len(suggestions) <= 5

    def test_unknown_id_without_close_match_prints_one_line(
        self, clean_bundle: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, _, err = _run(capsys, "show", clean_bundle, "zzzzqqqq")

        assert code == 1
        assert len(err.strip().splitlines()) == 1

    def test_a_hostile_id_argument_is_not_echoed_raw(
        self, clean_bundle: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, out, err = _run(capsys, "show", clean_bundle, f"a{_ESC}[31m" + "x" * 5000)

        assert code == 1
        assert _ESC not in out + err
        assert len(err) < 3000


# --------------------------------------------------------------
# export
# --------------------------------------------------------------


def _store(path: Path, entries: list[Any]) -> Path:
    path.write_text(
        json.dumps(
            {
                "embedding_model": "m",
                "counter": len(entries),
                "max_entries": 100,
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )
    return path


_ENTRIES: list[Any] = [
    {
        "id": "mem_1",
        "text": "The sky is blue.\nSecond line.",
        "metadata": {"tags": ["sky"], "api_key": "sk-secret-value-123456"},
        "embedding": [0.1, 0.2],
    },
    {"id": "mem_2", "text": "Water is wet.", "metadata": {}, "embedding": None},
]


def _files(root: Path) -> dict[str, bytes]:
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


class TestExport:
    def test_missing_file_is_exit_1(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        code, _, err = _run(capsys, "export", tmp_path / "nope.json", tmp_path / "out")

        assert code == 1
        assert "cannot read memory file" in err

    def test_an_oversize_file_is_refused_without_reading_it_all(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(okf_cli, "_MAX_STORE_BYTES", 50)
        store = _store(tmp_path / "store.json", _ENTRIES)

        code, _, err = _run(capsys, "export", store, tmp_path / "out")

        assert code == 1
        assert "larger than 50 bytes" in err

    def test_no_usable_entry_writes_nothing_and_fails(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        store = _store(tmp_path / "store.json", [{"id": "a", "text": "  "}])

        code, _, err = _run(capsys, "export", store, tmp_path / "out")

        assert code == 1
        assert "warning entry-skipped" in err
        assert "no exportable entries" in err
        assert not (tmp_path / "out").exists()


# --------------------------------------------------------------
# Usage errors, Ctrl-C, entry points
# --------------------------------------------------------------


class TestUsageAndExit:
    @pytest.mark.parametrize(
        "argv",
        [
            [],
            ["bogus"],
            ["validate"],
            ["show", "only-one-arg"],
            ["list", "x", "--nope"],
            ["search", "x", "q", "--limit", "many"],
            ["show", "x", "a", "--offset", "1.5"],
        ],
    )
    def test_usage_errors_exit_2(self, argv: list[str]) -> None:
        with pytest.raises(SystemExit) as info:
            main(argv)

        assert info.value.code == 2

    def test_help_exits_0(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as info:
            main(["--help"])

        assert info.value.code == 0
        assert "validate" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("command", "extra"),
        [
            ("_cmd_validate", ["validate", "p"]),
            ("_cmd_list", ["list", "p"]),
            ("_cmd_show", ["show", "p", "i"]),
            ("_cmd_search", ["search", "p", "q"]),
            ("_cmd_export", ["export", "m", "o"]),
        ],
    )
    def test_ctrl_c_exits_130_for_every_command(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        command: str,
        extra: list[str],
    ) -> None:
        def boom(args: Any) -> int:
            raise KeyboardInterrupt

        monkeypatch.setattr(okf_cli, command, boom)

        code, out, err = _run(capsys, *extra)

        assert code == 130
        assert out == ""
        assert "interrupted" in err

    def test_main_cli_exits_with_the_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sys, "argv", [okf_cli._PROG, "validate", "/no/such/dir"])

        with pytest.raises(SystemExit) as info:
            okf_cli.main_cli()

        assert info.value.code == 1

    def test_python_dash_m_runs_the_tool(self, clean_bundle: Path) -> None:
        result = subprocess.run(
            [sys.executable, "-I", "-m", "fsm_llm_okf.cli", "list", str(clean_bundle)],
            capture_output=True,
            text=True,
            timeout=60,
            cwd=_REPO,
        )

        assert result.returncode == 0, result.stderr
        assert "orders\tDataset\tOrders" in result.stdout


# --------------------------------------------------------------
# Packaging wiring and layering
# --------------------------------------------------------------


def _pyproject() -> dict[str, Any]:
    with open(_REPO / "packages/llm-fsm-okf/pyproject.toml", "rb") as handle:
        return tomllib.load(handle)


class TestWiring:
    def test_the_console_script_is_declared_and_its_target_imports(self) -> None:
        scripts = _pyproject()["project"]["scripts"]

        assert scripts["fsm-llm-okf"] == "fsm_llm_okf.cli:main_cli"
        module, attr = scripts["fsm-llm-okf"].split(":")
        assert callable(getattr(importlib.import_module(module), attr))


class TestSharedHelpersAndIssueCap:
    """Step 7.1: the CLI uses the core helpers and no longer re-caps issues."""


# --------------------------------------------------------------
# Step 4.2: export of hostile metadata exits cleanly (D-017 item 1)
# --------------------------------------------------------------


def _deep_store(path: Path, depth: int) -> Path:
    # built by string repetition: json.dumps on a deep structure recurses itself
    path.write_text(
        '{"entries":[{"id":"a","text":"hi","metadata":{"m":'
        + "[" * depth
        + "]" * depth
        + '}},{"id":"b","text":"second"}]}',
        encoding="utf-8",
    )
    return path


class TestExportOfDeepMetadata:
    def test_metadata_json_itself_cannot_parse_exits_one_without_a_traceback(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch
    ) -> None:
        # Forced: whether a 100,000-deep value overflows json.loads depends on
        # the build (a count-based limit on 3.11 to 3.13, a stack-based one on
        # 3.14 and later, where it can parse). The reader must turn the
        # RecursionError into an OKFError, so the error is injected.
        store = _deep_store(tmp_path / "store.json", 100_000)

        def _overflow(*args: Any, **kwargs: Any) -> Any:
            raise RecursionError("maximum recursion depth exceeded")

        monkeypatch.setattr(okf_cli.json, "loads", _overflow)

        code, out, err = _run(capsys, "export", store, tmp_path / "kb")

        assert code == 1 and out == ""
        assert err.startswith("fsm-llm-okf:") and "Traceback" not in err
        assert not (tmp_path / "kb").exists()


# --------------------------------------------------------------
# Step 7.2 (D-017): --max-seconds on the loading subcommands
# --------------------------------------------------------------

_LOADING = {
    "validate": ["validate", "KB"],
    "list": ["list", "KB"],
    "show": ["show", "KB", "orders"],
    "search": ["search", "KB", "orders"],
}


class TestMaxSeconds:
    def test_a_spent_budget_gives_a_load_deadline_error_and_exit_1(
        self,
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
        tmp_path: Path,
    ) -> None:
        root = _write(tmp_path / "kb", {f"{n}.md": _doc() for n in "abcde"})
        clock = _FakeClock()
        real = okf_module.parse_concept_text

        def slow(cid: str, text: str) -> Any:
            clock.now += 1.0  # every parsed concept costs one fake second
            return real(cid, text)

        _use_clock(monkeypatch, clock)
        monkeypatch.setattr(loader_module, "parse_concept_text", slow)

        code, out, err = _run(capsys, "validate", root, "--max-seconds", "2.5")

        assert code == 1
        line = next(x for x in out.splitlines() if " load-deadline " in x)
        assert line.startswith("error load-deadline d.md ")
        assert "--max-seconds" in line  # the validate output names the flag
        assert "3 concepts, 1 errors" in err

        code, out, _ = _run(capsys, "validate", root, "--max-seconds", "100")

        assert code == 0 and "load-deadline" not in out


# --------------------------------------------------------------
# Step 3.3 (D-018): the check phase honours --max-seconds, cuts warn on export
# --------------------------------------------------------------


# --------------------------------------------------------------
# Step 7.3 (D-018): an incomplete bundle is flagged; output encoding never fails
# --------------------------------------------------------------

_NOTE = (
    "Note: this bundle was loaded incompletely (load-deadline); results may be missing."
)


class TestIncompleteBundleNote:
    @pytest.fixture
    def cut_bundle(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
        """Five concepts of which a 2.5 s budget loads three (1 s of fake time each)."""
        root = _write(
            tmp_path / "kb", {f"{n}.md": _doc(body="text\n") for n in "abcde"}
        )
        clock = _FakeClock()
        real = okf_module.parse_concept_text

        def slow(cid: str, text: str) -> Any:
            clock.now += 1.0
            return real(cid, text)

        _use_clock(monkeypatch, clock)
        monkeypatch.setattr(loader_module, "parse_concept_text", slow)
        return root


_CJK_TITLE = "网关 café \U0001f600"


@pytest.fixture
def cjk_bundle(tmp_path: Path) -> Path:
    return _write(
        tmp_path / "kb",
        {
            "gw.md": _doc(
                "Guide", f"{_CJK_TITLE} text\n[x](/缺失.md)\n", title=_CJK_TITLE
            ),
        },
    )


# --------------------------------------------------------------
# Step 4.4 (D-018): a CLI export always validates
# --------------------------------------------------------------


# --------------------------------------------------------------
# Step 3.4 (D-019): a big export validates --strict, its index is bounded
# --------------------------------------------------------------
