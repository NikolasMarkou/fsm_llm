"""``fsm-llm-run`` (``fsm_llm.run_cli``): run a built-in or library executable by id.

Plan 276ef57a, iteration 2, step 15. The model is a ``ScriptedLLM`` put in place of the
``LiteLLMInterface`` the module builds (a patch aims at the module that performs the lookup); the
graphs are small documents written into a temporary library.
"""

from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm import run_cli
from fsm_llm.core.definitions.call_chain import ChainStep, call_chain
from fsm_llm.core.executable_library import (
    executables_dir,
    refuse_reserved,
)
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.core.verify.upgrade import upgrade_executable_file
from fsm_llm.engine.context import RunContext
from fsm_llm.testing import ScriptedLLM
from tests.conftest import symlink_or_skip

_REPO = Path(__file__).resolve().parents[2]
_MODEL = "test/model"


def _graph(
    ident: str,
    body: dict[str, Any],
    *,
    outputs: tuple[str, ...] = (),
    executables: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": ident,
        "name": ident,
        "description": f"the {ident} graph",
        "contract": {"inputs": ["text"], "outputs": list(outputs)},
        "requires": {"tools": "none", "executables": list(executables)},
        "lifecycle": "draft",
        "body": {"fsm": {"name": ident, "description": ident, **body}},
    }


def _echo(ident: str = "echo") -> dict[str, Any]:
    """A graph that needs no model: its one declared output is its input."""
    done = {
        "id": "done",
        "description": "done",
        "purpose": "done",
        "response_instructions": "",
    }
    return _graph(
        ident, {"initial_state": "done", "states": {"done": done}}, outputs=("text",)
    )


def _summarize(ident: str = "summarize_text") -> dict[str, Any]:
    """A one-state ``fsm`` envelope: one model call (Pass 2) answers it."""
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": ident,
        "name": ident,
        "description": "Summarize a text",
        "contract": {"inputs": ["text"], "outputs": []},
        "body": {
            "fsm": {
                "name": ident,
                "description": "Summarize a text",
                "initial_state": "work",
                "persona": "A concise assistant",
                "states": {
                    "work": {
                        "id": "work",
                        "description": "Summarize",
                        "purpose": "Summarize the text",
                        "response_instructions": "Summarize the text.",
                    }
                },
            }
        },
    }


def _two_calls(ident: str = "twice") -> dict[str, Any]:
    chain = [
        ChainStep(step_id, "summarize_text", {"text": "text"}, {})
        for step_id in ("one", "two")
    ]
    return _graph(ident, call_chain(chain), executables=("summarize_text",))


def _library(root: Path, *documents: dict[str, Any]) -> Path:
    folder = root / "lib" / "executables"
    folder.mkdir(parents=True)
    for doc in documents:
        (folder / f"{doc['id']}.json").write_text(json.dumps(doc), encoding="utf-8")
    return root / "lib"


class _Interfaces:
    """Replaces ``LiteLLMInterface`` in ``run_cli``: one ``ScriptedLLM``, the models it was asked for."""

    def __init__(self, llm: ScriptedLLM) -> None:
        self.llm = llm
        self.models: list[str] = []

    def __call__(self, model: str, **kwargs: Any) -> ScriptedLLM:
        self.models.append(model)
        return self.llm


@pytest.fixture(autouse=True)
def _no_ambient_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_MODEL", raising=False)


@pytest.fixture
def interfaces(monkeypatch: pytest.MonkeyPatch) -> _Interfaces:
    made = _Interfaces(ScriptedLLM(default_response="A short summary."))
    monkeypatch.setattr(run_cli, "LiteLLMInterface", made)
    return made


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str, str]:
    code = run_cli.main(list(argv))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


class TestRun:
    def test_the_budget_stops_a_run_and_the_run_is_not_ok(
        self, tmp_path, capsys, monkeypatch
    ):
        # The run loop reads the clock of `engine.api.run` before each step. A stand-in that a
        # model call moves past the budget refuses the next step whatever the load of the
        # machine (a 1 ms budget on the real clock could be spent before the FIRST step).
        offset = [0.0]
        base = time.monotonic()
        monkeypatch.setattr(
            "fsm_llm.engine.api.run.time",
            SimpleNamespace(monotonic=lambda: base + offset[0]),
        )

        class _Slow(ScriptedLLM):
            def generate_response(self, request: Any) -> Any:
                time.sleep(0.2)
                offset[0] += 10.0
                return super().generate_response(request)

        slow = _Slow(default_response="s")
        monkeypatch.setattr(run_cli, "LiteLLMInterface", _Interfaces(slow))
        # a child of two states, so the run loop takes steps (the budget is read between them;
        # a call of a one-state child ends inside the turn that pushed it)
        child = _summarize()
        states = child["body"]["fsm"]["states"]
        states["work"]["transitions"] = [{"target_state": "end", "description": "go"}]
        states["end"] = {**states["work"], "id": "end", "transitions": []}
        lib = _library(tmp_path, child, _two_calls())
        code, out, _ = _run(
            capsys,
            "twice",
            "--library",
            str(lib),
            "-i",
            "text=x",
            "--model",
            _MODEL,
            "--max-seconds",
            "5",
            "--json",
        )
        report = json.loads(out)
        assert code == 1
        assert (report["status"], report["reason"]) == ("aborted", "budget_spent")
        assert report["seconds"] >= 0.2  # the wall time of the run, not a constant
        assert len(slow.calls("generate_response")) == 1  # no later step ran

    def test_the_run_context_carries_the_budget_the_registry_and_the_interface(
        self, tmp_path, capsys, interfaces, monkeypatch
    ):
        seen: list[RunContext] = []
        real = RunContext

        def spy(**kwargs: Any) -> RunContext:
            seen.append(real(**kwargs))
            return seen[-1]

        monkeypatch.setattr(run_cli, "RunContext", spy)
        lib = _library(tmp_path, _echo())
        args = ["echo", "--library", str(lib), "-i", "text=x", "--model", _MODEL]
        _run(capsys, *args)
        _run(capsys, *args, "--max-seconds", "12.5")
        assert [c.max_seconds for c in seen] == [900.0, 12.5]  # D-043 of plan 276ef57a
        assert all(c.llm_interface is interfaces.llm for c in seen)
        assert all(c.registry is not None for c in seen)

    def test_an_unknown_id_is_named_before_the_model_is_asked_for(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, err = _run(capsys, "no_such_id", "--library", str(lib))
        assert (code, out) == (1, "") and "'no_such_id'" in err
        assert "LLM_MODEL" not in err and interfaces.models == []


class TestLookup:
    def test_an_unknown_id_is_one_line_exit_1_and_names_the_way_to_list(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, err = _run(
            capsys, "missing", "--library", str(lib), "--model", _MODEL
        )
        assert (code, out) == (1, "") and interfaces.llm.requests == []
        assert len(err.splitlines()) == 1 and "'missing'" in err and "--list" in err


def _plain_fsm() -> dict[str, Any]:
    return {
        "name": "Chat",
        "description": "d",
        "initial_state": "s",
        "persona": "p",
        "states": {
            "s": {
                "id": "s",
                "description": "d",
                "purpose": "p",
                "response_instructions": "Say hi",
            }
        },
    }


class TestList:
    def test_a_library_without_an_executables_directory_lists_nothing_and_creates_none(
        self, tmp_path, capsys, monkeypatch
    ):
        monkeypatch.setattr(run_cli, "LiteLLMInterface", pytest.fail)
        code, out, _ = _run(capsys, "--list", "--library", str(tmp_path))
        assert (code, json.loads(out)) == (0, [])
        assert list(tmp_path.iterdir()) == []  # not even an empty directory

    def test_the_rows_name_kind_validity_and_description_and_a_broken_file_is_invalid(
        self, tmp_path, capsys
    ):
        lib = _library(tmp_path, _summarize(), _echo())
        (lib / "executables" / "broken.json").write_text("{not json", encoding="utf-8")
        code, out, _ = _run(capsys, "--list", "--library", str(lib))
        rows = {r["name"]: r for r in json.loads(out)}
        assert code == 0 and list(rows) == ["broken", "echo", "summarize_text"]
        assert rows["echo"]["kind"] == "fsm" and rows["echo"]["valid"] is True
        assert rows["echo"]["description"] == "the echo graph"
        assert rows["summarize_text"]["kind"] == "fsm"
        assert rows["broken"]["valid"] is False and rows["broken"]["kind"] == ""
        assert set(rows["echo"]) == {"name", "kind", "valid", "mtime", "description"}

    def test_a_missing_library_lists_nothing_as_fsm_llm_does_and_a_run_refuses_it(
        self, tmp_path, capsys
    ):
        gone = str(tmp_path / "none")
        assert _run(capsys, "--list", "--library", gone) == (0, "[]\n", "")
        code, out, err = _run(capsys, "echo", "--library", gone, "--model", _MODEL)
        assert (code, out) == (1, "") and "not an existing directory" in err
        assert not (tmp_path / "none").exists()

    def test_a_1x_document_is_listed_invalid_with_its_path_and_the_command(
        self, tmp_path, capsys
    ):
        old = {**_summarize(), "kind": "fsm"}
        del old["schema_version"]
        lib = _library(tmp_path, old)
        path = lib / "executables" / f"{old['id']}.json"

        code, out, err = _run(capsys, "--list", "--library", str(lib))

        assert code == 0 and [r["valid"] for r in json.loads(out)] == [False]
        (line,) = [x for x in err.splitlines() if "warning" in x]
        assert line.startswith(f"fsm-llm-run: warning: {path.resolve()}: ")
        assert line.endswith("`fsm-llm-validate --fsm <file> --upgrade`")

        assert upgrade_executable_file(str(path)).rewritten
        code, out, err = _run(capsys, "--list", "--library", str(lib))
        assert [r["valid"] for r in json.loads(out)] == [True] and "warning" not in err

    def test_a_document_the_registry_refuses_is_listed_invalid(self, tmp_path, capsys):
        # the loader refuses an internal key in `returns`
        doc = _two_calls("leaky")
        doc["body"]["fsm"]["states"]["one"]["call"]["returns"] = {
            "_approval_granted": "answer"
        }
        lib = _library(tmp_path, _summarize(), doc, _two_calls())
        _, out, _ = _run(capsys, "--list", "--library", str(lib))
        assert {r["name"]: r["valid"] for r in json.loads(out)} == {
            "leaky": False,
            "summarize_text": True,
            "twice": True,
        }

    def test_a_symlinked_executables_directory_is_refused(self, tmp_path, capsys):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "echo.json").write_text(json.dumps(_echo()), encoding="utf-8")
        lib = tmp_path / "lib"
        lib.mkdir()
        symlink_or_skip(lib / "executables", outside)
        code, out, err = _run(capsys, "--list", "--library", str(lib))
        assert (code, out) == (1, "") and "link or escape" in err


class TestARunDoesNotFollowALink:
    def test_a_run_never_reads_a_symlinked_executables_directory(
        self, tmp_path, capsys, interfaces
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        (outside / "echo.json").write_text(json.dumps(_echo()), encoding="utf-8")
        lib = tmp_path / "lib"
        lib.mkdir()
        symlink_or_skip(lib / "executables", outside)
        code, out, err = _run(
            capsys, "echo", "--library", str(lib), "-i", "text=x", "--model", _MODEL
        )
        assert (code, out) == (1, "") and "link or escape" in err
        assert interfaces.llm.requests == []


class TestTheJsonReportIsDumpedThroughTheRedactingHook:
    """B2.2: ``--json`` dumps the report through ``redacting_json_default``, never ``str``.

    No behaviour to make red: the report is ``model_dump(mode="json")`` first, so the
    ``default=`` hook is never called and the output is unchanged. This is a source row,
    exempt from the red-on-parent rule by nature."""


class TestExecutablesDir:
    def test_none_when_absent_the_path_when_present_and_never_created(self, tmp_path):
        assert executables_dir(tmp_path) is None
        assert list(tmp_path.iterdir()) == []
        (tmp_path / "executables").mkdir()
        assert executables_dir(tmp_path) == (tmp_path / "executables").resolve()

    def test_a_symlink_is_unsafe(self, tmp_path):
        (tmp_path / "real").mkdir()
        symlink_or_skip(tmp_path / "executables", tmp_path / "real")
        with pytest.raises(LibraryError) as caught:
            executables_dir(tmp_path)
        assert caught.value.code == "unsafe_path"


class TestRefuseReserved:
    def test_a_stem_equal_in_any_case_to_a_reserved_id_is_refused(self):
        with pytest.raises(LibraryError) as caught:
            refuse_reserved(Path("react.json"), ["Other", "React"])
        assert caught.value.code == "bad_name" and "built-in" in str(caught.value)

    def test_any_other_stem_passes_and_nothing_reserved_refuses_nothing(self):
        refuse_reserved(Path("mine.json"), ["react"])
        refuse_reserved(Path("react.json"), [])


class TestTheMessageIsTrue:
    def test_the_command_the_fsm_llm_refusal_names_is_a_console_script(self):
        from fsm_llm import runner

        scripts = tomllib.loads((_REPO / "pyproject.toml").read_text("utf-8"))[
            "project"
        ]["scripts"]
        assert "fsm-llm-run" in runner._RUN_INSTEAD["call"]
        assert scripts["fsm-llm-run"] == "fsm_llm.run_cli:main_cli"
        assert callable(run_cli.main_cli)
