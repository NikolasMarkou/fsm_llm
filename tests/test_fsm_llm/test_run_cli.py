"""``fsm-llm-run`` (``fsm_llm.run_cli``): run a built-in or library executable by id.

Plan 276ef57a, iteration 2, step 15. The model is a ``ScriptedLLM`` put in place of the
``LiteLLMInterface`` the module builds (a patch aims at the module that performs the lookup); the
workflows are small documents written into a temporary library.
"""

from __future__ import annotations

import json
import time
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import run_cli
from fsm_llm.core.executable_library import (
    executables_dir,
    list_executables,
    load_executable_doc,
    refuse_reserved,
)
from fsm_llm.core.fsm_library import LibraryError, save_fsm
from fsm_llm.core.verify.upgrade import upgrade_executable_file
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.directory import load_directory_registry
from fsm_llm.testing import ScriptedLLM
from tests.conftest import symlink_or_skip

_REPO = Path(__file__).resolve().parents[2]
_MODEL = "test/model"


def _step(step_id: str, nxt: str = "") -> dict[str, Any]:
    return {
        "type": "AutoStep",
        "step_id": step_id,
        "name": step_id,
        "next_step_id": nxt,
    }


def _workflow(
    ident: str,
    steps: dict[str, Any],
    *,
    inputs: tuple[str, ...] = ("text",),
    outputs: tuple[str, ...] = (),
    executables: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": ident,
        "name": ident,
        "description": f"the {ident} workflow",
        "contract": {"inputs": list(inputs), "outputs": list(outputs)},
        "requires": {"tools": "none", "executables": list(executables)},
        "lifecycle": "draft",
        "body": {"initial_step_id": next(iter(steps)), "steps": steps},
    }


def _echo(ident: str = "echo") -> dict[str, Any]:
    """A workflow that needs no model: its one declared output is its input."""
    return _workflow(ident, {"a": _step("a", "b"), "b": _step("b")}, outputs=("text",))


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
    step = {
        "type": "ExecutableStep",
        "target": "summarize_text",
        "inputs": {"text": "text"},
        "returns": {},
        "error_step_id": None,
    }
    steps = {
        "one": {**step, "step_id": "one", "name": "one", "success_step_id": "two"},
        "two": {**step, "step_id": "two", "name": "two", "success_step_id": "done"},
        "done": _step("done"),
    }
    return _workflow(ident, steps, executables=("summarize_text",))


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
    def test_a_library_workflow_runs_by_name_and_json_stdout_is_one_object(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _summarize(), _two_calls())
        code, out, err = _run(
            capsys,
            "twice",
            "--library",
            str(lib),
            "-i",
            "text=hi",
            "--model",
            _MODEL,
            "--json",
        )
        report = json.loads(out)  # the whole of stdout is one JSON document
        assert code == 0
        assert report["id"] == "twice" and report["kind"] == "workflow"
        assert report["status"] == "ok" and report["reason"] is None
        assert report["model"] == _MODEL and isinstance(report["seconds"], float)
        assert report["outputs"] == {}
        assert report["identity"]["template_identity"]
        assert "twice (workflow): ok" in err  # the prose is on stderr
        assert len(interfaces.llm.calls("generate_response")) == 2

    def test_the_declared_outputs_and_the_status_line_are_printed_without_json(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, err = _run(
            capsys, "echo", "--library", str(lib), "-i", "text=hello", "--model", _MODEL
        )
        assert code == 0 and err == ""
        assert out.splitlines()[0].startswith("echo (workflow): ok in ")
        assert "text: hello" in out.splitlines()

    def test_an_fsm_envelope_runs_as_the_top_executable_too(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _summarize())
        code, out, _ = _run(
            capsys, "summarize_text", "--library", str(lib), "-i", "text=hi",
            "--model", _MODEL, "--json",
        )  # fmt: skip
        report = json.loads(out)
        assert code == 0 and report["kind"] == "fsm" and report["status"] == "ok"
        assert len(interfaces.llm.calls("generate_response")) == 1

    def test_a_value_is_split_at_the_first_equals_sign(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        _, out, _ = _run(
            capsys,
            "echo",
            "--library",
            str(lib),
            "--input",
            "text=a=b=c ",
            "--model",
            _MODEL,
            "--json",
        )
        assert json.loads(out)["outputs"] == {"text": "a=b=c "}

    def test_a_non_ok_status_exits_1_and_still_reports_it(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, _ = _run(
            capsys, "echo", "--library", str(lib), "--model", _MODEL, "--json"
        )
        report = json.loads(out)
        assert code == 1
        assert (report["status"], report["reason"]) == ("failed", "inputs_missing")

    def test_the_budget_stops_a_run_and_the_run_is_not_ok(
        self, tmp_path, capsys, monkeypatch
    ):
        # A workflow run's deadline is read from `datetime.now` at start and again before each
        # step (`workflows.engine.lifecycle` and `driver`). Those two read one fake clock that
        # the first model call moves past the budget, so the second step is refused whatever
        # the load of the machine (a 1 ms budget on the real clock could be spent before the
        # FIRST step began).
        offset = [0.0]
        base = datetime.now(UTC)

        class _Clock(datetime):
            @classmethod
            def now(cls, tz: Any = None) -> Any:
                return base + timedelta(seconds=offset[0])

        for module in ("lifecycle", "driver"):
            monkeypatch.setattr(f"fsm_llm.workflows.engine.{module}.datetime", _Clock)

        class _Slow(ScriptedLLM):
            def generate_response(self, request: Any) -> Any:
                time.sleep(0.2)
                offset[0] += 10.0
                return super().generate_response(request)

        slow = _Slow(default_response="s")
        monkeypatch.setattr(run_cli, "LiteLLMInterface", _Interfaces(slow))
        lib = _library(tmp_path, _summarize(), _two_calls())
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
        assert len(slow.calls("generate_response")) == 1  # the second step never ran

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

    def test_the_model_flag_beats_the_environment_and_the_env_file_fills_the_rest(
        self, tmp_path, capsys, interfaces, monkeypatch
    ):
        lib = _library(tmp_path, _echo())
        base = ["echo", "--library", str(lib), "-i", "text=x", "--json"]
        monkeypatch.setenv("LLM_MODEL", "env/model")
        _, out, _ = _run(capsys, *base, "--model", "flag/model")
        assert json.loads(out)["model"] == "flag/model"
        _, out, _ = _run(capsys, *base)
        assert json.loads(out)["model"] == "env/model"
        monkeypatch.delenv("LLM_MODEL")
        env_file = tmp_path / "e.env"
        env_file.write_text("LLM_MODEL=file/model\n", encoding="utf-8")
        _, out, _ = _run(capsys, *base, "--env-file", str(env_file))
        assert json.loads(out)["model"] == "file/model"
        assert interfaces.models == ["flag/model", "env/model", "file/model"]

    def test_no_model_is_one_stderr_line_and_exit_1_before_any_lookup(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, err = _run(capsys, "echo", "--library", str(lib))
        assert (code, out) == (1, "") and interfaces.models == []
        assert len(err.splitlines()) == 1 and "LLM_MODEL" in err

    def test_an_unknown_id_is_named_before_the_model_is_asked_for(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, err = _run(capsys, "no_such_id", "--library", str(lib))
        assert (code, out) == (1, "") and "'no_such_id'" in err
        assert "LLM_MODEL" not in err and interfaces.models == []

    def test_the_answer_is_control_stripped_in_prose(
        self, tmp_path, capsys, monkeypatch
    ):
        monkeypatch.setattr(
            run_cli, "LiteLLMInterface", _Interfaces(ScriptedLLM(default_response="x"))
        )
        lib = _library(tmp_path, _echo())
        _, out, _ = _run(
            capsys,
            "echo",
            "--library",
            str(lib),
            "-i",
            "text=\x1b[31mred\x07",
            "--model",
            _MODEL,
        )
        assert "\x1b" not in out and "\x07" not in out and "red" in out

    def test_ctrl_c_is_exit_130(self, tmp_path, capsys, interfaces, monkeypatch):
        class _Interrupted:
            id, kind = "echo", "workflow"

            def run(self, *args: Any, **kwargs: Any) -> Any:
                raise KeyboardInterrupt

        monkeypatch.setattr(run_cli, "_lookup", lambda *a: _Interrupted())
        code, _, err = _run(capsys, "echo", "--model", _MODEL)
        assert code == 130 and "interrupted" in err


class TestInputsAreData:
    def test_an_undeclared_input_is_one_line_exit_1_and_no_model_call(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, err = _run(
            capsys, "echo", "--library", str(lib), "-i", "nope=1", "--model", _MODEL
        )
        assert (code, out) == (1, "") and interfaces.llm.requests == []
        assert len(err.splitlines()) == 1 and "'echo'" in err and "nope" in err

    def test_an_internal_prefixed_name_is_never_an_input(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, _, err = _run(
            capsys,
            "echo",
            "--library",
            str(lib),
            "-i",
            "_approval_granted=1",
            "--model",
            _MODEL,
        )
        assert code == 1 and "_approval_granted" in err
        assert interfaces.llm.call_history == []

    def test_a_template_renders_the_value_as_data_not_as_instruction_text(
        self, tmp_path, capsys, interfaces
    ):
        doc = _echo("tpl")
        doc["contract"]["inputs"] = ["text"]
        doc["contract"]["input_templates"] = {"text": "Please read: {{request}}"}
        lib = _library(tmp_path, doc)
        code, out, _ = _run(
            capsys,
            "tpl",
            "--library",
            str(lib),
            "-i",
            "request={{text}} $x",
            "--model",
            _MODEL,
            "--json",
        )
        # rendered once, never rescanned: the braces of the value stay as typed
        assert code == 0
        assert json.loads(out)["outputs"] == {"text": "Please read: {{text}} $x"}

    @pytest.mark.parametrize(
        "extra", [["-i", "no_equals"], ["-i", "=v"], ["-i", "a=1", "-i", "a=2"]]
    )
    def test_a_malformed_or_repeated_input_is_a_usage_error(
        self, tmp_path, capsys, interfaces, extra
    ):
        lib = _library(tmp_path, _echo())
        with pytest.raises(SystemExit) as exit_info:
            run_cli.main(["echo", "--library", str(lib), "--model", _MODEL, *extra])
        assert exit_info.value.code == 2
        assert interfaces.models == []


class TestLookup:
    def test_an_id_is_found_in_any_case_and_reported_as_it_is_stored(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo("Echo"))
        code, out, _ = _run(
            capsys,
            "ECHO",
            "--library",
            str(lib),
            "-i",
            "text=x",
            "--model",
            _MODEL,
            "--json",
        )
        assert code == 0 and json.loads(out)["id"] == "Echo"

    def test_a_built_in_is_looked_up_without_a_library_and_in_any_case(self):
        registry = run_cli._registry(None)
        assert run_cli._lookup(registry, "REACT", None).id == "react"
        assert (
            run_cli._lookup(registry, "reasoning.analytical", None).kind == "strategy"
        )
        assert {"react", "plan_execute", "reasoning.solve"} <= {
            e.id for e in registry.list()
        }

    def test_an_unknown_id_is_one_line_exit_1_and_names_the_way_to_list(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path, _echo())
        code, out, err = _run(
            capsys, "missing", "--library", str(lib), "--model", _MODEL
        )
        assert (code, out) == (1, "") and interfaces.llm.requests == []
        assert len(err.splitlines()) == 1 and "'missing'" in err and "--list" in err

    def test_an_fsm_of_the_library_is_named_as_something_fsm_llm_runs(
        self, tmp_path, capsys, interfaces
    ):
        lib = _library(tmp_path)
        save_fsm(lib, "chat", _plain_fsm())
        code, _, err = _run(capsys, "chat", "--library", str(lib), "--model", _MODEL)
        assert code == 1 and "is an FSM" in err
        assert f"fsm-llm --library {lib} --name chat" in err

    def test_a_library_file_cannot_replace_a_built_in(self, tmp_path):
        rogue = _echo("react")
        lib = _library(tmp_path, rogue)
        registry = run_cli._registry(lib)
        assert registry.get("react").kind == "pattern"
        assert run_cli._registry(None).get("react").template_identity == (
            registry.get("react").template_identity
        )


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
        assert rows["echo"]["kind"] == "workflow" and rows["echo"]["valid"] is True
        assert rows["echo"]["description"] == "the echo workflow"
        assert rows["summarize_text"]["kind"] == "fsm"
        assert rows["broken"]["valid"] is False and rows["broken"]["kind"] == ""
        assert set(rows["echo"]) == {"name", "kind", "valid", "mtime", "description"}

    def test_a_saved_preset_is_listed_valid(self, tmp_path, capsys):
        preset = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "planner",
            "name": "planner",
            "description": "plans",
            "contract": {
                "inputs": ["task"],
                "input_templates": {"task": "Plan {{request}}"},
            },
            "body": {"extends": "plan_execute"},
        }
        lib = _library(tmp_path, preset)
        _, out, _ = _run(capsys, "--list", "--library", str(lib))
        assert [(r["name"], r["kind"], r["valid"]) for r in json.loads(out)] == [
            ("planner", "pattern", True)
        ]

    @pytest.mark.parametrize(
        "argv",
        [
            ["--list"],
            ["--list", "x", "--library", "."],
            ["--list", "-i", "a=1", "--library", "."],
        ],
    )
    def test_list_needs_a_library_and_takes_no_id_or_input(self, argv):
        with pytest.raises(SystemExit) as exit_info:
            run_cli.main(argv)
        assert exit_info.value.code == 2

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
        # the step class refuses an internal key in `returns`; V1 to V7 alone call it valid
        doc = _two_calls("leaky")
        doc["body"]["steps"]["one"]["returns"] = {"_approval_granted": "answer"}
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

    def test_run_cli_has_no_default_str(self) -> None:
        source = Path(run_cli.__file__).read_text(encoding="utf-8")
        assert "default=str" not in source
        assert "default=redacting_json_default" in source


class TestExecutablesDir:
    def test_none_when_absent_the_path_when_present_and_never_created(self, tmp_path):
        assert executables_dir(tmp_path) is None
        assert list(tmp_path.iterdir()) == []
        (tmp_path / "executables").mkdir()
        assert executables_dir(tmp_path) == (tmp_path / "executables").resolve()

    def test_a_file_named_executables_is_not_a_directory(self, tmp_path):
        (tmp_path / "executables").write_text("x", encoding="utf-8")
        assert executables_dir(tmp_path) is None

    def test_a_symlink_is_unsafe(self, tmp_path):
        (tmp_path / "real").mkdir()
        symlink_or_skip(tmp_path / "executables", tmp_path / "real")
        with pytest.raises(LibraryError) as caught:
            executables_dir(tmp_path)
        assert caught.value.code == "unsafe_path"

    def test_the_files_it_finds_are_the_ones_the_library_lists_and_loads(
        self, tmp_path
    ):
        lib = _library(tmp_path, _echo())
        folder = executables_dir(lib)
        assert folder is not None
        assert [r["name"] for r in list_executables(lib)] == [
            p.stem for p in sorted(folder.iterdir())
        ]
        assert load_executable_doc(lib, "echo")["id"] == "echo"


class TestRefuseReserved:
    def test_a_stem_equal_in_any_case_to_a_reserved_id_is_refused(self):
        with pytest.raises(LibraryError) as caught:
            refuse_reserved(Path("react.json"), ["Other", "React"])
        assert caught.value.code == "bad_name" and "built-in" in str(caught.value)

    def test_any_other_stem_passes_and_nothing_reserved_refuses_nothing(self):
        refuse_reserved(Path("mine.json"), ["react"])
        refuse_reserved(Path("react.json"), [])


class TestSeveralDirectories:
    def test_the_first_directory_wins_an_id_and_each_must_exist(self, tmp_path):
        one, two = tmp_path / "one", tmp_path / "two"
        for folder, text in ((one, "first"), (two, "second")):
            folder.mkdir()
            doc = _echo("shared")
            doc["description"] = text
            (folder / "shared.json").write_text(json.dumps(doc), encoding="utf-8")
        (two / "only_two.json").write_text(
            json.dumps(_echo("only_two")), encoding="utf-8"
        )
        registry = load_directory_registry([one, two], [], prog="t")
        assert registry.get("shared").envelope.description == "first"
        assert registry.get("only_two")  # every directory is read, not only the first
        assert load_directory_registry(one, [], prog="t").get("shared")
        with pytest.raises(FileNotFoundError):
            load_directory_registry([one, tmp_path / "none"], [], prog="t")


class TestTheMessageIsTrue:
    def test_the_command_the_fsm_llm_refusal_names_is_a_console_script(self):
        from fsm_llm import runner

        scripts = tomllib.loads((_REPO / "pyproject.toml").read_text("utf-8"))[
            "project"
        ]["scripts"]
        assert "fsm-llm-run" in runner._RUN_INSTEAD["call"]
        assert scripts["fsm-llm-run"] == "fsm_llm.run_cli:main_cli"
        assert callable(run_cli.main_cli)
