"""``python -m fsm_llm.synthesis`` (``fsm_llm.synthesis.__main__``): the synthesis CLI.

Plan 276ef57a, iteration 2, step 17. The compiling model is a ``ScriptedLLM`` put in place of the
``LiteLLMInterface`` the module builds (a patch aims at the module that performs the lookup); the
library and the FSM library are temporary directories. Nothing here reaches a network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from fsm_llm.core.definitions import FSMDefinition, LLMResponseError
from fsm_llm.core.fsm_library import list_fsms, load_fsm, save_fsm
from fsm_llm.core.verify.check import CheckFinding, CheckReport, check_fsm
from fsm_llm.synthesis import FSMLibrary, Procedure, inject_abort
from fsm_llm.synthesis import __main__ as cli
from fsm_llm.synthesis.gates import GATES
from fsm_llm.testing import ScriptedLLM
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm_synthesis.conftest import good_fsm
from tests.test_fsm_llm_synthesis.test_gates import _NOT_HIGH, _branching

_MODEL = "test/model"
_CANARY = "PROVIDER_CANARY_7f3a"
_GOAL = "collect one answer"
_BASE = ["--goal", _GOAL, "--return-key", "answer", "--model", _MODEL]


def _reply(fsm: dict[str, Any] | None = None) -> str:
    return json.dumps(fsm or good_fsm())


class _Run:
    """One ``cli.main`` call: its exit code, parsed stdout (``None`` when empty) and stderr."""

    def __init__(self, code: int, out: str, err: str) -> None:
        self.code, self.err = code, err
        self.out = out
        self.json: dict[str, Any] | None = json.loads(out) if out.strip() else None


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    """``run(replies, *argv) -> _Run``; the interface of the CLI is the scripted one."""
    built: list[str] = []

    def go(replies: list[Any], *argv: str) -> _Run:
        llm = ScriptedLLM(replies)
        go.llm = llm  # type: ignore[attr-defined]

        def make(model: str) -> ScriptedLLM:
            built.append(model)
            return llm

        monkeypatch.setattr(cli, "LiteLLMInterface", make)
        code = cli.main(list(argv))
        captured = capsys.readouterr()
        return _Run(code, captured.out, captured.err)

    go.built = built  # type: ignore[attr-defined]
    return go


def _lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def _fake_procedure(definition: dict[str, Any], *, injected: bool = True) -> Procedure:
    """A ``Procedure`` as ``obtain`` would hand it back, for the shapes a real compile cannot give."""
    data = inject_abort(definition) if injected else definition
    return Procedure("d" * 64, FSMDefinition(**data), None, "compiled")


class _Fake:
    """A stand-in ``FSMSynthesizer`` that records its arguments and returns one procedure."""

    instances: ClassVar[list[_Fake]] = []
    procedure: ClassVar[Procedure]

    def __init__(self, llm: Any, **kwargs: Any) -> None:
        self.llm, self.kwargs, self.calls = llm, kwargs, []
        type(self).instances.append(self)

    def obtain(self, goal: str, **kwargs: Any) -> Procedure:
        self.calls.append((goal, kwargs))
        return type(self).procedure


def _use_fake(monkeypatch: pytest.MonkeyPatch, procedure: Procedure) -> None:
    _Fake.instances, _Fake.procedure = [], procedure
    monkeypatch.setattr(cli, "FSMSynthesizer", _Fake)
    monkeypatch.setattr(cli, "LiteLLMInterface", lambda model: ScriptedLLM([]))


class TestTheReport:
    def test_a_compile_prints_one_json_object_and_exits_0(self, run):
        result = run([_reply()], *_BASE)
        assert result.code == 0, result.err
        report = result.json
        assert report is not None and report["status"] == "ok"
        assert len(report["digest"]) == 64 and report["source"] == "compiled"
        assert report["lifecycle"] == "verified"
        assert report["gates_passed"] == list(GATES)
        assert report["rounds"] == [] and report["refused"] is None
        assert report["saved"] is None and report["usage"]["calls"] == 1
        assert _lines(result.out) == [result.out.strip()]  # one line, one object
        run.llm.assert_exhausted()

    def test_the_label_says_what_the_gates_did_not_prove(self, run):
        label = run([_reply()], *_BASE).json["label"]
        assert label == "verified, not approved, not proven correct"

    def test_the_definition_is_the_plain_fsm_without_the_abort_path(self, run):
        definition = run([_reply()], *_BASE).json["definition"]
        assert "abort" not in definition["states"]
        assert "procedure_abort" not in json.dumps(definition)
        assert check_fsm(definition).errors == []
        assert set(definition["states"]) == {"ask", "done"}

    def test_the_check_of_the_plain_fsm_is_in_the_report(self, run):
        report = run([_reply()], *_BASE).json
        assert report["check"] == {"errors": [], "warnings": []}

    def test_the_model_flag_beats_the_environment_and_reaches_the_interface(
        self, run, monkeypatch
    ):
        monkeypatch.setenv("LLM_MODEL", "env/model")
        run([_reply()], *_BASE)
        assert run.built == [_MODEL]

    def test_the_repair_rounds_show_as_codes_and_the_branching_trap_is_one(self, run):
        # the live 9b wrote `{"!": [urgency, "high"]}`: the step 11 rule refuses it at G6a, so the
        # report shows a repaired compile whose first round failed with the code, never `verified` as is
        trap, good = (
            _branching(_NOT_HIGH),
            _branching({"==": [{"var": "urgency"}, "low"]}),
        )
        result = run(
            [_reply(trap), _reply(good)],
            "--goal",
            "high urgency asks for a phone, else an email",
            "--return-key",
            "urgency",
            "--model",
            _MODEL,
        )
        assert result.code == 0, result.err
        assert result.json["rounds"] == [["negation-operands"]]
        assert "!" not in json.dumps(result.json["definition"])


class TestInputsAndConstruction:
    def test_goal_inputs_and_return_keys_reach_obtain_and_nothing_approves(
        self, monkeypatch, capsys
    ):
        _use_fake(monkeypatch, _fake_procedure(good_fsm()))
        code = cli.main(
            [*_BASE, "--return-key", "extra", "--input", "name", "--input", "city"]
        )
        capsys.readouterr()
        fake = _Fake.instances[0]
        assert code == 0
        assert fake.calls == [
            (_GOAL, {"inputs": ["name", "city"], "return_keys": ["answer", "extra"]})
        ]
        # the CLI never approves: no reviewer, no simulator, no policy of its own
        assert set(fake.kwargs) == {"library"} and fake.kwargs["library"] is None

    def test_a_library_flag_builds_the_synthesis_library_there(
        self, monkeypatch, capsys, tmp_path
    ):
        _use_fake(monkeypatch, _fake_procedure(good_fsm()))
        cli.main([*_BASE, "--library", str(tmp_path / "lib")])
        capsys.readouterr()
        library = _Fake.instances[0].kwargs["library"]
        assert isinstance(library, FSMLibrary) and library.root == (tmp_path / "lib")

    def test_a_goal_with_no_return_key_is_a_usage_error(self, run):
        with pytest.raises(SystemExit) as exc:
            run([], "--goal", _GOAL, "--model", _MODEL)
        assert exc.value.code == 2

    def test_a_bad_key_name_is_one_line_and_exit_1(self, run):
        result = run(
            [], "--goal", _GOAL, "--return-key", "not a name", "--model", _MODEL
        )
        assert result.code == 1 and len(_lines(result.err)) == 1
        assert "Traceback" not in result.err and run.llm.requests == []


class TestTheModel:
    def test_no_model_is_the_one_message_and_exit_1(self, run, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        result = run([], "--goal", _GOAL, "--return-key", "answer")
        assert result.code == 1 and result.out == ""
        assert len(_lines(result.err)) == 1 and "Traceback" not in result.err
        assert "LLM_MODEL" in result.err and run.built == []

    def test_the_env_file_supplies_the_model(self, run, monkeypatch, tmp_path):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        env_file = tmp_path / ".env"
        env_file.write_text("LLM_MODEL=from/file\n", encoding="utf-8")
        result = run(
            [_reply()],
            "--goal",
            _GOAL,
            "--return-key",
            "answer",
            "--env-file",
            str(env_file),
        )
        assert result.code == 0, result.err
        assert run.built == ["from/file"]
        monkeypatch.delenv(
            "LLM_MODEL", raising=False
        )  # the file wrote it into the process

    def test_a_missing_env_file_is_one_line_and_exit_1(self, run, tmp_path):
        result = run([], *_BASE, "--env-file", str(tmp_path / "missing.env"))
        assert result.code == 1 and len(_lines(result.err)) == 1
        assert run.built == []

    def test_help_names_no_default_model(self, capsys):
        with pytest.raises(SystemExit):
            cli.main(["--help"])
        out = capsys.readouterr().out
        assert "bonsai" not in out and "ollama" not in out


class TestAFailedCompile:
    def test_rounds_that_never_pass_exit_1_with_the_codes(self, run):
        result = run(["not json"] * 4, *_BASE)
        assert result.code == 1
        assert result.json["status"] == "failed" and result.json["rounds"]
        assert len(_lines(result.err)) == 1 and "codes by round" in result.err
        assert result.json["rounds"][0] == result.json["rounds"][-1]

    def test_no_provider_or_model_text_is_ever_printed(self, run):
        replies = [f"{_CANARY} not json at all"] * 4
        result = run(replies, *_BASE)
        assert result.code == 1
        assert _CANARY not in result.out and _CANARY not in result.err

    def test_an_outage_is_exit_1_with_no_provider_text(self, run):
        result = run([LLMResponseError(f"{_CANARY} 503")], *_BASE)
        assert result.code == 1 and result.json["status"] == "failed"
        assert _CANARY not in result.out and _CANARY not in result.err

    def test_nothing_is_saved_for_a_failed_compile(self, run, tmp_path):
        result = run(
            ["x"] * 4, *_BASE, "--save-fsm", "demo", "--fsm-library", str(tmp_path)
        )
        assert result.code == 1 and not (tmp_path / "fsms").exists()


class TestTheSynthesisLibrary:
    def test_a_compile_is_stored_verified_and_reused_with_no_model_call(
        self, run, tmp_path
    ):
        lib = str(tmp_path / "lib")
        first = run([_reply()], *_BASE, "--library", lib).json
        record = FSMLibrary(lib).get_record(first["digest"])
        assert (
            record.lifecycle == "verified" and record.provenance["approved_by"] is None
        )
        again = run([], *_BASE, "--library", lib)
        assert again.code == 0, again.err
        assert (
            again.json["source"] == "library"
            and again.json["digest"] == first["digest"]
        )
        assert run.llm.requests == []  # a hit makes no strong call
        assert again.json["definition"] == first["definition"]

    def test_a_trusted_hit_reports_its_own_lifecycle_approver_and_gates(
        self, run, tmp_path
    ):
        library = FSMLibrary(tmp_path / "lib")
        digest = library.put(
            FSMDefinition(**inject_abort(good_fsm())),
            goal=_GOAL,
            inputs_required=(),
            return_keys=("answer",),
            gates_passed=(*GATES, "G6b"),
            approved_by="alice",
            lifecycle="verified",
        ).digest
        library.approve(digest, "alice")
        result = run([], *_BASE, "--library", str(tmp_path / "lib"))
        assert result.code == 0, result.err
        report = result.json
        assert report["source"] == "library" and report["lifecycle"] == "trusted"
        assert report["label"] == "trusted, approved by alice, not proven correct"
        assert report["gates_passed"] == [*GATES, "G6b"]

    def test_a_library_that_is_a_file_is_one_line_and_exit_1(self, run, tmp_path):
        file = tmp_path / "lib"
        file.write_text("x", encoding="utf-8")
        result = run([_reply()], *_BASE, "--library", str(file))
        assert result.code == 1 and len(_lines(result.err)) == 1
        assert "Traceback" not in result.err and run.llm.requests == []

    def test_a_symlinked_folder_cannot_redirect_a_write_outside(self, run, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        lib = tmp_path / "lib"
        lib.mkdir()
        symlink_or_skip(lib / "definitions", outside, target_is_directory=True)
        result = run([_reply()], *_BASE, "--library", str(lib))
        assert result.code == 1 and "Traceback" not in result.err
        assert list(outside.iterdir()) == []


class TestSavingThePlainFsm:
    def _save(self, run, tmp_path, *extra: str, replies=None):
        return run(
            [_reply()] if replies is None else replies,
            *_BASE,
            "--save-fsm",
            "collect",
            "--fsm-library",
            str(tmp_path / "fsms"),
            *extra,
        )

    def test_the_saved_file_is_the_stripped_fsm_and_passes_check_fsm(
        self, run, tmp_path
    ):
        result = self._save(run, tmp_path)
        assert result.code == 0, result.err
        stored = load_fsm(tmp_path / "fsms", "collect")
        assert stored == result.json["definition"]
        assert "abort" not in stored["states"] and "procedure_abort" not in json.dumps(
            stored
        )
        assert check_fsm(stored).errors == []
        assert result.json["saved"]["path"] == str(tmp_path / "fsms/fsms/collect.json")
        assert [r["name"] for r in list_fsms(tmp_path / "fsms")] == ["collect"]
        assert [r["valid"] for r in list_fsms(tmp_path / "fsms")] == [True]

    def test_the_label_still_does_not_call_it_correct(self, run, tmp_path):
        assert "not proven correct" in self._save(run, tmp_path).json["label"]

    def test_no_check_fsm_error_means_no_file_and_exit_1_with_the_report(
        self, run, tmp_path, monkeypatch
    ):
        bad = CheckReport("x", (CheckFinding("error", "trap", "ask", "a trap"),))
        monkeypatch.setattr(cli, "check_fsm", lambda data, *, inputs=(): bad)
        result = self._save(run, tmp_path)
        assert result.code == 1 and result.json["status"] == "ok"
        assert "a trap" in result.json["refused"] and result.json["saved"] is None
        assert result.json["definition"] is not None
        assert not (tmp_path / "fsms").exists()
        assert "not saved" in result.err

    def test_a_check_warning_is_saved_and_returned(self, run, tmp_path, monkeypatch):
        warn = CheckReport("x", (CheckFinding("warning", "silent-state", "done", "w"),))
        monkeypatch.setattr(cli, "check_fsm", lambda data, *, inputs=(): warn)
        result = self._save(run, tmp_path)
        assert result.code == 0 and result.json["check"]["warnings"] == ["w"]
        assert result.json["saved"]["warnings"] == []  # save_fsm's own check ran too
        assert (tmp_path / "fsms/fsms/collect.json").is_file()

    def test_the_inputs_are_given_to_the_check_of_the_saved_fsm(
        self, monkeypatch, capsys, tmp_path
    ):
        """A key the caller provides is no `undeclared-read`: `--input` reaches `check_fsm`."""
        fsm = good_fsm()
        edge = fsm["states"]["ask"]["transitions"][0]
        edge["conditions"] = [
            {"description": "city", "logic": {"==": [{"var": "city"}, "paris"]}}
        ]
        assert check_fsm(fsm).errors  # the flaw is real without the input
        _use_fake(monkeypatch, _fake_procedure(fsm))
        argv = [*_BASE, "--input", "city", "--save-fsm", "n", "--fsm-library"]
        assert cli.main([*argv, str(tmp_path)]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["check"]["errors"] == [] and report["saved"] is not None

    def test_a_procedure_with_a_completion_state_is_not_a_plain_fsm(
        self, monkeypatch, capsys, tmp_path
    ):
        fsm = good_fsm()
        fsm["states"]["ask"] = {
            "id": "ask",
            "description": "d",
            "purpose": "p",
            "completion": {"response_format_key": "_fmt"},
            "transitions": [
                {"target_state": "done", "description": "go", "priority": 1}
            ],
        }
        _use_fake(monkeypatch, _fake_procedure(fsm))
        code = cli.main([*_BASE, "--save-fsm", "n", "--fsm-library", str(tmp_path)])
        out, err = capsys.readouterr()
        report = json.loads(out)
        assert code == 1 and "completion" in report["refused"]
        assert "not a plain FSM" in err and not (tmp_path / "fsms").exists()

    def test_a_form_the_abort_path_does_not_strip_from_is_refused(
        self, monkeypatch, capsys, tmp_path
    ):
        _use_fake(monkeypatch, _fake_procedure(good_fsm(), injected=False))
        code = cli.main([*_BASE, "--save-fsm", "n", "--fsm-library", str(tmp_path)])
        report = json.loads(capsys.readouterr().out)
        assert code == 1 and "abort path" in report["refused"]
        assert report["definition"] is None and not (tmp_path / "fsms").exists()

    def test_without_save_fsm_a_refusal_shape_is_not_judged(self, monkeypatch, capsys):
        _use_fake(monkeypatch, _fake_procedure(good_fsm(), injected=False))
        assert cli.main(list(_BASE)) == 0
        assert json.loads(capsys.readouterr().out)["refused"] is None

    def test_an_existing_name_is_refused_before_any_model_call(self, run, tmp_path):
        assert self._save(run, tmp_path).code == 0
        again = self._save(run, tmp_path, replies=[])
        assert again.code == 1 and len(_lines(again.err)) == 1
        assert "exists" in again.err and again.out == "" and run.llm.requests == []

    def test_a_name_made_during_the_compile_is_not_replaced(
        self, monkeypatch, capsys, tmp_path
    ):
        """The preflight is before a compile that may take minutes: the save asks again."""
        _use_fake(monkeypatch, _fake_procedure(good_fsm()))
        other = good_fsm()
        other["description"] = "made by someone else"

        class Racing(_Fake):
            def obtain(self, goal: str, **kwargs: Any) -> Procedure:
                save_fsm(tmp_path, "n", other)
                return super().obtain(goal, **kwargs)

        monkeypatch.setattr(cli, "FSMSynthesizer", Racing)
        code = cli.main([*_BASE, "--save-fsm", "n", "--fsm-library", str(tmp_path)])
        assert code == 1 and "exists" in capsys.readouterr().err
        assert load_fsm(tmp_path, "n")["description"] == "made by someone else"

    def test_overwrite_replaces_it(self, run, tmp_path):
        self._save(run, tmp_path)
        other = good_fsm()
        other["description"] = "Collect it again"
        result = self._save(run, tmp_path, "--overwrite", replies=[_reply(other)])
        assert result.code == 0, result.err
        assert (
            load_fsm(tmp_path / "fsms", "collect")["description"] == "Collect it again"
        )

    def test_a_bad_name_is_refused_before_any_model_call(self, run, tmp_path):
        result = run(
            [],
            *_BASE,
            "--save-fsm",
            "../x",
            "--fsm-library",
            str(tmp_path),
        )
        assert result.code == 1 and "Traceback" not in result.err
        assert run.llm.requests == [] and not list(tmp_path.iterdir())

    @pytest.mark.parametrize(
        "argv",
        [
            ["--save-fsm", "n"],
            ["--fsm-library", "somewhere"],
        ],
    )
    def test_one_of_the_two_flags_alone_is_a_usage_error(self, run, argv):
        with pytest.raises(SystemExit) as exc:
            run([], *_BASE, *argv)
        assert exc.value.code == 2 and run.llm.requests == []

    def test_a_symlinked_fsm_folder_is_refused(self, run, tmp_path):
        outside = tmp_path / "outside"
        outside.mkdir()
        root = tmp_path / "root"
        root.mkdir()
        symlink_or_skip(root / "fsms", outside, target_is_directory=True)
        result = run([_reply()], *_BASE, "--save-fsm", "n", "--fsm-library", str(root))
        assert result.code == 1 and list(outside.iterdir()) == []


class TestTheEntryModule:
    def test_python_dash_m_runs_it_and_main_cli_exits_with_the_code(self):
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "-m", "fsm_llm.synthesis", "--help"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
            cwd=Path(__file__).resolve().parents[2],
        )
        assert proc.returncode == 0, proc.stderr
        assert "--return-key" in proc.stdout and "--save-fsm" in proc.stdout

    def test_it_is_not_loaded_by_importing_the_package(self):
        import subprocess
        import sys

        code = "import sys, fsm_llm.synthesis; print('fsm_llm.synthesis.__main__' in sys.modules)"
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert proc.stdout.strip() == "False", proc.stderr
