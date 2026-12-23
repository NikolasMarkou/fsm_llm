"""The ``fsm-llm-meta`` console script (``fsm_llm.meta.cli``).

Output to a terminal that cannot encode the artifact, and a domain error as
one stderr line.
"""

from __future__ import annotations

import io
import json
import sys
from typing import Any

import pytest

from fsm_llm.core.executable_library import load_executable_doc
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.engine.executables import bases_lookup
from fsm_llm.meta import cli as meta_cli
from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.builders.executables import agent_bases, assemble_agent
from fsm_llm.meta.constants import META_NOTES
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderResult
from fsm_llm.meta.exceptions import MetaBuilderError
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm_meta.conftest import (
    ScriptedMetaLLM,
    agent_reply,
    meta_registry,
    workflow_reply,
)


def _ascii_stream() -> io.TextIOWrapper:
    """A stream that cannot encode non-ASCII text (an ASCII terminal)."""
    return io.TextIOWrapper(io.BytesIO(), encoding="ascii", write_through=True)


class TestCliSurvivesAnUnencodableStdout:
    """F-AM-02: an artifact named "Café bot" is printed, not lost."""

    def _install(self, monkeypatch, outcome):
        class _FakeAgent:
            def __init__(self, config=None, **kwargs):
                pass

            def run_interactive(self):
                if isinstance(outcome, BaseException):
                    raise outcome
                return outcome

        monkeypatch.setattr(meta_cli, "MetaBuilderAgent", _FakeAgent)
        out, err = _ascii_stream(), _ascii_stream()
        monkeypatch.setattr(sys, "stdout", out)
        monkeypatch.setattr(sys, "stderr", err)
        monkeypatch.setattr(sys, "argv", ["fsm-llm-meta"])
        return out, err

    def test_the_artifact_is_printed_with_escapes(self, monkeypatch):
        artifact = {"name": "Café bot", "initial_state": "s", "states": {}}
        out, _ = self._install(
            monkeypatch,
            MetaBuilderResult(
                artifact=artifact,
                artifact_json=json.dumps(artifact, ensure_ascii=False),
                is_valid=True,
            ),
        )
        with pytest.raises(SystemExit) as exit_info:
            meta_cli.main_cli()
        assert exit_info.value.code == 0
        assert "Caf\\xe9 bot" in out.buffer.getvalue().decode("ascii")

    def test_a_domain_error_is_one_stderr_line_and_exit_1(self, monkeypatch):
        out, err = self._install(monkeypatch, MetaBuilderError("Café failed"))
        with pytest.raises(SystemExit) as exit_info:
            meta_cli.main_cli()
        assert exit_info.value.code == 1
        assert out.buffer.getvalue() == b""
        assert "fsm-llm-meta: error: Caf" in err.buffer.getvalue().decode("ascii")

    def test_a_bad_option_value_is_no_traceback(self, monkeypatch):
        _, err = self._install(monkeypatch, MetaBuilderError("unused"))
        monkeypatch.setattr(sys, "argv", ["fsm-llm-meta", "--temperature", "9"])
        assert meta_cli.main() == 1
        assert "fsm-llm-meta: error:" in err.buffer.getvalue().decode("ascii")


# ---------------------------------------------------------------------------
# Non-interactive and honest (plan 276ef57a step 5): --request, --type, --json,
# --library, --name, --overwrite, --repair-rounds, the spec labels, the exit codes
# ---------------------------------------------------------------------------

_MODEL = "test/model"


def _fsm(name: str = "ApptBot", **changes: Any) -> str:
    spec: dict[str, Any] = {
        "name": name,
        "description": "Books a visit",
        "persona": "A clerk",
        "states": [
            {
                "state_id": "ask_name",
                "description": "Ask the name",
                "purpose": "Learn who the patient is",
                "extraction_instructions": "Extract the patient name as 'patient'",
                "response_instructions": "Ask for the name",
                "required_context_keys": ["patient"],
            },
            {
                "state_id": "done",
                "description": "Confirm",
                "purpose": "Close",
                "extraction_instructions": "",
                "response_instructions": "Confirm the visit",
                "required_context_keys": [],
            },
        ],
        "transitions": [
            {
                "from_state": "ask_name",
                "target_state": "done",
                "description": "Name known",
                "when": {"key": "patient", "op": "exists", "value": ""},
            }
        ],
    }
    spec.update(changes)
    return json.dumps(spec)


_BAD_FSM = _fsm(
    transitions=[
        {"from_state": "ask_name", "target_state": "nowhere", "description": "lost"}
    ]
)
_WORKFLOW = workflow_reply(
    ("a", "reasoning.analytical", "input"),
    ("b", "reasoning.critical", "a"),
    name="Flow",
)

_AGENT = agent_reply("plan_execute", "Plan the work: {{request}}", name="Researcher")


class _Cli:
    """Runs ``meta_cli.main`` against a scripted model, with ``stdin`` text and captured output."""

    def __init__(self, monkeypatch, capsys, llm: ScriptedMetaLLM, stdin: str = ""):
        self.llm, self.capsys = llm, capsys
        real = MetaBuilderAgent

        def factory(config=None, **kwargs):
            return real(config=config, llm_interface=llm, **kwargs)

        monkeypatch.setattr(meta_cli, "MetaBuilderAgent", factory)
        monkeypatch.setattr(sys, "stdin", io.StringIO(stdin))  # no terminal

    def __call__(self, *argv: str) -> tuple[int, str, str]:
        code = meta_cli.main(["--model", _MODEL, *argv])
        captured = self.capsys.readouterr()
        return code, captured.out, captured.err


@pytest.fixture
def cli(monkeypatch, capsys):
    def make(llm: ScriptedMetaLLM, stdin: str = "") -> _Cli:
        return _Cli(monkeypatch, capsys, llm, stdin)

    return make


class TestRemovedFlags:
    def test_a_design_chat_flag_is_a_usage_error(self, capsys):
        for argv in (["--chat"], ["--edit", "x"], ["--resume", "x"]):
            with pytest.raises(SystemExit) as info:
                meta_cli.main(["--model", _MODEL, *argv])
            assert info.value.code == 2
            assert (
                "unrecognized arguments: " + " ".join(argv) in capsys.readouterr().err
            )


class TestRequestAndJson:
    def test_an_empty_request_is_one_stderr_line_and_exit_1(self, cli):
        llm = ScriptedMetaLLM()
        code, out, err = cli(llm)("--request", "  ")
        assert (code, out) == (1, "")
        assert "the request is empty" in err and llm.requests == []

    def test_with_no_repair_a_bad_build_is_invalid_and_exit_1(self, cli):
        llm = ScriptedMetaLLM(builds=[_BAD_FSM])
        code, out, err = cli(llm)("--request", "r", "--type", "fsm", "--json")
        report = json.loads(out)
        assert code == 1 and report["is_valid"] is False
        assert report["runnable"] is False and report["validation_errors"]
        assert "validation errors" in err


_SILENT_END = _fsm(
    states=[
        {
            "state_id": "ask_name",
            "description": "Ask the name",
            "purpose": "Learn who the patient is",
            "extraction_instructions": "Extract the patient name as 'patient'",
            "response_instructions": "Ask for the name",
            "required_context_keys": ["patient"],
        },
        {
            "state_id": "done",
            "description": "Confirm",
            "purpose": "Close",
            "response_instructions": "",
        },
    ]
)


class TestStrict:
    """``--strict`` (plan 276ef57a step 18): any warning of the build is a failed run."""

    def test_an_invalid_build_is_still_the_invalid_message_under_strict(self, cli):
        c = cli(ScriptedMetaLLM(builds=[_BAD_FSM]))
        code, _, err = c("--request", "r", "--type", "fsm", "--strict")
        assert code == 1 and "validation errors" in err and "--strict:" not in err


class TestHonestLabels:
    def test_an_invalid_build_is_not_runnable_and_gets_no_note(self, cli):
        bad = workflow_reply(("a", "made_up", "input"))
        code, out, err = cli(ScriptedMetaLLM(builds=[bad]))(
            "--request", "r", "--type", "workflow", "--json"
        )
        report = json.loads(out)
        assert code == 1 and report["is_valid"] is False
        assert report["runnable"] is False
        assert "made_up" in " ".join(report["validation_errors"])
        assert "Note: the workflow" not in err

    def test_the_review_text_makes_no_approval_offer_and_labels_the_agent(self):
        from fsm_llm.meta.prompts import build_review_presentation

        _, draft = assemble_agent(
            "A",
            "d",
            "plan_execute",
            "Plan: {{request}}",
            {},
            agent_bases(meta_registry()),
            bases_lookup(meta_registry()),
        )
        text = build_review_presentation(draft, ArtifactType.AGENT)
        assert "approve" not in text.lower()
        assert META_NOTES["agent"] in text
        assert "start a new build" in text


class TestLibrarySave:
    def test_an_existing_name_is_refused_before_any_model_call(self, cli, tmp_path):
        args = ("--request", "r", "--type", "fsm", "--library", str(tmp_path))
        cli(ScriptedMetaLLM(builds=[_fsm("First")]))(*args, "--name", "appt")
        before = (tmp_path / "fsms" / "appt.json").read_text(encoding="utf-8")
        llm = ScriptedMetaLLM(builds=[_fsm("Second")])
        code, out, err = cli(llm)(*args, "--name", "appt")
        assert (code, out) == (1, "")
        assert "already exists" in err and "--overwrite" in err
        assert llm.requests == []  # the refusal comes before the first call
        assert (tmp_path / "fsms" / "appt.json").read_text(encoding="utf-8") == before

    def test_the_librarys_own_refusal_still_ends_in_exit_1_if_the_early_check_misses(
        self, cli, tmp_path, monkeypatch
    ):
        args = ("--request", "r", "--type", "fsm", "--library", str(tmp_path))
        cli(ScriptedMetaLLM(builds=[_fsm("First")]))(*args, "--name", "appt")
        before = (tmp_path / "fsms" / "appt.json").read_text(encoding="utf-8")
        monkeypatch.setattr(meta_cli, "_preflight", lambda args, reserved: None)
        code, out, err = cli(ScriptedMetaLLM(builds=[_fsm("Second")]))(
            *args, "--name", "appt", "--json"
        )
        assert code == 1 and json.loads(out)["saved_to"] is None
        assert "not saved" in err and "named appt exists" in err
        assert (tmp_path / "fsms" / "appt.json").read_text(encoding="utf-8") == before

    def test_a_bad_name_is_refused_before_any_model_call(self, cli, tmp_path):
        llm = ScriptedMetaLLM(builds=[_fsm()])
        code, _, err = cli(llm)(
            "--request", "r", "--library", str(tmp_path), "--name", "../escape"
        )
        assert code == 1 and "library name" in err and llm.requests == []

    def test_an_existing_executable_is_refused_before_the_first_call_and_overwrite_replaces(
        self, cli, tmp_path
    ):
        args = ("--request", "r", "--type", "workflow", "--library", str(tmp_path))
        cli(ScriptedMetaLLM(builds=[_WORKFLOW]))(*args, "--name", "w")
        before = (tmp_path / "executables" / "w.json").read_text(encoding="utf-8")
        llm = ScriptedMetaLLM(builds=[_WORKFLOW])
        code, out, err = cli(llm)(*args, "--name", "w")
        assert (code, out) == (1, "") and llm.requests == []
        assert "already exists" in err and "--overwrite" in err
        assert (tmp_path / "executables" / "w.json").read_text(
            encoding="utf-8"
        ) == before
        changed = workflow_reply(("only", "reasoning.critical", "input"), name="Other")
        code, _, _ = cli(ScriptedMetaLLM(builds=[changed]))(
            *args, "--name", "w", "--overwrite"
        )
        assert code == 0 and load_executable_doc(tmp_path, "w")["name"] == "Other"

    def test_a_refused_executable_save_is_exit_1_and_saved_to_stays_null(
        self, cli, tmp_path, monkeypatch
    ):
        def boom(*a, **k):
            raise LibraryError("disk is full", code="io")

        monkeypatch.setattr(meta_cli, "save_executable", boom)
        code, out, err = cli(ScriptedMetaLLM(builds=[_WORKFLOW]))(
            "--request", "r", "--type", "workflow", "--json",
            "--library", str(tmp_path), "--name", "w",
        )  # fmt: skip
        report = json.loads(out)
        assert code == 1 and report["saved_to"] is None and report["is_valid"] is True
        assert "not saved: disk is full" in err
        assert not (tmp_path / "executables").exists()

    def test_an_invalid_workflow_is_not_saved(self, cli, tmp_path):
        bad = workflow_reply(("a", "no.such.executable", "input"))
        code, _, err = cli(ScriptedMetaLLM(builds=[bad] * 4))(
            "--request", "r", "--type", "workflow", "--library", str(tmp_path),
            "--name", "w",
        )  # fmt: skip
        assert code == 1 and "validation errors" in err
        assert not (tmp_path / "executables").exists()

    def test_a_symlinked_executables_directory_is_not_written_through(
        self, cli, tmp_path
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        lib = tmp_path / "lib"
        lib.mkdir()
        symlink_or_skip(lib / "executables", outside)
        llm = ScriptedMetaLLM(builds=[_WORKFLOW])
        code, _, err = cli(llm)(
            "--request", "r", "--type", "workflow", "--library", str(lib), "--name", "w"
        )
        assert code == 1 and "link or escape" in err
        assert list(outside.iterdir()) == []

    def test_an_invalid_build_is_not_saved(self, cli, tmp_path):
        code, _, _ = cli(ScriptedMetaLLM(builds=[_BAD_FSM]))(
            "--request",
            "r",
            "--type",
            "fsm",
            "--library",
            str(tmp_path),
            "--name",
            "bad",
        )
        assert code == 1 and not (tmp_path / "fsms").exists()

    def test_an_invalid_result_is_not_saved_even_if_its_artifact_loads(
        self, tmp_path, monkeypatch, capsys
    ):
        # an artifact the loader accepts, which the flow check may still fault
        built = MetaBuilderAgent(llm_interface=ScriptedMetaLLM(builds=[_fsm()]))
        loads = built.run("r", artifact_type="fsm").artifact

        class _Faulted:
            def __init__(self, config=None, **kwargs):
                pass

            def run(self, task, artifact_type=None):
                return MetaBuilderResult(
                    artifact=loads,
                    artifact_json=json.dumps(loads),
                    is_valid=False,
                    validation_errors=["trap [ask_name]: no way out"],
                )

        monkeypatch.setattr(meta_cli, "MetaBuilderAgent", _Faulted)
        argv = ["--model", _MODEL, "--request", "r", "--library", str(tmp_path)]
        assert meta_cli.main([*argv, "--name", "flow", "--json"]) == 1
        report = json.loads(capsys.readouterr().out)
        assert report["saved_to"] is None and not (tmp_path / "fsms").exists()

    def test_a_failed_save_is_exit_1_and_saved_to_stays_null(
        self, cli, tmp_path, monkeypatch
    ):
        def boom(*a, **k):
            raise LibraryError("disk is full", code="io")

        monkeypatch.setattr(meta_cli, "save_fsm", boom)
        code, out, err = cli(ScriptedMetaLLM(builds=[_fsm()]))(
            "--request",
            "r",
            "--type",
            "fsm",
            "--json",
            "--library",
            str(tmp_path),
            "--name",
            "appt",
        )
        report = json.loads(out)
        assert code == 1 and report["saved_to"] is None and report["is_valid"] is True
        assert "not saved: disk is full" in err
