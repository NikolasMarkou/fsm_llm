"""The ``fsm-llm-meta`` console script (``fsm_llm.agents.meta_cli``).

Output to a terminal that cannot encode the artifact, and a domain error as
one stderr line.
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents import meta_cli
from fsm_llm.agents.constants import META_NOTES
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderResult
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.agents.meta_builders.executables import (
    agent_bases,
    assemble_agent,
    bases_lookup,
    default_registry,
)
from fsm_llm.core.definitions.executable import adapter_label
from fsm_llm.core.executable_library import list_executables, load_executable_doc
from fsm_llm.core.fsm_library import LibraryError, load_fsm
from fsm_llm.engine.executables.directory import load_directory_registry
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


class TestRequestAndJson:
    def test_json_stdout_is_exactly_one_object_and_the_prose_is_on_stderr(self, cli):
        c = cli(ScriptedMetaLLM(builds=[_fsm()]))
        code, out, err = c("--request", "book visits", "--type", "fsm", "--json")
        assert code == 0
        report = json.loads(out)  # the whole of stdout is one JSON document
        assert set(report) == {
            "artifact_type",
            "is_valid",
            "runnable",
            "validation_errors",
            "validation_warnings",
            "artifact",
            "saved_to",
            "model",
            "repair_rounds_used",
            "note",
            "strict",
        }
        assert report["strict"] == {"enabled": False, "failed": False}
        assert report["artifact_type"] == "fsm"
        assert report["is_valid"] is True and report["runnable"] is True
        assert report["model"] == _MODEL
        assert report["saved_to"] is None and report["note"] is None
        assert report["artifact"]["name"] == "ApptBot"
        assert "Artifact type: fsm" in err and "=" * 10 in err
        assert "Artifact type" not in out

    def test_stray_prints_of_the_run_never_reach_a_json_stdout(
        self, monkeypatch, capsys
    ):
        class _Noisy:
            def __init__(self, config=None, **kwargs):
                pass

            def run(self, task, artifact_type=None):
                print("progress: working")
                return MetaBuilderResult(
                    artifact={"name": "x"}, artifact_json="{}", is_valid=True
                )

        monkeypatch.setattr(meta_cli, "MetaBuilderAgent", _Noisy)
        assert meta_cli.main(["--model", _MODEL, "--request", "r", "--json"]) == 0
        captured = capsys.readouterr()
        assert json.loads(captured.out)["artifact"] == {"name": "x"}
        assert "progress: working" in captured.err

    def test_a_request_needs_no_terminal_and_never_prompts(self, cli, monkeypatch):
        monkeypatch.setattr(
            "builtins.input",
            lambda *a: pytest.fail("a --request run must not prompt"),
        )
        c = cli(ScriptedMetaLLM(builds=[_fsm()]), stdin="")
        code, out, _ = c("--request", "book visits", "--type", "fsm")
        assert code == 0
        assert "Generated artifact JSON:" in out and '"ApptBot"' in out

    def test_a_dash_reads_the_request_from_stdin(self, cli):
        llm = ScriptedMetaLLM(builds=[_fsm()])
        c = cli(llm, stdin="a bot that books visits\n")
        code, _, _ = c("--request", "-", "--type", "fsm", "--json")
        assert code == 0
        (build,) = llm.build_requests()
        assert "a bot that books visits" in json.dumps(build.messages)

    def test_an_empty_request_is_one_stderr_line_and_exit_1(self, cli):
        llm = ScriptedMetaLLM()
        code, out, err = cli(llm)("--request", "  ")
        assert (code, out) == (1, "")
        assert "the request is empty" in err and llm.requests == []

    def test_the_type_is_the_flags_and_fsm_without_it(self, cli):
        llm = ScriptedMetaLLM(builds=[_fsm()])
        code, out, _ = cli(llm)("--request", "a research agent", "--json")
        assert code == 0 and json.loads(out)["artifact_type"] == "fsm"
        llm = ScriptedMetaLLM(builds=[_WORKFLOW])
        code, out, _ = cli(llm)("--request", "r", "--type", "workflow", "--json")
        assert code == 0 and json.loads(out)["artifact_type"] == "workflow"

    def test_the_repair_rounds_flag_reaches_the_build_loop(self, cli):
        llm = ScriptedMetaLLM(builds=[_BAD_FSM, _fsm()])
        code, out, _ = cli(llm)(
            "--request", "r", "--type", "fsm", "--json", "--repair-rounds", "1"
        )
        report = json.loads(out)
        assert (code, report["is_valid"], report["repair_rounds_used"]) == (0, True, 1)
        assert len(llm.build_requests()) == 2

    def test_with_no_repair_a_bad_build_is_invalid_and_exit_1(self, cli):
        llm = ScriptedMetaLLM(builds=[_BAD_FSM])
        code, out, err = cli(llm)("--request", "r", "--type", "fsm", "--json")
        report = json.loads(out)
        assert code == 1 and report["is_valid"] is False
        assert report["runnable"] is False and report["validation_errors"]
        assert "validation errors" in err

    def test_warnings_are_printed_on_stderr(self, cli):
        silent = json.loads(_fsm())
        silent["states"][1]["response_instructions"] = ""
        code, out, err = cli(ScriptedMetaLLM(builds=[json.dumps(silent)]))(
            "--request", "r", "--type", "fsm"
        )
        assert code == 0
        assert "fsm-llm-meta: warning:" in err and "no response_instructions" in err
        assert "no response_instructions" not in out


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

    def test_a_warning_without_strict_is_still_exit_0_and_saved(self, cli, tmp_path):
        c = cli(ScriptedMetaLLM(builds=[_SILENT_END]))
        code, out, err = c(
            "--request",
            "r",
            "--type",
            "fsm",
            "--json",
            "--library",
            str(tmp_path),
            "--name",
            "bot",
        )
        report = json.loads(out)
        assert code == 0 and report["validation_warnings"] and report["saved_to"]
        assert report["strict"] == {"enabled": False, "failed": False}
        assert "warning:" in err

    def test_with_strict_a_warning_is_exit_1_nothing_is_saved_and_json_says_so(
        self, cli, tmp_path
    ):
        c = cli(ScriptedMetaLLM(builds=[_SILENT_END]))
        code, out, err = c(
            "--request",
            "r",
            "--type",
            "fsm",
            "--json",
            "--strict",
            "--library",
            str(tmp_path),
            "--name",
            "bot",
        )
        report = json.loads(out)
        assert code == 1
        assert report["strict"] == {"enabled": True, "failed": True}
        assert report["is_valid"] is True and report["saved_to"] is None
        assert report["validation_warnings"]  # shown in --json
        assert "--strict: 1 warning(s); nothing was saved" in err
        assert not list(tmp_path.rglob("*.json"))

    def test_with_strict_the_output_file_is_not_written_either(self, cli, tmp_path):
        target = tmp_path / "out.json"
        c = cli(ScriptedMetaLLM(builds=[_SILENT_END]))
        code, _, _ = c(
            "--request", "r", "--type", "fsm", "--strict", "--output", str(target)
        )
        assert code == 1 and not target.exists()

    def test_with_strict_a_clean_build_is_exit_0_and_saved(self, cli, tmp_path):
        c = cli(ScriptedMetaLLM(builds=[_fsm()]))
        code, out, _ = c(
            "--request",
            "r",
            "--type",
            "fsm",
            "--json",
            "--strict",
            "--library",
            str(tmp_path),
            "--name",
            "bot",
        )
        report = json.loads(out)
        assert code == 0 and report["saved_to"]
        assert report["strict"] == {"enabled": True, "failed": False}

    def test_an_invalid_build_is_still_the_invalid_message_under_strict(self, cli):
        c = cli(ScriptedMetaLLM(builds=[_BAD_FSM]))
        code, _, err = c("--request", "r", "--type", "fsm", "--strict")
        assert code == 1 and "validation errors" in err and "--strict:" not in err


class TestNoBuildNoSuccess:
    def test_a_piped_session_that_never_builds_exits_1_and_names_the_trigger(self, cli):
        llm = ScriptedMetaLLM()
        c = cli(llm, stdin="I want a bot that books visits\n")
        code, _, err = c()
        assert code == 1
        assert "say 'build it'" in err and "--request" in err
        assert llm.build_requests() == []

    def test_the_json_of_a_session_that_never_built_says_so(self, cli):
        code, out, err = cli(ScriptedMetaLLM(), stdin="")("--json")
        report = json.loads(out)
        assert code == 1 and report["is_valid"] is False and report["artifact"] == {}
        assert "say 'build it'" in err

    def test_a_piped_session_that_builds_exits_0(self, cli):
        c = cli(ScriptedMetaLLM(builds=[_fsm()]), stdin="a visit bot\nbuild it\n")
        code, out, _ = c()
        assert code == 0 and "Generated artifact JSON:" in out


class TestHonestLabels:
    def test_a_workflow_is_labelled_a_checked_document_everywhere(self, cli):
        code, out, err = cli(ScriptedMetaLLM(builds=[_WORKFLOW]))(
            "--request", "r", "--type", "workflow", "--json"
        )
        report = json.loads(out)
        assert code == 0 and report["is_valid"] is True
        assert report["runnable"] is True
        assert report["note"] == META_NOTES["workflow"]
        assert "not proven to give a good answer" in report["note"]
        assert "Runnable: yes" in err
        assert f"the workflow is a {META_NOTES['workflow']}" in err
        assert (
            "the workflow is a checked executable document" in err
        )  # no "a executable"
        assert adapter_label(report["artifact"]) == "fsm"

    def test_an_agent_is_labelled_a_prompt_over_a_pattern_in_text_mode_too(self, cli):
        code, out, _ = cli(ScriptedMetaLLM(builds=[_AGENT]))(
            "--request", "r", "--type", "agent"
        )
        assert code == 0
        assert "Runnable: yes" in out
        assert "prompt over a fixed pattern" in out
        assert "not a tool-using agent" in out and "flaky" in out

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

    def test_the_agent_document_names_no_model(self, cli):
        _, out, _ = cli(ScriptedMetaLLM(builds=[_AGENT]))(
            "--request", "r", "--type", "agent", "--json"
        )
        artifact = json.loads(out)["artifact"]
        assert adapter_label(artifact) == "pattern" and "model" not in json.dumps(
            artifact
        )
        assert "gpt-4o-mini" not in out

    def test_no_help_or_docstring_names_the_cloud_model(self, capsys):
        with pytest.raises(SystemExit):
            meta_cli.main(["--help"])
        assert "gpt-4o-mini" not in capsys.readouterr().out
        assert "gpt-4o-mini" not in (meta_cli.__doc__ or "")

    def test_the_review_text_makes_no_approval_offer_and_labels_the_agent(self):
        from fsm_llm.agents.meta_prompts import build_review_presentation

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
    def test_a_valid_fsm_is_saved_and_listed_in_the_json(self, cli, tmp_path):
        code, out, _ = cli(ScriptedMetaLLM(builds=[_fsm()]))(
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
        target = tmp_path / "fsms" / "appt.json"
        assert code == 0 and report["saved_to"] == str(target.resolve())
        assert json.loads(target.read_text(encoding="utf-8"))["name"] == "ApptBot"
        assert load_fsm(tmp_path, "appt") == report["artifact"]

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

    def test_overwrite_replaces_the_file(self, cli, tmp_path):
        args = ("--request", "r", "--type", "fsm", "--library", str(tmp_path))
        cli(ScriptedMetaLLM(builds=[_fsm("First")]))(*args, "--name", "appt")
        code, _, _ = cli(ScriptedMetaLLM(builds=[_fsm("Second")]))(
            *args, "--name", "appt", "--overwrite"
        )
        assert code == 0
        assert load_fsm(tmp_path, "appt")["name"] == "Second"

    def test_a_bad_name_is_refused_before_any_model_call(self, cli, tmp_path):
        llm = ScriptedMetaLLM(builds=[_fsm()])
        code, _, err = cli(llm)(
            "--request", "r", "--library", str(tmp_path), "--name", "../escape"
        )
        assert code == 1 and "library name" in err and llm.requests == []

    def test_a_workflow_is_saved_as_an_executable_document_and_listed(
        self, cli, tmp_path
    ):
        code, out, _ = cli(ScriptedMetaLLM(builds=[_WORKFLOW]))(
            "--request", "r", "--type", "workflow", "--json",
            "--library", str(tmp_path), "--name", "flow1",
        )  # fmt: skip
        report = json.loads(out)
        target = tmp_path / "executables" / "flow1.json"
        assert code == 0 and report["saved_to"] == str(target.resolve())
        assert not (tmp_path / "fsms").exists()
        stored = load_executable_doc(tmp_path, "flow1")
        assert adapter_label(stored) == "fsm" and stored["id"] == "flow1"
        assert stored == {**report["artifact"], "id": "flow1"}  # the id is the NAME
        rows = list_executables(tmp_path)
        assert [(r["name"], r["kind"], r["valid"]) for r in rows] == [
            ("flow1", "fsm", True)
        ]

    def test_an_agent_is_saved_as_a_preset_that_loads_back(self, cli, tmp_path):
        code, out, _ = cli(ScriptedMetaLLM(builds=[_AGENT]))(
            "--request", "r", "--type", "agent", "--json",
            "--library", str(tmp_path), "--name", "researcher",
        )  # fmt: skip
        report = json.loads(out)
        assert code == 0 and report["saved_to"].endswith("researcher.json")
        stored = load_executable_doc(tmp_path, "researcher")
        assert (
            adapter_label(stored) == "pattern"
            and stored["body"]["extends"] == "plan_execute"
        )
        registry = load_directory_registry(
            tmp_path / "executables", default_registry().list(), prog="t"
        )
        assert registry.get("researcher").kind == "pattern"

    def test_the_built_ins_are_loaded_once_per_run(self, cli, tmp_path, monkeypatch):
        """One ``default_registry()`` serves the preflight, the agent, ``--executables`` and the save."""
        calls = []

        def counting():
            calls.append(1)
            return default_registry()

        monkeypatch.setattr(meta_cli, "default_registry", counting)
        own = tmp_path / "own"
        own.mkdir()
        code, out, _ = cli(ScriptedMetaLLM(builds=[_AGENT]))(
            "--request", "r", "--type", "agent", "--json", "--executables", str(own),
            "--library", str(tmp_path / "lib"), "--name", "researcher",
        )  # fmt: skip
        assert code == 0 and json.loads(out)["saved_to"].endswith("researcher.json")
        assert len(calls) == 1

    def test_a_build_with_no_type_is_an_fsm_saved_to_the_fsm_folder(
        self, cli, tmp_path
    ):
        code, out, _ = cli(ScriptedMetaLLM(builds=[_fsm()]))(
            "--request", "r", "--library", str(tmp_path), "--name", "w", "--json"
        )
        report = json.loads(out)
        assert code == 0 and Path(report["saved_to"]).as_posix().endswith("fsms/w.json")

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

    @pytest.mark.parametrize("kind", ["workflow", "agent"])
    @pytest.mark.parametrize("name", ["react", "React", "reasoning.solve"])
    def test_the_id_of_a_built_in_is_refused_in_any_case_before_the_first_call(
        self, cli, tmp_path, kind, name
    ):
        llm = ScriptedMetaLLM(builds=[_WORKFLOW])
        code, out, err = cli(llm)(
            "--request", "r", "--type", kind, "--library", str(tmp_path), "--name", name
        )
        assert (code, out) == (1, "") and llm.requests == []
        assert "built-in" in err or "library name" in err
        assert not (tmp_path / "executables").exists()

    def test_an_fsm_and_an_executable_of_one_name_do_not_collide(self, cli, tmp_path):
        args = ("--request", "r", "--library", str(tmp_path), "--name", "same")
        assert cli(ScriptedMetaLLM(builds=[_fsm()]))(*args, "--type", "fsm")[0] == 0
        code, _, _ = cli(ScriptedMetaLLM(builds=[_WORKFLOW]))(
            *args, "--type", "workflow"
        )
        assert code == 0
        assert (tmp_path / "fsms" / "same.json").is_file()
        assert (tmp_path / "executables" / "same.json").is_file()

    def test_the_save_checks_against_the_targets_the_build_was_offered(
        self, cli, tmp_path, monkeypatch
    ):
        seen: dict[str, Any] = {}
        real = meta_cli.save_executable

        def spy(root, name, doc, **kwargs):
            seen.update(kwargs)
            return real(root, name, doc, **kwargs)

        monkeypatch.setattr(meta_cli, "save_executable", spy)
        code, _, _ = cli(ScriptedMetaLLM(builds=[_WORKFLOW]))(
            "--request", "r", "--type", "workflow", "--library", str(tmp_path),
            "--name", "w", "--allow-executable", "reasoning.analytical",
            "--allow-executable", "reasoning.critical",
        )  # fmt: skip
        assert code == 0
        assert seen["allow"]["executables"] == [
            "reasoning.analytical",
            "reasoning.critical",
        ]
        assert seen["allow"]["callables"] == [] and seen["allow"]["tools"] == []
        assert "react" in seen["reserved"] and "reasoning.solve" in seen["reserved"]
        assert seen["bases"]("plan_execute") is not None and "resolver" not in seen
        assert seen["overwrite"] is False

    def test_an_agent_is_saved_against_the_bases_not_the_workflow_targets(
        self, cli, tmp_path, monkeypatch
    ):
        seen: dict[str, Any] = {}
        real = meta_cli.save_executable
        monkeypatch.setattr(
            meta_cli,
            "save_executable",
            lambda root, name, doc, **kw: (
                seen.update(kw),
                real(root, name, doc, **kw),
            )[1],
        )
        cli(ScriptedMetaLLM(builds=[_AGENT]))(
            "--request",
            "r",
            "--type",
            "agent",
            "--library",
            str(tmp_path),
            "--name",
            "a",
        )
        assert seen["allow"]["executables"] == ["plan_execute"]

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

    def test_output_still_writes_the_file(self, cli, tmp_path):
        target = tmp_path / "out.json"
        code, out, _ = cli(ScriptedMetaLLM(builds=[_fsm()]))(
            "--request", "r", "--type", "fsm", "--json", "-o", str(target)
        )
        assert code == 0 and json.loads(out)["saved_to"] == str(target.resolve())
        assert json.loads(target.read_text(encoding="utf-8"))["name"] == "ApptBot"


class TestUsageErrorsAreExit2:
    @pytest.mark.parametrize(
        "argv",
        [
            ["--type", "fsm"],
            ["--library", "x"],
            ["--name", "x"],
            ["--overwrite"],
            ["--request", "r", "--library", "x", "--name", "n", "-o", "f.json"],
            ["--request", "r", "--type", "robot"],
            ["--request", "r", "--repair-rounds", "-1"],
            ["--request", "r", "--repair-rounds", "two"],
            ["--request", "r", "--repair-rounds", "1.5"],
        ],
    )
    def test_a_flag_without_its_partner_is_a_usage_error(self, argv, capsys):
        llm = ScriptedMetaLLM()
        with pytest.raises(SystemExit) as exit_info:
            meta_cli.main(["--model", _MODEL, *argv])
        assert exit_info.value.code == 2
        captured = capsys.readouterr()
        assert captured.out == "" and llm.requests == []
        assert "validation error" not in captured.err
