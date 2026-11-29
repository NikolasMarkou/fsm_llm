"""The ``fsm-llm-meta`` console script (``fsm_llm.agents.meta_cli``).

Output to a terminal that cannot encode the artifact, and a domain error as
one stderr line.
"""

from __future__ import annotations

import io
import json
import sys
from typing import Any

import pytest

from fsm_llm.agents import meta_cli
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderResult
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.core.fsm_library import LibraryError, load_fsm
from tests.test_fsm_llm_meta.conftest import ScriptedMetaLLM


def _ascii_stream() -> io.TextIOWrapper:
    """A stream that cannot encode non-ASCII text (an ASCII terminal)."""
    return io.TextIOWrapper(io.BytesIO(), encoding="ascii", write_through=True)


class TestCliSurvivesAnUnencodableStdout:
    """F-AM-02: an artifact named "Café bot" is printed, not lost."""

    def _install(self, monkeypatch, outcome):
        class _FakeAgent:
            def __init__(self, config=None):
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
_WORKFLOW = json.dumps(
    {
        "workflow_id": "wf",
        "name": "Flow",
        "description": "d",
        "steps": [
            {
                "step_id": "a",
                "step_type": "auto_transition",
                "name": "A",
                "description": "a",
            },
            {
                "step_id": "b",
                "step_type": "auto_transition",
                "name": "B",
                "description": "b",
            },
        ],
    }
)
_AGENT = json.dumps(
    {
        "name": "Researcher",
        "description": "Searches",
        "agent_type": "react",
        "tools": [{"name": "web_search", "description": "Search the web"}],
    }
)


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
        }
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

    def test_the_type_is_fixed_by_the_flag(self, cli):
        llm = ScriptedMetaLLM(intents=["agent"], builds=[_fsm()])
        code, out, _ = cli(llm)("--request", "r", "--type", "fsm", "--json")
        assert code == 0 and json.loads(out)["artifact_type"] == "fsm"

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


class TestHonestSpecs:
    def test_a_workflow_is_labelled_a_spec_everywhere(self, cli):
        code, out, err = cli(ScriptedMetaLLM(builds=[_WORKFLOW]))(
            "--request", "r", "--type", "workflow", "--json"
        )
        report = json.loads(out)
        assert code == 0 and report["is_valid"] is True
        assert report["runnable"] is False
        assert report["note"] == "spec, not runnable by the framework yet"
        assert "Runnable: no (spec, not runnable by the framework yet)" in err
        assert (
            "the workflow artifact is a spec, not runnable by the framework yet" in err
        )

    def test_an_agent_is_labelled_a_spec_in_text_mode_too(self, cli):
        code, out, _ = cli(ScriptedMetaLLM(builds=[_AGENT]))(
            "--request", "r", "--type", "agent"
        )
        assert code == 0
        assert "Runnable: no (spec, not runnable by the framework yet)" in out
        assert "Note: the agent artifact is a spec, not runnable" in out

    def test_the_agent_config_names_the_model_the_run_used_never_a_cloud_default(
        self, cli
    ):
        _, out, _ = cli(ScriptedMetaLLM(builds=[_AGENT]))(
            "--request", "r", "--type", "agent", "--json"
        )
        config = json.loads(out)["artifact"]["config"]
        assert config["model"] == _MODEL
        assert "gpt-4o-mini" not in out

    def test_with_no_known_model_the_agent_config_has_none(self, monkeypatch):
        monkeypatch.delenv("LLM_MODEL", raising=False)
        agent = MetaBuilderAgent(llm_interface=ScriptedMetaLLM(builds=[_AGENT]))
        result = agent.run("an agent", artifact_type="agent")
        assert "model" not in result.artifact["config"]
        assert result.is_valid and "gpt-4o-mini" not in result.artifact_json

    def test_no_help_or_docstring_names_the_cloud_model(self, capsys):
        with pytest.raises(SystemExit):
            meta_cli.main(["--help"])
        assert "gpt-4o-mini" not in capsys.readouterr().out
        assert "gpt-4o-mini" not in (meta_cli.__doc__ or "")

    def test_the_review_text_makes_no_approval_offer_and_labels_a_spec(self):
        from fsm_llm.agents.meta_builders import AgentArtifactBuilder
        from fsm_llm.agents.meta_prompts import build_review_presentation

        builder = AgentArtifactBuilder().set_overview("A", "d").set_agent_type("react")
        builder.add_tool("t", "d")
        text = build_review_presentation(builder, ArtifactType.AGENT)
        assert "approve" not in text.lower()
        assert "spec, not runnable by the framework yet" in text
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
        monkeypatch.setattr(meta_cli, "_preflight", lambda args: None)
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

    def test_a_workflow_or_agent_with_a_library_is_one_error_line(self, cli, tmp_path):
        llm = ScriptedMetaLLM(builds=[_WORKFLOW])
        code, out, err = cli(llm)(
            "--request",
            "r",
            "--type",
            "workflow",
            "--library",
            str(tmp_path),
            "--name",
            "w",
        )
        assert (code, out) == (1, "")
        assert "FSMs only" in err and "spec, not runnable" in err
        assert llm.requests == [] and not (tmp_path / "fsms").exists()

    def test_a_classified_workflow_with_a_library_builds_then_refuses_the_save(
        self, cli, tmp_path
    ):
        code, out, err = cli(ScriptedMetaLLM(intents=["workflow"], builds=[_WORKFLOW]))(
            "--request", "r", "--library", str(tmp_path), "--name", "w", "--json"
        )
        report = json.loads(out)
        assert code == 1 and report["saved_to"] is None and report["is_valid"] is True
        assert "FSMs only" in err and not (tmp_path / "fsms").exists()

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
