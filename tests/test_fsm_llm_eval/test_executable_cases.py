"""Dataset cases that run an executable through the ``Executable`` protocol (scripted, offline).

The document of ``_document`` ends ``ok`` with the output ``result`` only when Pass 1 extracts
it, so the same case is asserted passing and failing. One row runs a built-in strategy by id.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.executables import ExecutableRegistry, GraphExecutable
from fsm_llm.eval import (
    ConversationCase,
    EvalConfig,
    EvalDatasetError,
    TrialResult,
    load_cases,
    read_rows,
    run_case_trial,
    run_dataset,
)
from fsm_llm.eval import __main__ as cli
from fsm_llm.simulation import play
from fsm_llm.testing import MockLLM2Interface


def _fsm() -> dict[str, Any]:
    return {
        "name": "Lookup",
        "description": "Looks one value up and ends",
        "initial_state": "look",
        "states": {
            "look": {
                "id": "look",
                "description": "Look the value up",
                "purpose": "Extract the result",
                "extraction_instructions": "Extract 'result'",
                "required_context_keys": ["result"],
                "response_instructions": "Say what was found",
                "transitions": [{"target_state": "done", "description": "Looked"}],
            },
            "done": {
                "id": "done",
                "description": "End",
                "purpose": "Report",
                "response_instructions": "Report the result",
            },
        },
    }


def _document(ident: str = "lookup") -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": ident,
        "contract": {"inputs": ["topic"], "outputs": ["result"]},
        "body": {"fsm": _fsm()},
    }


def _found() -> MockLLM2Interface:
    return MockLLM2Interface(extraction_data={"result": "42"}, response_text="It is 42")


def _dataset(tmp_path: Path, **case: Any) -> Path:
    (tmp_path / "lookup.json").write_text(json.dumps(_document()), encoding="utf-8")
    raw = {
        "id": "c",
        "executable": "lookup.json",
        "inputs": {"topic": "answers"},
        "expect": {"status": "ok"},
        **case,
    }
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([raw]), encoding="utf-8")
    return path


def _trial(
    tmp_path: Path, factory: Any = _found, config: EvalConfig | None = None, **case: Any
) -> TrialResult:
    cases, _ = load_cases(_dataset(tmp_path, **case))
    return run_case_trial(cases[0], config or EvalConfig(), 1, factory)


class TestExecutableTrials:
    def test_an_envelope_file_runs_and_passes(self, tmp_path):
        trial = _trial(
            tmp_path,
            expect={
                "status": "ok",
                "context": {"result": "42"},
                "context_keys": ["result"],
                "responses_contain": ["it is 42"],
            },
        )
        assert trial.passed, trial
        assert (trial.status, trial.reason, trial.error) == ("ok", None, None)
        assert trial.context == {"result": "42"}
        assert trial.responses == ["It is 42"]
        assert (trial.final_state, trial.visited_states, trial.turns_sent) == (
            None,
            [],
            0,
        )

    def test_a_built_in_id_runs_through_the_registry(self):
        case = ConversationCase(
            id="calc",
            executable="reasoning.simple_calculator",
            inputs={"problem_statement": "6 times 7"},
            expect={"status": "ok", "context": {"calculation_result": 42}},
        )
        trial = run_case_trial(
            case,
            EvalConfig(),
            1,
            lambda: MockLLM2Interface({"calculation_expression": "6 * 7"}),
        )
        assert trial.passed, trial

    def test_the_run_goes_through_executable_run(self, tmp_path, monkeypatch):
        seen: list[tuple[str, dict[str, Any]]] = []
        real = GraphExecutable.run

        def spy(self: GraphExecutable, inputs: Any, *, context: Any = None) -> Any:
            seen.append((self.id, dict(inputs)))
            return real(self, inputs, context=context)

        monkeypatch.setattr(GraphExecutable, "run", spy)
        assert _trial(tmp_path).passed
        assert seen == [("lookup", {"topic": "answers"})]

    def test_a_wrong_output_value_fails(self, tmp_path):
        trial = _trial(tmp_path, expect={"context": {"result": "43"}})
        assert not trial.passed
        assert trial.failures == ["context.result: expected '43', got '42'"]

    def test_an_answer_without_the_text_fails(self, tmp_path):
        trial = _trial(tmp_path, expect={"responses_contain": ["forty"]})
        assert trial.failures == ["responses_contain: 'forty' not in any response"]

    def test_a_missing_output_fails_with_the_reason(self, tmp_path):
        trial = _trial(tmp_path, MockLLM2Interface)
        assert not trial.passed
        assert trial.error is None
        assert (trial.status, trial.reason) == ("failed", "return_keys_missing")
        assert "status: expected 'ok', got 'failed' (return_keys_missing)" in (
            trial.failures
        )

    def test_a_run_that_did_not_end_ok_fails_without_expect_status(self, tmp_path):
        trial = _trial(tmp_path, MockLLM2Interface, expect={"responses_contain": ["h"]})
        assert trial.failures == [
            "status: the run ended failed (return_keys_missing) "
            "(declare expect.status to allow it)"
        ]

    def test_an_expected_failure_passes(self, tmp_path):
        trial = _trial(tmp_path, MockLLM2Interface, expect={"status": "failed"})
        assert trial.passed, trial

    def test_a_provider_failure_is_a_status(self, tmp_path):
        class Down(MockLLM2Interface):
            def generate_response(self, request: Any) -> Any:
                raise LLMResponseError("down")

        trial = _trial(tmp_path, Down)
        assert not trial.passed
        assert trial.status != "ok" and trial.reason == "provider_error"

    def test_an_undeclared_input_is_a_trial_error(self, tmp_path):
        trial = _trial(tmp_path, inputs={"topic": "a", "other": "b"})
        assert not trial.passed
        assert trial.status is None
        assert trial.error is not None and "declares no input ['other']" in trial.error

    def test_a_raising_factory_is_a_trial_error(self, tmp_path):
        def factory() -> Any:
            raise RuntimeError("no interface")

        assert _trial(tmp_path, factory).error == "RuntimeError: no interface"

    def test_stop_is_asked_once_before_the_run(self, tmp_path):
        cases, _ = load_cases(_dataset(tmp_path))
        built: list[int] = []

        def factory() -> MockLLM2Interface:
            built.append(1)
            return _found()

        trial = run_case_trial(cases[0], EvalConfig(), 1, factory, stop=lambda: True)
        assert trial.error == "stopped before the run"
        assert not trial.passed and built == []

    def test_a_custom_check_sees_the_trial(self, tmp_path):
        cases, _ = load_cases(_dataset(tmp_path))
        trial = run_case_trial(
            cases[0],
            EvalConfig(),
            1,
            _found,
            checks=[lambda t: [f"saw {t.status} {t.context['result']}"]],
        )
        assert trial.failures == ["saw ok 42"]


class TestRunContextOfATrial:
    """What the trial hands to ``Executable.run``."""

    @pytest.fixture
    def contexts(self, monkeypatch) -> list[Any]:
        seen: list[Any] = []
        real = GraphExecutable.run

        def spy(self: GraphExecutable, inputs: Any, *, context: Any = None) -> Any:
            seen.append(context)
            return real(self, inputs, context=_scripted(context))

        def _scripted(context: Any) -> Any:
            import dataclasses

            return dataclasses.replace(context, llm_interface=_found())

        monkeypatch.setattr(GraphExecutable, "run", spy)
        return seen

    def test_the_injected_interface_and_the_default_budget(self, tmp_path, contexts):
        llm = _found()
        _trial(tmp_path, lambda: llm)
        assert contexts[0].llm_interface is llm
        assert contexts[0].max_seconds == 900.0
        assert isinstance(contexts[0].registry, ExecutableRegistry)
        assert contexts[0].event_log is None and contexts[0].tools is None

    def test_the_time_budget_of_the_case(self, tmp_path, contexts):
        _trial(tmp_path, max_seconds=12.5)
        assert contexts[0].max_seconds == 12.5

    def test_the_model_and_the_settings_of_the_config(self, tmp_path, contexts):
        config = EvalConfig(
            model="ollama_chat/scripted",
            temperature=0.25,
            max_tokens=77,
            llm_kwargs={"api_base": "http://127.0.0.1:9", "max_history_size": 3},
        )
        trial = _trial(tmp_path, None, config)
        assert trial.passed, trial
        llm = contexts[0].llm_interface
        assert (llm.model, llm.temperature, llm.max_tokens) == (
            "ollama_chat/scripted",
            0.25,
            77,
        )
        assert dict(contexts[0].api_settings) == {"max_history_size": 3}

    def test_an_api_setting_the_run_cannot_take_is_refused(self, tmp_path, contexts):
        config = EvalConfig(
            model="ollama_chat/scripted", llm_kwargs={"max_message_length": 10}
        )
        trial = _trial(tmp_path, None, config)
        assert trial.error is not None and "['max_message_length']" in trial.error
        assert contexts == []


class TestLoading:
    @pytest.mark.parametrize(
        ("case", "message"),
        [
            ({"fsm": _fsm()}, "exactly one of fsm and executable"),
            ({"executable": None, "inputs": {}}, "exactly one of fsm and executable"),
            ({"turns": ["hi"]}, "takes no turns and no initial_context"),
            ({"initial_context": {"a": 1}}, "takes no turns and no initial_context"),
            (
                {"expect": {"final_state": "done"}},
                "expect.final_state cannot be checked for an executable",
            ),
            (
                {"expect": {"status": "ok", "visited_states": ["look"]}},
                "expect.visited_states cannot be checked for an executable",
            ),
            (
                {"expect": {"ended": True}},
                "expect.ended cannot be checked for an executable",
            ),
            ({"expect": {"status": "fine"}}, "status"),
            ({"max_seconds": 0}, "max_seconds"),
            ({"executable": "absent.json"}, "cannot load executable"),
            ({"executable": "no_such_id"}, "no executable 'no_such_id'"),
        ],
    )
    def test_refused_at_load(self, tmp_path, case, message):
        with pytest.raises(EvalDatasetError) as caught:
            load_cases(_dataset(tmp_path, **case))
        assert message in str(caught.value)

    @pytest.mark.parametrize(
        ("extra", "message"),
        [
            ({"expect": {"status": "ok"}}, "expect.status is the status of an"),
            ({"inputs": {"a": 1}}, "belong to an executable case"),
            ({"max_seconds": 5}, "belong to an executable case"),
            ({"turns": []}, "at least one user message"),
        ],
    )
    def test_an_fsm_case_refuses_the_executable_fields(self, tmp_path, extra, message):
        raw = {
            "id": "c",
            "fsm": _fsm(),
            "turns": ["hi"],
            "expect": {"ended": True},
            **extra,
        }
        path = tmp_path / "cases.json"
        path.write_text(json.dumps([raw]), encoding="utf-8")
        with pytest.raises(EvalDatasetError, match=message):
            load_cases(path)

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("{not json", "cannot load executable"),
            (json.dumps(_fsm()), "invalid executable document"),
            (json.dumps(_document("react")), "cannot add executable"),
        ],
    )
    def test_a_file_that_is_no_executable_is_refused(self, tmp_path, text, message):
        path = _dataset(tmp_path)
        (tmp_path / "lookup.json").write_text(text, encoding="utf-8")
        with pytest.raises(EvalDatasetError, match=message):
            load_cases(path)

    def test_a_path_is_resolved_against_the_dataset_and_an_id_is_kept(self, tmp_path):
        cases, _ = load_cases(_dataset(tmp_path))
        assert cases[0].executable == str((tmp_path / "lookup.json").resolve())
        cases, _ = load_cases(_dataset(tmp_path, executable="summarize"))
        assert cases[0].executable == "summarize"


class TestRuns:
    def test_rows_hold_status_and_reason(self, tmp_path):
        report = run_dataset(
            _dataset(tmp_path),
            llm_interface_factory=_found,
            trials=2,
            workers=2,
            output_dir=str(tmp_path / "out"),
        )
        assert report.overall["k"] == report.overall["n"] == 2
        rows = read_rows(report.run_dir / "rows.jsonl")
        assert [(r["status"], r["reason"], r["context"]) for r in rows] == [
            ("ok", None, {"result": "42"})
        ] * 2

    def test_a_conversation_row_keeps_its_keys(self):
        row = TrialResult(case_id="c", trial=1, passed=True).to_row()
        assert "status" not in row and "reason" not in row

    def test_list_names_an_executable_case(self, tmp_path, capsys):
        assert cli.main_cli(["run", str(_dataset(tmp_path)), "--list"]) == 0
        assert "[executable]" in capsys.readouterr().out


class TestSimulation:
    def test_play_takes_an_api_built_from_an_executables_instance(self):
        """``fsm_llm.simulation`` is API-driven and needs no change for a graph executable."""
        executable = ExecutableRegistry().add_document(_document())
        assert isinstance(executable, GraphExecutable)
        definition = executable.instantiate().definition
        played = play(
            lambda: API.from_definition(definition, llm_interface=_found()),
            {"topic": "answers"},
            ["what is it"],
        )
        assert played.error is None and played.close_error is None
        assert played.final_state == "done" and played.ended
        assert played.context["result"] == "42"
