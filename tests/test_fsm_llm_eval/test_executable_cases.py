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
from fsm_llm.engine.executables import ExecutableRegistry, GraphExecutable
from fsm_llm.eval import (
    EvalConfig,
    TrialResult,
    load_cases,
    run_case_trial,
)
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
                "conversation": {
                    "purpose": "Extract the result",
                    "extraction_instructions": "Extract 'result'",
                    "required_context_keys": ["result"],
                    "response_instructions": "Say what was found",
                },
                "transitions": [{"target_state": "done", "description": "Looked"}],
            },
            "done": {
                "id": "done",
                "description": "End",
                "conversation": {
                    "purpose": "Report",
                    "response_instructions": "Report the result",
                },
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

    def test_an_api_setting_the_run_cannot_take_is_refused(self, tmp_path, contexts):
        config = EvalConfig(
            model="ollama_chat/scripted", llm_kwargs={"max_message_length": 10}
        )
        trial = _trial(tmp_path, None, config)
        assert trial.error is not None and "['max_message_length']" in trial.error
        assert contexts == []
