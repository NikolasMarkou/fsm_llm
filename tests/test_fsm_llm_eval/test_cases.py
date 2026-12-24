"""Tests for fsm_llm.eval.cases and ``fsm-llm-eval run`` (offline, mock LLM).

The fixture FSM moves ``start -> done`` only when Pass 1 extracts ``name``, so
the same case passes with ``extraction_data={"name": "Ada"}`` and fails with an
empty extraction. Both outcomes are asserted: a suite that only ever sees
passing trials cannot tell a working checker from one that checks nothing.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import ClassVar

import pytest

from fsm_llm import ModelNotConfiguredError
from fsm_llm.eval import (
    ConversationCase,
    EvalConfig,
    EvalConfigError,
    EvalDatasetError,
    Expectations,
    TrialResult,
    check_expectations,
    load_cases,
    run_case_trial,
    run_cases,
    run_dataset,
)
from fsm_llm.eval import __main__ as cli
from fsm_llm.eval import cases as cases_mod
from fsm_llm.testing import MockLLM2Interface

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAMPLE_DATASET = _REPO_ROOT / "evaluation" / "datasets" / "simple_greeting_cases.json"


def _name_fsm() -> dict:
    return {
        "name": "NameBot",
        "description": "Asks for a name, then says goodbye",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "Ask for the name",
                "conversation": {
                    "purpose": "Learn the user's name",
                    "extraction_instructions": "Extract the user's name as 'name'",
                    "response_instructions": "Ask for the user's name",
                    "required_context_keys": ["name"],
                },
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "The name is known",
                        "priority": 0,
                        "conditions": [
                            {
                                "description": "name extracted",
                                "requires_context_keys": ["name"],
                                "logic": {"!!": [{"var": "name"}]},
                            }
                        ],
                    }
                ],
            },
            "done": {
                "id": "done",
                "description": "Goodbye",
                "conversation": {
                    "purpose": "Close the conversation",
                    "response_instructions": "Say goodbye",
                },
            },
        },
    }


_FULL_EXPECT = {
    "final_state": "done",
    "visited_states": ["start", "done"],
    "context": {"name": "Ada"},
    "context_keys": ["name"],
    "responses_contain": ["HOW CAN I HELP"],
    "ended": True,
}


def _case(**overrides) -> ConversationCase:
    raw = {
        "id": "name_case",
        "fsm": _name_fsm(),
        "turns": ["I am Ada"],
        "expect": _FULL_EXPECT,
    }
    raw.update(overrides)
    return ConversationCase.model_validate(raw)


def _factory(extraction: dict):
    return lambda: MockLLM2Interface(extraction_data=dict(extraction))


def _passing():
    return _factory({"name": "Ada"})


def _failing():
    return _factory({})


def _write(path: Path, obj) -> Path:
    path.write_text(json.dumps(obj), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class TestLoadCases:
    def test_missing_fsm_file(self, tmp_path: Path):
        path = _write(tmp_path / "d.json", [{**_case().model_dump(), "fsm": "no.json"}])
        with pytest.raises(EvalDatasetError, match="FSM file not found"):
            load_cases(path)

    def test_duplicate_ids_rejected(self, tmp_path: Path):
        path = _write(tmp_path / "d.json", [_case().model_dump()] * 2)
        with pytest.raises(EvalDatasetError, match="duplicate case id"):
            load_cases(path)

    def test_zero_cases_rejected(self, tmp_path: Path):
        with pytest.raises(EvalDatasetError, match="no cases"):
            load_cases(_write(tmp_path / "d.json", []))

    def test_bad_embedded_config_rejected(self, tmp_path: Path):
        path = _write(
            tmp_path / "d.json",
            {"config": {"trials": 0}, "cases": [_case().model_dump()]},
        )
        with pytest.raises(EvalConfigError, match="embedded config"):
            load_cases(path)

    def test_unknown_top_level_key_rejected(self, tmp_path: Path):
        path = _write(tmp_path / "d.json", {"cases": [], "extra": 1})
        with pytest.raises(EvalDatasetError, match="unknown top-level"):
            load_cases(path)

    def test_missing_dataset(self, tmp_path: Path):
        with pytest.raises(EvalDatasetError, match="not found"):
            load_cases(tmp_path / "nope.json")


# ---------------------------------------------------------------------------
# Expectation checks (pure)
# ---------------------------------------------------------------------------


def _observed() -> TrialResult:
    return TrialResult(
        case_id="c",
        trial=1,
        passed=False,
        final_state="done",
        visited_states=["start", "done"],
        responses=["Hello! How can I help you?"],
        context={"name": "Ada", "empty": None},
        ended=True,
    )


class TestCheckExpectations:
    def test_all_checks_hold(self):
        assert check_expectations(Expectations(**_FULL_EXPECT), _observed()) == []

    @pytest.mark.parametrize(
        ("expect", "fragment"),
        [
            ({"final_state": "start"}, "final_state"),
            ({"visited_states": ["middle"]}, "'middle' not visited"),
            ({"context": {"name": "Bob"}}, "context.name: expected 'Bob'"),
            ({"context": {"age": 3}}, "context.age: missing"),
            ({"context_keys": ["empty"]}, "'empty' missing or null"),
            ({"context_keys": ["absent"]}, "'absent' missing or null"),
            ({"responses_contain": ["goodbye"]}, "'goodbye' not in any response"),
            ({"ended": False}, "ended: expected False"),
        ],
    )
    def test_each_check_can_fail(self, expect, fragment):
        (failure,) = check_expectations(Expectations(**expect), _observed())
        assert fragment in failure

    def test_empty_expectations_rejected(self):
        with pytest.raises(ValueError, match="at least one check"):
            Expectations()


# ---------------------------------------------------------------------------
# One trial
# ---------------------------------------------------------------------------


class TestRunCaseTrial:
    def test_empty_extraction_fails_state_and_context(self):
        result = run_case_trial(_case(), EvalConfig(), 1, _failing())
        assert result.passed is False
        assert result.error is None
        joined = "\n".join(result.failures)
        assert "final_state: expected 'done', got 'start'" in joined
        assert "context.name: missing" in joined
        assert "ended: expected True, got False" in joined

    def test_raising_factory_is_a_failed_trial(self):
        def boom():
            raise RuntimeError("provider down")

        result = run_case_trial(_case(), EvalConfig(), 2, boom)
        assert result.passed is False
        assert result.error == "RuntimeError: provider down"
        assert result.first_failure() == "error: RuntimeError: provider down"
        assert result.trial == 2

    def test_invalid_inline_fsm_is_a_failed_trial(self):
        result = run_case_trial(_case(fsm={"name": "x"}), EvalConfig(), 1, _passing())
        assert result.passed is False
        assert result.error


# ---------------------------------------------------------------------------
# Whole runs and reports
# ---------------------------------------------------------------------------


class TestRunCases:
    def test_failing_extraction_is_reported_as_failure(self, tmp_path: Path):
        report = run_cases(
            [_case()], EvalConfig(trials=2), tmp_path, llm_interface_factory=_failing()
        )
        assert report.overall["k"] == 0
        assert "final_state" in report.cases[0]["first_failure"]
        assert report.cases[0]["failure_counts"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


@pytest.fixture
def offline_cli(monkeypatch):
    """Route the CLI's run_cases through a mock LLM chosen per test."""

    def use(factory):
        monkeypatch.setattr(
            cli,
            "run_cases",
            functools.partial(run_cases, llm_interface_factory=factory),
        )

    return use


class TestRunCli:
    def test_missing_dataset_exits_1(self, tmp_path: Path):
        assert cli.main_cli(["run", str(tmp_path / "nope.json")]) == 1

    def test_fail_under_exits_2_on_failures(self, tmp_path, offline_cli, capsys):
        offline_cli(_failing())
        path = _write(tmp_path / "d.json", [_case().model_dump()])
        out = tmp_path / "out"
        code = cli.main_cli(
            [
                "run",
                str(path),
                "--trials",
                "1",
                "--output-dir",
                str(out),
                "--fail-under",
                "100",
            ]
        )
        assert code == 2
        assert "below --fail-under" in capsys.readouterr().err
        assert (out / "results.json").is_file()
        assert (out / "summary.md").is_file()


# ---------------------------------------------------------------------------
# Review-iter-1 fixes
# ---------------------------------------------------------------------------


class TestUnsentTurns:
    def test_early_end_without_ended_expectation_fails(self):
        """Defect guarded: a case whose FSM ended early passed a final_state
        check although later turns were never sent (review NOTE 10)."""
        case = _case(turns=["I am Ada", "one more"], expect={"final_state": "done"})
        result = run_case_trial(case, EvalConfig(), 1, _passing())
        assert result.turns_sent == 1
        assert result.passed is False
        assert result.failures == [
            "turns: conversation ended with 1 of 2 turns unsent "
            "(declare expect.ended to allow it)"
        ]


class TestChecksHook:
    def test_custom_check_failures_are_recorded(self, tmp_path: Path):
        def short_greeting(trial: TrialResult) -> list[str]:
            return [] if len(trial.responses[0]) < 5 else ["greeting too long"]

        report = run_cases(
            [_case()],
            EvalConfig(trials=2),
            tmp_path,
            llm_interface_factory=_passing(),
            checks=[short_greeting],
        )
        assert report.overall["k"] == 0
        assert report.cases[0]["first_failure"] == "greeting too long"

    def test_raising_check_is_a_trial_error(self):
        def boom(_trial: TrialResult) -> list[str]:
            raise ValueError("bad check")

        result = run_case_trial(_case(), EvalConfig(), 1, _passing(), checks=[boom])
        assert result.passed is False
        assert result.error == "ValueError: bad check"


class TestRunDataset:
    def test_unknown_override_is_a_config_error(self, tmp_path: Path):
        dataset = _write(tmp_path / "d.json", [_case().model_dump()])
        with pytest.raises(EvalConfigError):
            run_dataset(dataset, trails=2)


class TestRunsNeedNoModelWithAFactory:
    """Review gate 1, concern 2: an injected factory needs no ``LLM_MODEL``."""

    @pytest.fixture(autouse=True)
    def _no_model(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LLM_MODEL", raising=False)

    def test_a_run_without_a_factory_or_a_model_raises(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """Plan ace7a8c8 D-048: no default model; nothing is built or written."""
        monkeypatch.setattr(cases_mod, "API", _CapturingAPI)
        _CapturingAPI.seen = []
        with pytest.raises(ModelNotConfiguredError):
            run_cases([_case()], EvalConfig(trials=1, workers=1), tmp_path)
        assert _CapturingAPI.seen == []
        assert list(tmp_path.iterdir()) == []

    def test_run_dataset_without_a_factory_or_a_model_raises_before_a_directory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(cases_mod, "API", _CapturingAPI)
        _CapturingAPI.seen = []
        dataset = _write(tmp_path / "d.json", [_case().model_dump()])
        out = tmp_path / "out"
        with pytest.raises(ModelNotConfiguredError):
            run_dataset(dataset, output_root=str(out), trials=1)
        assert _CapturingAPI.seen == []
        assert not out.exists()


class _CapturingAPI:
    """Stands in for ``fsm_llm.API``: records the constructor kwargs, then fails."""

    seen: ClassVar[list[dict]] = []

    @classmethod
    def from_definition(cls, _fsm, **kwargs):
        cls.seen.append(kwargs)
        raise RuntimeError("captured")

    from_file = from_definition


class TestSampleDatasetMeasuresTheModel:
    def test_do_nothing_model_fails_the_extraction_case(self, tmp_path: Path):
        """Defect guarded: the shipped sample passed 100% with a mock that
        extracts nothing, so it measured no model behaviour (review W6)."""
        cases, _ = load_cases(_SAMPLE_DATASET)
        report = run_cases(
            cases,
            EvalConfig(trials=1),
            tmp_path,
            llm_interface_factory=lambda: MockLLM2Interface(),
        )
        rates = {c["id"]: c["k"] for c in report.cases}
        assert rates["name_is_extracted"] == 0
        assert report.overall["k"] < report.overall["n"]
