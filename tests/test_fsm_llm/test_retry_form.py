"""The ``retry`` derived form: a state wraps a ``call`` with a visit bound and an
optional backoff ``wait``.
"""

from __future__ import annotations

import copy
import sys
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import FSMDefinition, State, derived_forms
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.executable_model import unwritable_forms
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry

_AWAITING = Reason.AWAITING_NOTICE
_T0 = 1_000_000.0

CALLS: list[str] = []
FAIL_TIMES = 1


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    global FAIL_TIMES
    FAIL_TIMES = 1
    yield
    CALLS.clear()


class _Clock:
    def __init__(self) -> None:
        self.now = _T0

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    from fsm_llm.engine.kinds import wait

    fake = _Clock()
    monkeypatch.setattr(wait, "time", fake)
    return fake


def _flaky() -> Any:
    """A tool that returns no usable value for its first ``FAIL_TIMES`` calls."""
    CALLS.append("flaky")
    if len(CALLS) <= FAIL_TIMES:
        return None
    return "done"


def _tools() -> ToolRegistry:
    tools = ToolRegistry()
    tools.register_function(_flaky, name="flaky", description="flaky")
    return tools


def _call(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "target": "flaky",
        "returns": {"answer": "value"},
        "on_failure": "gave_up",
    }
    config.update(overrides)
    return config


def _retry_state(attempt: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "id": "attempt",
        "description": "Try the flaky call",
        "retry": attempt
        if attempt is not None
        else {"call": _call(), "max_attempts": 3},
        "transitions": [
            {
                "target_state": "done",
                "description": "ok",
                "priority": 1,
                "conditions": [
                    {
                        "description": "ok",
                        "logic": {"==": [{"var": "call_result.status"}, "ok"]},
                    }
                ],
            },
            {
                "target_state": "gave_up",
                "description": "failed",
                "priority": 2,
                "conditions": [
                    {
                        "description": "failed or aborted",
                        "logic": {
                            "in": [
                                {"var": "call_result.status"},
                                ["failed", "aborted"],
                            ]
                        },
                    }
                ],
            },
        ],
    }


def _fsm(attempt: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "name": "Retry",
        "description": "one retry state",
        "initial_state": "attempt",
        "states": {
            "attempt": _retry_state(attempt),
            "done": {
                "id": "done",
                "description": "Done",
                "conversation": {
                    "purpose": "finish",
                    "response_instructions": "done",
                },
            },
            "gave_up": {
                "id": "gave_up",
                "description": "Gave up",
                "conversation": {
                    "purpose": "apologise",
                    "response_instructions": "sorry",
                },
            },
        },
    }


def _run(fsm: dict[str, Any], **kwargs: Any):
    api = API.from_definition(
        fsm, llm_interface=ScriptedLLM(default_response="r"), tools=_tools(), **kwargs
    )
    conv_id, _ = api.start_conversation()
    return api, conv_id


class TestRetryLoads:
    def test_a_retry_state_expands_to_the_call_a_gate(self):
        definition = FSMDefinition(**_fsm())
        assert list(definition.states) == [
            "attempt",
            "attempt__gate",
            "done",
            "gave_up",
        ]
        attempt = definition.states["attempt"]
        assert attempt.call is not None and attempt.call.target == "flaky"
        assert attempt.call.on_failure == "attempt__gate"  # rerouted from gave_up
        assert attempt.origin == "retry"
        assert definition.states["attempt__gate"].origin == "retry"
        gate_edges = definition.states["attempt__gate"].transitions
        assert [(e.target_state, e.priority) for e in gate_edges] == [
            ("attempt", 1),
            ("gave_up", 2),
        ]

    def test_the_given_dict_is_not_mutated(self):
        raw = _fsm()
        before = copy.deepcopy(raw)
        FSMDefinition(**raw)
        assert raw == before

    def test_a_definition_without_the_field_is_untouched(self):
        raw = {
            "name": "Golden",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "x",
                    "conversation": {
                        "purpose": "p",
                        "response_instructions": "hi",
                    },
                    "transitions": [{"target_state": "b", "description": "go"}],
                },
                "b": {
                    "id": "b",
                    "description": "y",
                    "conversation": {
                        "purpose": "q",
                    },
                },
            },
        }
        definition = FSMDefinition(**raw)
        assert list(definition.states) == ["a", "b"]

    def test_a_state_model_refuses_the_field(self):
        with pytest.raises(ValidationError, match="derived form"):
            State(**_retry_state())

    def test_a_model_origin_gate_refuses_the_form(self):
        assert "retry" in unwritable_forms()

    def test_every_derived_form_has_an_expander_and_a_model_gate(self):
        assert list(derived_forms.DERIVED_FORMS) == ["synthesize", "retry"]
        for form, expander in derived_forms.DERIVED_FORMS.items():
            assert callable(expander())
            assert form in unwritable_forms()

    def test_a_third_form_is_one_table_entry_and_one_expander(self, monkeypatch):
        def expand(state_id, state, data):
            plain = {name: value for name, value in state.items() if name != "twice"}
            return {state_id: plain, f"{state_id}__again": {**plain, "id": "b__again"}}

        table = {**derived_forms.DERIVED_FORMS, "twice": lambda: expand}
        monkeypatch.setattr(derived_forms, "DERIVED_FORMS", table)
        raw = {
            "name": "Plain",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "x",
                    "conversation": {
                        "purpose": "p",
                    },
                    "transitions": [
                        {"target_state": "b", "description": "go", "priority": 1},
                        {
                            "target_state": "b__again",
                            "description": "go",
                            "priority": 2,
                        },
                    ],
                },
                "b": {
                    "id": "b",
                    "description": "y",
                    "conversation": {
                        "purpose": "q",
                    },
                    "twice": True,
                },
            },
        }
        assert list(FSMDefinition(**raw).states) == ["a", "b", "b__again"]
        raw["states"]["b__again"] = {
            "id": "b__again",
            "description": "z",
            "conversation": {
                "purpose": "r",
            },
        }
        with pytest.raises(ValidationError, match="the twice form needs the state id"):
            FSMDefinition(**raw)


class TestRetryRefusals:
    def test_a_second_form_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["llm"] = {"plain": True}
        with pytest.raises(ValidationError, match="cannot also declare llm"):
            FSMDefinition(**raw)

    def test_extraction_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["conversation"] = {
            "purpose": "p",
            "required_context_keys": ["k"],
        }
        with pytest.raises(ValidationError, match="cannot also declare conversation"):
            FSMDefinition(**raw)

    def test_a_role_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["role"] = "r"
        with pytest.raises(ValidationError, match="cannot wear a role"):
            FSMDefinition(**raw)

    def test_a_terminal_retry_state_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["transitions"] = []
        with pytest.raises(ValidationError, match="cannot be terminal"):
            FSMDefinition(**raw)

    def test_a_spawn_wrapped_call_is_refused(self):
        raw = _fsm(
            {
                "call": {"target": "flaky", "on_failure": "gave_up", "spawn": True},
                "max_attempts": 2,
            }
        )
        with pytest.raises(ValidationError, match="cannot wrap a spawn"):
            FSMDefinition(**raw)

    def test_on_failure_must_be_a_transition_target(self):
        raw = _fsm({"call": _call(on_failure="nowhere"), "max_attempts": 2})
        with pytest.raises(ValidationError, match="on_failure"):
            FSMDefinition(**raw)

    def test_an_emitted_id_in_use_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt__gate"] = {
            "id": "attempt__gate",
            "description": "x",
            "conversation": {
                "purpose": "p",
            },
        }
        with pytest.raises(ValidationError, match=r"attempt__gate.*already uses"):
            FSMDefinition(**raw)

    def test_the_validator_agrees_with_the_loader(self):
        raw = _fsm({"call": _call(on_failure="nowhere"), "max_attempts": 2})
        assert not FSMValidator(raw).validate().is_valid


class TestRetryResultEdgeRule:
    def test_an_edge_that_ignores_the_result_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["transitions"].insert(
            0, {"target_state": "done", "description": "bare"}
        )
        with pytest.raises(ValidationError, match="must read"):
            FSMDefinition(**raw)


class TestRetryRuns:
    @pytest.mark.parametrize(
        ("fails", "attempts", "end", "calls"),
        [(1, 3, "done", 2), (99, 2, "gave_up", 2)],
    )
    @pytest.mark.parametrize("backoff", [None, 30])
    def test_a_call_is_retried_until_it_succeeds_or_the_attempts_are_spent(
        self, clock: _Clock, monkeypatch, fails, attempts, end, calls, backoff
    ):
        monkeypatch.setattr(sys.modules[__name__], "FAIL_TIMES", fails)
        attempt = {"call": _call(), "max_attempts": attempts}
        if backoff:
            attempt["backoff_seconds"] = backoff
        api, conv_id = _run(_fsm(attempt))
        last = api.run_until_terminal(conv_id, max_steps=40)[-1]
        if backoff:
            assert last.suspended is _AWAITING and len(CALLS) == 1
            for _ in range(attempts):
                if last.ended:
                    break
                clock.advance(backoff + 1)
                last = api.run_until_terminal(conv_id, max_steps=40)[-1]
        assert last.ended and last.state_after == end
        assert len(CALLS) == calls
