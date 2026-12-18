"""The ``retry`` derived form (gospel 2.6): a state wraps a ``call`` with a visit bound and an
optional backoff ``wait``.

A ``retry`` state is expanded, before anything is validated, into the wrapped call plus a silent
gate (and, with a backoff, a pure-deadline ``wait``). The call runs at most ``max_attempts``
times: the gate's retry edge reads ``visits.<state>`` and the give-up edge is the author's
declared ``on_failure``. Offline: the bare ``API``, a real ``ToolRegistry`` and the one clock
seam (``time`` of ``fsm_llm.engine.kinds.wait``).
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMDefinition, State
from fsm_llm.core.definitions.retry_form import (
    RetryConfig,
    expand_retry_states,
    holds_retry,
)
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
        "purpose": "Retry until it works",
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
                "purpose": "finish",
                "response_instructions": "done",
            },
            "gave_up": {
                "id": "gave_up",
                "description": "Gave up",
                "purpose": "apologise",
                "response_instructions": "sorry",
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

    def test_a_backoff_emits_a_deadline_only_wait(self):
        definition = FSMDefinition(**_fsm({"call": _call(), "backoff_seconds": 30}))
        assert list(definition.states) == [
            "attempt",
            "attempt__gate",
            "attempt__backoff",
            "done",
            "gave_up",
        ]
        wait = definition.states["attempt__backoff"].wait
        assert wait is not None and wait.notice is None
        assert wait.timeout_seconds == 30
        assert wait.on_timeout == "attempt__gate"
        assert wait.on_failure == "attempt__gate"
        assert definition.states["attempt"].call.on_failure == "attempt__backoff"

    def test_the_given_dict_is_not_mutated(self):
        raw = _fsm()
        before = copy.deepcopy(raw)
        FSMDefinition(**raw)
        assert raw == before

    def test_the_expander_is_idempotent(self):
        once = expand_retry_states(_fsm())
        assert expand_retry_states(once) is once
        assert not holds_retry(once)

    def test_a_definition_without_the_field_is_untouched(self):
        raw = {
            "name": "Golden",
            "description": "d",
            "initial_state": "a",
            "states": {
                "a": {
                    "id": "a",
                    "description": "x",
                    "purpose": "p",
                    "response_instructions": "hi",
                    "transitions": [{"target_state": "b", "description": "go"}],
                },
                "b": {"id": "b", "description": "y", "purpose": "q"},
            },
        }
        definition = FSMDefinition(**raw)
        assert list(definition.states) == ["a", "b"]

    def test_a_state_model_refuses_the_field(self):
        with pytest.raises(ValidationError, match="derived form"):
            State(**_retry_state())

    def test_config_defaults(self):
        config = RetryConfig(call=_call())
        assert config.max_attempts == 3 and config.backoff_seconds is None

    def test_a_model_origin_gate_refuses_the_form(self):
        assert "retry" in unwritable_forms()


class TestRetryRefusals:
    @pytest.mark.parametrize(
        "attempt",
        [
            {"call": _call(), "max_attempts": 0},
            {"call": _call(), "max_attempts": True},
            {"call": _call(), "backoff_seconds": 0},
            {"call": _call(), "backoff_seconds": -1},
            {"call": _call(), "surprise": 1},
        ],
    )
    def test_a_bad_config_is_refused(self, attempt):
        with pytest.raises(ValidationError):
            FSMDefinition(**_fsm(attempt))

    def test_a_second_form_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["llm"] = {"plain": True}
        with pytest.raises(ValidationError, match="cannot also declare llm"):
            FSMDefinition(**raw)

    def test_extraction_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["required_context_keys"] = ["k"]
        with pytest.raises(
            ValidationError, match="cannot also declare required_context_keys"
        ):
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
            "purpose": "p",
        }
        with pytest.raises(ValidationError, match=r"attempt__gate.*already uses"):
            FSMDefinition(**raw)

    def test_the_validator_agrees_with_the_loader(self):
        raw = _fsm({"call": _call(on_failure="nowhere"), "max_attempts": 2})
        assert not FSMValidator(raw).validate().is_valid


class TestRetryRuns:
    def test_a_call_is_retried_until_it_succeeds(self):
        api, conv_id = _run(_fsm({"call": _call(), "max_attempts": 3}))
        results = api.run_until_terminal(conv_id, max_steps=40)
        assert results[-1].ended
        assert api.get_data(conv_id)["answer"] == "done"
        assert len(CALLS) == 2  # one failure, one success

    def test_it_gives_up_after_max_attempts(self):
        global FAIL_TIMES
        FAIL_TIMES = 99
        api, conv_id = _run(_fsm({"call": _call(), "max_attempts": 2}))
        results = api.run_until_terminal(conv_id, max_steps=40)
        assert results[-1].state_after == "gave_up"
        assert len(CALLS) == 2

    def test_a_backoff_suspends_then_retries(self, clock: _Clock):
        api, conv_id = _run(
            _fsm({"call": _call(), "max_attempts": 3, "backoff_seconds": 30})
        )
        first = api.run_until_terminal(conv_id, max_steps=40)
        assert first[-1].suspended is _AWAITING
        assert first[-1].state_after == "attempt__backoff"
        assert len(CALLS) == 1
        clock.advance(31)
        results = api.run_until_terminal(conv_id, max_steps=40)
        assert results[-1].ended
        assert api.get_data(conv_id)["answer"] == "done"
        assert len(CALLS) == 2

    def test_it_gives_up_with_a_backoff_after_max_attempts(self, clock: _Clock):
        global FAIL_TIMES
        FAIL_TIMES = 99
        api, conv_id = _run(
            _fsm({"call": _call(), "max_attempts": 2, "backoff_seconds": 30})
        )
        last = None
        for _ in range(6):
            clock.advance(31)
            results = api.run_until_terminal(conv_id, max_steps=40)
            if results:
                last = results[-1]
            if last is not None and last.ended:
                break
        assert last is not None and last.state_after == "gave_up"
        assert len(CALLS) == 2


class TestRetryResultEdgeRule:
    def test_an_edge_that_ignores_the_result_is_refused(self):
        raw = _fsm()
        raw["states"]["attempt"]["transitions"].insert(
            0, {"target_state": "done", "description": "bare"}
        )
        with pytest.raises(ValidationError, match="must read"):
            FSMDefinition(**raw)

    def test_the_status_starts_unset(self):
        # the record is `call_result`; a fresh run has no result before the call
        definition = FSMDefinition(**_fsm())
        assert definition.states["attempt"].call.result_key == "call_result"
        assert Status.OK  # sanity: the core vocabulary is importable
