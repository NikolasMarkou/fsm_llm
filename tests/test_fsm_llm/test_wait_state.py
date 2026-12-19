"""The ``wait`` state form in core: what the loader takes and refuses (plan 9ee64bbc, step 8).

A wait state stops the run until a notice of its name arrives from outside, records it under its
result key and routes on that record. Core only LOADS it: this file pins the shape, the loader's
edge rule (the call kind's, in the wait wording), the version tier, the identity of a definition
that omits it, the validator's agreement, the refusal of an engine that has no executor of the
kind, and the model-origin refusals (G5 and V7). Offline; every name that is new in this step is
imported inside the test that needs it, so a row fails on its own on a tree without the form.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import (
    FSMDefinition,
)
from fsm_llm.core.definitions.schema import newer_fields
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.testing import ScriptedLLM

_STATUS = {"var": "wait_result.status"}


def _edge(target: str, priority: int, logic: Any) -> dict[str, Any]:
    return {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
        "conditions": [
            {
                "description": "gate",
                "requires_context_keys": ["wait_result"],
                "logic": logic,
            }
        ],
    }


def _wait(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {"notice": "payment_done", "on_failure": "sorry"}
    config.update(overrides)
    return config


def _definition(config: dict[str, Any] | None = None, **state: Any) -> dict[str, Any]:
    hold: dict[str, Any] = {
        "id": "hold",
        "description": "Wait for the payment",
        "purpose": "Wait until the payment is confirmed",
        "wait": _wait() if config is None else config,
        "transitions": [
            _edge("done", 1, {"==": [_STATUS, "ok"]}),
            _edge("sorry", 2, {"in": [_STATUS, ["failed", "aborted"]]}),
        ],
    }
    hold.update(state)
    return {
        "name": "Hold",
        "description": "One wait state",
        "initial_state": "hold",
        "states": {
            "hold": hold,
            "done": {"id": "done", "description": "d", "purpose": "p"},
            "sorry": {"id": "sorry", "description": "s", "purpose": "p"},
        },
    }


def _owned(**state: Any) -> dict[str, Any]:
    """`_definition` with a wait keyed by `order_id`, which the definition lists in
    `handler_only_keys` (the host owns it, D-050)."""
    data = _definition(_wait(correlation_key="order_id"), **state)
    data["handler_only_keys"] = ["order_id"]
    return data


def _with_a_call_state(data: dict[str, Any]) -> dict[str, Any]:
    """*data* plus a reachable `call` state whose result key is `call_result` (`done` calls
    it, and `sorry` stays the terminal state)."""
    data["states"]["ask"] = {
        "id": "ask",
        "description": "A call",
        "purpose": "Call a target",
        "call": {"target": "t", "on_failure": "sorry"},
        "transitions": [
            {
                "target_state": "sorry",
                "description": "settled",
                "conditions": [
                    {
                        "description": "a result",
                        "requires_context_keys": ["call_result"],
                        "logic": {
                            "in": [
                                {"var": "call_result.status"},
                                ["ok", "failed", "aborted"],
                            ]
                        },
                    }
                ],
            }
        ],
    }
    data["states"]["done"]["transitions"] = [
        {"target_state": "ask", "description": "then call"}
    ]
    return data


def _refusals() -> list[tuple[str, dict[str, Any]]]:
    return [
        ("no notice", {"on_failure": "sorry"}),
        ("blank notice", _wait(notice="")),
        ("notice with a hyphen", _wait(notice="payment-done")),
        ("notice starting with a digit", _wait(notice="1st_payment")),
        ("notice not ascii", _wait(notice="café")),
        ("notice too long", _wait(notice="n" * 65)),
        ("notice not a string", _wait(notice=7)),
        ("internal correlation key", _wait(correlation_key="_order")),
        ("reserved correlation key", _wait(correlation_key="visits")),
        ("secret correlation key", _wait(correlation_key="api_token")),
        ("blank correlation key", _wait(correlation_key="")),
        ("correlation key not a string", _wait(correlation_key=["order_id"])),
        ("returns not a mapping", _wait(returns=["value"])),
        ("internal return key", _wait(returns={"_approval_granted": "value"})),
        ("reserved return key", _wait(returns={"visits": "value"})),
        ("secret return key", _wait(returns={"api_token": "value"})),
        ("return of another output", _wait(returns={"receipt": "payload"})),
        ("return of an empty field", _wait(returns={"receipt": "value."})),
        ("return of a lookalike output", _wait(returns={"receipt": "values"})),
        ("internal result key", _wait(result_key="_wait")),
        ("reserved result key", _wait(result_key="visits")),
        (
            "result key is the correlation key",
            _wait(correlation_key="order_id", result_key="order_id"),
        ),
        (
            "result key is a return key",
            _wait(returns={"paid": "value"}, result_key="paid"),
        ),
        ("no on_failure", {"notice": "payment_done"}),
        ("on_failure not a target", _wait(on_failure="elsewhere")),
        ("a timeout (not in this version)", _wait(timeout_seconds=30)),
        ("an on_timeout (not in this version)", _wait(on_timeout="sorry")),
        ("unknown key", _wait(retries=3)),
    ]


class TestRefusals:
    @pytest.mark.parametrize(
        ("label", "config"), _refusals(), ids=[label for label, _ in _refusals()]
    )
    def test_a_bad_shape_does_not_load(self, label, config):
        with pytest.raises((ValidationError, ValueError)):
            FSMDefinition(**_definition(config))


class TestTheEdgeRuleIsTheCallKinds:
    def test_an_edge_that_fires_before_the_notice_is_refused(self):
        data = _definition()
        data["states"]["hold"]["transitions"][0] = _edge(
            "done", 1, {"!=": [_STATUS, "ok"]}
        )
        with pytest.raises(ValueError, match="fires before the notice"):
            FSMDefinition(**data)

    def test_an_edge_that_reads_no_result_key_is_refused(self):
        data = _definition()
        data["states"]["hold"]["transitions"][0]["conditions"][0] = {
            "description": "another key",
            "requires_context_keys": ["order_id"],
        }
        with pytest.raises(ValueError, match="must read the wait result key"):
            FSMDefinition(**data)

    def test_the_failure_edge_must_pass_for_failed_and_aborted(self):
        data = _definition()
        data["states"]["hold"]["transitions"][1]["conditions"][0]["logic"] = {
            "==": [_STATUS, "failed"]
        }
        with pytest.raises(
            ValueError, match="no transition to 'sorry' fires when the wait"
        ):
            FSMDefinition(**data)

    def test_the_failure_edge_must_win_outright(self):
        rival = _edge("done", 1, {"in": [_STATUS, ["ok", "failed", "aborted"]]})
        data = _definition()
        data["states"]["hold"]["transitions"][0] = rival
        with pytest.raises(ValueError, match="wins over the failure edge"):
            FSMDefinition(**data)
        rival["priority"] = 2
        with pytest.raises(ValueError, match="ties with the transition"):
            FSMDefinition(**data)


class TestTheCorrelationIsHostOwned:
    """Review R10 (D-043) and review P2 (D-050): the correlation key of a wait must be listed in
    `handler_only_keys`, which every plain extraction skips (the bulk reply of
    `extraction_instructions` included), and no state may classify it, or the user whose text the
    model extracts into it would receive another run's notice."""

    _CHANNELS: ClassVar[dict[str, dict[str, Any]]] = {
        "required_context_keys": {"required_context_keys": ["order_id"]},
        "a gate's requires_context_keys": {
            "transitions": [
                {
                    "target_state": "sorry",
                    "description": "x",
                    "conditions": [
                        {"description": "y", "requires_context_keys": ["order_id"]}
                    ],
                }
            ]
        },
        "field_extractions": {
            "field_extractions": [
                {
                    "field_name": "order_id",
                    "field_type": "str",
                    "extraction_instructions": "the order",
                }
            ]
        },
        "extraction_instructions (the bulk reply)": {
            "extraction_instructions": "Extract the order number the user gives as 'order_id'."
        },
        "classification_extractions": {
            "classification_extractions": [
                {
                    "field_name": "order_id",
                    "intents": [
                        {"name": "a", "description": "first"},
                        {"name": "b", "description": "second"},
                    ],
                    "fallback_intent": "a",
                }
            ]
        },
    }

    def _data(self, channel: str, *, handler_only: bool = False) -> dict[str, Any]:
        data = _definition(_wait(correlation_key="order_id"))
        data["states"]["done"].update(self._CHANNELS[channel])
        if handler_only:
            data["handler_only_keys"] = ["order_id"]
        return data

    def test_a_key_that_is_not_listed_is_refused_even_when_nothing_extracts_it(self):
        """The rule reads the list, not the extractions: a later edit that adds an extraction
        cannot open the channel. Kills: a rule that judges only the channels it can name."""
        with pytest.raises(ValueError, match="is not in handler_only_keys"):
            FSMDefinition(**_definition(_wait(correlation_key="order_id")))

    def test_a_classification_of_the_key_is_refused_even_when_it_is_listed(self):
        """A classification still writes a listed key (D-002 of plan 52ce5464). Kills: a rule
        that lets the listing close the classification channel too."""
        data = self._data("classification_extractions", handler_only=True)
        with pytest.raises(ValueError, match="is classified by 'done'"):
            FSMDefinition(**data)


class TestTheVersionTier:
    def test_the_default_version_reports_nothing(self):
        assert newer_fields(FSMDefinition(**_definition())) == ()


class TestTheValidatorAgrees:
    def test_an_unlisted_correlation_key_is_an_error_as_at_the_loader(self):
        """Review P2 (D-050): the validator is never stricter than the loader and never looser."""
        result = FSMValidator(_definition(_wait(correlation_key="order_id"))).validate()
        assert result.is_valid is False
        assert "is not in handler_only_keys" in result.errors[0]

    def test_a_bad_wait_definition_is_an_error_as_at_the_loader(self):
        for label, config in _refusals():
            result = FSMValidator(_definition(config)).validate()
            assert result.is_valid is False, label


class TestTheEngineNeedsAnExecutor:
    """The kind sets ``requires_executor``: an engine with no executor of it refuses the
    definition (``MissingExecutorError``) instead of running the state as a conversation
    state, which would stay BLOCKED and never write a record. The module table is replaced by
    one without a ``wait`` entry, so the rows hold whether or not the engine registers one."""

    @pytest.fixture
    def no_wait_executor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from fsm_llm.core.names import NameRegistry
        from fsm_llm.engine.kinds import registry

        table: NameRegistry[Any] = NameRegistry("state_kinds")
        for name, executor in registry._EXECUTORS.items():
            if name != "wait":
                table.register(name, executor)
        monkeypatch.setattr(registry, "_EXECUTORS", table)

    def test_an_api_without_a_wait_executor_refuses_the_definition(
        self, no_wait_executor: None
    ):
        from fsm_llm.core.definitions import MissingExecutorError

        with pytest.raises(MissingExecutorError) as raised:
            API.from_definition(_definition(), llm_interface=ScriptedLLM([]))
        assert raised.value.kind == "wait"
        assert raised.value.state_id == "hold"

    def test_the_kind_has_no_conversation_fallback(self, no_wait_executor: None):
        from fsm_llm.core.definitions import MissingExecutorError
        from fsm_llm.engine.kinds import executor_for

        state = FSMDefinition(**_definition()).states["hold"]
        with pytest.raises(MissingExecutorError, match="kind 'wait'"):
            executor_for(state)


class TestModelOrigin:
    def test_v7_refuses_it_at_model_origin_and_an_operator_may_write_it(self):
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "hold",
            "body": {"fsm": _definition()},
        }
        _, model = load_executable(document, origin="model", allow={})
        _, operator = load_executable(document, origin="operator")
        assert any(
            m.startswith("[model]") and "is a wait state" in m for m in model.errors
        ), model.errors
        assert operator.errors == []
