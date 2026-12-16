"""The ``wait`` state form in core: what the loader takes and refuses (plan 9ee64bbc, step 8).

A wait state stops the run until a notice of its name arrives from outside, records it under its
result key and routes on that record. Core only LOADS it: this file pins the shape, the loader's
edge rule (the call kind's, in the wait wording), the version tier, the identity of a definition
that omits it, the validator's agreement, the refusal of an engine that has no executor of the
kind, and the model-origin refusals (G5 and V7). Offline; every name that is new in this step is
imported inside the test that needs it, so a row fails on its own on a tree without the form.
"""

from __future__ import annotations

import copy
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import (
    FSMDefinition,
    definition_digest,
    fsm_id_of,
    handler_only_names,
    result_key_names,
)
from fsm_llm.core.definitions.schema import newer_fields
from fsm_llm.core.state_kinds import get_kind, kind_of
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.flow import analyze_data_flow
from fsm_llm.synthesis import SynthesisPolicy
from fsm_llm.synthesis.policy import check_policy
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


class TestLoads:
    def test_a_wait_state_loads_and_is_of_the_wait_kind(self):
        from fsm_llm.core.definitions import WaitStateConfig

        state = FSMDefinition(**_definition()).states["hold"]
        assert state.kind == "wait"
        assert kind_of(state) is get_kind("wait")
        assert isinstance(state.wait, WaitStateConfig)
        assert state.wait.notice == "payment_done"
        assert state.wait.correlation_key is None
        assert state.wait.returns == {}
        assert state.wait.result_key == "wait_result"

    def test_the_full_shape_loads(self):
        config = _wait(
            correlation_key="order_id",
            returns={"receipt": "value.receipt", "payment": "value"},
            result_key="paid",
        )
        data = _definition(config)
        data["handler_only_keys"] = ["order_id"]
        for transition in data["states"]["hold"]["transitions"]:
            condition = transition["conditions"][0]
            condition["requires_context_keys"] = ["paid"]
            condition["logic"] = copy.deepcopy(condition["logic"])
            next(iter(condition["logic"].values()))[0] = {"var": "paid.status"}
        wait = FSMDefinition(**data).states["hold"].wait
        assert wait.correlation_key == "order_id"
        assert wait.returns == {"receipt": "value.receipt", "payment": "value"}
        assert wait.result_key == "paid"

    def test_the_config_is_frozen(self):
        wait = FSMDefinition(**_definition()).states["hold"].wait
        with pytest.raises(ValidationError):
            wait.notice = "other"

    def test_the_result_key_is_handler_only(self):
        definition = FSMDefinition(**_definition())
        assert "wait_result" in result_key_names(definition)
        assert "wait_result" in handler_only_names(definition)

    def test_a_definition_that_omits_it_keeps_its_dump_and_its_fsm_id(self):
        dump = FSMDefinition(**_definition()).model_dump(exclude_defaults=True)
        assert dump["states"]["hold"]["wait"] == {
            "notice": "payment_done",
            "on_failure": "sorry",
        }
        assert "wait" not in dump["states"]["done"]
        plain = {
            "name": "Hold",
            "description": "A definition with no wait state",
            "initial_state": "hold",
            "states": {
                "hold": {
                    "id": "hold",
                    "description": "Ask",
                    "purpose": "Ask for the order",
                    "transitions": [{"target_state": "done", "description": "always"}],
                },
                "done": {"id": "done", "description": "d", "purpose": "p"},
            },
        }
        definition = FSMDefinition(**plain)
        # the id and digest the parent commit (7ad75cb1) gives the same definition
        assert fsm_id_of(definition) == "fsm_Hold_6e9a9228"
        assert definition_digest(definition) == (
            "6e9a9228e17d9b35973f374421f492f99387c406b039744b52c2124e0b1f50e9"
        )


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

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("llm", {"response_format_key": "_format"}),
            ("synthesize", {"goal": "g", "return_keys": ["r"], "on_failure": "sorry"}),
            ("call", {"target": "t", "on_failure": "sorry"}),
            ("parallel", {"map": {"over": "xs", "target": "t"}, "on_failure": "sorry"}),
        ],
        ids=["llm", "synthesize", "call", "parallel"],
    )
    def test_a_state_cannot_hold_a_wait_and_another_form(self, field, value):
        # a synthesize state is refused by its own form, the others by the wait kind
        with pytest.raises(ValueError, match="state cannot also declare"):
            FSMDefinition(**_definition(**{field: value}))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("required_context_keys", ["order_id"]),
            ("extraction_instructions", "Extract the order id"),
            (
                "field_extractions",
                [{"field_name": "order_id", "extraction_instructions": "the id"}],
            ),
        ],
        ids=["required", "instructions", "fields"],
    )
    def test_a_wait_state_declares_no_extraction(self, field, value):
        with pytest.raises(ValueError, match="wait state cannot also declare"):
            FSMDefinition(**_definition(**{field: value}))

    def test_a_wait_state_takes_no_role(self):
        data = _definition(role="cashier")
        data["roles"] = {"cashier": {"persona": "p"}}
        with pytest.raises(ValueError, match="role"):
            FSMDefinition(**data)

    def test_a_wait_state_may_speak_and_set_on_arrival(self):
        """A wait is a form beside the arrival fields and the reply: a static `say` or a
        `set` is allowed (the state is not silent by force)."""
        state = FSMDefinition(
            **_definition(say="Waiting for your payment.", set={"asked": True})
        ).states["hold"]
        assert state.kind == "wait"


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

    def test_a_return_key_may_not_be_a_result_or_handler_only_key(self):
        data = _with_a_call_state(_definition(_wait(returns={"call_result": "value"})))
        with pytest.raises(ValueError, match="returns entry 'call_result' collides"):
            FSMDefinition(**data)
        data = _definition(_wait(returns={"approved": "value"}))
        data["handler_only_keys"] = ["approved"]
        with pytest.raises(ValueError, match="a handler_only_keys entry"):
            FSMDefinition(**data)

    def test_the_correlation_key_may_not_be_a_result_key_of_another_state(self):
        data = _with_a_call_state(_definition(_wait(correlation_key="call_result")))
        with pytest.raises(ValueError, match="inputs entry 'call_result' collides"):
            FSMDefinition(**data)

    def test_the_probe_definition_with_a_call_state_loads(self):
        """The two refusals above are the wait's own: the same definition with a plain wait
        loads."""
        FSMDefinition(**_with_a_call_state(_definition()))

    def test_the_correlation_key_may_be_a_handler_only_key(self):
        data = _definition(_wait(correlation_key="order_id"))
        data["handler_only_keys"] = ["order_id"]
        state = FSMDefinition(**data).states["hold"]
        assert state.wait.correlation_key == "order_id"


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

    @pytest.mark.parametrize("channel", list(_CHANNELS))
    def test_a_key_that_is_not_listed_is_refused_whatever_extracts_it(self, channel):
        """Kills: a rule that enumerates the extraction channels (the bulk reply of
        `extraction_instructions` was missed: such a key loaded and the model wrote it)."""
        with pytest.raises(
            ValueError, match="correlation must be host-owned"
        ) as raised:
            FSMDefinition(**self._data(channel))
        assert "is not in handler_only_keys" in str(raised.value)

    def test_a_key_that_is_not_listed_is_refused_even_when_nothing_extracts_it(self):
        """The rule reads the list, not the extractions: a later edit that adds an extraction
        cannot open the channel. Kills: a rule that judges only the channels it can name."""
        with pytest.raises(ValueError, match="is not in handler_only_keys"):
            FSMDefinition(**_definition(_wait(correlation_key="order_id")))

    @pytest.mark.parametrize(
        "channel", [name for name in _CHANNELS if "classif" not in name]
    )
    def test_a_listed_key_loads_with_every_plain_extraction_of_it(self, channel):
        """Green on the parent by design: `handler_only_keys` is how an author says the host
        writes the key, and the bulk and per-field channels drop it."""
        data = self._data(channel, handler_only=True)
        assert FSMDefinition(**data).states["hold"].wait.correlation_key == "order_id"

    def test_a_classification_of_the_key_is_refused_even_when_it_is_listed(self):
        """A classification still writes a listed key (D-002 of plan 52ce5464). Kills: a rule
        that lets the listing close the classification channel too."""
        data = self._data("classification_extractions", handler_only=True)
        with pytest.raises(ValueError, match="is classified by 'done'"):
            FSMDefinition(**data)

    def test_the_structural_rules_of_the_call_kind_still_speak_first(self):
        """A key that is also a result key reports that, not the missing listing."""
        data = _with_a_call_state(_definition(_wait(correlation_key="call_result")))
        with pytest.raises(ValueError, match="inputs entry 'call_result' collides"):
            FSMDefinition(**data)

    def test_an_extraction_of_another_key_loads_and_no_key_needs_no_listing(self):
        data = _owned()
        data["states"]["done"]["required_context_keys"] = ["note"]
        FSMDefinition(**data)
        data = _definition(_wait())
        data["states"]["done"]["required_context_keys"] = ["order_id"]
        FSMDefinition(**data)  # no correlation key: nothing to own

    def test_a_listed_key_is_not_written_by_the_bulk_extraction_of_a_run(self):
        """The P2 repro at run time: the user names an order, the model extracts it as
        `order_id`, and the bulk channel drops it (the key is listed), so the notice meant for
        that order is not taken. Kills: a definition whose key the model can write."""
        data = _owned()
        data["states"]["ask"] = {
            "id": "ask",
            "description": "Ask for the order",
            "purpose": "Ask for the order number",
            "extraction_instructions": "Extract the order number as 'order_id'.",
            "response_instructions": "Ask for the order number.",
            "transitions": [{"target_state": "hold", "description": "go"}],
        }
        data["initial_state"] = "ask"
        llm = ScriptedLLM(default_response="r", extraction_data={"order_id": "o-1"})
        api = API.from_definition(data, llm_interface=llm)
        cid, _ = api.start_conversation({})
        api.converse("my order is o-1", cid)
        assert api.get_data(cid).get("order_id") is None
        assert api.get_current_state(cid) == "hold"
        api.notify(cid, "paid", {"receipt": "R"}, correlation="o-1")
        assert api.get_suspension(cid) is not None  # still waiting: not taken
        assert len(api._inbox[cid]) == 1
        api.close()


class TestTheVersionTier:
    def test_wait_is_a_5_0_field_and_an_older_declared_version_is_reported(self):
        data = _definition()
        data["version"] = "4.4"
        findings = newer_fields(FSMDefinition(**data))
        assert {(f.model, f.field) for f in findings} >= {("State", "wait")}

    def test_the_default_version_reports_nothing(self):
        assert newer_fields(FSMDefinition(**_definition())) == ()


class TestDataFlow:
    def test_the_correlation_key_is_a_read_that_must_be_declared(self):
        definition = FSMDefinition(**_owned())
        codes = {f.code: f for f in analyze_data_flow(definition)}
        assert "undeclared-input" in codes
        assert "order_id" in codes["undeclared-input"].message
        assert not analyze_data_flow(definition, inputs=["order_id"])

    def test_a_returned_key_counts_as_produced(self):
        """A gate after the wait reads `receipt`: declared on the path only by the wait's
        `returns` (the control without it keeps the `undeclared-read` finding)."""

        def gated(returns: dict[str, str]) -> FSMDefinition:
            data = _definition(_wait(returns=returns))
            data["states"]["done"]["transitions"] = [
                {
                    "target_state": "fin",
                    "description": "paid in full",
                    "conditions": [
                        {
                            "description": "a receipt",
                            "logic": {"==": [{"var": "receipt"}, "r1"]},
                        }
                    ],
                }
            ]
            data["states"]["fin"] = {"id": "fin", "description": "f", "purpose": "p"}
            return FSMDefinition(**data)

        assert analyze_data_flow(gated({"receipt": "value.receipt"})) == []
        assert [f.code for f in analyze_data_flow(gated({}))] == ["undeclared-read"]


class TestTheValidatorAgrees:
    def test_a_good_wait_definition_is_valid_with_no_warning(self):
        result = FSMValidator(_owned()).validate()
        assert result.is_valid, result.errors
        assert result.warnings == []

    def test_an_unlisted_correlation_key_is_an_error_as_at_the_loader(self):
        """Review P2 (D-050): the validator is never stricter than the loader and never looser."""
        result = FSMValidator(_definition(_wait(correlation_key="order_id"))).validate()
        assert result.is_valid is False
        assert "is not in handler_only_keys" in result.errors[0]

    def test_a_bad_wait_definition_is_an_error_as_at_the_loader(self):
        for label, config in _refusals():
            result = FSMValidator(_definition(config)).validate()
            assert result.is_valid is False, label

    def test_an_extraction_of_the_wait_result_key_is_named_as_never_extracted(self):
        data = _definition()
        data["states"]["done"]["required_context_keys"] = ["wait_result"]
        warnings = FSMValidator(data).validate().warnings
        assert any(
            "names 'wait_result'" in w and "the wait executor" in w for w in warnings
        ), warnings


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
    @pytest.mark.parametrize(
        "config",
        [_wait(), {}, {"notice": 5}, {"returns": "evil"}, {"notice": "n", "x": 1}],
        ids=["good", "empty", "bad notice", "bad returns", "unknown key"],
    )
    def test_g5_refuses_any_wait_state_whatever_its_shape(self, config):
        data = copy.deepcopy(_definition())
        data["states"]["hold"]["wait"] = config
        codes = [f.code for f in check_policy(data, SynthesisPolicy())]
        assert "call-state" in codes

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
