"""Schema 5.0 and the arrival fields of a state (One Graph plan 31d45e86, step 3).

``State.set``, ``clear``, ``say``, ``result`` and ``origin`` are model-and-gates only here: the
loader judges them for every origin, the kind hooks and G3 understand them, G5 and V7 refuse
what a model may not write; `test_one_graph_effects.py` pins what the engine does with them.
"""

from __future__ import annotations

import copy
import json
from typing import Any, ClassVar

import pytest
from pydantic import ValidationError

from fsm_llm.constants import (
    CONTEXT_KEY_VISITS,
    CONTEXT_KEY_VISITS_INTERNAL,
    RESERVED_CONTEXT_KEYS,
    RESERVED_PUBLIC_CONTEXT_KEYS,
    has_internal_prefix,
)
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    State,
    StateResult,
    definition_digest,
    fsm_id_of,
)
from fsm_llm.core.definitions.limits import ARRIVAL_MAX_KEYS
from fsm_llm.core.definitions.schema import (
    FIELD_VERSIONS,
    SCHEMA_VERSION_DEFAULT,
    newer_fields,
)
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.core.verify import FSMValidator
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.core.verify.flow import analyze_data_flow, analyze_liveness
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy

_NEW_FIELDS = ("set", "clear", "say", "result", "origin")


def _definition(
    start: dict[str, Any] | None = None,
    end: dict[str, Any] | None = None,
    **top: Any,
) -> dict[str, Any]:
    """A two-state definition; `start` and `end` add fields to the states.

    A state that gets `say` has no `response_instructions` (two reply sources are refused)."""
    data = {
        "name": "Pin",
        "description": "d",
        "initial_state": "a",
        **top,
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "purpose": "p",
                "response_instructions": "hi",
                "transitions": [
                    {"target_state": "b", "description": "go", "priority": 10}
                ],
                **(start or {}),
            },
            "b": {
                "id": "b",
                "description": "b",
                "purpose": "p",
                "response_instructions": "bye",
                **(end or {}),
            },
        },
    }
    for state in data["states"].values():
        if "say" in state:
            state.pop("response_instructions", None)
    return data


def _refused(data: dict[str, Any]) -> str:
    """The loader refuses `data`, so does `FSMValidator` (never stricter, never laxer)."""
    with pytest.raises(ValidationError) as caught:
        FSMDefinition(**data)
    assert FSMValidator(data).validate().is_valid is False
    return str(caught.value)


class TestTheFieldsLoad:
    def test_every_field_loads_and_is_read_back(self):
        definition = FSMDefinition(
            **_definition(
                start={
                    "set": {"n": {"+": [{"var": "n"}, 1]}, "flag": True},
                    "clear": ["scratch"],
                },
                end={
                    "say": "All done.",
                    "result": {"status": "failed", "reason": "provider_error"},
                    "origin": "expander.demo",
                },
            )
        )
        start, end = definition.states["a"], definition.states["b"]
        assert list(start.set or {}) == ["n", "flag"]  # insertion order is the order
        assert start.clear == ["scratch"]
        assert end.say == "All done."
        assert end.result == StateResult(
            status=Status.FAILED, reason=Reason.PROVIDER_ERROR
        )
        assert end.origin == "expander.demo"

    def test_a_state_without_them_has_every_field_at_none(self):
        state = FSMDefinition(**_definition()).states["a"]
        assert [getattr(state, name) for name in _NEW_FIELDS] == [None] * 5

    def test_none_of_them_is_a_state_kind(self):
        state = FSMDefinition(
            **_definition(start={"set": {"n": 1}, "say": "x", "clear": ["y"]})
        ).states["a"]
        assert kind_of(state).name == "conversation" and state.kind == "conversation"

    def test_the_result_defaults_to_ok_and_is_frozen_and_strict(self):
        assert StateResult().status is Status.OK and StateResult().reason is None
        with pytest.raises(ValidationError):
            StateResult(status="done")  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            StateResult(unknown=1)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            StateResult().status = Status.FAILED  # type: ignore[misc]

    def test_a_removed_or_misspelt_result_keyword_raises(self):
        _refused(_definition(end={"result": {"state": "ok"}}))

    def test_an_empty_say_and_an_overlong_say_are_refused(self):
        _refused(_definition(end={"say": ""}))
        _refused(_definition(end={"say": "x" * 5001}))
        assert FSMDefinition(**_definition(end={"say": "x" * 5000}))

    def test_a_set_or_clear_with_too_many_keys_is_refused(self):
        many = {f"k{i}": i for i in range(ARRIVAL_MAX_KEYS + 1)}
        _refused(_definition(start={"set": many}))
        _refused(_definition(start={"clear": list(many)}))
        fits = dict(list(many.items())[:ARRIVAL_MAX_KEYS])
        assert FSMDefinition(**_definition(start={"set": fits, "clear": list(fits)}))

    def test_the_dump_of_a_state_holds_the_fields_only_when_they_are_used(self):
        plain = FSMDefinition(**_definition())
        dumped = plain.model_dump(exclude_defaults=True)["states"]["a"]
        assert not set(_NEW_FIELDS) & set(dumped)
        used = FSMDefinition(**_definition(start={"say": "x"}))
        assert used.model_dump(exclude_defaults=True)["states"]["a"]["say"] == "x"


class TestResultIsTerminalOnly:
    def test_a_result_on_a_state_with_transitions_is_refused(self):
        message = _refused(_definition(start={"result": {"status": "ok"}}))
        assert "terminal" in message

    def test_a_result_on_a_terminal_state_is_accepted_for_every_status(self):
        for status in Status:
            data = _definition(end={"result": {"status": status.value}})
            assert FSMDefinition(**data).states["b"].result.status is status

    def test_the_default_result_is_not_a_default_of_the_field(self):
        # `{}` is a result (ok, no reason): it is not None, so the state is labelled
        state = FSMDefinition(**_definition(end={"result": {}})).states["b"]
        assert state.result == StateResult()


class TestNamesAreValidated:
    @pytest.mark.parametrize(
        "name",
        [
            "_approval_granted",  # the driver-only HITL grant: the forgery this closes
            "_private",
            "system_note",
            "internal_x",
            "__dunder",
            "_conversation_id",  # a RESERVED_CONTEXT_KEYS member
            CONTEXT_KEY_VISITS_INTERNAL,
            CONTEXT_KEY_VISITS,
            "api_key",
            "password",
            "",
            " ",
            "k" * 101,
        ],
    )
    def test_a_set_or_clear_key_that_is_not_public_is_refused(self, name):
        assert "public key names" in _refused(_definition(start={"set": {name: 1}}))
        assert "public key names" in _refused(_definition(start={"clear": [name]}))

    def test_agent_trace_is_the_one_framework_key_a_set_may_write(self):
        """plan 984b4c50 D-005: an agent graph builds its trace entries with `obj`; a `clear` and
        a result key still refuse the name, and the model-origin gates refuse both (below)."""
        assert FSMDefinition(**_definition(start={"set": {"agent_trace": []}}))
        assert "public key names" in _refused(
            _definition(start={"clear": ["agent_trace"]})
        )
        assert "public key names" in _refused(
            _definition(start={"set": {"agent_trace": [], "_hidden": 1}})
        )

    def test_every_reserved_name_is_refused_as_a_set_key(self):
        for name in RESERVED_CONTEXT_KEYS | RESERVED_PUBLIC_CONTEXT_KEYS:
            _refused(_definition(start={"set": {name: 1}}))

    def test_visits_and_its_internal_twin_are_reserved(self):
        assert CONTEXT_KEY_VISITS in RESERVED_PUBLIC_CONTEXT_KEYS
        assert CONTEXT_KEY_VISITS_INTERNAL in RESERVED_CONTEXT_KEYS
        assert has_internal_prefix(CONTEXT_KEY_VISITS_INTERNAL)
        assert not has_internal_prefix(CONTEXT_KEY_VISITS)
        assert all(has_internal_prefix(key) for key in RESERVED_CONTEXT_KEYS)

    def test_a_duplicate_clear_entry_is_refused(self):
        assert "more than once" in _refused(_definition(start={"clear": ["x", "x"]}))

    def test_a_set_and_a_clear_of_the_same_key_is_allowed(self):
        # clear runs first, so the pair means "reset": harmless
        assert FSMDefinition(**_definition(start={"set": {"x": 1}, "clear": ["x"]}))

    def test_no_extraction_field_required_key_or_edge_key_may_be_visits(self, subtests):
        for channel in ["required_context_keys", "field_extractions", "edge"]:
            with subtests.test(channel=channel):
                if channel == "required_context_keys":
                    start = {"required_context_keys": ["visits"]}
                elif channel == "field_extractions":
                    start = {
                        "extraction_instructions": "x",
                        "field_extractions": [
                            {"field_name": "visits", "extraction_instructions": "count"}
                        ],
                    }
                else:
                    start = {
                        "transitions": [
                            {
                                "target_state": "b",
                                "description": "go",
                                "conditions": [
                                    {
                                        "description": "c",
                                        "requires_context_keys": ["visits"],
                                    }
                                ],
                            }
                        ]
                    }
                assert "visits" in _refused(_definition(start=start))

    def test_a_classification_field_may_not_be_visits(self):
        classification = {
            "field_name": "visits",
            "intents": [
                {"name": "x", "description": "x"},
                {"name": "y", "description": "y"},
            ],
            "fallback_intent": "y",
        }
        _refused(_definition(start={"classification_extractions": [classification]}))

    def test_a_result_key_may_not_be_visits(self):
        completion = {"tools": [{"type": "function", "function": {"name": "f"}}]}
        with pytest.raises(ValidationError):
            State(
                id="c",
                description="d",
                purpose="p",
                response_instructions="",
                llm={**completion, "result_key": "visits"},
                transitions=[{"target_state": "a", "description": "go"}],
            )

    def test_a_set_or_clear_key_may_not_be_a_result_key_of_the_definition(self):
        call = {
            "id": "c",
            "description": "c",
            "purpose": "p",
            "response_instructions": "",
            "call": {"target": "t", "on_failure": "b", "result_key": "call_out"},
            "transitions": [
                {
                    "target_state": "b",
                    "description": "go",
                    "priority": 1,
                    "conditions": [
                        {
                            "description": "settled",
                            "requires_context_keys": ["call_out"],
                            "logic": {
                                "in": [
                                    {"var": "call_out.status"},
                                    ["ok", "failed", "aborted"],
                                ]
                            },
                        }
                    ],
                }
            ],
        }
        base = _definition()
        base["states"]["a"]["transitions"][0]["target_state"] = "c"
        base["states"]["c"] = call
        assert FSMDefinition(**base)
        for field, value in (("set", {"call_out": 1}), ("clear", ["call_out"])):
            bad = copy.deepcopy(base)
            bad["states"]["a"][field] = value
            assert "result key" in _refused(bad)


class TestSetExpressionsAreValidated:
    def test_an_unknown_operator_is_refused(self):
        message = _refused(_definition(start={"set": {"n": {"bogus": [1]}}}))
        assert "Unsupported JsonLogic operator" in message

    def test_a_malformed_expression_is_refused(self):
        _refused(_definition(start={"set": {"n": {}}}))
        _refused(_definition(start={"set": {"n": {"+": [1, 2], "-": [1, 2]}}}))

    def test_an_over_deep_expression_is_refused(self):
        expression: Any = 1
        for _ in range(60):
            expression = {"+": [expression, 1]}
        assert "depth" in _refused(_definition(start={"set": {"n": expression}}))

    def test_the_array_operators_and_data_pass(self):
        mapped = {"map": [{"var": "items"}, {"+": [{"var": ""}, 1]}]}
        data = _definition(
            start={"set": {"n": mapped, "lit": [1, {"not": "logic"}], "s": "text"}}
        )
        assert FSMDefinition(**data)

    def test_the_set_check_is_the_gate_check(self):
        """One rule: an operator a gate refuses is refused in a `set`, and one it accepts
        is accepted (`check_logic_operators`, read by both)."""
        for logic in ({"merge": [[1], [2]]}, {"bogus": 1}, {"all": [[1], {"var": ""}]}):
            gate = _definition(
                start={
                    "transitions": [
                        {
                            "target_state": "b",
                            "description": "go",
                            "conditions": [{"description": "c", "logic": logic}],
                        }
                    ]
                }
            )
            setter = _definition(start={"set": {"n": logic}})
            for data in (gate, setter):
                try:
                    FSMDefinition(**data)
                    loaded = True
                except ValidationError:
                    loaded = False
                assert loaded is ("bogus" not in json.dumps(logic))


class TestAForgedGrantCannotBeSet:
    """`set: {"_approval_granted": true}` must not load, for any origin, by any door."""

    FORGED: ClassVar[dict[str, Any]] = {"set": {"_approval_granted": True}}

    def test_the_loader_refuses_it(self):
        _refused(_definition(start=self.FORGED))

    def test_the_expression_may_not_read_it_either_at_model_origin(self):
        data = _definition(start={"set": {"copy": {"var": "_approval_granted"}}})
        # loads (a read of an internal key is the author's business) ...
        assert FSMDefinition(**data)
        # ... but a model may not read one (G5 `internal-key`, as for a gate)
        assert "internal-key" in [f.code for f in check_policy(data, SynthesisPolicy())]

    def test_a_clear_of_it_is_refused_too(self):
        _refused(_definition(start={"clear": ["_approval_granted"]}))

    def test_the_file_loader_and_api_refuse_it(self, tmp_path):
        from fsm_llm import API

        path = tmp_path / "forged.json"
        path.write_text(json.dumps(_definition(start=self.FORGED)), encoding="utf-8")
        with pytest.raises(Exception, match="public key names"):
            API.from_file(str(path), model="m")

    def test_an_operator_origin_executable_body_does_not_load_either(self):
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "forged",
            "body": {"fsm": _definition(start=self.FORGED)},
        }
        for origin in ("operator", "model"):
            _, result = load_executable(document, origin=origin, allow={})
            assert result.errors, origin

    def test_g5_names_the_key(self):
        findings = check_policy(_definition(start=self.FORGED), SynthesisPolicy())
        assert [f.code for f in findings] == ["internal-key"]


class TestTheIdentityOfADefinitionWithoutTheFields:
    # Recorded on the PARENT commit (default version 4.4) with `_definition()`: an omitted
    # version keeps its id across the bump to 5.0, an explicit "4.4" moves (BREAKING), an
    # explicit older one never moved.
    OMITTED = "fsm_Pin_abfe5111"
    DIGEST = "abfe511108451a9508d6c20003f50a17d1a7152326cc1db5d06606ff5cf1575f"

    def test_an_omitted_version_keeps_the_id_and_the_digest(self):
        definition = FSMDefinition(**_definition())
        assert fsm_id_of(definition) == self.OMITTED
        assert definition_digest(definition) == self.DIGEST

    def test_the_default_spelled_out_is_the_omitted_id(self):
        assert SCHEMA_VERSION_DEFAULT == "5.0"
        explicit = FSMDefinition(**_definition(version="5.0"))
        assert fsm_id_of(explicit) == self.OMITTED

    def test_an_explicit_4_4_moves_the_id_and_an_older_one_keeps_its_own(self):
        assert fsm_id_of(FSMDefinition(**_definition(version="4.4"))) == (
            "fsm_Pin_a72874b2"
        )
        assert fsm_id_of(FSMDefinition(**_definition(version="4.3"))) == (
            "fsm_Pin_d557ed9b"  # unchanged by this step
        )

    def test_using_a_field_changes_the_id(self):
        used = FSMDefinition(**_definition(start={"say": "x"}))
        assert fsm_id_of(used) != self.OMITTED

    def test_the_hand_written_default_version_files_keep_their_recorded_ids(self):
        """They were authored at the then-default 4.4 and are rewritten to 5.0 as `--upgrade`
        does (the precedent of plan 32019baf), so the id recorded on the parent still holds."""
        from pathlib import Path

        root = Path(__file__).resolve().parents[2]
        recorded = {
            "tests/fixtures/design/appt.json": "fsm_AppointmentBot_21cc092a",
            "tests/fixtures/design/pizza.json": "fsm_PizzaOrderBot_78403588",
            "tests/fixtures/design/ticket.json": "fsm_TicketBot_603fc75e",
            "examples/basic/story_time/fsm.json": (
                "fsm_Three Little Pigs Interactive Story_93b8703f"
            ),
        }
        for rel, expected in recorded.items():
            data = json.loads((root / rel).read_text(encoding="utf-8"))
            assert data["version"] == SCHEMA_VERSION_DEFAULT, rel
            assert fsm_id_of(FSMDefinition(**data)) == expected, rel
            data["version"] = "4.4"
            assert fsm_id_of(FSMDefinition(**data)) != expected, rel


class TestTheVersionTier:
    def test_every_field_is_a_5_0_introduction(self):
        for name in _NEW_FIELDS:
            assert FIELD_VERSIONS[f"State.{name}"] == "5.0"
        assert FIELD_VERSIONS["StateResult.status"] == "5.0"
        assert FIELD_VERSIONS["StateResult.reason"] == "5.0"

    def test_an_older_declared_version_using_a_field_is_warned(self, subtests):
        for field, value in [
            ("set", {"n": 1}),
            ("clear", ["n"]),
            ("say", "x"),
            ("origin", "e"),
        ]:
            with subtests.test(field=field, value=value):
                old = FSMDefinition(**_definition(start={field: value}, version="4.4"))
                assert {
                    (f.model, f.field, f.introduced) for f in newer_fields(old)
                } == {("State", field, "5.0")}
                assert (
                    newer_fields(FSMDefinition(**_definition(start={field: value})))
                    == ()
                )

    def test_the_result_container_is_listed_and_its_fields_are_not_listed_again(self):
        old = FSMDefinition(
            **_definition(end={"result": {"status": "failed"}}, version="4.4")
        )
        assert [(f.model, f.field) for f in newer_fields(old)] == [("State", "result")]

    def test_a_4_4_definition_without_the_fields_is_quiet(self):
        assert newer_fields(FSMDefinition(**_definition(version="4.4"))) == ()

    def test_the_loader_and_the_validator_only_warn(self):
        data = _definition(start={"say": "x"}, version="4.4")
        assert FSMDefinition(**data)
        result = FSMValidator(data).validate()
        assert result.is_valid is True
        assert any("State.say" in w for w in result.warnings)


class TestTheKindHooksAndDataFlowKnowTheFields:
    def test_a_set_key_is_produced_and_mentioned(self):
        state = FSMDefinition(**_definition(start={"set": {"n": 1}})).states["a"]
        spec = kind_of(state)
        assert "n" in spec.produced_keys(state, frozenset())
        assert "n" in spec.mentioned_keys(state)

    def test_a_set_key_is_produced_even_when_the_author_lists_it_handler_only(self):
        state = FSMDefinition(**_definition(start={"set": {"n": 1}})).states["a"]
        assert "n" in kind_of(state).produced_keys(state, frozenset({"n"}))

    def test_a_gate_may_read_a_key_an_earlier_state_sets(self):
        gated = {
            "transitions": [
                {
                    "target_state": "b",
                    "description": "go",
                    "conditions": [
                        {
                            "description": "c",
                            "logic": {">": [{"var": "n"}, 1]},
                        }
                    ],
                }
            ]
        }
        unset = FSMDefinition(**_definition(start=gated))
        assert [f.code for f in analyze_data_flow(unset)] == ["undeclared-read"]
        produced = FSMDefinition(**_definition(start={**gated, "set": {"n": 2}}))
        assert analyze_data_flow(produced) == []

    def test_a_gate_may_read_visits_with_nothing_declared(self):
        data = _definition(
            start={
                "transitions": [
                    {
                        "target_state": "b",
                        "description": "go",
                        "conditions": [
                            {
                                "description": "c",
                                "logic": {">": [{"var": "visits.a"}, 2]},
                            }
                        ],
                    }
                ]
            }
        )
        definition = FSMDefinition(**data)
        assert analyze_data_flow(definition) == []
        assert not [
            f for f in analyze_liveness(definition) if f.code == "cycle-no-exit"
        ]

    def test_a_set_expression_reads_what_is_declared_before_it(self):
        definition = FSMDefinition(
            **_definition(start={"set": {"a1": 1, "a2": {"+": [{"var": "a1"}, 1]}}})
        )
        assert analyze_data_flow(definition) == []

    def test_a_set_expression_reading_an_undeclared_key_is_an_undeclared_input(self):
        definition = FSMDefinition(
            **_definition(start={"set": {"n": {"+": [{"var": "missing_key"}, 1]}}})
        )
        found = analyze_data_flow(definition)
        assert [(f.code, f.state) for f in found] == [("undeclared-input", "a")]
        assert "missing_key" in found[0].message

    def test_a_set_expression_may_read_visits_and_declared_inputs(self):
        definition = FSMDefinition(
            **_definition(
                start={"set": {"n": {"+": [{"var": "visits.a"}, {"var": "given"}]}}}
            )
        )
        assert [f.code for f in analyze_data_flow(definition)] == ["undeclared-input"]
        assert analyze_data_flow(definition, inputs=["given"]) == []

    def test_a_set_expression_with_a_computed_read_is_unresolvable(self):
        definition = FSMDefinition(
            **_definition(start={"set": {"n": {"var": {"cat": ["a", "b"]}}}})
        )
        assert [f.code for f in analyze_data_flow(definition)] == ["unresolvable-read"]

    def test_a_lambda_body_var_in_a_set_is_not_a_context_read(self):
        mapped = {"map": [{"var": "items"}, {"+": [{"var": ""}, 1]}]}
        definition = FSMDefinition(**_definition(start={"set": {"n": mapped}}))
        found = analyze_data_flow(definition, inputs=["items"])
        assert found == []

    def test_a_clear_kills_the_key_for_later_reads(self):
        data = _definition(
            start={"set": {"n": 1}},
            end={
                "clear": ["n"],
                "transitions": [{"target_state": "c", "description": "go"}],
            },
        )
        data["states"]["b"]["transitions"][0]["conditions"] = [
            {"description": "c", "logic": {"==": [{"var": "n"}, 1]}}
        ]
        data["states"]["c"] = {
            "id": "c",
            "description": "c",
            "purpose": "p",
            "response_instructions": "end",
        }
        definition = FSMDefinition(**data)
        # `n` is set in `a` and cleared on arrival at `b`, which then gates on it
        assert [(f.code, f.state) for f in analyze_data_flow(definition)] == [
            ("undeclared-read", "b")
        ]
        data["states"]["b"].pop("clear")
        assert analyze_data_flow(FSMDefinition(**data)) == []


class TestModelOriginGates:
    def test_origin_is_refused_by_g5_and_by_v7(self):
        data = _definition(start={"origin": "expander.x"})
        assert [f.code for f in check_policy(data, SynthesisPolicy())] == ["origin-set"]
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "o",
            "body": {"fsm": data},
        }
        _, model = load_executable(document, origin="model", allow={})
        assert any("sets an origin" in m for m in model.errors), model.errors
        _, operator = load_executable(document, origin="operator")
        assert not any(m.startswith("[model]") for m in operator.errors)

    @pytest.mark.parametrize(
        ("key", "code", "phrase"),
        [
            ("_approval_granted", "internal-key", "internal"),
            ("_visits", "reserved-key", "reserved"),
            ("visits", "reserved-key", "reserved"),
            ("agent_trace", "reserved-key", "reserved"),
            ("api_key", "secret-key", "secret"),
        ],
    )
    @pytest.mark.parametrize("field", ["set", "clear"])
    def test_an_unsafe_key_is_refused_by_both_gates(self, field, key, code, phrase):
        value: Any = {key: 1} if field == "set" else [key]
        data = _definition(start={field: value})
        assert code in [f.code for f in check_policy(data, SynthesisPolicy())]
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "k",
            "body": {"fsm": data},
        }
        _, model = load_executable(document, origin="model", allow={})
        assert any(m.startswith("[model]") and phrase in m for m in model.errors), (
            model.errors
        )

    def test_a_key_read_by_a_set_expression_is_judged_like_a_gate_read(self):
        data = _definition(start={"set": {"n": {"var": "_secret_state"}}})
        assert "internal-key" in [f.code for f in check_policy(data, SynthesisPolicy())]

    def test_a_handler_only_key_may_not_be_set_or_cleared_by_a_compile(self):
        for field, value in (("set", {"hidden": 1}), ("clear", ["hidden"])):
            data = _definition(start={field: value}, handler_only_keys=["hidden"])
            assert "handler-only-key" in [
                f.code for f in check_policy(data, SynthesisPolicy())
            ]
            document = {
                "schema": "fsm-llm/executable",
                "schema_version": "2.0",
                "id": "h",
                "body": {"fsm": data},
            }
            _, model = load_executable(document, origin="model", allow={})
            assert any("handler-only" in m for m in model.errors), model.errors

    def test_a_clean_use_passes_both_gates(self):
        data = _definition(
            start={"set": {"n": {"+": [{"var": "count"}, 1]}}, "clear": ["old"]},
            end={"say": "Goodbye.", "result": {"status": "ok"}},
        )
        assert check_policy(data, SynthesisPolicy()) == []
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "clean",
            "body": {"fsm": data},
        }
        _, model = load_executable(document, origin="model", allow={})
        assert not [m for m in model.errors if m.startswith("[model]")], model.errors

    def test_a_compile_may_not_read_the_visit_counter_yet(self):
        """`visits` is reserved at model origin for reads as well as writes: the first
        model-written graphs do not get the counter (a later plan may open the read)."""
        data = _definition(start={"set": {"n": {"var": "visits.a"}}})
        assert FSMDefinition(**data)
        assert [f.code for f in check_policy(data, SynthesisPolicy())] == [
            "reserved-key"
        ]

    def test_say_is_judged_by_the_text_rules(self):
        data = _definition(end={"say": "x" * 700})
        assert "text-too-long" in [
            f.code for f in check_policy(data, SynthesisPolicy())
        ]
        data = _definition(end={"say": "bell\x07 text"})
        assert "control-text" in [f.code for f in check_policy(data, SynthesisPolicy())]

    def test_a_set_or_clear_of_the_wrong_shape_is_a_bad_shape(self):
        for field, value in (("set", ["a"]), ("clear", {"a": 1})):
            data = _definition(start={field: value})
            assert "bad-shape" in [
                f.code for f in check_policy(data, SynthesisPolicy())
            ]
