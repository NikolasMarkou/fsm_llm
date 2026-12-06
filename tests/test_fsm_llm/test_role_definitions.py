"""Roles per phase, the data model and the loader (plan 32019baf, step 4; docs/agents_in_fsm.md).

``Role`` (names and operator text), ``FSMDefinition.roles``, ``State.role``, the per-kind
``KindSpec.role_fields``, the loader rules, the schema 4.4 tiers and the default version bump
with its one documented ``fsm_id`` exception (an explicit ``"version": "4.3"``). The engine
does nothing with a role yet (later steps), so every row here is about the definition.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, Role, State
from fsm_llm.core.definitions.role import (
    ROLE_NAME_PATTERN,
    role_problem,
)
from fsm_llm.core.definitions.schema import (
    FIELD_VERSIONS,
    SCHEMA_VERSION_DEFAULT,
    newer_fields,
)
from fsm_llm.core.state_kinds import CALL, CONVERSATION, KINDS, LLM, SYNTHESIZE
from fsm_llm.core.verify import FSMValidator, upgrade_fsm_file

_ROLE_FIELDS = set(Role.model_fields)


def _state(state_id: str, **extra: Any) -> dict[str, Any]:
    state: dict[str, Any] = {"id": state_id, "description": "d", "purpose": "p"}
    state.update(extra)
    return state


def _failure_edge(result_key: str, target: str = "end") -> dict[str, Any]:
    return {
        "target_state": target,
        "description": "failed or aborted",
        "conditions": [
            {
                "description": "status failed or aborted",
                "requires_context_keys": [result_key],
                "logic": {
                    "in": [{"var": f"{result_key}.status"}, ["failed", "aborted"]]
                },
            }
        ],
    }


def _call_state(state_id: str = "work", **extra: Any) -> dict[str, Any]:
    return _state(
        state_id,
        call={"target": "reasoning.analytical", "on_failure": "end"},
        transitions=[_failure_edge("call_result")],
        **extra,
    )


def _completion_state(state_id: str = "tools", **extra: Any) -> dict[str, Any]:
    return _state(
        state_id,
        llm={
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Look a word up.",
                        "parameters": {
                            "type": "object",
                            "properties": {"word": {"type": "string"}},
                        },
                    },
                }
            ],
        },
        transitions=[{"target_state": "end", "description": "done"}],
        **extra,
    )


def _synthesize_state(state_id: str = "solve", **extra: Any) -> dict[str, Any]:
    return _state(
        state_id,
        synthesize={
            "goal": "Book a table",
            "inputs": ["topic"],
            "return_keys": ["answer"],
            "on_failure": "end",
        },
        transitions=[_failure_edge("synthesis_result")],
        **extra,
    )


def _body(
    roles: dict[str, Any] | None = None, **states: dict[str, Any]
) -> dict[str, Any]:
    """A raw definition: ``start`` (conversation) leads to every given state and ``end``."""
    names = ["end", *states]
    body: dict[str, Any] = {
        "name": "Roles",
        "description": "d",
        "initial_state": "start",
        "states": {
            "start": _state(
                "start",
                transitions=[
                    {"target_state": n, "description": "go", "priority": i}
                    for i, n in enumerate(names, start=1)
                ],
            ),
            "end": _state("end"),
            **states,
        },
    }
    if roles is not None:
        body["roles"] = roles
    return body


def _load(body: dict[str, Any]) -> FSMDefinition:
    return FSMDefinition(**body)


def _refusal(body: dict[str, Any]) -> str:
    with pytest.raises(ValidationError) as caught:
        FSMDefinition(**body)
    return str(caught.value)


class TestRoleModel:
    def test_every_field_is_optional(self):
        role = Role()
        assert all(getattr(role, name) is None for name in _ROLE_FIELDS)
        assert _ROLE_FIELDS == {
            "persona",
            "instructions",
            "model",
            "tools",
            "approval",
            "context_scope",
            "max_seconds",
        }

    def test_a_full_role_loads(self):
        role = Role(
            persona="A careful reviewer.",
            instructions="Be brief.",
            model="strong",
            tools=["search", "send-mail"],
            approval="operator",
            context_scope={"read_keys": ["topic"]},
            max_seconds=12.5,
        )
        assert role.context_scope is not None
        assert role.context_scope.read_keys == ["topic"]
        assert role.max_seconds == 12.5

    @pytest.mark.parametrize("keyword", ["profile", "mode", "tool", "api_key", "extra"])
    def test_an_unknown_or_removed_keyword_raises(self, keyword):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            Role(**{keyword: "x"})

    @pytest.mark.parametrize("field", ["model", "approval"])
    @pytest.mark.parametrize(
        "name", ["fast", "a", "Strong", "a.b-c_1", "x" * 64, "gpt4.fast"]
    )
    def test_a_connection_or_approval_name_loads(self, field, name):
        assert getattr(Role(**{field: name}), field) == name

    @pytest.mark.parametrize("field", ["model", "approval"])
    @pytest.mark.parametrize(
        "name",
        [
            "ollama_chat/some-model",
            "openai/gpt-4o",
            "a:b",
            "ollama:7b",
            "x" * 65,
            "",
            "1fast",
            "_fast",
            "fast model",
            "fast\n",
            "café",
        ],
    )
    def test_a_provider_model_id_or_a_malformed_name_is_refused(self, field, name):
        with pytest.raises(ValidationError):
            Role(**{field: name})

    def test_the_name_pattern_is_the_one_the_models_read(self):
        assert Role.model_fields["model"].metadata[0].pattern == ROLE_NAME_PATTERN
        assert Role.model_fields["approval"].metadata[0].pattern == ROLE_NAME_PATTERN

    @pytest.mark.parametrize("bad", [0, 0.0, -1, -0.5, math.inf, -math.inf, math.nan])
    def test_max_seconds_is_finite_and_above_zero(self, bad):
        with pytest.raises(ValidationError):
            Role(max_seconds=bad)

    @pytest.mark.parametrize("bad", [True, "5", "ten", [5]])
    def test_max_seconds_is_a_real_number(self, bad):
        with pytest.raises(ValidationError):
            Role(max_seconds=bad)

    @pytest.mark.parametrize("good", [0.001, 1, 30, 3600.5])
    def test_a_positive_finite_budget_loads(self, good):
        assert Role(max_seconds=good).max_seconds == good

    def test_the_text_fields_are_capped_like_state_text(self):
        assert Role(persona="x" * 4000, instructions="y" * 5000)
        with pytest.raises(ValidationError):
            Role(persona="x" * 4001)
        with pytest.raises(ValidationError):
            Role(instructions="y" * 5001)

    def test_tools_are_distinct_tool_names(self):
        assert Role(tools=[]).tools == []
        assert Role(tools=["a", "b"]).tools == ["a", "b"]
        for bad in (["a", "a"], ["not a tool"], ["a/b"], ["x" * 65], [""], ["café"]):
            with pytest.raises(ValidationError):
                Role(tools=bad)
        with pytest.raises(ValidationError):
            Role(tools=[f"t{i}" for i in range(257)])

    def test_the_context_scope_is_the_state_model_and_refuses_extras(self):
        with pytest.raises(ValidationError):
            Role(context_scope={"read_keys": ["a"], "read_key": ["b"]})
        with pytest.raises(ValidationError):
            Role(context_scope={"read_keys": "a"})

    def test_the_model_round_trips_through_dump_and_json(self):
        role = Role(
            persona="p",
            model="fast",
            tools=["a"],
            context_scope={"write_keys": ["k"]},
            max_seconds=2.0,
        )
        assert Role(**role.model_dump()) == role
        assert Role.model_validate_json(role.model_dump_json()) == role
        assert Role(**role.model_dump(exclude_defaults=True)) == role


class TestKindRoleFields:
    def test_the_field_table_of_the_design_record(self):
        assert CONVERSATION.role_fields == (
            "persona",
            "instructions",
            "model",
            "context_scope",
        )
        assert CALL.role_fields == (
            "persona",
            "instructions",
            "model",
            "tools",
            "approval",
            "max_seconds",
        )
        assert LLM.role_fields == ()
        assert SYNTHESIZE.role_fields == ()

    def test_every_listed_field_is_a_role_field_and_every_role_field_is_taken(self):
        listed = {name for spec in KINDS for name in spec.role_fields}
        assert listed <= _ROLE_FIELDS
        assert listed == _ROLE_FIELDS  # a Role field no kind takes would be dead config

    def test_the_fields_both_kinds_take_are_the_text_and_the_model(self):
        assert set(CONVERSATION.role_fields) & set(CALL.role_fields) == {
            "persona",
            "instructions",
            "model",
        }


class TestDefinitionRoles:
    def test_the_default_is_an_empty_table_and_no_state_role(self):
        definition = _load(_body())
        assert definition.roles == {}
        assert all(state.role is None for state in definition.states.values())
        assert State.model_fields["role"].default is None

    def test_a_role_free_definition_dumps_neither_key_in_the_hash_input(self):
        text = json.dumps(_load(_body()).model_dump(exclude_defaults=True))
        assert '"roles"' not in text and '"role"' not in text

    def test_conversation_roles_load(self):
        body = _body({"writer": {"persona": "A poet", "model": "fast"}})
        body["states"]["end"]["role"] = "writer"
        definition = _load(body)
        assert definition.states["end"].role == "writer"
        assert definition.roles["writer"].model == "fast"

    def test_call_roles_load(self):
        body = _body(
            {
                "runner": {
                    "persona": "p",
                    "instructions": "i",
                    "model": "strong",
                    "tools": ["search"],
                    "approval": "operator",
                    "max_seconds": 30,
                }
            },
            work=_call_state(role="runner"),
        )
        assert _load(body).states["work"].role == "runner"

    def test_an_unused_role_loads(self):
        # the unused-role warning is a check_fsm rule (a later step), never a loader error
        assert _load(_body({"spare": {"persona": "p"}})).roles["spare"].persona == "p"

    def test_a_definition_round_trips_through_dump_and_json(self):
        body = _body(
            {"writer": {"persona": "a", "context_scope": {"read_keys": ["k"]}}},
            work=_call_state(role="runner"),
        )
        body["roles"]["runner"] = {"tools": ["a"], "max_seconds": 3}
        body["states"]["end"]["role"] = "writer"
        definition = _load(body)
        assert FSMDefinition(**definition.model_dump()) == definition
        assert (
            FSMDefinition.model_validate_json(definition.model_dump_json())
            == definition
        )
        assert (
            API.process_fsm_definition(definition.model_dump())[1]
            == (API.process_fsm_definition(definition)[1])
        )

    def test_a_role_changes_the_fsm_id(self):
        plain = _body({"writer": {"persona": "a"}})
        worn = _body({"writer": {"persona": "a"}})
        worn["states"]["end"]["role"] = "writer"
        assert (
            API.process_fsm_definition(plain)[1] != API.process_fsm_definition(worn)[1]
        )

    @pytest.mark.parametrize("name", ["bad-name", "1x", "has space", "café", "a.b", ""])
    def test_a_role_name_must_be_an_ascii_identifier(self, name):
        message = _refusal(_body({name: {"persona": "p"}}))
        assert "role name" in message and "ASCII identifier" in message

    def test_a_role_name_of_the_state_id_length_loads_and_one_more_is_refused(self):
        assert _load(_body({"r" * 100: {"persona": "p"}}))
        assert "role name" in _refusal(_body({"r" * 101: {"persona": "p"}}))

    @pytest.mark.parametrize("name", ["bad-name", "1x", "café", ""])
    def test_a_state_role_must_be_an_ascii_identifier_too(self, name):
        body = _body()
        body["states"]["end"]["role"] = name
        with pytest.raises(ValidationError):
            _load(body)

    def test_a_state_naming_an_unknown_role_is_refused(self):
        body = _body({"writer": {"persona": "p"}})
        body["states"]["end"]["role"] = "editor"
        message = _refusal(body)
        assert "State 'end'" in message and "role 'editor' is not defined" in message

    def test_a_state_naming_a_role_with_no_table_is_refused(self):
        body = _body()
        body["states"]["end"]["role"] = "writer"
        assert "role 'writer' is not defined" in _refusal(body)

    @pytest.mark.parametrize(
        ("kind", "state"),
        [
            ("completion", _completion_state("tools", role="r")),
            ("synthesize", _synthesize_state("solve", role="r")),
        ],
    )
    def test_a_role_on_a_kind_that_takes_none_is_refused(self, kind, state):
        kind_name = "llm" if kind == "completion" else kind
        message = _refusal(_body({"r": {"persona": "p"}}, **{state["id"]: state}))
        assert f"a {kind_name} state cannot wear a role" in message
        assert f"State '{state['id']}'" in message

    def test_a_removed_or_unknown_role_keyword_in_a_table_raises(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            _load(_body({"r": {"profile": "x"}}))

    def test_roles_must_be_a_mapping_of_roles(self):
        for bad in ([], "x", {"r": "text"}, {"r": []}, {"r": None}):
            body = _body()
            body["roles"] = bad
            with pytest.raises(ValidationError):
                _load(body)


class TestFieldsPerKind:
    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("tools", ["search"]),
            ("approval", "operator"),
            ("max_seconds", 5),
        ],
    )
    def test_a_conversation_state_refuses_the_call_only_fields(self, field, value):
        body = _body({"r": {"persona": "p", field: value}})
        body["states"]["end"]["role"] = "r"
        message = _refusal(body)
        assert "State 'end'" in message and "role 'r' sets" in message
        assert field in message and "a conversation state does not take" in message

    def test_a_call_state_refuses_the_conversation_only_field(self):
        body = _body(
            {"r": {"persona": "p", "context_scope": {"read_keys": ["k"]}}},
            work=_call_state(role="r"),
        )
        message = _refusal(body)
        assert "State 'work'" in message
        assert "context_scope" in message and "a call state does not take" in message

    @pytest.mark.parametrize("field", ["persona", "instructions", "model"])
    def test_a_role_shared_by_two_kinds_may_set_the_common_fields(self, field):
        value = {"model": "fast"}.get(field, "text")
        body = _body({"shared": {field: value}}, work=_call_state(role="shared"))
        body["states"]["end"]["role"] = "shared"
        assert getattr(_load(body).roles["shared"], field) == value

    @pytest.mark.parametrize(
        ("field", "value", "refused_kind"),
        [
            ("tools", ["search"], "conversation"),
            ("approval", "operator", "conversation"),
            ("max_seconds", 5, "conversation"),
            ("context_scope", {"read_keys": ["k"]}, "call"),
        ],
    )
    def test_a_role_shared_by_two_kinds_is_refused_for_the_field_one_kind_lacks(
        self, field, value, refused_kind
    ):
        body = _body({"shared": {"persona": "p", field: value}})
        body["states"]["work"] = _call_state(role="shared")
        body["states"]["start"]["transitions"].append(
            {"target_state": "work", "description": "go", "priority": 9}
        )
        body["states"]["end"]["role"] = "shared"
        message = _refusal(body)
        assert field in message and f"a {refused_kind} state does not take" in message

    def test_a_field_set_to_none_is_not_set(self):
        body = _body({"r": {"persona": "p", "tools": None, "max_seconds": None}})
        body["states"]["end"]["role"] = "r"
        assert _load(body)

    def test_an_empty_tools_list_is_set_and_refused_on_a_conversation_state(self):
        body = _body({"r": {"tools": []}})
        body["states"]["end"]["role"] = "r"
        assert "tools" in _refusal(body)

    def test_the_loader_refusals_are_value_errors_of_the_definition(self):
        body = _body({"r": {"tools": ["a"]}})
        body["states"]["end"]["role"] = "r"
        with pytest.raises(ValueError, match="does not take"):
            _load(body)

    def test_role_problem_reads_a_definition_with_no_roles_attribute(self):
        assert role_problem(SimpleNamespace(states={})) is None


def _accepted_cases() -> list[dict[str, Any]]:
    conversation = _body({"r": {"persona": "p", "model": "fast"}})
    conversation["states"]["end"]["role"] = "r"
    call = _body({"r": {"tools": ["a"], "approval": "ok"}}, work=_call_state(role="r"))
    return [_body(), _body({"unused": {"persona": "p"}}), conversation, call]


def _refused_cases() -> list[dict[str, Any]]:
    unknown = _body({"r": {"persona": "p"}})
    unknown["states"]["end"]["role"] = "nope"
    wrong_field = _body({"r": {"tools": ["a"]}})
    wrong_field["states"]["end"]["role"] = "r"
    on_completion = _body({"r": {"persona": "p"}}, tools=_completion_state(role="r"))
    on_synthesize = _body({"r": {"persona": "p"}}, solve=_synthesize_state(role="r"))
    bad_name = _body({"bad-name": {"persona": "p"}})
    return [unknown, wrong_field, on_completion, on_synthesize, bad_name]


class TestTheValidatorIsNeverStricter:
    """`FSMValidator` builds the same `FSMDefinition`, so it inherits every loader rule."""

    @pytest.mark.parametrize("body", _accepted_cases())
    def test_what_the_loader_accepts_the_validator_accepts(self, body):
        FSMDefinition(**body)
        assert FSMValidator(body).validate().is_valid is True

    @pytest.mark.parametrize("body", _refused_cases())
    def test_what_the_loader_refuses_the_validator_reports_as_an_error(self, body):
        with pytest.raises(ValidationError):
            FSMDefinition(**body)
        result = FSMValidator(body).validate()
        assert result.is_valid is False
        assert any(error.startswith("Schema:") for error in result.errors)

    def test_roles_and_role_are_known_keys_not_unknown_key_warnings(self):
        body = _body({"r": {"persona": "p"}})
        body["states"]["end"]["role"] = "r"
        result = FSMValidator(body).validate()
        assert not [w for w in result.warnings if "Unknown key" in w]


def _conversation_role(role: Any) -> dict[str, Any]:
    body = _body({"r": role})
    body["states"]["end"]["role"] = "r"
    return body


def _call_role(role: Any) -> dict[str, Any]:
    return _body({"r": role}, work=_call_state(role="r"))


def _with_state_role(value: Any) -> dict[str, Any]:
    body = _body({"r": {}})
    body["states"]["end"]["role"] = value
    return body


def _loader_messages(body: dict[str, Any]) -> list[str]:
    try:
        FSMDefinition(**body)
    except ValidationError as error:
        return [str(item["msg"]) for item in error.errors()]
    return []


# Every way a role can be refused, one body each (plan 32019baf step 6): the pydantic-level
# constraints of `Role` (types, patterns, caps, bounds), the shapes of the two new containers and
# the four cross-field loader rules.
_REFUSED_BY_THE_LOADER = {
    "max_seconds_zero": _call_role({"max_seconds": 0}),
    "max_seconds_negative": _call_role({"max_seconds": -1.5}),
    "max_seconds_infinite": _call_role({"max_seconds": float("inf")}),
    "max_seconds_nan": _call_role({"max_seconds": float("nan")}),
    "max_seconds_string": _call_role({"max_seconds": "5"}),
    "max_seconds_bool": _call_role({"max_seconds": True}),
    "model_with_slash": _conversation_role({"model": "ollama_chat/some-model"}),
    "model_with_colon": _conversation_role({"model": "a:b"}),
    "model_not_a_string": _conversation_role({"model": 5}),
    "approval_with_colon": _call_role({"approval": "a:b"}),
    "persona_over_cap": _conversation_role({"persona": "x" * 100_000}),
    "instructions_over_cap": _conversation_role({"instructions": "x" * 6000}),
    "tools_not_names": _call_role({"tools": ["not a tool name"]}),
    "tools_repeated": _call_role({"tools": ["a", "a"]}),
    "tools_over_cap": _call_role({"tools": ["a"] * 100_000}),
    "tools_not_a_list": _call_role({"tools": "a"}),
    "unknown_keyword": _conversation_role({"temperature": 1}),
    "scope_unknown_keyword": _conversation_role({"context_scope": {"zzz": 1}}),
    "scope_not_a_mapping": _conversation_role({"context_scope": "x"}),
    "role_not_a_mapping": _body({"r": "x"}),
    "roles_a_list": _body([]),
    "roles_null": {**_body(), "roles": None},
    "state_role_not_a_string": _with_state_role(5),
    "state_role_empty": _with_state_role(""),
    "state_role_unknown": _with_state_role("nope"),
    "name_numeric": _body({"1": {}}),
    "name_non_ascii": _body({"caf\u00e9": {}}),
    "name_empty": _body({"": {}}),
    "name_too_long": _body({"a" * 101: {}}),
    "role_on_completion": _body({"r": {}}, tools=_completion_state(role="r")),
    "role_on_synthesize": _body({"r": {}}, solve=_synthesize_state(role="r")),
    "call_field_on_conversation": _conversation_role({"tools": ["a"]}),
    "conversation_field_on_call": _call_role({"context_scope": {"read_keys": ["k"]}}),
    "shared_role_call_field": _body(
        {"r": {"tools": ["a"]}}, work=_call_state(role="r")
    ),
}
_REFUSED_BY_THE_LOADER["shared_role_call_field"]["states"]["end"]["role"] = "r"

# Bodies the loader accepts, edges included: nothing here may be an error of the validator.
_ACCEPTED_BY_THE_LOADER = {
    "no_roles": _body(),
    "null_state_role": _with_state_role(None),
    "empty_role": _conversation_role({}),
    "smallest_budget": _call_role({"max_seconds": 1e-9}),
    "integer_budget": _call_role({"max_seconds": 30}),
    "name_of_the_longest_length": _conversation_role({"model": "a" * 64}),
    "role_name_at_the_cap": _body({"a" * 100: {"persona": "p"}}),
    "empty_tools_on_call": _call_role({"tools": []}),
    "shared_role_common_fields": _body(
        {"r": {"persona": "p", "instructions": "i", "model": "fast"}},
        work=_call_state(role="r"),
    ),
    "unused_role": _body({"r": {"persona": "p"}}),
    "completion_without_role": _body({}, tools=_completion_state()),
}


class TestValidatorParityForRoles:
    """Plan 32019baf step 6, success criterion 3: the validator reports an ERROR where the
    loader refuses and nowhere else, with the loader's own message and no extra error."""

    @pytest.mark.parametrize("label", sorted(_REFUSED_BY_THE_LOADER))
    def test_every_loader_refusal_is_a_validator_error_with_the_same_message(
        self, label
    ):
        body = _REFUSED_BY_THE_LOADER[label]
        messages = _loader_messages(body)
        assert messages, "the loader must refuse this body"
        result = FSMValidator(body).validate()
        assert result.is_valid is False
        for message in messages:
            assert any(message in error for error in result.errors), (
                message,
                result.errors,
            )

    @pytest.mark.parametrize("label", sorted(_REFUSED_BY_THE_LOADER))
    def test_a_role_defect_adds_no_error_beyond_the_loaders(self, label):
        """Every error is a ``Schema:`` one: no raw-dict check of ``structure.py`` adds a
        second sentence of its own to a body the model cannot be built from."""
        errors = FSMValidator(_REFUSED_BY_THE_LOADER[label]).validate().errors
        assert errors
        assert all(error.startswith("Schema:") for error in errors), errors

    @pytest.mark.parametrize("label", sorted(_ACCEPTED_BY_THE_LOADER))
    def test_what_the_loader_accepts_the_validator_accepts_with_no_error(self, label):
        body = _ACCEPTED_BY_THE_LOADER[label]
        FSMDefinition(**body)
        result = FSMValidator(body).validate()
        assert result.errors == []
        assert result.is_valid is True

    def test_a_zero_or_negative_budget_is_an_error_not_a_warning(self):
        """The one gap the sweep found: ``gt=0`` raises pydantic's ``greater_than``, which was
        not on the validator's allow-list, so ``fsm-llm-validate`` printed a warning for a
        file ``API.from_file`` refuses (a call state's ``max_seconds`` had the same gap)."""
        for budget in (0, -1):
            result = FSMValidator(_call_role({"max_seconds": budget})).validate()
            assert result.is_valid is False
            assert any("greater than 0" in error for error in result.errors)
        on_call = _body(
            {},
            work=_state(
                "work",
                call={"target": "x", "on_failure": "end", "max_seconds": 0},
                transitions=[_failure_edge("call_result")],
            ),
        )
        with pytest.raises(ValidationError):
            FSMDefinition(**on_call)
        assert FSMValidator(on_call).validate().is_valid is False

    @pytest.mark.parametrize("field", sorted(Role.model_fields))
    def test_every_role_field_has_a_refused_row(self, field):
        """A new `Role` field must add a refusal row here."""
        names = {
            "persona": "persona_over_cap",
            "instructions": "instructions_over_cap",
            "model": "model_with_slash",
            "tools": "tools_not_names",
            "approval": "approval_with_colon",
            "max_seconds": "max_seconds_zero",
            "context_scope": "scope_unknown_keyword",
        }
        assert field in names, f"add a refused row for Role.{field}"
        assert names[field] in _REFUSED_BY_THE_LOADER

    def test_the_validator_is_not_stricter_on_the_whole_matrix(self):
        """The IFF over both tables: invalid exactly when the loader raises."""
        every = {**_REFUSED_BY_THE_LOADER, **_ACCEPTED_BY_THE_LOADER}
        for label, body in every.items():
            try:
                FSMDefinition(**body)
                loader_refuses = False
            except ValidationError:
                loader_refuses = True
            assert (
                FSMValidator(body).validate().is_valid is False
            ) is loader_refuses, label


class TestSchema44:
    def test_the_default_is_the_constant_and_the_model_reads_it(self):
        # the roles came with 4.4; the default moved on to 5.0 with the arrival fields
        assert SCHEMA_VERSION_DEFAULT == "5.0"
        assert FSMDefinition.model_fields["version"].default == "5.0"
        assert _load(_body()).version == "5.0"

    def test_every_new_field_has_a_4_4_row(self):
        assert FIELD_VERSIONS["FSMDefinition.roles"] == "4.4"
        assert FIELD_VERSIONS["State.role"] == "4.4"
        for name in _ROLE_FIELDS:
            assert FIELD_VERSIONS[f"Role.{name}"] == "4.4"

    def test_a_4_3_definition_using_a_role_warns_and_a_4_4_one_is_quiet(self):
        def definition(version: str) -> FSMDefinition:
            body = _body({"r": {"persona": "p"}})
            body["states"]["end"]["role"] = "r"
            body["version"] = version
            return _load(body)

        found = {(f.model, f.field) for f in newer_fields(definition("4.3"))}
        assert found == {("FSMDefinition", "roles"), ("State", "role")}
        assert newer_fields(definition("4.4")) == ()

    def test_a_4_3_definition_with_no_role_is_quiet(self):
        body = _body()
        body["version"] = "4.3"
        assert newer_fields(_load(body)) == ()


# The id of a definition that declares no version and no role, recorded from the PARENT
# commit (version default 4.3, no role fields) with the body of `_plain`.
_PLAIN_FSM_ID = "fsm_PlainBot_6c01b350"


def _plain() -> dict[str, Any]:
    return {
        "name": "PlainBot",
        "description": "A plain definition with no role and no declared version.",
        "initial_state": "start",
        "persona": "A friendly assistant.",
        "handler_only_keys": ["secret_note"],
        "states": {
            "start": {
                "id": "start",
                "description": "Greet and collect a name.",
                "purpose": "Collect the name.",
                "required_context_keys": ["name"],
                "response_instructions": "Greet the user.",
                "context_scope": {"read_keys": ["name"]},
                "transitions": [
                    {
                        "target_state": "work",
                        "description": "Name known.",
                        "priority": 10,
                        "conditions": [
                            {
                                "description": "Name present.",
                                "requires_context_keys": ["name"],
                                "logic": {"==": [{"var": "name"}, "ada"]},
                            }
                        ],
                    },
                    {"target_state": "end", "description": "Give up.", "priority": 50},
                ],
            },
            "work": _call_state("work"),
            "end": {"id": "end", "description": "Done.", "purpose": "Say goodbye."},
        },
    }


class TestFsmIdentity:
    def test_a_definition_omitting_the_version_keeps_the_id_recorded_on_the_parent(
        self,
    ):
        assert API.process_fsm_definition(_plain())[1] == _PLAIN_FSM_ID

    def test_the_default_spelled_out_is_the_omitted_id(self):
        explicit = {**_plain(), "version": SCHEMA_VERSION_DEFAULT}
        assert API.process_fsm_definition(explicit)[1] == _PLAIN_FSM_ID

    def test_an_explicit_4_4_moves_the_id_once_the_default_is_5_0(self):
        # the documented BREAKING exception of schema 5.0: 4.4 is below the default now
        explicit = {**_plain(), "version": "4.4"}
        assert API.process_fsm_definition(explicit)[1] != _PLAIN_FSM_ID

    def test_an_explicit_4_3_moves_the_id_once_the_default_is_4_4(self):
        # the documented BREAKING exception: 4.3 is below the default, so it enters the hash
        explicit = {**_plain(), "version": "4.3"}
        moved = API.process_fsm_definition(explicit)[1]
        assert moved != _PLAIN_FSM_ID
        assert moved.startswith("fsm_PlainBot_")

    def test_an_explicit_older_version_still_moves_the_id(self):
        for old in ("4.0", "4.1", "4.2"):
            assert API.process_fsm_definition({**_plain(), "version": old})[1] != (
                _PLAIN_FSM_ID
            )

    def test_upgrading_a_4_3_file_restores_the_omitted_id(self, tmp_path):
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps({**_plain(), "version": "4.3"}), encoding="utf-8")
        before = API.process_fsm_definition(str(path))[1]
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is True and result.refusal is None
        assert (
            json.loads(path.read_text(encoding="utf-8"))["version"]
            == SCHEMA_VERSION_DEFAULT
        )
        after = API.process_fsm_definition(str(path))[1]
        assert before != after == _PLAIN_FSM_ID

    def test_upgrading_a_4_4_file_restores_the_omitted_id(self, tmp_path):
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps({**_plain(), "version": "4.4"}), encoding="utf-8")
        before = API.process_fsm_definition(str(path))[1]
        assert upgrade_fsm_file(str(path)).rewritten is True
        after = API.process_fsm_definition(str(path))[1]
        assert before != after == _PLAIN_FSM_ID

    def test_a_current_file_is_left_alone_by_the_upgrade(self, tmp_path):
        path = tmp_path / "fsm.json"
        text = json.dumps({**_plain(), "version": SCHEMA_VERSION_DEFAULT})
        path.write_text(text, encoding="utf-8")
        result = upgrade_fsm_file(str(path))
        assert result.rewritten is False and result.refusal is None
        assert path.read_text(encoding="utf-8") == text

    def test_upgrading_a_4_3_file_that_wears_a_role_keeps_the_role(self, tmp_path):
        body = {**_plain(), "version": "4.3", "roles": {"r": {"persona": "p"}}}
        body["states"]["end"]["role"] = "r"
        path = tmp_path / "fsm.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        assert upgrade_fsm_file(str(path)).rewritten is True
        upgraded = json.loads(path.read_text(encoding="utf-8"))
        assert upgraded["version"] == SCHEMA_VERSION_DEFAULT
        assert upgraded["roles"] == body["roles"]
        assert upgraded["states"]["end"]["role"] == "r"
