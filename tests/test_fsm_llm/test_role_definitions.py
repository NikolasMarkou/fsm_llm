"""Roles per phase, the data model and the loader (plan 32019baf, step 4; docs/agents_in_fsm.md).

``Role`` (names and operator text), ``FSMDefinition.roles``, ``State.role``, the per-kind
``KindSpec.role_fields``, the loader rules, the schema 4.4 tiers and the default version bump
with its one documented ``fsm_id`` exception (an explicit ``"version": "4.3"``). The engine
does nothing with a role yet (later steps), so every row here is about the definition.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.definitions import FSMDefinition, Role, State
from fsm_llm.core.definitions.schema import (
    SCHEMA_VERSION_DEFAULT,
)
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
    def test_the_context_scope_is_the_state_model_and_refuses_extras(self):
        with pytest.raises(ValidationError):
            Role(context_scope={"read_keys": ["a"], "read_key": ["b"]})
        with pytest.raises(ValidationError):
            Role(context_scope={"read_keys": "a"})


class TestDefinitionRoles:
    def test_the_default_is_an_empty_table_and_no_state_role(self):
        definition = _load(_body())
        assert definition.roles == {}
        assert all(state.role is None for state in definition.states.values())
        assert State.model_fields["role"].default is None

    def test_a_role_name_of_the_state_id_length_loads_and_one_more_is_refused(self):
        assert _load(_body({"r" * 100: {"persona": "p"}}))
        assert "role name" in _refusal(_body({"r" * 101: {"persona": "p"}}))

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
            ("synthesize", _synthesize_state("solve", role="r")),
        ],
    )
    def test_a_role_on_a_kind_that_takes_none_is_refused(self, kind, state):
        kind_name = kind
        message = _refusal(_body({"r": {"persona": "p"}}, **{state["id"]: state}))
        assert f"a {kind_name} state cannot wear a role" in message
        assert f"State '{state['id']}'" in message

    def test_a_removed_or_unknown_role_keyword_in_a_table_raises(self):
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            _load(_body({"r": {"profile": "x"}}))


class TestFieldsPerKind:
    def test_a_call_state_refuses_the_conversation_only_field(self):
        body = _body(
            {"r": {"persona": "p", "context_scope": {"read_keys": ["k"]}}},
            work=_call_state(role="r"),
        )
        message = _refusal(body)
        assert "State 'work'" in message
        assert "context_scope" in message and "a call state does not take" in message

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
    on_synthesize = _body({"r": {"persona": "p"}}, solve=_synthesize_state(role="r"))
    bad_name = _body({"bad-name": {"persona": "p"}})
    return [unknown, wrong_field, on_synthesize, bad_name]


class TestTheValidatorIsNeverStricter:
    """`FSMValidator` builds the same `FSMDefinition`, so it inherits every loader rule."""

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
    "role_on_completion": _body({"r": {}}, tools=_completion_state(role="r")),
}


class TestValidatorParityForRoles:
    """Plan 32019baf step 6, success criterion 3: the validator reports an ERROR where the
    loader refuses and nowhere else, with the loader's own message and no extra error."""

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
    def test_the_default_spelled_out_is_the_omitted_id(self):
        explicit = {**_plain(), "version": SCHEMA_VERSION_DEFAULT}
        assert API.process_fsm_definition(explicit)[1] == _PLAIN_FSM_ID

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
