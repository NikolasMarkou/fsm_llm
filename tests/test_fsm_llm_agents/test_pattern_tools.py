"""``tool_options``: the ``tools`` option of a graph pattern (plan b6b24aef, step 2, D-005).

The function reads a ``ToolRegistry`` once and says, for each tool, which parameters the generated
``call`` state passes and from where. These rows pin that reading and every refusal, on registries built
with explicit schemas (the shapes agents really register).
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents.pattern_tools import tool_options
from fsm_llm.constants import MAX_EXPAND_ITEMS
from fsm_llm.core.definitions import AgentError
from fsm_llm.tools import ToolRegistry


def _registry(**schemas: dict[str, Any] | None) -> ToolRegistry:
    registry = ToolRegistry()
    for name, schema in schemas.items():
        registry.register_function(
            lambda params: "ok",
            name=name,
            description=f"tool {name}",
            parameter_schema=schema,
        )
    return registry


def _by_name(options: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in options}


def _sources(entry: dict[str, Any]) -> dict[str, str]:
    return {p["name"]: p["source"] for p in entry["parameters"]}


class TestTheShape:
    def test_an_entry_per_tool_in_registry_order_with_the_parameters_it_passes(self):
        registry = _registry(
            zeta={"properties": {"q": {"type": "string"}}, "required": ["q"]},
            alpha={
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                    "mode": {"type": "string", "default": "fast"},
                    "note": {"type": "string"},
                },
                "required": ["a", "b"],
            },
        )
        options = tool_options(registry)
        assert [e["name"] for e in options] == ["zeta", "alpha"]
        alpha = options[1]
        assert alpha["keys"] == ["a", "b", "mode"]
        assert alpha["parameters"] == [
            {"name": "a", "required": True, "type": "integer", "source": "input"},
            {"name": "b", "required": True, "type": "integer", "source": "input"},
            {
                "name": "mode",
                "required": False,
                "type": "string",
                "source": "default",
                "default": "fast",
            },
            {"name": "note", "required": False, "type": "string", "source": "skip"},
        ]

    def test_a_tool_with_no_parameter_passes_no_key(self):
        entry = _by_name(tool_options(_registry(ping={"properties": {}})))["ping"]
        assert entry == {"name": "ping", "keys": [], "parameters": [], "args": None}

    def test_the_result_is_fresh_json_that_shares_nothing_with_the_registry(self):
        registry = _registry(
            t={"properties": {"d": {"type": "string", "default": "z"}}, "required": []}
        )
        first = tool_options(registry)
        first[0]["parameters"][0]["default"] = "changed"
        again = tool_options(registry)
        assert again[0]["parameters"][0]["default"] == "z"
        assert registry.get("t").parameter_schema["properties"]["d"]["default"] == "z"


class TestWhatIsRequired:
    def test_a_schema_with_no_required_key_makes_every_parameter_required(self):
        """The agents' convention (``recover_tool_input``), not ``describe_tool``'s: the shipped
        ``search`` and ``calc`` declare ``{"properties": {"x": ...}}`` and must still receive ``x``."""
        entry = _by_name(
            tool_options(
                _registry(
                    search={"properties": {"x": {"type": "string"}}},
                    pair={"properties": {"a": {}, "b": {}}},
                )
            )
        )
        assert _sources(entry["search"]) == {"x": "task"}
        assert _sources(entry["pair"]) == {"a": "input", "b": "input"}

    def test_an_empty_required_list_makes_every_parameter_optional(self):
        entry = tool_options(
            _registry(t={"properties": {"a": {}, "b": {"default": 1}}, "required": []})
        )[0]
        assert _sources(entry) == {"a": "skip", "b": "default"}
        assert entry["keys"] == ["b"]


class TestWhereAParameterComesFrom:
    def test_the_one_required_parameter_is_recovered_from_the_task_by_its_type(
        self, subtests
    ):
        for spec, source in [
            ({"type": "string"}, "task"),
            ({}, "task"),
            ({"type": ["string", "null"]}, "task"),
            ({"type": "array"}, "task_list"),
            ({"type": "integer"}, "input"),
            ({"type": "object"}, "input"),
            ({"type": "boolean"}, "input"),
        ]:
            with subtests.test(spec=spec, source=source):
                entry = tool_options(
                    _registry(t={"properties": {"p": spec}, "required": ["p"]})
                )[0]
                assert entry["parameters"][0]["source"] == source

    def test_two_required_parameters_are_never_recovered(self):
        entry = tool_options(
            _registry(
                t={"properties": {"a": {"type": "string"}, "b": {"type": "string"}}}
            )
        )[0]
        assert set(_sources(entry).values()) == {"input"}

    def test_an_optional_beside_the_one_required_does_not_stop_its_recovery(self):
        entry = tool_options(
            _registry(
                t={
                    "properties": {"q": {"type": "string"}, "n": {"type": "integer"}},
                    "required": ["q"],
                }
            )
        )[0]
        assert _sources(entry) == {"q": "task", "n": "skip"}

    def test_an_optional_with_a_scalar_default_passes_it(self, subtests):
        for default in [
            "text",
            3,
            2.5,
            True,
            False,
            0,
            "",
        ]:
            with subtests.test(default=default):
                entry = tool_options(
                    _registry(
                        t={"properties": {"o": {"default": default}}, "required": []}
                    )
                )[0]
                assert entry["parameters"][0]["source"] == "default"
                assert entry["parameters"][0]["default"] == default

    @pytest.mark.parametrize(
        "default",
        [None, [1], {"a": 1}, "hello {{name}}", "{{x}}"],
    )
    def test_a_default_that_is_no_plain_scalar_is_not_passed(self, default):
        """null, a list, an object and a text with ``{{`` (the expander refuses it as an option value)."""
        entry = tool_options(
            _registry(t={"properties": {"o": {"default": default}}, "required": []})
        )[0]
        assert entry["parameters"][0]["source"] == "skip"
        assert "default" not in entry["parameters"][0]
        assert entry["keys"] == []

    def test_a_type_list_with_no_single_type_has_no_type(self):
        entry = tool_options(
            _registry(t={"properties": {"p": {"type": ["integer", "string"]}}})
        )[0]
        assert entry["parameters"][0]["type"] == ""


class TestRefusals:
    @pytest.mark.parametrize("registry", [None, ToolRegistry()])
    def test_no_tool_is_a_clear_error_and_never_an_empty_option(self, registry):
        with pytest.raises(AgentError, match="at least one tool"):
            tool_options(registry)

    def test_a_registry_past_the_expander_bound_is_refused_by_name(self):
        registry = _registry(
            **{f"t{i}": {"properties": {}} for i in range(MAX_EXPAND_ITEMS + 1)}
        )
        with pytest.raises(AgentError, match=str(MAX_EXPAND_ITEMS)):
            tool_options(registry)

    def test_the_bound_itself_is_accepted(self):
        registry = _registry(
            **{f"t{i}": {"properties": {}} for i in range(MAX_EXPAND_ITEMS)}
        )
        assert len(tool_options(registry)) == MAX_EXPAND_ITEMS

    @pytest.mark.parametrize("name", ["_hidden", "-flag"])
    def test_a_tool_name_that_is_no_call_target_is_refused_and_named(self, name):
        # a tool is a `call` target: it starts with a letter or a digit
        with pytest.raises(AgentError, match="call target") as caught:
            tool_options(_registry(**{name: {"properties": {}}}))
        assert name[:60] in str(caught.value)

    @pytest.mark.parametrize("name", ["web-search", "a-b-c"])
    def test_a_hyphen_is_part_of_a_call_target(self, name):
        assert tool_options(_registry(**{name: {"properties": {}}}))[0]["name"] == name

    def test_a_leading_digit_is_a_valid_call_target(self):
        assert (
            tool_options(_registry(**{"9lives": {"properties": {}}}))[0]["name"]
            == "9lives"
        )

    @pytest.mark.parametrize("parameter", ["a-b", "x.y", "1st", "{{x}}", "$each", ""])
    def test_a_parameter_name_that_is_no_path_segment_is_refused_by_tool(
        self, parameter
    ):
        with pytest.raises(AgentError, match="'t'"):
            tool_options(_registry(t={"properties": {parameter: {"type": "string"}}}))

    @pytest.mark.parametrize("parameter", ["_hidden", "system_x", "visits"])
    def test_a_parameter_the_graph_would_pass_must_be_a_public_name(self, parameter):
        with pytest.raises(AgentError, match=r"'remember'.*rename the parameter"):
            tool_options(
                _registry(
                    remember={
                        "properties": {parameter: {"type": "string"}},
                        "required": [parameter],
                    }
                )
            )

    @pytest.mark.parametrize("parameter", ["key", "token", "password"])
    def test_a_secret_looking_parameter_name_is_passed(self, parameter):
        """The memory tools take ``key``: it names a tool parameter, not a context key (D-004)."""
        entry = tool_options(
            _registry(
                remember={
                    "properties": {parameter: {"type": "string"}},
                    "required": [parameter],
                }
            )
        )[0]

        assert entry["keys"] == [parameter]

    def test_a_secret_looking_parameter_the_graph_never_passes_is_fine(self):
        entry = tool_options(
            _registry(t={"properties": {"token": {"type": "string"}}, "required": []})
        )[0]

        assert _sources(entry) == {"token": "skip"}

    def test_no_message_shows_a_default_value(self):
        registry = _registry(
            t={"properties": {"bad name": {"default": "SECRET-VALUE"}}}
        )
        with pytest.raises(AgentError) as caught:
            tool_options(registry)
        assert "SECRET-VALUE" not in str(caught.value)
