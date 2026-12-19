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


class TestWhatIsRequired:
    def test_an_empty_required_list_makes_every_parameter_optional(self):
        entry = tool_options(
            _registry(t={"properties": {"a": {}, "b": {"default": 1}}, "required": []})
        )[0]
        assert _sources(entry) == {"a": "skip", "b": "default"}
        assert entry["keys"] == ["b"]


class TestWhereAParameterComesFrom:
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


class TestRefusals:
    def test_a_registry_past_the_expander_bound_is_refused_by_name(self):
        registry = _registry(
            **{f"t{i}": {"properties": {}} for i in range(MAX_EXPAND_ITEMS + 1)}
        )
        with pytest.raises(AgentError, match=str(MAX_EXPAND_ITEMS)):
            tool_options(registry)

    def test_a_secret_looking_parameter_the_graph_never_passes_is_fine(self):
        entry = tool_options(
            _registry(t={"properties": {"token": {"type": "string"}}, "required": []})
        )[0]

        assert _sources(entry) == {"token": "skip"}
