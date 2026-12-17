"""A tool whose parameters all have defaults requires none of them.

The schema inferred from such a function carries no ``required`` key, and so may the schema of an
MCP server. A hand-written schema with no ``required`` key keeps its reading in a graph pattern:
every declared parameter.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent, tool
from fsm_llm.agents.mcp import _mcp_schema_to_parameter_schema
from fsm_llm.agents.pattern_tools import tool_options
from fsm_llm.agents.tools import recover_tool_input
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs


def _typed(got: list[tuple[Any, ...]]) -> ToolRegistry:
    @tool
    def list_items(limit: int = 10, cursor: str = "") -> str:
        """List the items."""
        got.append((limit, cursor))
        return "three items"

    return ToolRegistry().register(list_items._tool_definition)


def _untyped(got: list[tuple[Any, ...]]) -> ToolRegistry:
    def list_items(limit=10, cursor=""):
        got.append((limit, cursor))
        return "three items"

    return ToolRegistry().register_function(list_items, description="List the items")


@pytest.mark.parametrize(
    ("tool_input", "called_with"),
    [
        ({"limit": 5}, (5, "")),
        ({"cursor": "b"}, (10, "b")),
        ({"limit": 5, "cursor": "b"}, (5, "b")),
        ({}, (10, "")),
    ],
    ids=["no cursor", "no limit", "both", "neither"],
)
@pytest.mark.parametrize("pattern", ["react", "reflexion"])
def test_a_call_may_omit_a_parameter_that_has_a_default(
    pattern, tool_input, called_with
):
    got: list[tuple[Any, ...]] = []
    model = runs.ScriptedModel("list_items", tool_input=tool_input)
    agent = Agent(pattern, tools=_typed(got), **runs._config(), llm_interface=model)
    agent.run("what is there")
    assert got and set(got) == {called_with}


def test_the_parameters_are_optional_with_the_defaults_of_the_function():
    (entry,) = tool_options(_typed([]))
    assert entry["parameters"] == [
        {
            "name": "limit",
            "required": False,
            "type": "integer",
            "source": "default",
            "default": 10,
        },
        {
            "name": "cursor",
            "required": False,
            "type": "string",
            "source": "default",
            "default": "",
        },
    ]


def test_a_default_of_another_type_than_the_schema_says_is_left_to_the_function():
    # an unannotated parameter is advertised as a string: 10 is no value to pass for it
    (entry,) = tool_options(_untyped([]))
    assert [p["source"] for p in entry["parameters"]] == ["skip", "default"]


def test_a_lone_text_parameter_with_a_default_still_takes_the_task():
    def search(query: str = "") -> str:
        return query

    registry = ToolRegistry().register_function(search, description="Search")
    (entry,) = tool_options(registry)
    assert [p["source"] for p in entry["parameters"]] == ["task"]
    assert recover_tool_input(registry, "search", {}, "find it") == {"query": "find it"}


def test_a_lone_number_with_a_default_is_not_required():
    def page(size: int = 20) -> str:
        return str(size)

    registry = ToolRegistry().register_function(page, description="Page")
    (entry,) = tool_options(registry)
    assert [(p["required"], p["source"]) for p in entry["parameters"]] == [
        (False, "default")
    ]


def test_a_hand_written_schema_with_no_required_key_keeps_its_reading():
    def find(limit: int = 10, cursor: str = "") -> str:
        return cursor

    registry = ToolRegistry().register_function(
        find,
        description="Find",
        parameter_schema={
            "properties": {
                "limit": {"type": "integer", "description": "How many"},
                "cursor": {"type": "string"},
            }
        },
    )
    (entry,) = tool_options(registry)
    assert [(p["required"], p["source"]) for p in entry["parameters"]] == [
        (True, "input"),
        (True, "input"),
    ]


def test_an_mcp_schema_with_no_required_key_requires_nothing():
    schema = _mcp_schema_to_parameter_schema(
        {"type": "object", "properties": {"path": {"type": "string"}}}
    )
    assert schema["required"] == []
    registry = ToolRegistry().register_function(
        lambda **_: "", name="ls", description="List", parameter_schema=schema
    )
    (entry,) = tool_options(registry)
    assert [p["required"] for p in entry["parameters"]] == [False]
    assert recover_tool_input(registry, "ls", {}, "list it") == {}
