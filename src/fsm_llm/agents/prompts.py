"""Prompt builders for agent tool awareness and observation formatting.

The prompt text of a pattern is in its document; here is what a run fills in from its
tools, and the text of a chain step. The texts of a ``ChainStep`` go in unsanitized, so
they must be developer-authored, never live end-user content.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from fsm_llm.tools import ToolRegistry, schema_types, tool_parameters_schema

if TYPE_CHECKING:
    from .semantic_tools import SemanticToolRegistry


# Every generated text field opens with this sentence, in the documents too: a small model returns null for a value the prompt does not hold.
_COMPOSE = (
    "This value does not exist yet: do not look for it in the messages or the "
    "context, compose it yourself now and never return null. "
)


def _build_tool_example(tool_name: str, schema: dict) -> str:
    """Build a compact JSON example for a call of the tool with *schema*.

    *schema* is the tool's ``tool_parameters_schema`` (its ``$defs`` resolve
    ``$ref`` parameters).
    """
    import json

    example_values: dict[str, object] = {}
    for pname, pschema in schema.get("properties", {}).items():
        types = [t for t in schema_types(pschema, root=schema) if t != "null"]
        ptype = types[0] if types else "string"
        if ptype == "number" or ptype == "integer":
            example_values[pname] = 0
        elif ptype == "boolean":
            example_values[pname] = True
        else:
            example_values[pname] = f"<{pname}>"

    return json.dumps({"tool_name": tool_name, "tool_input": example_values})


def _get_tool_list(
    registry: ToolRegistry,
    task_description: str | None = None,
) -> tuple[str, list]:
    """Get tool prompt text and tool list, with optional semantic filtering.

    When the registry is a SemanticToolRegistry and a task_description is
    provided, returns only the most relevant tools for the task.
    """
    if task_description and hasattr(registry, "retrieve"):
        # The `hasattr(registry, "retrieve")` guard means registry is a
        # SemanticToolRegistry here, whose `to_prompt_description` accepts `query`
        # (base ToolRegistry has neither); the cast follows that narrowing for mypy.
        semantic = cast("SemanticToolRegistry", registry)
        tool_text = semantic.to_prompt_description(query=task_description)
        tools = semantic.retrieve(task_description)
    else:
        tool_text = registry.to_prompt_description()
        tools = registry.list_tools()
    return tool_text, tools


def tool_list(registry: ToolRegistry, task_description: str | None = None) -> str:
    """The registry's tool list, narrowed to the task by a semantic registry."""
    return _get_tool_list(registry, task_description)[0]


def build_think_extraction_instructions(
    registry: ToolRegistry,
    include_observations: bool = True,
    task_description: str | None = None,
) -> str:
    """Build extraction instructions for the think state."""
    tool_list, tools = _get_tool_list(registry, task_description)

    if include_observations:
        intro = (
            "Analyze the task and all previous observations to decide your next action."
        )
    else:
        intro = "Analyze the task to decide your next action."

    parts = [
        intro,
        "",
        tool_list,
        "",
        "Extract the following as JSON:",
        '- "tool_name": name of the tool to use (must be one of the available tools), or "none" if no tool is needed',
        '- "tool_input": a JSON object with the parameters for the tool (MUST include all required parameters)',
        '- "reasoning": your step-by-step reasoning for choosing this action',
        '- "should_terminate": true if you have enough information to answer the task, false otherwise',
    ]

    # Generate per-tool examples from registry (uses filtered list if semantic)
    tools_with_params = []
    for tool in tools:
        schema = tool_parameters_schema(tool)
        if schema.get("properties"):
            tools_with_params.append((tool.name, schema))

    if tools_with_params:
        parts.append("")
        parts.append("Examples for each tool (you MUST provide tool_input parameters):")
        for tool_name, schema in tools_with_params:
            parts.append(_build_tool_example(tool_name, schema))
    else:
        parts.append("")
        parts.append("Example — using a tool:")
        parts.append(
            '{"tool_name": "search", "tool_input": {"query": "example query"}, '
            '"reasoning": "I need to find this information", "should_terminate": false}'
        )

    parts.extend(
        [
            "",
            "Example — terminating with enough information:",
            '{"tool_name": "none", "tool_input": {}, '
            '"reasoning": "I have all the information needed", "should_terminate": true}',
        ]
    )

    parts.extend(
        [
            "",
            "RULES:",
            "1. You MUST select a tool on the first iteration. "
            "Do not set should_terminate=true without calling at least one tool first.",
            "2. Only set should_terminate=true AFTER you have tool results that fully answer the task.",
            "3. Always provide the required parameters for the selected tool.",
        ]
    )

    if include_observations:
        parts.extend(
            [
                "",
                "IMPORTANT: Review all previous observations carefully before deciding.",
                "If previous tool calls have provided sufficient information, set should_terminate to true.",
                "Do NOT repeat the same tool call with the same parameters.",
            ]
        )

    return "\n".join(parts)


def tool_section(
    registry: ToolRegistry | None, task_description: str | None = None
) -> str:
    """The registry's tool list as a prompt section, or "" with no tools."""
    if registry is None or len(registry) == 0:
        return ""
    return "\n\n" + tool_list(registry, task_description)


# These two rules stop small models adding plan steps that need no tool: never add "one tool call per step" or "plan exactly the task's listed steps", and never name a loop or a signal.
def no_tool_rule(
    registry: ToolRegistry | None, task_description: str | None = None
) -> str:
    """The rule of a plan prompt against a step that needs no tool, or "" with no tools."""
    if registry is None or len(registry) == 0:
        return ""
    return (
        " Add no step that needs no tool (such as combining, comparing, "
        "synthesizing, drafting or reviewing results already gathered) "
        "unless the task asks for one: the final answer is written from "
        "the step results after the last step."
    )


def build_chain_step_field_instructions(
    index: int,
    name: str,
    response_instructions: str,
    extraction_instructions: str,
) -> str:
    """Per-field instructions for step ``index`` (0-based) of a prompt chain.

    ``chain_step_result`` (any) is the step's output. The ChainStep's
    ``response_instructions`` say what the step does and its
    ``extraction_instructions`` what the output must hold; the prompt shows
    ``chain_results`` (the earlier steps' outputs).
    """
    return (
        f"{_COMPOSE}The complete output of pipeline step {index + 1} "
        f"('{name}') as plain text (not a JSON object), building on the "
        f"earlier steps' outputs in chain_results. Step: {response_instructions} "
        f"The output must cover: {extraction_instructions}"
    )
