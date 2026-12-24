"""
REWOO Agent Example — Plan-First Tool Use
==========================================

Demonstrates the REWOO (Reasoning Without Observation) pattern:
the LLM plans ALL tool calls upfront in a single pass, then
executes them sequentially with evidence substitution (#E1, #E2).

This is more token-efficient than ReAct (2 LLM calls instead of
2*N for N tools) but less adaptive to intermediate results.

Tools:
  - search: Simulates web search
  - calculate: Performs arithmetic
  - lookup: Retrieves specific facts

Run:
    export OPENAI_API_KEY=your-key-here
    python examples/agents/rewoo/run.py

    # Or with Ollama:
    export LLM_MODEL=ollama_chat/qwen3.5:9b
    python examples/agents/rewoo/run.py
"""

import os
import sys

from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.reasoning.calculator import evaluate_expression


def search(params: dict) -> str:
    """Simulate a web search engine."""
    query = str(params.get("query", "")).lower()
    if "population" in query and "france" in query:
        return "France population: approximately 67.8 million (2024)."
    if "population" in query and "germany" in query:
        return "Germany population: approximately 84.4 million (2024)."
    if "gdp" in query and "france" in query:
        return "France GDP: approximately $3.05 trillion (2024)."
    return f"Search results for: {params.get('query', '')} — data found."


def calculate(params: dict) -> str:
    """Perform arithmetic calculations safely using AST parsing."""
    expression = str(params.get("expression", ""))
    if not expression.strip():
        return "Error: Empty expression"

    try:
        return f"Result: {evaluate_expression(expression)}"
    except ValueError as e:
        return f"Could not evaluate: {expression} ({e})"


def lookup(params: dict) -> str:
    """Look up specific facts."""
    topic = str(params.get("topic", "")).lower()
    facts = {
        "france capital": "Paris",
        "germany capital": "Berlin",
        "france area": "640,679 km²",
        "germany area": "357,022 km²",
    }
    for key, value in facts.items():
        if key in topic:
            return value
    return f"Lookup for '{params.get('topic', '')}': data available."


def main() -> None:
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )

    registry = ToolRegistry()
    registry.register_function(
        search,
        name="search",
        description="Search the web for information",
        parameter_schema={
            "properties": {
                "query": {"type": "string", "description": "search query string"}
            }
        },
    )
    registry.register_function(
        calculate,
        name="calculate",
        description="Perform arithmetic calculations",
        parameter_schema={
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "math expression to evaluate",
                }
            }
        },
    )
    registry.register_function(
        lookup,
        name="lookup",
        description="Look up specific facts about a topic",
        parameter_schema={
            "properties": {
                "topic": {"type": "string", "description": "topic to look up"}
            }
        },
    )

    agent = Agent("rewoo", registry, model=model, max_iterations=10, temperature=0.3)

    task = (
        "Find the population of France and Germany, calculate the "
        "difference, and tell me which country is more populous."
    )
    print(f"Task: {task}")
    print(f"Model: {model}")
    print("-" * 60)

    try:
        result = agent.run(task)

        print(f"\nAnswer: {result.answer}")
        print(f"Success: {result.success}")
        print(f"Tools used: {result.detail['tools_used']}")

        # Show execution evidence
        evidence = result.outputs.get("evidence", {})
        if evidence:
            print(f"\nEvidence chain ({len(evidence)} steps):")
            for key, value in evidence.items():
                display = str(value)[:80]
                print(f"  {key}: {display}")
    except Exception as e:
        print(f"Error: {e}")
        return

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "answer_present": result.answer is not None and len(str(result.answer)) > 10,
        "tools_called": len(result.detail["tools_used"]) > 0,
    }
    extracted = 0
    for key, passed in checks.items():
        status = "EXTRACTED" if passed else "MISSING"
        if passed:
            extracted += 1
        print(f"  {key:25s}: {passed!s:40s} [{status}]")
    print(
        f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
    )


if __name__ == "__main__":
    main()
