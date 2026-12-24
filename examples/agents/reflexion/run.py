"""
Reflexion Agent Example — Self-Improving Search Agent
=====================================================

Demonstrates the Reflexion pattern: extends ReAct with evaluation and
verbal self-critique. When the agent's answer doesn't pass evaluation,
it reflects on what went wrong, stores the lesson in episodic memory,
and retries with improved strategy.

Tools:
  - search: Simulates a web search
  - calculate: Evaluates math expressions

Run:
    export OPENAI_API_KEY=your-key-here
    python examples/agents/reflexion/run.py

    # Or with Ollama:
    export LLM_MODEL=ollama_chat/qwen3.5:9b
    python examples/agents/reflexion/run.py
"""

import os
import sys

from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.reasoning.calculator import evaluate_expression

# ──────────────────────────────────────────────
# Tool Definitions
# ──────────────────────────────────────────────


def search(params: dict) -> str:
    """Simulate a web search engine."""
    query = params.get("query", "")
    q = query.lower()

    results = {
        ("population", "density"): (
            "Population density is calculated as population divided by area."
        ),
        ("population", "france"): (
            "France has a population of approximately 68.4 million people."
        ),
        ("area", "france"): "France has an area of approximately 643,801 km².",
    }

    for words, value in results.items():
        if all(word in q for word in words):
            return value
    return f"No specific results for: {query}"


def calculate(params: dict) -> str:
    """Evaluate a math expression."""
    expression = params.get("expression", "")
    if not expression or not expression.strip():
        return "Error: Empty expression"

    try:
        return str(evaluate_expression(expression))
    except ValueError as e:
        return f"Calculation error: {e}"


# ──────────────────────────────────────────────
# Agent Setup and Execution
# ──────────────────────────────────────────────


def main() -> None:
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )

    # Register tools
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
        description="Evaluate a math expression",
        parameter_schema={
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "math expression to evaluate",
                }
            }
        },
    )

    # Create Reflexion agent: the model judges its own answer in the graph's evaluate state

    agent = Agent(
        "reflexion",
        registry,
        model=model,
        max_iterations=8,
        temperature=0.5,
        max_reflections=3,
    )

    # Run the agent
    task = (
        "What is the population density of France in people per square kilometer? "
        "Give a specific number computed from searched figures."
    )
    print(f"Task: {task}")
    print(f"Model: {model}")
    print("-" * 60)

    try:
        result = agent.run(task)

        print(f"\nAnswer: {result.answer}")
        print(f"Success: {result.success}")
        print(f"Iterations: {result.detail['iterations_used']}")
        print(f"Tools used: {result.detail['tools_used']}")

        # Show episodic memory (reflections)
        memory = result.outputs.get("episodic_memory", [])
        if memory:
            print(f"\nReflections ({len(memory)}):")
            for m in memory:
                if isinstance(m, dict):
                    print(f"  - {m.get('reflection', 'N/A')}")
    except Exception as e:
        print(f"Error: {e}")
        return

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "answer_present": result.answer is not None and len(str(result.answer)) > 10,
        "iterations_ok": result.detail["iterations_used"] >= 1,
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
