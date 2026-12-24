"""
Method 4: Reasoning as a tool (the reasoning_react pattern)
============================================================

Uses the ``reasoning_react`` pattern, a react agent with a ``reason``
tool. When the LLM selects ``reason``, the tool runs a reasoning solve
on the ``problem`` it was given, and the solution is an observation of the
agent loop.

The agent autonomously decides when to use structured reasoning
versus regular tools based on task complexity.

Run:
    export OPENAI_API_KEY=your-key-here
    python examples/agents/reasoning_stacking/run.py

    # Or with Ollama:
    export LLM_MODEL=ollama_chat/qwen3.5:9b
    python examples/agents/reasoning_stacking/run.py
"""

import os
import sys

from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.reasoning.calculator import evaluate_expression

# ──────────────────────────────────────────────
# Tool Definitions
# ──────────────────────────────────────────────


def search(params: dict) -> str:
    """Search for factual information."""
    query = params.get("query", "")
    q = query.lower()

    results = {
        "population of france": "France: ~68.4 million people (2024).",
        "speed of light": "Speed of light: 299,792,458 m/s.",
        "boiling point": "Water boils at 100C (212F) at sea level.",
        "prime number": "A prime is a natural number > 1 divisible only by 1 and itself.",
    }

    for key, value in results.items():
        if key in q:
            return value
    return f"No results for '{query}'."


def calculate(params: dict) -> str:
    """Evaluate a math expression."""
    expression = params.get("expression", "")
    if not expression or not expression.strip():
        return "Error: Empty expression"

    try:
        result = evaluate_expression(expression)
        return f"{expression} = {result}"
    except ValueError as e:
        return f"Error: {e}"


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────


def main() -> None:
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )

    # Build tool registry (reason is auto-registered)
    registry = ToolRegistry()
    registry.register_function(
        search,
        name="search",
        description="Search the web for factual information",
        parameter_schema={
            "properties": {"query": {"type": "string", "description": "Search query"}}
        },
    )
    registry.register_function(
        calculate,
        name="calculate",
        description="Evaluate a mathematical expression",
        parameter_schema={
            "properties": {
                "expression": {"type": "string", "description": "Math expression"}
            }
        },
    )

    agent = Agent(
        "reasoning_react", registry, model=model, max_iterations=12, temperature=0.7
    )

    print("=" * 60)
    print("Method 4: Reasoning via FSM Stacking")
    print("=" * 60)
    print(f"Model: {model}")
    print(f"Tools: {', '.join(registry.tool_names)}")
    print("  (reason tool auto-registered by the reasoning_react pattern)")
    print("Type a question or 'quit' to exit.\n")

    last_result = None
    tasks_completed = 0

    while True:
        task = input("Task: ").strip()
        if task.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not task:
            continue

        print(f"\nAgent working on: {task}")
        print("-" * 40)

        try:
            result = agent.run(task)
            print(f"\nAnswer: {result.answer}")
            print(f"Tools used: {result.detail['tools_used']}")
            print(f"Iterations: {result.detail['iterations_used']}")

            # Show reasoning integration results if present
            for note in result.outputs.get("observations", []):
                if "Structured reasoning result" in str(note):
                    print(f"Reasoning: {str(note)[:300]}...")
            last_result = result
            tasks_completed += 1
        except Exception as e:
            print(f"Error: {e}")
        print()

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "answer_present": last_result is not None and len(str(last_result.answer)) > 10,
        "iterations_ok": last_result is not None
        and last_result.detail["iterations_used"] >= 1,
        "tools_called": last_result is not None
        and len(last_result.detail["tools_used"]) > 0,
        "completed": tasks_completed >= 1,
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
