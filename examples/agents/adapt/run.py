"""
ADaPT Agent Example -- Adaptive Decomposition and Planning
==========================================================

Demonstrates the ADaPT pattern: attempt a task directly, and if
it's too complex, decompose it into subtasks solved recursively.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/adapt/run.py
"""

import os
import sys

from fsm_llm.agents import Agent, ToolRegistry, tool


@tool
def search(query: str) -> str:
    """Search the web for information."""
    q = query.lower()
    facts = {
        "python": "Python is a high-level language. Latest stable: 3.12. Created by Guido van Rossum.",
        "rust": "Rust is a systems language focused on safety. Created by Mozilla Research.",
        "javascript": "JavaScript is the language of the web. Runs in browsers and Node.js.",
        "go": "Go (Golang) is a statically typed language by Google. Known for concurrency.",
        "java": "Java is a class-based OOP language. Runs on the JVM. Used in enterprise.",
    }
    for key, value in facts.items():
        if key in q:
            return value
    return f"No results for: {query}"


@tool
def summarize(text: str) -> str:
    """Summarize a block of text into key points."""
    words = text.split()
    if len(words) > 20:
        return f"Summary ({len(words)} words): {' '.join(words[:20])}..."
    return f"Summary: {text}"


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    api_key = os.environ.get("OPENAI_API_KEY")

    if not api_key and "ollama" not in model.lower():
        print("Set OPENAI_API_KEY or use: export LLM_MODEL=ollama_chat/<your-model>")
        return

    registry = ToolRegistry()
    registry.register(search._tool_definition)
    registry.register(summarize._tool_definition)

    agent = Agent(
        "adapt", registry, model=model, max_iterations=7, temperature=0.7, max_depth=2
    )

    task = (
        "Summarize the key differences between Python and Rust for building web APIs."
    )

    print("=" * 60)
    print("ADaPT Agent -- Adaptive Decomposition")
    print("=" * 60)
    print(f"Model: {model}")
    print("Max depth: 2")
    print(f"Task: {task}\n")

    try:
        result = agent.run(task)
        print(f"\nAnswer: {result.answer}")
        print(f"Success: {result.success}")
        print(f"Iterations: {result.detail['iterations_used']}")
        print(f"Tools used: {result.detail['tools_used']}")
    except Exception as e:
        print(f"Error: {e}")
        return

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "answer_present": result.answer is not None and len(str(result.answer)) > 10,
        "iterations_ok": result.detail["iterations_used"] >= 1,
        "completed": result.success,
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
