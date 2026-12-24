"""
ADaPT Agent Example -- Adaptive Decomposition and Planning
==========================================================

Demonstrates the ADaPT pattern: attempt a task directly, and if
it's too complex, decompose it into subtasks solved recursively.
The pattern runs no tools.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/adapt/run.py
"""

import os
import sys

from fsm_llm.agents import Agent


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

    agent = Agent("adapt", model=model, max_iterations=7, temperature=0.7, max_depth=2)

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
