"""
Orchestrator Agent Example -- Multi-Agent Coordination
======================================================

Demonstrates the orchestrator-workers pattern: the orchestrator
decomposes a task, delegates subtasks to worker agents, and
synthesizes the results.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/orchestrator/run.py
"""

import os
import sys

from fsm_llm.agents import Agent
from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult


def simple_worker(subtask: str) -> RunResult:
    """A mock worker that handles subtasks with canned responses."""
    s = subtask.lower()

    responses = {
        "benefit": (
            "Key benefits of renewable energy: reduces carbon emissions, "
            "creates jobs, decreases dependence on fossil fuels, and provides "
            "long-term cost savings as technology improves."
        ),
        "challenge": (
            "Main challenges: intermittency (sun/wind aren't constant), "
            "high upfront infrastructure costs, energy storage limitations, "
            "and land use / environmental impact concerns."
        ),
        "economic": (
            "Economic impact: renewables sector employs over 12 million globally, "
            "solar costs dropped 89% since 2010, wind is now cheaper than coal "
            "in most markets. Transition costs are offset by fuel savings."
        ),
        "policy": (
            "Policy recommendations: carbon pricing, renewable portfolio standards, "
            "grid modernization investment, R&D tax credits, and international "
            "cooperation frameworks like the Paris Agreement."
        ),
    }

    for key, response in responses.items():
        if key in s:
            return RunResult(status=Status.OK, answer=response)

    return RunResult(
        status=Status.OK,
        answer=f"Researched: {subtask}. Found general information on the topic.",
    )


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

    agent = Agent(
        "orchestrator",
        model=model,
        max_iterations=15,
        temperature=0.7,
        worker_factory=simple_worker,
        max_workers=4,
    )

    task = (
        "Analyze the global transition to renewable energy. "
        "Cover benefits, challenges, economic impact, and policy recommendations."
    )

    print("=" * 60)
    print("Orchestrator Agent -- Multi-Agent Coordination")
    print("=" * 60)
    print(f"Model: {model}")
    print("Max workers: 4")
    print(f"Task: {task}\n")

    try:
        result = agent.run(task)
        print(f"\nSynthesized Answer:\n{result.answer}")
        print(f"\nSuccess: {result.success}")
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
