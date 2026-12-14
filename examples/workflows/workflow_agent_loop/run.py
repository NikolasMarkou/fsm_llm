"""
Workflow-Agent Loop: a quality gate sends the agent back to work
=================================================================

The ``call`` step runs a react agent. A grading step scores its draft and, below
the bar, rewrites the task with the feedback and loops back to the agent, at
most three times.

Flow:
  write (agent) -> grade -> (low score: write again) -> end

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/workflows/workflow_agent_loop/run.py
"""

import os
import sys

from fsm_llm.agents import create_agent, tool
from fsm_llm.core.codes import Status
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.workflows.builder import Workflow

BRIEF = (
    "Write a short summary of quantum computing: overview, current state, "
    "challenges and future outlook. Gather facts with the search_topic tool."
)
WANTED = {
    "mention qubits": ("qubit",),
    "name a company": ("ibm", "google", "microsoft"),
    "cover the challenges": ("challenge", "error", "difficult", "problem"),
    "give an outlook": ("future", "will", "expect", "potential"),
}
MAX_ATTEMPTS = 3


@tool
def search_topic(query: str) -> str:
    """Search for information about a topic."""
    return (
        "Quantum computing uses qubits in superposition and entanglement. IBM "
        "(1,121 qubits) and Google lead. The main challenge is error correction. "
        "Practical advantage is expected in 5 to 10 years."
    )


def grade(draft: str, attempts: int) -> dict:
    text = draft.lower()
    missing = [
        want
        for want, words in WANTED.items()
        if not any(word in text for word in words)
    ]
    score = 1 - len(missing) / len(WANTED)
    print(f"  [Grade] attempt {attempts + 1}: score {score:.0%}")
    task = f"{BRIEF} Also: {', '.join(missing)}." if missing else BRIEF
    return {
        "quality_score": score,
        "good_enough": score >= 0.75,
        "attempts": attempts + 1,
        "task": task,
    }


def build_flow() -> Workflow:
    again = {
        "and": [
            {"!": {"var": "good_enough"}},
            {"<": [{"var": "attempts"}, MAX_ATTEMPTS]},
        ]
    }
    return (
        Workflow("agent_loop", "Run an agent until its draft passes the gate")
        .call("write", "writer", takes=["task"], gives={"draft": "answer"})
        .step(
            "grade",
            grade,
            takes=["draft", "attempts"],
            gives=["quality_score", "good_enough", "attempts", "task"],
            when=[(again, "write")],
        )
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    registry = ExecutableRegistry()
    agent = create_agent("react", [search_topic], max_iterations=8)
    registry.register(agent.as_executable("writer"))

    result = build_flow().run(
        {"task": BRIEF, "attempts": 0}, model=model, targets=registry
    )
    print(f"\nWorkflow status: {result.status.value}")
    print(f"\n{result.outputs.get('draft')}\n")

    checks = {"workflow_completed": result.status is Status.OK}
    for key in ["draft", "quality_score", "attempts"]:
        checks[key] = result.outputs.get(key)
    extracted = 0
    for key, value in checks.items():
        ok = value not in (None, False, 0, "")
        extracted += ok
        shown = " ".join(str(value).split())[:40]
        print(f"  {key:25s}: {shown:40s} [{'EXTRACTED' if ok else 'MISSING'}]")
    print(f"\nExtraction rate: {extracted}/{len(checks)}")


if __name__ == "__main__":
    main()
