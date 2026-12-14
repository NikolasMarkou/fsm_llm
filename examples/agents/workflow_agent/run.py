"""
Workflow Orchestrating an Agent FSM
====================================

A workflow prepares a task, applies a self-consistency agent as one ``call``
step (its FSM runs as a frame of the workflow's own conversation), and
post-processes the answer.

Flow:
  setup -> analyse (agent) -> post_process

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/workflow_agent/run.py
"""

import os
import sys

from fsm_llm.agents import create_agent
from fsm_llm.core.codes import Status
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.workflows.builder import Workflow


def setup(user_task: str) -> dict:
    return {"task": f"Answer briefly, from more than one perspective: {user_task}"}


def post_process(agent_answer: str) -> dict:
    return {"final_output": f"Processed result: {agent_answer}"}


def build_flow() -> Workflow:
    return (
        Workflow("agent_workflow", "Workflow with an agent FSM")
        .step("setup", setup, takes=["user_task"], gives=["task"])
        .call("analyse", "analyst", takes=["task"], gives={"agent_answer": "answer"})
        .step(
            "post_process",
            post_process,
            takes=["agent_answer"],
            gives=["final_output"],
        )
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    registry = ExecutableRegistry()
    agent = create_agent("self_consistency", num_samples=3)
    registry.register(agent.as_executable("analyst"))

    task = "What are the main benefits and drawbacks of remote work?"
    print(f"Task: {task}\n")
    result = build_flow().run({"user_task": task}, model=model, targets=registry)
    print(f"Workflow status: {result.status.value}")
    print(f"\n{result.outputs.get('final_output', 'N/A')}\n")

    checks = {"completed": result.status is Status.OK}
    for key in ["task", "agent_answer", "final_output"]:
        checks[key] = result.outputs.get(key)
    extracted = 0
    for key, value in checks.items():
        ok = value not in (None, False, "")
        extracted += ok
        shown = " ".join(str(value).split())[:40]
        print(f"  {key:25s}: {shown:40s} [{'EXTRACTED' if ok else 'MISSING'}]")
    print(f"\nExtraction rate: {extracted}/{len(checks)}")


if __name__ == "__main__":
    main()
