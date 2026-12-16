"""
Agent-Workflow Chain: one workflow drives two agents
=====================================================

A react agent researches with a search tool; its answer becomes the task of an
evaluator-optimizer agent, which must end with a recommendation. Each agent is
registered with ``Agent.as_executable`` and applied by a ``call`` step.

Flow:
  research (agent) -> analysis (agent) -> summary

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/workflows/agent_workflow_chain/run.py
"""

import os
import sys

from fsm_llm.agents import EvaluationResult, ToolRegistry, create_agent, tool
from fsm_llm.core.codes import Status
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.workflows.builder import Workflow


@tool
def search(query: str) -> str:
    """Search for facts about a topic."""
    return (
        "AI in healthcare: 95% accuracy in some imaging tasks, drug discovery "
        "timelines cut by 40%, personalized care plans; privacy is a concern."
    )


def recommends(output: str, task: str) -> EvaluationResult:
    ok = "recommend" in output.lower()
    return EvaluationResult(
        passed=ok,
        score=float(ok),
        feedback="" if ok else "End with a sentence starting 'We recommend'.",
    )


def summary(findings: str, conclusions: str) -> dict:
    print(f"\nResearch findings:\n{findings}\n\nConclusions:\n{conclusions}\n")
    return {"report": f"{findings}\n\n{conclusions}"}


def build_flow() -> Workflow:
    analyse = "Give two conclusions and one recommendation from these findings: "
    return (
        Workflow("agent_chain", "Research, then analyse")
        .call("research", "researcher", takes=["task"], gives={"findings": "answer"})
        .call(
            "analysis",
            "analyst",
            takes={"task": {"cat": [analyse, {"var": "findings"}]}},
            gives={"conclusions": "answer"},
        )
        .step("summary", summary, takes=["findings", "conclusions"], gives=["report"])
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    registry = ExecutableRegistry()
    researcher = create_agent("react", [search], max_iterations=6)
    judge = ToolRegistry().register_function(
        recommends, name="evaluator", description="Check for a recommendation."
    )
    analyst = create_agent("evaluator_optimizer", judge)
    registry.register(researcher.as_executable("researcher"))
    registry.register(analyst.as_executable("analyst"))

    task = "Research the impact of AI on healthcare with the search tool."
    result = build_flow().run({"task": task}, model=model, targets=registry)
    print(f"Workflow status: {result.status.value}")

    checks = {"workflow_completed": result.status is Status.OK}
    for key in ["findings", "conclusions", "report"]:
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
