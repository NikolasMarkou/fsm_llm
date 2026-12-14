"""
Release Management: a pipeline with a retried test step and a deploy agent
===========================================================================

``retries=`` runs a flaky test step again, and a react agent with deployment
tools is applied by one ``call`` step (``Agent.as_executable``).

Flow:
  plan -> build -> test (retries=2) -> staging -> deploy (agent) -> verify

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/workflows/release_management/run.py
"""

import os
import sys

from fsm_llm.agents import create_agent, tool
from fsm_llm.core.codes import Status
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.workflows.builder import Workflow

DEPLOY_TASK = (
    "Deploy version v2.8.0 to production with 12 pods: 1) run the database "
    "migration, 2) deploy the service, 3) verify the health endpoints. Use each "
    "tool once, then report the deployment status."
)
attempts: list[int] = []


@tool
def run_database_migration(environment: str, version: str) -> str:
    """Run the database migration scripts of a version."""
    return f"Migration of {version} applied to {environment}."


@tool
def deploy_service(environment: str, version: str, pod_count: int) -> str:
    """Deploy a version with a rolling update."""
    return f"{version} deployed to {environment}: {pod_count} pods healthy."


@tool
def verify_health_endpoints(environment: str) -> str:
    """Check the health endpoints of an environment."""
    return f"{environment}: all regions healthy, error rate 0.02%."


def plan() -> dict:
    print("  [Plan] reviews, CI and security scan are green")
    return {"release_version": "v2.8.0"}


def build(release_version: str) -> dict:
    print(f"  [Build] platform-service:{release_version}")
    return {"build_status": "success"}


def run_tests() -> dict:
    attempts.append(1)
    if len(attempts) == 1:
        print("  [Test] attempt 1: test_websocket_reconnect timed out (flaky)")
        raise RuntimeError("flaky test")
    print(f"  [Test] attempt {len(attempts)}: 847/847 passed")
    return {"tests_passed": 847, "test_attempt": len(attempts)}


def staging(release_version: str) -> dict:
    print(f"  [Staging] {release_version} deployed, smoke tests passed")
    return {"smoke_tests_passed": True}


def verify(deploy_report: str) -> dict:
    print("  [Verify] P99 latency 180ms, dashboards green")
    return {"release_complete": bool(deploy_report.strip())}


def build_flow() -> Workflow:
    return (
        Workflow("release_management", "Plan, build, test, stage, deploy, verify")
        .step("plan", plan, gives=["release_version"])
        .step("build", build, takes=["release_version"], gives=["build_status"])
        .step("test", run_tests, gives=["tests_passed", "test_attempt"], retries=2)
        .step(
            "staging",
            staging,
            takes=["release_version"],
            gives=["smoke_tests_passed"],
        )
        .call(
            "deploy",
            "deployer",
            takes=["task"],
            gives={"deploy_report": "answer"},
        )
        .step(
            "verify",
            verify,
            takes=["deploy_report"],
            gives=["release_complete"],
        )
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    agent = create_agent(
        "react",
        [run_database_migration, deploy_service, verify_health_endpoints],
        max_iterations=8,
    )
    registry = ExecutableRegistry()
    registry.register(agent.as_executable("deployer"))

    result = build_flow().run({"task": DEPLOY_TASK}, model=model, targets=registry)
    print(f"\nWorkflow status: {result.status.value}")

    checks = {"workflow_completed": result.status is Status.OK}
    for key in [
        "release_version",
        "build_status",
        "tests_passed",
        "test_attempt",
        "smoke_tests_passed",
        "deploy_report",
        "release_complete",
    ]:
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
