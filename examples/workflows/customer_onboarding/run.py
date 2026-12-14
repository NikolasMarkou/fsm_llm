"""
Customer Onboarding: an agent gates the account creation
=========================================================

A react agent with three compliance tools is registered with
``Agent.as_executable`` and applied by one ``call`` step; its answer decides
whether the account is created.

Flow:
  profile -> verify (agent) -> review -> account -> welcome -> training

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/workflows/customer_onboarding/run.py
"""

import os
import sys

from fsm_llm.agents import create_agent, tool
from fsm_llm.core.codes import Status
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.workflows.builder import FAILED, Workflow

CUSTOMER = {
    "company_name": "Meridian Analytics Ltd.",
    "contact_email": "d.chen@meridian-analytics.co.uk",
    "service_tier": "enterprise",
    "task": (
        "Run the compliance checks for Meridian Analytics Ltd. (registration "
        "UK-2019-87432, United Kingdom, beneficial owner David Chen): verify the "
        "identity, screen for sanctions and assess the risk, using each tool once. "
        "Then answer PASSED or FAILED with the reasons."
    ),
}


@tool
def verify_identity(entity_name: str, registration_number: str) -> str:
    """Verify a business against the government registry."""
    return f"{entity_name} ({registration_number}): ACTIVE, address matches. PASSED"


@tool
def check_sanctions(entity_name: str, owner_name: str) -> str:
    """Screen a business and its owner against sanctions lists."""
    return f"{entity_name} and {owner_name}: no match on OFAC, EU or UK lists. CLEAR"


@tool
def assess_risk(industry: str, jurisdiction: str) -> str:
    """Assess the anti money laundering risk of a business."""
    return f"{industry} in {jurisdiction}: risk score 18/100 (LOW). APPROVED"


def profile(company_name: str) -> dict:
    print(f"  [Profile] created for {company_name}")
    return {"profile_id": "PROF-2024-MER-0891"}


def review(compliance_summary: str) -> dict:
    text = compliance_summary.lower()
    passed = any(word in text for word in ("passed", "clear", "approved"))
    print(f"  [Review] compliance {'PASSED' if passed else 'needs a manual review'}")
    return {"compliance_passed": passed}


def account(company_name: str, service_tier: str) -> dict:
    print(f"  [Account] {service_tier} account for {company_name}")
    return {"account_id": "ACC-2024-ENT-MER-0891"}


def welcome(contact_email: str, account_id: str) -> dict:
    print(f"  [Welcome] {account_id} sent to {contact_email}")
    return {"welcome_email_sent": True}


def training(company_name: str) -> dict:
    print(f"  [Training] three sessions booked for {company_name}")
    return {"training_scheduled": 3}


def build_flow() -> Workflow:
    return (
        Workflow("customer_onboarding", "Onboard an enterprise customer")
        .step("profile", profile, takes=["company_name"], gives=["profile_id"])
        .call(
            "verify",
            "compliance_officer",
            takes=["task"],
            gives={"compliance_summary": "answer"},
        )
        .step(
            "review",
            review,
            takes=["compliance_summary"],
            gives=["compliance_passed"],
            when=[({"!": {"var": "compliance_passed"}}, FAILED)],
        )
        .step(
            "account",
            account,
            takes=["company_name", "service_tier"],
            gives=["account_id"],
        )
        .step(
            "welcome",
            welcome,
            takes=["contact_email", "account_id"],
            gives=["welcome_email_sent"],
        )
        .step(
            "training",
            training,
            takes=["company_name"],
            gives=["training_scheduled"],
        )
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    agent = create_agent(
        "react", [verify_identity, check_sanctions, assess_risk], max_iterations=8
    )
    registry = ExecutableRegistry()
    registry.register(agent.as_executable("compliance_officer"))

    result = build_flow().run(CUSTOMER, model=model, targets=registry)
    print(f"\nWorkflow status: {result.status.value}")

    checks = {"workflow_completed": result.status is Status.OK}
    for key in [
        "profile_id",
        "compliance_summary",
        "compliance_passed",
        "account_id",
        "welcome_email_sent",
        "training_scheduled",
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
