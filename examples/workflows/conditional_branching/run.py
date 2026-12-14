"""
Conditional Branching Workflow: a support ticket router
========================================================

The ``Workflow`` builder writes an ordinary FSM: each function step is a
state that applies the function, and ``branch`` picks the path by priority.
No model is called.

Flow:
  intake -> classify -> urgent?  yes: urgent -> escalate -> notify
                                 no:  standard -> notify

Run:
    python examples/workflows/conditional_branching/run.py
"""

from fsm_llm.core.codes import Status
from fsm_llm.workflows.builder import Workflow

TICKET = ["ticket_id", "customer", "subject", "priority"]


def intake() -> dict:
    ticket = {
        "ticket_id": "TK-2024-001",
        "customer": "John Doe",
        "subject": "System outage affecting the production database",
        "priority": "high",
    }
    print(f"  [Intake] {ticket['ticket_id']}: {ticket['subject']}")
    return ticket


def classify(subject: str, priority: str) -> dict:
    urgent = priority == "high" or "outage" in subject.lower()
    team = "infrastructure" if "database" in subject.lower() else "general_support"
    print(f"  [Classify] urgent={urgent}, team={team}")
    return {"is_urgent": urgent, "assigned_team": team}


def urgent(assigned_team: str) -> dict:
    print(f"  [Urgent] paging the on-call engineer of {assigned_team}")
    return {"response_type": "urgent", "sla_hours": 1}


def escalate(ticket_id: str) -> dict:
    print(f"  [Escalate] {ticket_id} escalated to management")
    return {"escalation_level": "P1"}


def standard(assigned_team: str) -> dict:
    print(f"  [Standard] queued for {assigned_team}")
    return {"response_type": "standard", "sla_hours": 24}


def notify(customer: str, sla_hours: int) -> dict:
    print(f"  [Notify] {customer}: expect a reply within {sla_hours} hour(s)")
    return {"notification_sent": True}


def build_flow() -> Workflow:
    return (
        Workflow("ticket_router", "Route a support ticket by its priority")
        .step("intake", intake, gives=TICKET)
        .step(
            "classify",
            classify,
            takes=["subject", "priority"],
            gives=["is_urgent", "assigned_team"],
        )
        .branch("route", [({"var": "is_urgent"}, "urgent")], default="standard")
        .step(
            "urgent",
            urgent,
            takes=["assigned_team"],
            gives=["response_type", "sla_hours"],
        )
        .step(
            "escalate",
            escalate,
            takes=["ticket_id"],
            gives=["escalation_level"],
            next="notify",
        )
        .step(
            "standard",
            standard,
            takes=["assigned_team"],
            gives=["response_type", "sla_hours"],
        )
        .step(
            "notify",
            notify,
            takes=["customer", "sla_hours"],
            gives=["notification_sent"],
        )
    )


def main():
    result = build_flow().run()
    print(f"\nWorkflow status: {result.status.value}")

    checks = {"workflow_completed": result.status is Status.OK}
    for key in [*TICKET, "is_urgent", "response_type", "notification_sent"]:
        checks[key] = result.outputs.get(key)
    extracted = 0
    for key, value in checks.items():
        ok = value not in (None, False, 0, "")
        extracted += ok
        status = "EXTRACTED" if ok else "MISSING"
        print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
    print(f"\nExtraction rate: {extracted}/{len(checks)}")


if __name__ == "__main__":
    main()
