"""
Employee Onboarding Flow -- Onboarding Pipeline Tracked in the Event Log
========================================================================

Demonstrates an employee onboarding process and reads its event log
after the run to track completion status, document verification, and
orientation scheduling across a detailed HR scenario.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/advanced/employee_onboarding/run.py
"""

import os
import sys
import time
from datetime import datetime
from typing import Any

from fsm_llm import API
from fsm_llm.runtime import EventLog


def build_fsm() -> dict:
    return {
        "name": "EmployeeOnboardingBot",
        "description": "Guides new employees through the onboarding process",
        "initial_state": "welcome",
        "persona": (
            "You are an HR onboarding specialist at Meridian Global Consulting, a "
            "management consulting firm with 2,800 employees across 14 offices in "
            "North America, Europe, and Asia-Pacific. Be welcoming and thorough "
            "when guiding new employees through the onboarding process."
        ),
        "states": {
            "welcome": {
                "id": "welcome",
                "description": "Welcome new employee and collect basic info",
                "conversation": {
                    "purpose": "Identify the new hire and their role",
                    "extraction_instructions": "Extract 'employee_name' (full name) and 'department' (which department they're joining).",
                    "response_instructions": "Welcome the new employee to Meridian Global Consulting, founded in 2005 and ranked among the top 50 consulting firms for 8 consecutive years. New hires go through a structured 5-day onboarding: IT setup (laptop, email, VPN), benefits enrollment (medical, dental, vision, 401k with 5% match, FSA, life insurance), compliance training (code of conduct, data privacy, anti-harassment, information security), team integration (buddy assignment, department lunch, project briefing), and goal setting. The company uses Workday for HR, Salesforce for CRM, Slack for communication, and Confluence for documentation. New hires receive a $2,000 home office stipend if remote, or ergonomic desk setup if in-office. Performance reviews are semi-annual (March and September). The culture emphasizes collaboration, continuous learning ($3,500 annual professional development budget), and work-life balance. Ask for their name and which department they're joining.",
                },
                "transitions": [
                    {
                        "target_state": "it_setup",
                        "description": "Welcome complete",
                        "conditions": [
                            {
                                "description": "Name provided",
                                "requires_context_keys": ["employee_name"],
                                "logic": {"has_context": "employee_name"},
                            }
                        ],
                    }
                ],
            },
            "it_setup": {
                "id": "it_setup",
                "description": "IT equipment and access setup",
                "conversation": {
                    "purpose": "Determine IT needs and work location",
                    "extraction_instructions": "Extract 'work_location' (remote, office, or hybrid) and 'laptop_preference' (Mac or Windows).",
                    "response_instructions": "Ask about their work arrangement (remote/office/hybrid) and laptop preference (Mac or Windows). Mention the $2,000 home office stipend for remote workers.",
                },
                "transitions": [
                    {
                        "target_state": "benefits",
                        "description": "IT setup configured",
                        "conditions": [
                            {
                                "description": "Location and laptop set",
                                "requires_context_keys": ["work_location"],
                                "logic": {"has_context": "work_location"},
                            }
                        ],
                    }
                ],
            },
            "benefits": {
                "id": "benefits",
                "description": "Benefits enrollment",
                "conversation": {
                    "purpose": "Guide through benefits selection",
                    "extraction_instructions": "Extract 'benefits_tier' (individual, spouse, or family) and 'retirement_contribution' (401k percentage).",
                    "response_instructions": "Walk through benefits options: medical/dental/vision tiers, 401k with 5% company match, FSA, and life insurance. Ask about their coverage needs.",
                },
                "transitions": [
                    {
                        "target_state": "compliance",
                        "description": "Benefits selected",
                        "conditions": [
                            {
                                "description": "Benefits chosen",
                                "requires_context_keys": ["benefits_tier"],
                                "logic": {"has_context": "benefits_tier"},
                            }
                        ],
                    }
                ],
            },
            "compliance": {
                "id": "compliance",
                "description": "Compliance training acknowledgment",
                "conversation": {
                    "purpose": "Confirm understanding of company policies",
                    "extraction_instructions": "Extract 'compliance_acknowledged' (yes or no) and 'emergency_contact' (name of emergency contact person).",
                    "response_instructions": "Review required compliance training: code of conduct, data privacy, anti-harassment, and information security. Ask them to acknowledge understanding and provide an emergency contact name.",
                },
                "transitions": [
                    {
                        "target_state": "summary",
                        "description": "Compliance complete",
                        "conditions": [
                            {
                                "description": "Acknowledged",
                                "requires_context_keys": ["compliance_acknowledged"],
                                "logic": {"has_context": "compliance_acknowledged"},
                            }
                        ],
                    }
                ],
            },
            "summary": {
                "id": "summary",
                "description": "Onboarding summary",
                "conversation": {
                    "purpose": "Present complete onboarding status",
                    "extraction_instructions": "None",
                    "response_instructions": "Summarize the onboarding: employee name, department, work location, laptop, benefits tier, 401k contribution, compliance status, and emergency contact. Welcome them to the Meridian team.",
                },
                "transitions": [],
            },
        },
    }


def clock(ts: str) -> str:
    """The local wall-clock time of a log line (``ts`` is ISO 8601 UTC and orders nothing)."""
    return datetime.fromisoformat(ts).astimezone().strftime("%H:%M:%S")


def read_metrics(log: EventLog, conv_id: str) -> dict[str, Any]:
    """The analytics of one conversation, read from its event log after the run.

    The lines are read in ``seq`` order: an executed ``transition`` is a hop, an
    ``extraction`` names the blob of the values a turn extracted, and ``turn/start``
    and ``turn/end`` name the blob of the state before and after a turn.
    """
    metrics: dict[str, Any] = {"steps_completed": [], "context_snapshots": []}
    context: dict[str, Any] = {}  # the extracted values so far
    for event in log.read(conv_id):
        if event["type"] == "transition" and event["executed"]:
            metrics["steps_completed"].append(
                {"state": event["to_state"], "time": clock(event["ts"])}
            )
        elif event["type"] == "extraction":
            context.update(log.get_json(event["delta_ref"]))
            metrics["context_snapshots"].append(len(context))
    return metrics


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

    print("=" * 60)
    print("Employee Onboarding -- Pipeline Tracked in the Event Log")
    print("=" * 60)
    print(f"Model: {model}\n")

    # The API writes this log; the analytics below are read from it after the run.
    log = EventLog()
    fsm = API.from_definition(
        definition=build_fsm(),
        model=model,
        api_key=api_key,
        temperature=0.5,
        event_log=log,
    )

    conv_id, response = fsm.start_conversation()
    print(f"Bot: {response}")

    messages = [
        "Hi, I'm Alex Rivera. I'm joining the Strategy and Analytics department",
        "I'll be working hybrid, 3 days in office. I'd prefer a Mac laptop",
        "Family coverage for benefits please, and I'll contribute 6% to the 401k",
        "Yes, I acknowledge all compliance policies. My emergency contact is Maria Rivera",
    ]

    expected_keys = [
        "employee_name",
        "department",
        "work_location",
        "laptop_preference",
        "benefits_tier",
        "retirement_contribution",
        "compliance_acknowledged",
        "emergency_contact",
    ]

    time_per_step: list[float] = []
    for msg in messages:
        print(f"\nYou: {msg}")
        t0 = time.time()
        response = fsm.converse(msg, conv_id)
        elapsed = time.time() - t0
        time_per_step.append(elapsed)
        print(f"Bot: {response}")
        state = fsm.get_current_state(conv_id)
        print(f"  State: {state} ({elapsed:.1f}s)")

        if fsm.has_conversation_ended(conv_id):
            break

    print("\n" + "=" * 60)
    print("ONBOARDING SUMMARY")
    print("=" * 60)
    data = fsm.get_data(conv_id)
    extracted = 0
    for key in expected_keys:
        value = data.get(key)
        status = "EXTRACTED" if value is not None else "MISSING"
        if value is not None:
            extracted += 1
        print(f"  {key:30s}: {str(value)[:35]:35s} [{status}]")

    print(
        f"\nExtraction rate: {extracted}/{len(expected_keys)} ({100 * extracted / len(expected_keys):.0f}%)"
    )

    metrics = read_metrics(log, conv_id)
    print("\n" + "=" * 60)
    print("EVENT LOG METRICS")
    print("=" * 60)
    print(f"  Steps completed: {len(metrics['steps_completed'])}")
    for step in metrics["steps_completed"]:
        print(f"    -> {step['state']} at {step['time']}")
    print(f"  Processing times: {[f'{t:.1f}s' for t in time_per_step]}")
    print(f"  Context growth: {metrics['context_snapshots']}")

    fsm.end_conversation(conv_id)


if __name__ == "__main__":
    main()
