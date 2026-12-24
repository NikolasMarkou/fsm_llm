"""
Support Pipeline Example: Triage + Hand-over + Event Log
========================================================

A classifier triages the first message, the main FSM hands the customer to the
specialist it named, and the event log answers how the session went.

Key Concepts:
    - ``call`` with ``choose``: the triaged intent picks a specialist from a closed list
    - The customer talks to the specialist through the same ``api.converse``
    - Named inputs and returns: nothing else crosses between the two FSMs
    - Session metrics read from the event log (turns, hops, hand-overs)

Usage:
    export OPENAI_API_KEY="your-key-here"
    python run.py

    # Or with a local Ollama model:
    export LLM_MODEL="ollama_chat/<your-model>"
    python run.py
"""

import os
import sys
from collections import Counter
from typing import Any

from fsm_llm import (
    API,
    ClassificationPromptConfig,
    ClassificationSchema,
    Classifier,
    IntentDefinition,
)
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.runtime import EventLog

schema = ClassificationSchema(
    intents=[
        IntentDefinition(
            name="billing",
            description="Billing questions: charges, invoices, refunds, payment methods, subscription changes",
        ),
        IntentDefinition(
            name="technical",
            description="Technical issues: bugs, errors, performance problems, setup help, configuration",
        ),
        IntentDefinition(
            name="general",
            description="General questions, feedback, or anything else",
        ),
    ],
    fallback_intent="general",
    confidence_threshold=0.5,
)

# Each specialist: who it is, and the detail it asks for before it can help
SPECIALISTS = {
    "billing": (
        "A precise billing specialist",
        "the charge, invoice or payment it is about",
    ),
    "technical": (
        "A patient technical specialist",
        "the product or system that fails and what it does",
    ),
    "general": (
        "A helpful customer care agent",
        "the order number or the exact question",
    ),
}
EXPECTED_KEYS = [
    "customer_name",
    "issue_summary",
    "issue_detail",
    "issue_resolved",
    "needs_more_help",
]


def moves(keys: tuple[str, ...], to: dict[str, Any]) -> list[dict[str, Any]]:
    """Transitions, *to* maps a target to its JsonLogic; none fires before *keys* are known."""
    return [
        {
            "target_state": target,
            "description": f"Go to {target}",
            "conditions": [
                {
                    "description": f"ready for {target}",
                    "requires_context_keys": list(keys),
                    "logic": logic,
                }
            ],
        }
        for target, logic in to.items()
    ]


def talk(
    id: str,
    say: str,
    extract: str = "",
    keys: tuple[str, ...] = (),
    to: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """A conversation state: what it says, what it extracts and where it goes."""
    return {
        "id": id,
        "description": say,
        "conversation": {
            "purpose": say,
            "extraction_instructions": extract,
            "response_instructions": say,
            "required_context_keys": list(keys),
        },
        "transitions": moves(keys, to or {}),
    }


def specialist(intent: str) -> dict[str, Any]:
    """The executable document of the specialist for *intent*."""
    persona, detail = SPECIALISTS[intent]
    states = [
        talk(
            "assess",
            f"Introduce yourself, name the issue in 'issue_summary' and ask for {detail}",
            f"Extract 'issue_detail': {detail}",
            ("issue_detail",),
            {"resolve": {"has_context": "issue_detail"}},
        ),
        talk(
            "resolve",
            "Give clear steps that solve the issue and ask if that fixed it",
            "Extract 'issue_resolved': 'yes' or 'no', whether the issue is fixed now",
            ("issue_resolved",),
            {"hand_back": {"has_context": "issue_resolved"}},
        ),
        talk("hand_back", "Thank the customer and hand them back to support"),
    ]
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": f"support.{intent}",
        "name": f"{intent}_specialist",
        "description": f"Handles {intent} issues",
        "lifecycle": "draft",
        "contract": {
            "inputs": ["customer_name", "issue_summary"],
            "outputs": ["issue_detail", "issue_resolved"],
        },
        "body": {
            "fsm": {
                "name": f"{intent}_specialist",
                "description": f"Handles {intent} issues",
                "persona": persona,
                "initial_state": "assess",
                "states": {state["id"]: state for state in states},
            }
        },
    }


def build_main_fsm() -> dict[str, Any]:
    """Greets, hands over to the specialist ``desk`` names, then follows up."""
    more = {"var": "needs_more_help"}
    ended = {"var": "session.status"}
    states = [
        talk(
            "greeting",
            "Welcome the customer and ask for their name and their issue",
            "Extract 'customer_name' and 'issue_summary' from the message",
            ("customer_name", "issue_summary"),
            {"with_specialist": {"has_context": "issue_summary"}},
        ),
        {
            "id": "with_specialist",
            "description": "The customer is with the specialist the triage named",
            "clear": ["needs_more_help"],
            "call": {
                "choose": {
                    "key": "desk",
                    "targets": [f"support.{intent}" for intent in SPECIALISTS],
                    "fallback": "support.general",
                },
                "inputs": ["customer_name", "issue_summary"],
                "returns": {
                    "issue_detail": "issue_detail",
                    "issue_resolved": "issue_resolved",
                },
                "result_key": "session",
                "on_failure": "farewell",
            },
            "transitions": moves(
                ("session",),
                {
                    "follow_up": {"==": [ended, "ok"]},
                    "farewell": {"in": [ended, ["failed", "aborted"]]},
                },
            ),
        },
        talk(
            "follow_up",
            "Sum up what the specialist did and ask if anything else is needed",
            "Extract 'needs_more_help': 'yes' or 'no'",
            ("needs_more_help",),
            {
                "with_specialist": {"==": [more, "yes"]},
                "farewell": {"==": [more, "no"]},
            },
        ),
        talk("farewell", "Thank the customer and close the conversation"),
    ]
    return {
        "name": "support_main",
        "description": "Main support conversation that hands over to specialists",
        "persona": "You are a friendly support agent",
        "initial_state": "greeting",
        "states": {state["id"]: state for state in states},
    }


def read_metrics(log: EventLog, conv_id: str) -> Counter[str]:
    """The metrics of one session, read from its event log after the run. One log holds the
    whole tree: a specialist writes its turns between its ``stack/push`` and ``stack/pop``."""
    counts: Counter[str] = Counter()
    for event in log.read(conv_id):
        if event["type"] == "turn/end" and event["outcome"] == "committed":
            counts["Total turns"] += 1
        elif event["type"] == "transition" and event["executed"]:
            counts["State transitions"] += 1
        elif event["type"] == "stack/push":
            counts["Specialist sessions"] += 1
    return counts


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    if not os.getenv("OPENAI_API_KEY") and "ollama" not in model.lower():
        print("Error: OPENAI_API_KEY not set. Export it or use Ollama.")
        print("       export LLM_MODEL='ollama_chat/<your-model>'")
        return

    print("Support Pipeline (Triage + Hand-over + Event Log)")
    print("=" * 60)
    print("Describe your issue and the system will triage and route you.\n")
    message = input("You: ").strip()
    if not message or message.lower() in ("quit", "exit"):
        return

    # Step 1: triage the first message
    triage = Classifier(
        schema, model=model, config=ClassificationPromptConfig(temperature=0.0)
    ).classify(message)
    print(f"\n  [Triage] Intent: {triage.intent} ({triage.confidence:.2f})")

    # Step 2: the main FSM, the specialists it may call and the log it writes
    specialists = ExecutableRegistry()
    for intent in SPECIALISTS:
        specialists.add_document(specialist(intent))
    log = EventLog()
    api = API.from_definition(
        build_main_fsm(),
        model=model,
        temperature=0.7,
        max_tokens=500,
        targets=specialists,
        event_log=log,
    )
    conv_id, greeting = api.start_conversation({"desk": f"support.{triage.intent}"})
    print(f"\nAgent: {greeting}")

    # Step 3: one loop, whoever the customer talks to
    while message and message.lower() not in ("exit", "quit"):
        print(f"\nAgent: {api.converse(message, conv_id)}")
        # A specialist that is done hands back here: the main FSM takes its next step
        for step in api.run_until_terminal(
            conv_id, max_steps=4, stop_at_conversation=True
        ):
            print(f"\n  [Back to main support]\n\nAgent: {step.response}")
        print(f"  State: {api.get_current_state(conv_id)}")
        if api.has_conversation_ended(conv_id):
            break
        message = input("\nYou: ").strip()

    print("\n" + "=" * 60 + "\nVERIFICATION\n" + "=" * 60)
    data = api.get_data(conv_id)
    for key in EXPECTED_KEYS:
        status = "MISSING" if data.get(key) is None else "EXTRACTED"
        print(f"  {key:25s}: {str(data.get(key))[:40]:40s} [{status}]")
    extracted = sum(data.get(key) is not None for key in EXPECTED_KEYS)
    print(
        f"\nExtraction rate: {extracted}/{len(EXPECTED_KEYS)} "
        f"({100 * extracted / len(EXPECTED_KEYS):.0f}%)"
    )
    print(f"Final state: {api.get_current_state(conv_id)}")

    print("\n" + "=" * 60 + "\nSESSION METRICS (read from the event log)\n" + "=" * 60)
    for name, count in read_metrics(log, conv_id).items():
        print(f"  {name + ':':22s}{count}")
    api.close()


if __name__ == "__main__":
    main()
