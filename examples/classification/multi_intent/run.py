"""
Multi-Intent Classification Example -- Multiple Intents Per Message
===================================================================

Tests classification when a single user message contains multiple
intents (e.g., "I want to buy a phone AND check my order status").
Uses classification_extractions on states.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/classification/multi_intent/run.py
"""

import os
import sys

from fsm_llm import API

INTENTS = {
    "question": "User is asking a question or seeking information",
    "complaint": "User is complaining about something or reporting a problem",
    "purchase": "User wants to buy something or make a transaction",
    "greeting": "User is only greeting: the message asks for nothing",
}
ROUTES = {
    "complaint": "handle_complaint",
    "purchase": "handle_purchase",
    "question": "handle_question",
    "greeting": "done",
}


def open_state(name: str, description: str, purpose: str, reply: str) -> dict:
    """A state that classifies every message and moves to the state of its intent.

    Every open state needs this: a state without it leaves its message unclassified.
    """
    return {
        "id": name,
        "description": description,
        "conversation": {
            "purpose": purpose,
            "response_instructions": reply
            + " If they mentioned multiple things, acknowledge all of them.",
            "classification_extractions": [
                {
                    "field_name": "primary_intent",
                    "intents": [
                        {"name": intent, "description": meaning}
                        for intent, meaning in INTENTS.items()
                    ],
                    "fallback_intent": "question",
                    "confidence_threshold": 0.5,
                    "required": False,
                }
            ],
        },
        "transitions": [
            {
                "target_state": target,
                "description": f"The intent is {intent}",
                "conditions": [
                    {
                        "description": f"The intent is {intent}",
                        "requires_context_keys": ["primary_intent"],
                        "logic": {"==": [{"var": "primary_intent"}, intent]},
                    }
                ],
            }
            for intent, target in ROUTES.items()
            if target != name  # the same intent again stays in the state
        ],
    }


def build_fsm() -> dict:
    """FSM with classification_extractions for multi-intent detection."""
    states = [
        open_state(
            "listen",
            "Listen for user intents",
            "Classify user intent(s) and route appropriately",
            "Greet the user and ask how you can help.",
        ),
        open_state(
            "handle_complaint",
            "Handle customer complaint",
            "Address the complaint with empathy and solutions",
            "Empathize with the customer and offer to resolve their issue. "
            "Ask for details if needed.",
        ),
        open_state(
            "handle_purchase",
            "Handle purchase intent",
            "Guide the user through a purchase",
            "Help the user with their purchase. Ask about preferences and budget.",
        ),
        open_state(
            "handle_question",
            "Answer user question",
            "Provide helpful answers",
            "Answer the user's question clearly and helpfully.",
        ),
        {
            "id": "done",
            "description": "Conversation complete",
            "conversation": {
                "purpose": "End the conversation",
                "response_instructions": "Thank the user and say goodbye",
            },
        },
    ]
    return {
        "name": "MultiIntentBot",
        "description": "Detects and handles multiple intents in one message",
        "initial_state": "listen",
        "persona": "A smart assistant that can detect when users ask multiple things at once",
        "states": {state["id"]: state for state in states},
    }


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )

    print("=" * 60)
    print("Multi-Intent Classification")
    print("=" * 60)
    print(f"Model: {model}")
    print("Intents: question, complaint, purchase, greeting\n")

    fsm = API.from_definition(definition=build_fsm(), model=model, temperature=0.5)

    conv_id, response = fsm.start_conversation()
    print(f"Bot: {response}")

    test_messages = [
        ("I want to buy a new phone", "purchase"),
        ("Your service was terrible last time!", "complaint"),
        ("What are your store hours?", "question"),
        (
            "Hi there, I need help with a return and also want to order something new",
            "complaint+purchase",
        ),
    ]

    results = []
    for msg, expected_intent in test_messages:
        print(f"\nYou: {msg}")
        print(f"  Expected intent: {expected_intent}")

        try:
            response = fsm.converse(msg, conv_id)
            state = fsm.get_current_state(conv_id)
            data = fsm.get_data(conv_id)
            detected = data.get("primary_intent", "none")

            print(f"  Detected intent: {detected}")
            print(f"  State: {state}")
            print(f"  Bot: {response}")

            # For multi-intent cases like "complaint+purchase", accept either
            expected_options = expected_intent.split("+")
            matched = detected in expected_options
            results.append((expected_intent, detected, matched))
        except Exception as e:
            print(f"  Error: {e}")
            results.append((expected_intent, "error", False))

    fsm.end_conversation(conv_id)

    # Verification summary
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    correct = 0
    total = len(results)
    for i, (expected, actual, matched) in enumerate(results):
        status = "EXTRACTED" if matched else "MISSING"
        if matched:
            correct += 1
        print(f"  test_{i}_{expected:20s}: {actual!s:40s} [{status}]")
    print(f"\nExtraction rate: {correct}/{total} ({100 * correct / total:.0f}%)")


if __name__ == "__main__":
    main()
