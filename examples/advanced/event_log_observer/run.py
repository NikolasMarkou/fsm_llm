"""
Event Log Observer Example -- Watching a Conversation Through Its Event Log
===========================================================================

Demonstrates observing a conversation with no code inside the turn: the
API writes an event log, and after the run the script reads back the
start, every turn, every context write, every hop, a failed turn and
the end of the conversation.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/advanced/event_log_observer/run.py
"""

import os
import sys
from collections import Counter
from datetime import datetime

from fsm_llm import API
from fsm_llm.runtime import EventLog


def build_fsm() -> dict:
    """Simple 3-state FSM to observe."""
    return {
        "name": "ObservedBot",
        "description": "A short conversation to observe through the event log",
        "initial_state": "ask_name",
        "persona": "A friendly bot collecting your name and favorite color",
        "states": {
            "ask_name": {
                "id": "ask_name",
                "description": "Ask for name",
                "conversation": {
                    "purpose": "Collect the user's name",
                    "extraction_instructions": "Extract the user's name as 'user_name'",
                    "response_instructions": "Ask the user for their name",
                },
                "transitions": [
                    {
                        "target_state": "ask_color",
                        "description": "Name provided",
                        "conditions": [
                            {
                                "description": "Name available",
                                "requires_context_keys": ["user_name"],
                                "logic": {"has_context": "user_name"},
                            }
                        ],
                    }
                ],
            },
            "ask_color": {
                "id": "ask_color",
                "description": "Ask for favorite color",
                "conversation": {
                    "purpose": "Collect favorite color",
                    "extraction_instructions": "Extract the user's favorite color as 'favorite_color'",
                    "response_instructions": "Ask for their favorite color",
                },
                "transitions": [
                    {
                        "target_state": "farewell",
                        "description": "Color provided",
                        "conditions": [
                            {
                                "description": "Color available",
                                "requires_context_keys": ["favorite_color"],
                                "logic": {"has_context": "favorite_color"},
                            }
                        ],
                    }
                ],
            },
            "farewell": {
                "id": "farewell",
                "description": "Say goodbye",
                "conversation": {
                    "purpose": "Thank them and end",
                    "extraction_instructions": "None",
                    "response_instructions": "Thank them using their name and favorite color, then say goodbye",
                },
                "transitions": [],
            },
        },
    }


# The kinds of observation the report counts, in the order a conversation meets them
OBSERVATIONS = [
    "START",
    "TURN_START",
    "CONTEXT_WRITE",
    "HOP",
    "TURN_END",
    "ERROR",
    "END",
]


def observe(log: EventLog, conv_id: str) -> list[dict]:
    """The observations of one conversation, read from its event log in ``seq`` order.

    Each entry holds the kind, the local time of the line, the state it is about and
    a short detail. A line of another type (a model request, a reply) is skipped.
    """
    observed: list[dict] = []
    state = "?"

    def note(kind: str, event: dict, extra: str = "") -> None:
        time = datetime.fromisoformat(event["ts"]).astimezone().strftime("%H:%M:%S")
        observed.append({"kind": kind, "time": time, "state": state, "extra": extra})

    for event in log.read(conv_id):
        kind = event["type"]
        if kind == "context/record" and event.get("source") == "start":
            state = event["state"]
            note("START", event)
        elif kind == "turn/start":
            state = event["state"]
            # the user's message is a blob the event names, as the model saw it
            ref = event.get("user_message_ref")
            message = log.get_json(ref) if ref else ""
            note("TURN_START", event, f"input='{message[:40]}'")
        elif kind == "extraction":
            note("CONTEXT_WRITE", event, f"keys={event['keys']}")
        elif kind == "transition" and event["executed"]:
            note("HOP", event, f"target={event['to_state']}")
            state = event["to_state"]
        elif kind == "turn/end" and "error_type" in event:
            # a failed turn names the type of its error, never the text
            note("ERROR", event, f"error={event['error_type']}")
        elif kind == "turn/end":
            keys = sorted(log.get_json(event["state_ref"])["context_data"])
            note("TURN_END", event, f"outcome={event['outcome']} keys={keys}")
        elif kind == "context/record" and event.get("source") == "end":
            state = event["state"]
            note("END", event)
    return observed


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
    print("Event Log Observer -- Watching a Conversation")
    print("=" * 60)
    print(f"Model: {model}\n")

    # A log the host passes outlives the conversation: it is read after the end.
    log = EventLog()
    fsm_def = build_fsm()
    fsm = API.from_definition(
        definition=fsm_def,
        model=model,
        api_key=api_key,
        temperature=0.7,
        event_log=log,
    )

    # Run the conversation
    conv_id, response = fsm.start_conversation()
    print(f"\nBot: {response}\n")

    messages = ["My name is Alice", "Blue is my favorite color", "Bye!"]

    for msg in messages:
        print(f"You: {msg}")
        try:
            response = fsm.converse(msg, conv_id)
            print(f"Bot: {response}")
            print(f"  State: {fsm.get_current_state(conv_id)}\n")
        except Exception as e:
            print(f"Error: {e}\n")

        if fsm.has_conversation_ended(conv_id):
            break

    fsm.end_conversation(conv_id)

    # Field extraction verification
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    data = fsm.get_data(conv_id)
    expected_keys = ["user_name", "favorite_color"]
    extracted = 0
    for key in expected_keys:
        value = data.get(key)
        status = "EXTRACTED" if value is not None else "MISSING"
        if value is not None:
            extracted += 1
        print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
    print(
        f"\nExtraction rate: {extracted}/{len(expected_keys)} ({100 * extracted / len(expected_keys):.0f}%)"
    )
    print(f"Final state: {fsm.get_current_state(conv_id)}")

    # What the log says happened, line by line
    observed = observe(log, conv_id)
    print("\n" + "=" * 60)
    print("WHAT THE EVENT LOG RECORDED")
    print("=" * 60)
    for entry in observed:
        print(
            f"  {entry['time']} [{entry['kind']}] state={entry['state']} {entry['extra']}"
        )

    # Summary
    print("\n" + "=" * 60)
    print("OBSERVATION SUMMARY")
    print("=" * 60)
    counts = Counter(entry["kind"] for entry in observed)
    for kind in OBSERVATIONS:
        count = counts.get(kind, 0)
        status = "SEEN" if count > 0 else "not seen"
        print(f"  {kind:25s} : {count:2d}x  ({status})")
    print(f"\n  Total observations: {len(observed)}")


if __name__ == "__main__":
    main()
