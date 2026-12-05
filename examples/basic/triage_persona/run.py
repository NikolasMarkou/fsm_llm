"""
Triage Persona Example (persona-only roles, no host configuration)
===================================================================

Shows the simplest use of roles: a `roles` table on the FSM definition and a `role` on
three states, so each phase of a support conversation speaks as its own person.

  - `greeter` greets, finds out what the problem is about, and hands over;
  - `billing` and `tech` are specialists with their own persona and instructions.

A role that sets only a persona and instructions needs nothing from the host: this script
builds the API exactly as `basic/simple_greeting` does, with no `roles=` catalog. (A role
that names a model, a tool or an approval needs a `RoleCatalog`; see
`agents/role_models_per_phase` and `agents/research_write_send`.)

The script plays a fixed customer, so it needs no typing:

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/basic/triage_persona/run.py
"""

import json
import os
import sys

from fsm_llm import API

# What the customer says, one message per turn.
MESSAGES = [
    "Hi, I was charged twice for my plan this month.",
    "The second charge was on the 3rd. That is all I need, thanks.",
]


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `fsm-llm-eval examples`, which passes it."
        )
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and "ollama" not in model.lower():
        print("Please set your OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY=your-api-key-here")
        print("Or use Ollama: export LLM_MODEL=ollama_chat/<your-model>")
        return

    current_dir = os.path.dirname(os.path.abspath(__file__))
    fsm_path = os.path.join(current_dir, "fsm.json")
    with open(fsm_path, encoding="utf-8") as f:
        states = json.load(f)["states"]

    def role_of(state_id: str) -> str:
        return states[state_id].get("role", "-")

    try:
        # No `roles=`: persona-only roles need no catalog.
        fsm = API.from_file(
            path=fsm_path, model=model, api_key=api_key, temperature=0.7
        )

        conversation_id, response = fsm.start_conversation()
        state = fsm.get_current_state(conversation_id)
        print(f"[{state} / role {role_of(state)}] {response}")

        visited = [state]
        for message in MESSAGES:
            if fsm.has_conversation_ended(conversation_id):
                break
            print(f"\nYou: {message}")
            response = fsm.converse(message, conversation_id)
            state = fsm.get_current_state(conversation_id)
            visited.append(state)
            print(f"[{state} / role {role_of(state)}] {response}")

        print("\n" + "=" * 60)
        print("VERIFICATION")
        print("=" * 60)
        data = fsm.get_data(conversation_id)
        checks = {
            "issue_area": data.get("issue_area"),
            "issue_resolved": data.get("issue_resolved"),
        }
        extracted = 0
        for key, value in checks.items():
            status = "EXTRACTED" if value is not None else "MISSING"
            if value is not None:
                extracted += 1
            print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
        print(
            f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
        )
        print(f"States visited: {' -> '.join(visited)}")
        print(f"Final state: {fsm.get_current_state(conversation_id)}")

        fsm.end_conversation(conversation_id)

    except FileNotFoundError:
        print(f"Error: Could not find FSM definition at {fsm_path}")
    except Exception as e:
        print(f"Error: {e!s}")


if __name__ == "__main__":
    main()
