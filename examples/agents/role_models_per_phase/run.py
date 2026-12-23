"""
Models per Phase Example (roles on conversation states)
========================================================

One conversation, two phases, two models. The FSM file declares two roles and puts one on
each state:

  - `drafter` (state `draft`) names the connection `cheap`;
  - `reviewer` (state `review`) names the connection `strong`.

A role holds NAMES only. This script is the host: it builds a `RoleCatalog` that gives each
connection name a model, and passes it as `API(roles=...)`. The first phase then runs on the
cheap model (greeting, extraction and reply), the second on the strong one, and the script
prints which connection served each turn.

Models come from the environment and never from code:
  - `LLM_MODEL` is the cheap model (and the model of the conversation itself);
  - `LLM_MODEL_STRONG` is the strong model and is optional: when it is unset or blank the
    strong connection uses `LLM_MODEL` too, so the example runs on one model and still shows
    the two connections.

The script plays a fixed user, so it needs no typing:

Run:
    export LLM_MODEL=ollama_chat/<your-small-model>
    export LLM_MODEL_STRONG=ollama_chat/<your-larger-model>    # optional
    python examples/agents/role_models_per_phase/run.py
"""

import os
import sys

from fsm_llm import API, LiteLLMInterface, RoleCatalog

# What the user says, one message per turn.
MESSAGES = [
    "Write a short note on why tea beats coffee for an afternoon break.",
    "That works. Please send the draft to the reviewer.",
]


def connection(model: str, api_key: str | None):
    """A factory: the interface is built the first time a role uses the connection."""
    return lambda: LiteLLMInterface(model=model, api_key=api_key, temperature=0.7)


def build_catalog(model: str, strong_model: str, api_key: str | None) -> RoleCatalog:
    """The host side of the roles: the names `cheap` and `strong` become interfaces."""
    return RoleCatalog(
        {
            "cheap": connection(model, api_key),
            "strong": connection(strong_model, api_key),
        }
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    # The strong model is optional and falls back to the one model the caller set.
    strong_model = (os.environ.get("LLM_MODEL_STRONG") or "").strip() or model
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and "ollama" not in model.lower():
        print("Please set your OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY=your-api-key-here")
        print("Or use Ollama: export LLM_MODEL=ollama_chat/<your-model>")
        return

    current_dir = os.path.dirname(os.path.abspath(__file__))
    fsm_path = os.path.join(current_dir, "fsm.json")

    catalog = build_catalog(model, strong_model, api_key)

    def calls() -> dict[str, int]:
        return {
            name: catalog.interface(name).usage().calls for name in ("cheap", "strong")
        }

    print("=" * 60)
    print("Models per Phase")
    print("=" * 60)
    print(f"cheap connection : {model}")
    print(f"strong connection: {strong_model}")

    try:
        fsm = API.from_file(
            path=fsm_path, model=model, api_key=api_key, temperature=0.7, roles=catalog
        )

        before = calls()

        def report(reply: str) -> None:
            """Print a reply, its state and the connections that served this turn."""
            nonlocal before
            after = calls()
            used = [name for name in after if after[name] > before[name]]
            print(f"[{fsm.get_current_state(conversation_id)}] {reply}")
            print(f"  connections used this turn: {', '.join(used) or 'none'}")
            before = after

        conversation_id, response = fsm.start_conversation()
        report(response)
        for message in MESSAGES:
            if fsm.has_conversation_ended(conversation_id):
                break
            print(f"\nYou: {message}")
            report(fsm.converse(message, conversation_id))

        print("\n" + "=" * 60)
        print("VERIFICATION")
        print("=" * 60)
        data = fsm.get_data(conversation_id)
        final_state = fsm.get_current_state(conversation_id)
        total = calls()
        checks = {
            "topic": data.get("topic"),
            "cheap_connection_used": total["cheap"] > 0 or None,
            "strong_connection_used": total["strong"] > 0 or None,
            "reached_review": final_state == "review" or None,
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
        print(f"Calls per connection: {total}")
        print(f"Final state: {final_state}")

        fsm.end_conversation(conversation_id)

    except Exception as e:
        print(f"Error: {e!s}")


if __name__ == "__main__":
    main()
