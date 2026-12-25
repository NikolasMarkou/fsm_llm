"""
Chat, Agent and Workflow in One Conversation
============================================

A chat, an agent and a workflow are all graphs, so a state of one can call another:

  1. the chat asks what the customer wants to return,
  2. an agent looks up what it cost,
  3. a workflow books the refund and sends the mail (plain Python steps, no model),
  4. the chat tells the customer.

Shows:
  - ``agent.as_executable(id)`` and ``workflow.as_executable(id, takes=, gives=)`` go into
    one ``ExecutableRegistry``, and a ``call`` state names either of them the same way
  - the steps of the workflow are private to it: the chat cannot call them
  - a call that fails is a value the graph routes, here to ``sorry``

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/workflows/chat_agent_workflow/run.py
"""

import os
import sys

from fsm_llm import API, LiteLLMInterface
from fsm_llm.agents import Agent
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.tools import registry_from, tool
from fsm_llm.workflows import Workflow

PRICES = {"lamp": 40, "chair": 85, "desk": 210}
SENT: list[str] = []


@tool
def lookup_price(item: str) -> str:
    """The price that was paid for an item, in euros."""
    for name, price in PRICES.items():
        if name in item.lower():
            return f"The {name} cost {price} euros."
    return f"There is no order with {item}."


def book_refund(item: str, finding: str) -> dict:
    return {"booking": f"R-{len(item) + len(finding)}"}


def send_mail(item: str, booking: str) -> dict:
    SENT.append(f"Refund {booking} for your {item} is on its way.")
    return {"mailed": True}


def refund_flow() -> Workflow:
    return (
        Workflow("refund", "Book a refund and tell the customer by mail")
        .step("book", book_refund, takes=["item", "finding"], gives=["booking"])
        .step("mail", send_mail, takes=["item", "booking"], gives=["mailed"])
    )


def call_state(name: str, target: str, inputs, returns: dict, then: str) -> dict:
    """A state that applies *target* and moves on, or to ``sorry`` when it fails."""
    status = {"var": f"{name}_result.status"}
    return {
        "id": name,
        "description": f"Apply {target}",
        "call": {
            "target": target,
            "inputs": inputs,
            "returns": returns,
            "on_failure": "sorry",
            "result_key": f"{name}_result",
        },
        "transitions": [
            {
                "target_state": then,
                "description": "It worked",
                "priority": 10,
                "conditions": [{"description": "ok", "logic": {"==": [status, "ok"]}}],
            },
            {
                "target_state": "sorry",
                "description": "It did not",
                "priority": 20,
                "conditions": [
                    {
                        "description": "failed or stopped",
                        "logic": {"in": [status, ["failed", "aborted"]]},
                    }
                ],
            },
        ],
    }


def build_chat() -> dict:
    task = {"cat": ["What did the customer pay for this item: ", {"var": "item"}, "?"]}
    return {
        "name": "Returns",
        "description": "Takes a return and refunds it",
        "initial_state": "ask",
        "persona": "A friendly shop assistant",
        "states": {
            "ask": {
                "id": "ask",
                "description": "Ask what to return",
                "conversation": {
                    "purpose": "Learn which item the customer wants to return",
                    "extraction_instructions": "Extract the item to return as 'item'",
                    "response_instructions": "Ask which item they want to return",
                    "required_context_keys": ["item"],
                },
                "transitions": [
                    {
                        "target_state": "price",
                        "description": "The item is known",
                        "conditions": [
                            {
                                "description": "item is known",
                                "requires_context_keys": ["item"],
                            }
                        ],
                    }
                ],
            },
            # an agent and a workflow, called the same way
            "price": call_state(
                "price", "price_agent", {"task": task}, {"finding": "answer"}, "refund"
            ),
            "refund": call_state(
                "refund",
                "refund_flow",
                ["item", "finding"],
                {"booking": "booking", "mailed": "mailed"},
                "done",
            ),
            "done": {
                "id": "done",
                "description": "The refund is booked",
                "conversation": {
                    "purpose": "Tell the customer the refund is booked",
                    "response_instructions": "Give the booking number (booking) and say a "
                    "mail is on its way",
                },
            },
            "sorry": {
                "id": "sorry",
                "description": "Something did not work",
                "conversation": {
                    "purpose": "Apologize",
                    "response_instructions": "Say the refund could not be booked and that "
                    "a colleague will call",
                },
                "result": {"status": "failed"},
            },
        },
    }


def main() -> None:
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    llm = LiteLLMInterface(model=model, temperature=0.3, max_tokens=2000)
    agent = Agent("react", registry_from([lookup_price]), llm_interface=llm)
    registry = ExecutableRegistry()
    registry.register(agent.as_executable("price_agent"))
    registry.register(
        refund_flow().as_executable(
            "refund_flow", takes=["item", "finding"], gives=["booking", "mailed"]
        )
    )

    api = API.from_definition(build_chat(), llm_interface=llm, targets=registry)
    conversation_id, reply = api.start_conversation()
    print("=" * 60)
    print("Chat, Agent and Workflow in One Conversation")
    print("=" * 60)
    print(f"Model: {model}")
    print(f"\nBot: {reply}")
    message = "I want to return the lamp I bought last week"
    print(f"You: {message}")
    reply = api.converse(message, conversation_id)
    if not api.has_conversation_ended(conversation_id):
        steps = api.run_until_terminal(conversation_id, max_steps=100)
        reply = next((s.response for s in reversed(steps) if s.response), reply)
    print(f"Bot: {reply}")
    data = api.get_data(conversation_id)
    state = api.get_current_state(conversation_id)
    api.end_conversation(conversation_id)
    for mail in SENT:
        print(f"Mail: {mail}")

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "item": data.get("item"),
        "finding": data.get("finding"),
        "booking": data.get("booking"),
        "reached_done": state == "done" or None,
    }
    extracted = sum(value is not None for value in checks.values())
    for key, value in checks.items():
        status = "EXTRACTED" if value is not None else "MISSING"
        print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
    print(
        f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
    )


if __name__ == "__main__":
    main()
