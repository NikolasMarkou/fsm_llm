#!/usr/bin/env python3
"""
Hand-over Example: a shop that calls its checkout and its returns desk
======================================================================

One main conversation hands the customer to a smaller one and comes back. Each
desk is an executable (a small FSM with a contract), and a ``call`` state of the
main FSM runs it:

- the customer talks to the desk through the same ``api.converse``;
- the desk gets only the ``inputs`` the call names;
- the shop gets back only the ``returns`` the call names, then goes on.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/advanced/e_commerce/run.py
"""

import os
import sys
from typing import Any

from fsm_llm import API
from fsm_llm.engine.executables import ExecutableRegistry

MESSAGES = [
    "Hi, I'm Dana. I would like to buy something.",
    "The ThinkPad E14 laptop, delivered to 12 Main Street, Athens.",
    "I'll pay by card.",
    "Yes, I also want to return something from an earlier order.",
    "It is order 4471: the headphones do not fit.",
    "No, that is all. Thank you!",
]
EXPECTED_KEYS = [
    "customer_name",
    "product",
    "delivery_address",
    "payment_method",
    "order_number",
    "return_reason",
]


def go(target: str, *keys: str, logic: dict[str, Any] | None = None) -> dict[str, Any]:
    """A transition to *target* once every key of *keys* is known and *logic* holds."""
    condition = {
        "description": f"ready for {target}",
        "requires_context_keys": list(keys),
        "logic": logic or {"has_context": keys[0]},
    }
    return {
        "target_state": target,
        "description": f"Go to {target}",
        "conditions": [condition],
    }


def talk(id: str, say: str, ask_for: dict[str, str], *transitions: dict) -> dict:
    """A conversation state: what it says and the keys it extracts, each with a meaning."""
    conversation: dict[str, Any] = {"purpose": say, "response_instructions": say}
    if ask_for:
        conversation["required_context_keys"] = list(ask_for)
        conversation["extraction_instructions"] = "Extract " + "; ".join(
            f"'{key}': {meaning}" for key, meaning in ask_for.items()
        )
    return {
        "id": id,
        "description": say,
        "conversation": conversation,
        "transitions": list(transitions),
    }


def hand_over(id: str, target: str, returns: list[str]) -> dict:
    """A call state: the desk *target* takes the customer, then the shop goes on."""
    return {
        "id": id,
        "description": f"The customer is with {target}",
        "call": {
            "target": target,
            "inputs": ["customer_name"],
            "returns": {key: key for key in returns},
            "result_key": "desk",
            "on_failure": "farewell",
        },
        "transitions": [
            go("anything_else", "desk", logic={"==": [{"var": "desk.status"}, "ok"]}),
            go(
                "farewell",
                "desk",
                logic={"in": [{"var": "desk.status"}, ["failed", "aborted"]]},
            ),
        ],
    }


def fsm(name: str, persona: str, *states: dict) -> dict[str, Any]:
    return {
        "name": name,
        "description": name,
        "persona": persona,
        "initial_state": states[0]["id"],
        "states": {state["id"]: state for state in states},
    }


def desk(id: str, outputs: list[str], graph: dict[str, Any]) -> dict[str, Any]:
    """The executable document of a desk: its id, its contract and its graph."""
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": id,
        "name": graph["name"],
        "description": graph["description"],
        "lifecycle": "draft",
        "contract": {"inputs": ["customer_name"], "outputs": outputs},
        "body": {"fsm": graph},
    }


CHECKOUT = desk(
    "shop.checkout",
    ["product", "delivery_address", "payment_method"],
    fsm(
        "Checkout",
        "A quick and precise checkout clerk",
        talk(
            "cart",
            "Ask which product the customer wants and where to deliver it",
            {
                "product": "the product to buy",
                "delivery_address": "the full delivery address",
            },
            go("payment", "product", "delivery_address"),
        ),
        talk(
            "payment",
            "Ask how the customer wants to pay (never for a card number)",
            {"payment_method": "card, cash or bank transfer"},
            go("order_placed", "payment_method"),
        ),
        talk("order_placed", "Confirm the order in one sentence", {}),
    ),
)

RETURNS = desk(
    "shop.returns",
    ["order_number", "return_reason"],
    fsm(
        "Returns",
        "A patient returns clerk",
        talk(
            "return_details",
            "Ask for the order number and the reason of the return",
            {
                "order_number": "the number of the order",
                "return_reason": "why the item comes back",
            },
            go("return_arranged", "order_number", "return_reason"),
        ),
        talk("return_arranged", "Confirm that the return is arranged", {}),
    ),
)


def build_shop_fsm() -> dict[str, Any]:
    """The main FSM: it finds out what the customer wants and calls the desk for it."""
    request = {
        "request": "exactly one word: 'buy' for a new purchase, 'return' to send an "
        "item back, 'done' when the customer needs nothing more"
    }
    routes = [
        go(target, "customer_name", "request", logic={"==": [{"var": "request"}, word]})
        for target, word in (
            ("checkout", "buy"),
            ("returns", "return"),
            ("farewell", "done"),
        )
    ]
    again = talk(
        "anything_else",
        "Say what was just done and ask if the customer needs anything else",
        request,
        *routes,
    )
    again["clear"] = ["request"]  # the last wish is served: ask for a new one
    return fsm(
        "Shop",
        "A friendly shop assistant",
        talk(
            "welcome",
            "Welcome the customer, ask for their name and what they want to do",
            {"customer_name": "the first name of the customer", **request},
            *routes,
        ),
        hand_over("checkout", "shop.checkout", CHECKOUT["contract"]["outputs"]),
        hand_over("returns", "shop.returns", RETURNS["contract"]["outputs"]),
        again,
        talk("farewell", "Thank the customer and say goodbye", {}),
    )


def main() -> None:
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    if not os.getenv("OPENAI_API_KEY") and "ollama" not in model.lower():
        sys.exit("Set OPENAI_API_KEY or use: export LLM_MODEL=ollama_chat/<your-model>")

    desks = ExecutableRegistry()
    for document in (CHECKOUT, RETURNS):
        desks.add_document(document)
    api = API.from_definition(
        build_shop_fsm(), model=model, temperature=0.7, max_tokens=300, targets=desks
    )

    conv_id, greeting = api.start_conversation()
    print(f"Shop: {greeting}")
    for message in MESSAGES:
        if api.has_conversation_ended(conv_id):
            break
        print(f"\nCustomer: {message}")
        print(f"Reply: {api.converse(message, conv_id)}")
        # A desk that is done hands back here: the shop takes its own next step.
        for step in api.run_until_terminal(
            conv_id, max_steps=4, stop_at_conversation=True
        ):
            print(f"Back at the shop: {step.response}")
        print(f"  Desk depth: {api.get_stack_depth(conv_id)}")
        print(f"  State: {api.get_current_state(conv_id)}")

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
    api.close()


if __name__ == "__main__":
    main()
