"""
Multi-Level Hand-over Example: three levels deep
================================================

A main customer service FSM calls a product specialist, which calls a warranty
specialist. Each level is a ``call`` state on an executable: the customer always
talks to the deepest one through the same ``api.converse``, and each level gives
the one below it only the outputs the call names.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/advanced/multi_level_stack/run.py
"""

import os
import sys
from typing import Any

from fsm_llm import API
from fsm_llm.engine.executables import ExecutableRegistry

LEVELS = ["CustomerService", "ProductSpecialist", "WarrantySpecialist"]
MESSAGES = [
    "I bought a laptop from you and I have questions about it",
    "I want to know about the warranty coverage",
    "It's a ProBook X1 I bought last month",
    "Great, thanks for the info!",
]
# Level 1 extracts topic, level 2 inquiry_type and product_question, level 3 warranty_product
EXPECTED_KEYS = ["topic", "inquiry_type", "product_question", "warranty_product"]


def go(target: str, key: str, logic: dict[str, Any] | None = None) -> dict[str, Any]:
    """A transition to *target* once *key* is known and *logic* (default: known) holds."""
    condition = {
        "description": f"ready for {target}",
        "requires_context_keys": [key],
        "logic": logic or {"has_context": key},
    }
    return {
        "target_state": target,
        "description": f"Go to {target}",
        "conditions": [condition],
    }


def talk(id: str, say: str, extract: str, keys: list[str], *transitions: dict) -> dict:
    """A conversation state: what it says, what it extracts and where it goes."""
    return {
        "id": id,
        "description": say,
        "conversation": {
            "purpose": say,
            "extraction_instructions": extract,
            "response_instructions": say,
            "required_context_keys": keys,
        },
        "transitions": list(transitions),
    }


def hand_over(id: str, target: str, inputs: list[str], returns: list[str], then: str):
    """A call state: *target* takes the customer; *then* follows, whatever came of it."""
    ended = {"in": [{"var": "handover.status"}, ["ok", "failed", "aborted"]]}
    return {
        "id": id,
        "description": f"The customer is with {target}",
        "call": {
            "target": target,
            "inputs": inputs,
            "returns": {key: key for key in returns},
            "result_key": "handover",
            "on_failure": then,
        },
        "transitions": [go(then, "handover", ended)],
    }


def fsm(name: str, *states: dict) -> dict[str, Any]:
    return {
        "name": name,
        "description": name,
        "persona": f"A friendly {name}",
        "initial_state": states[0]["id"],
        "states": {state["id"]: state for state in states},
    }


def specialist(id: str, inputs: list[str], outputs: list[str], *states: dict) -> dict:
    """The executable document of a specialist: its id, its contract and its graph."""
    name = LEVELS[1] if id == "service.product" else LEVELS[2]
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": id,
        "name": name,
        "description": name,
        "lifecycle": "draft",
        "contract": {"inputs": inputs, "outputs": outputs},
        "body": {"fsm": fsm(name, *states)},
    }


WARRANTY = specialist(
    "service.warranty",
    ["topic", "inquiry_type"],
    ["warranty_product"],
    talk(
        "warranty_check",
        "Ask which product it is and when it was bought",
        "Extract 'warranty_product': the product name",
        ["warranty_product"],
        go("warranty_result", "warranty_product"),
    ),
    talk("warranty_result", "Say it has a standard 2-year full warranty", "", []),
)

PRODUCT = specialist(
    "service.product",
    ["topic"],
    ["inquiry_type", "product_question", "warranty_product"],
    talk(
        "product_inquiry",
        "Ask what the customer wants to know about the product",
        "Extract 'product_question': what the customer asks; and 'inquiry_type': "
        "'warranty' for warranty, guarantee or coverage, else 'other'",
        ["product_question", "inquiry_type"],
        go("warranty", "inquiry_type", {"==": [{"var": "inquiry_type"}, "warranty"]}),
        go(
            "product_answer",
            "inquiry_type",
            {"!=": [{"var": "inquiry_type"}, "warranty"]},
        ),
    ),
    hand_over(
        "warranty",
        "service.warranty",
        ["topic", "inquiry_type"],
        ["warranty_product"],
        "product_done",
    ),
    # each output of the contract must be set, so an answer with no warranty check sets it
    {
        **talk("product_answer", "Answer the question about the product", "", []),
        "set": {"warranty_product": "not asked"},
    },
    talk("product_done", "Sum up the answer about the product", "", []),
)


def build_main_fsm() -> dict[str, Any]:
    """Level 1: customer service, which calls the product specialist."""
    topic = {"var": "topic"}
    return fsm(
        LEVELS[0],
        talk(
            "greeting",
            "Welcome the customer and ask how you can help",
            "Extract 'topic': 'product' for anything about a product, else 'general'",
            ["topic"],
            go("product", "topic", {"==": [topic, "product"]}),
            go("goodbye", "topic", {"!=": [topic, "product"]}),
        ),
        hand_over(
            "product",
            "service.product",
            ["topic"],
            PRODUCT["contract"]["outputs"],
            "wrap_up",
        ),
        talk(
            "wrap_up",
            "Ask if everything is clear now",
            "Extract 'feedback': what the customer says about the help",
            ["feedback"],
            go("goodbye", "feedback"),
        ),
        talk("goodbye", "Thank the customer and say goodbye", "", []),
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    if not os.environ.get("OPENAI_API_KEY") and "ollama" not in model.lower():
        print("Set OPENAI_API_KEY or use: export LLM_MODEL=ollama_chat/<your-model>")
        return

    print("=" * 60 + "\nMulti-Level Hand-over (3 Levels Deep)\n" + "=" * 60)
    print(f"Model: {model}\nStack: {' -> '.join(LEVELS)}\n")
    specialists = ExecutableRegistry()
    for document in (WARRANTY, PRODUCT):
        specialists.add_document(document)
    api = API.from_definition(
        build_main_fsm(), model=model, temperature=0.7, targets=specialists
    )

    def show(reply: str | None) -> None:
        depth = api.get_stack_depth(conv_id)
        print(f"  Reply: {reply}")
        print(f"  Stack depth: {depth} ({LEVELS[depth - 1]})")
        print(f"  State: {api.get_current_state(conv_id)}")

    conv_id, greeting = api.start_conversation()
    show(greeting)
    for message in MESSAGES:
        if api.has_conversation_ended(conv_id):
            break
        print(f"\nCustomer: {message}")
        show(api.converse(message, conv_id))
        # A specialist that is done hands back here: the levels below take their next step
        for step in api.run_until_terminal(
            conv_id, max_steps=6, stop_at_conversation=True
        ):
            show(step.response)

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
