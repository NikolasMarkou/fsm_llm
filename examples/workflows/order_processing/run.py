"""
Order Processing: an FSM conversation inside a workflow
========================================================

The first step is a plain function that drives the order form FSM
(``fsm_order_form.json``) with a scripted customer. The later steps check the
stock, charge and confirm; a failed or refused step goes to ``failed``.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/workflows/order_processing/run.py
"""

import os
import sys
from pathlib import Path

from fsm_llm import API
from fsm_llm.core.codes import Status
from fsm_llm.workflows.builder import FAILED, Workflow

FSM = str(Path(__file__).with_name("fsm_order_form.json"))
ORDER = [
    "customer_name",
    "customer_email",
    "product_name",
    "quantity",
    "shipping_address",
]
MESSAGES = [
    "Hi, I'm Alice Johnson, my email is alice@example.com",
    "I'd like to order 2 wireless headphones, ship to 123 Main St, Springfield, IL",
    "Yes, that looks correct!",
]


def collect_order() -> dict:
    """Run the order form conversation and hand on what it extracted."""
    api = API.from_file(FSM)
    conversation_id, _ = api.start_conversation()
    for message in MESSAGES:
        if api.has_conversation_ended(conversation_id):
            break
        api.converse(message, conversation_id)
    data = api.get_data(conversation_id)
    api.close()
    return {key: data.get(key) for key in ORDER}


def check_inventory(product_name: str, quantity: str) -> dict:
    digits = "".join(c for c in str(quantity) if c.isdigit())
    count = max(1, int(digits or 1))
    print(f"  [Inventory] {count} x {product_name} in stock")
    return {"in_stock": True, "total_price": round(29.99 * count, 2)}


def process_payment(total_price: float, customer_email: str) -> dict:
    print(f"  [Payment] ${total_price:.2f} charged to {customer_email}")
    return {"payment_status": "approved", "transaction_id": "TXN-2024-00042"}


def send_confirmation(customer_email: str, transaction_id: str) -> dict:
    print(f"  [Email] confirmation of {transaction_id} sent to {customer_email}")
    return {"confirmation_sent": True}


def build_flow() -> Workflow:
    return (
        Workflow("order_processing", "Collect an order, charge it, confirm it")
        .step("collect_order", collect_order, gives=ORDER)
        .step(
            "check_inventory",
            check_inventory,
            takes=["product_name", "quantity"],
            gives=["in_stock", "total_price"],
            when=[({"!": {"var": "in_stock"}}, FAILED)],
        )
        .step(
            "process_payment",
            process_payment,
            takes=["total_price", "customer_email"],
            gives=["payment_status", "transaction_id"],
        )
        .step(
            "send_confirmation",
            send_confirmation,
            takes=["customer_email", "transaction_id"],
            gives=["confirmation_sent"],
        )
    )


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    result = build_flow().run()
    print(f"\nWorkflow status: {result.status.value}")

    checks = {"workflow_completed": result.status is Status.OK}
    for key in [*ORDER, "total_price", "transaction_id", "confirmation_sent"]:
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
