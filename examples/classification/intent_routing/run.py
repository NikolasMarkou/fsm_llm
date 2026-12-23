"""
Intent Classification and Routing Example
==========================================

Demonstrates using fsm_llm_classification to classify customer support
messages and route them to appropriate handler functions.

Usage:
    export OPENAI_API_KEY="your-key-here"
    python run.py

    # Or with a local Ollama model:
    export LLM_MODEL="ollama_chat/qwen3.5:9b"
    python run.py
"""

import os
import sys

from fsm_llm import (
    ClassificationPromptConfig,
    ClassificationSchema,
    Classifier,
    IntentDefinition,
)

# ------------------------------------------------------------------
# 1. Define the classification schema
# ------------------------------------------------------------------

schema = ClassificationSchema(
    intents=[
        IntentDefinition(
            name="order_status",
            description="User is asking about the status, delivery, or tracking of an order",
        ),
        IntentDefinition(
            name="product_info",
            description="User is asking about product details, specs, or availability",
        ),
        IntentDefinition(
            name="payment_issue",
            description="User is reporting a payment failure, charge dispute, or billing error",
        ),
        IntentDefinition(
            name="return_request",
            description="User wants to initiate or track a product return",
        ),
        IntentDefinition(
            name="general_support",
            description="Any query that does not fit the above categories",
        ),
    ],
    fallback_intent="general_support",
    confidence_threshold=0.6,
)


# ------------------------------------------------------------------
# 2. Define handler functions (one per intent)
# ------------------------------------------------------------------


def handle_order_status(message: str, entities: dict) -> str:
    order_id = entities.get("order_id", "unknown")
    return f"[Order Status] Looking up order {order_id}. Your package is on its way!"


def handle_product_info(message: str, entities: dict) -> str:
    product = entities.get("product_name", "the product")
    return f"[Product Info] Here are the details for {product}."


def handle_payment_issue(message: str, entities: dict) -> str:
    return "[Payment Issue] I'm sorry about the trouble. Let me connect you with our billing team."


def handle_return_request(message: str, entities: dict) -> str:
    order_id = entities.get("order_id", "your order")
    return f"[Return Request] Starting a return for {order_id}. You'll receive a shipping label shortly."


def handle_general_support(message: str, entities: dict) -> str:
    return "[General Support] Thanks for reaching out! How can I help you today?"


def handle_clarification(message: str, entities: dict) -> str:
    return "[Clarification] I'm not quite sure what you need. Could you rephrase your question?"


# ------------------------------------------------------------------
# 3. Build classifier and router
# ------------------------------------------------------------------


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    is_ollama = "ollama" in model.lower()

    if not is_ollama and not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not set. Export it or add it to your .env file.")
        print(
            "       Or use a local Ollama model: export LLM_MODEL='ollama_chat/qwen3.5:9b'"
        )
        return

    classifier = Classifier(
        schema,
        model=model,
        config=ClassificationPromptConfig(temperature=0.0),
    )

    handlers = {
        "order_status": handle_order_status,
        "product_info": handle_product_info,
        "payment_issue": handle_payment_issue,
        "return_request": handle_return_request,
        "general_support": handle_general_support,
    }

    def route(message: str, result) -> str:
        """Dispatch on the classified intent; ask again when the model was unsure."""
        if result.confidence < schema.confidence_threshold:
            return handle_clarification(message, result.entities)
        handler = handlers.get(result.intent, handlers[schema.fallback_intent])
        return handler(message, result.entities)

    # ------------------------------------------------------------------
    # 4. Test cases with expected intents
    # ------------------------------------------------------------------

    test_cases = [
        ("Where is my order #12345?", "order_status"),
        ("What colors does the iPhone come in?", "product_info"),
        ("My credit card was charged twice", "payment_issue"),
        ("I want to return the shoes I bought", "return_request"),
    ]

    print("Customer Support Classifier")
    print("-" * 50)

    results = []
    for msg, expected in test_cases:
        print(f"\nYou: {msg}")
        print(f"  Expected: {expected}")

        try:
            result = classifier.classify(msg)
            actual = result.intent

            print(f"  Intent:     {actual}")
            print(f"  Confidence: {result.confidence:.2f}")
            if result.entities:
                print(f"  Entities:   {result.entities}")

            response = route(msg, result)
            print(f"\nBot: {response}")

            results.append((expected, actual))
        except Exception as e:
            print(f"  Error: {e}")
            results.append((expected, "error"))

    # Verification summary
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    correct = 0
    total = len(results)
    for i, (expected, actual) in enumerate(results):
        status = "EXTRACTED" if actual == expected else "MISSING"
        if actual == expected:
            correct += 1
        print(f"  test_{i}_{expected:20s}: {actual!s:40s} [{status}]")
    print(f"\nExtraction rate: {correct}/{total} ({100 * correct / total:.0f}%)")


if __name__ == "__main__":
    main()
