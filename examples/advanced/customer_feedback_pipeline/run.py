"""
Customer Feedback Pipeline -- Multi-Stage Feedback with Event Log Analytics
===========================================================================

Demonstrates a multi-stage customer feedback collection pipeline and
reads its event log after the run to track sentiment progression,
response times, and engagement metrics across a detailed product
feedback scenario.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/advanced/customer_feedback_pipeline/run.py
"""

import os
import sys
import time
from collections import Counter
from typing import Any

from fsm_llm import API
from fsm_llm.runtime import EventLog


def build_fsm() -> dict:
    return {
        "name": "CustomerFeedbackPipeline",
        "description": "Multi-stage customer feedback pipeline with analytics",
        "initial_state": "product_rating",
        "persona": (
            "You are a senior customer experience analyst at NovaTech Electronics, "
            "a consumer electronics company that manufactures smartphones, tablets, "
            "laptops, and smart home devices. Be appreciative of feedback and probe "
            "for specific, actionable details."
        ),
        "states": {
            "product_rating": {
                "id": "product_rating",
                "description": "Collect initial product rating",
                "conversation": {
                    "purpose": "Get overall satisfaction score and product identification",
                    "extraction_instructions": "Extract 'product_name' (which NovaTech product) and 'overall_rating' (1-5 score).",
                    "response_instructions": "Thank the customer for taking time to provide feedback. NovaTech sold 4.2 million units last quarter across 12 product lines, including the Nova Pro X smartphone ($899), Nova Tab Ultra tablet ($649), and Nova Home Hub smart display ($249). Customer satisfaction is trending at 4.1/5.0 with a 4.5/5.0 year-end goal. Common feedback themes: battery life (34% of reviews), camera quality (28%), software updates (22%), build quality (16%). The product team reviews feedback weekly. NovaTech offers a 2-year warranty, 30-day satisfaction guarantee, and a loyalty program with points for accessories and early product access (returns down 15% since launch). Ask which NovaTech product they're reviewing and their overall satisfaction rating (1-5).",
                },
                "transitions": [
                    {
                        "target_state": "detailed_feedback",
                        "description": "Rating received",
                        "conditions": [
                            {
                                "description": "Product and rating provided",
                                "requires_context_keys": ["product_name"],
                                "logic": {"has_context": "product_name"},
                            }
                        ],
                    }
                ],
            },
            "detailed_feedback": {
                "id": "detailed_feedback",
                "description": "Collect detailed feedback on specific aspects",
                "conversation": {
                    "purpose": "Gather specific praise and criticism",
                    "extraction_instructions": "Extract 'best_feature' (what they like most) and 'biggest_issue' (main complaint or area for improvement).",
                    "response_instructions": "Ask what they like best about the product and what could be improved. Reference the common feedback areas: battery, camera, software, build quality.",
                },
                "transitions": [
                    {
                        "target_state": "improvement_suggestions",
                        "description": "Details collected",
                        "conditions": [
                            {
                                "description": "Feedback provided",
                                "requires_context_keys": ["best_feature"],
                                "logic": {"has_context": "best_feature"},
                            }
                        ],
                    }
                ],
            },
            "improvement_suggestions": {
                "id": "improvement_suggestions",
                "description": "Collect specific improvement suggestions",
                "conversation": {
                    "purpose": "Get actionable product improvement ideas",
                    "extraction_instructions": "Extract 'suggestion' (specific improvement idea) and 'would_recommend' (yes or no).",
                    "response_instructions": "Ask for a specific suggestion for improvement. Also ask if they would recommend this product to others.",
                },
                "transitions": [
                    {
                        "target_state": "loyalty_check",
                        "description": "Suggestions collected",
                        "conditions": [
                            {
                                "description": "Suggestion provided",
                                "requires_context_keys": ["suggestion"],
                                "logic": {"has_context": "suggestion"},
                            }
                        ],
                    }
                ],
            },
            "loyalty_check": {
                "id": "loyalty_check",
                "description": "Check loyalty program status",
                "conversation": {
                    "purpose": "Offer loyalty program benefits",
                    "extraction_instructions": "Extract 'loyalty_member' (yes or no) and 'purchase_frequency' (how often they buy NovaTech products).",
                    "response_instructions": "Ask if they're a NovaTech loyalty program member. Ask how often they purchase NovaTech products. Mention loyalty benefits: points, early access, accessories.",
                },
                "transitions": [
                    {
                        "target_state": "summary",
                        "description": "Loyalty checked",
                        "conditions": [
                            {
                                "description": "Loyalty status known",
                                "requires_context_keys": ["loyalty_member"],
                                "logic": {"has_context": "loyalty_member"},
                            }
                        ],
                    }
                ],
            },
            "summary": {
                "id": "summary",
                "description": "Summarize feedback session",
                "conversation": {
                    "purpose": "Present feedback summary and thank customer",
                    "extraction_instructions": "None",
                    "response_instructions": "Summarize all feedback: product, rating, best feature, biggest issue, suggestion, recommendation status, and loyalty info. Thank them for their valuable input.",
                },
                "transitions": [],
            },
        },
    }


def read_metrics(log: EventLog, conv_id: str) -> dict[str, Any]:
    """The analytics of one conversation, read from its event log after the run.

    The lines are read in ``seq`` order: an executed ``transition`` is a hop, an
    ``extraction`` names the blob of the values a turn extracted, and ``turn/start``
    and ``turn/end`` name the blob of the state before and after a turn.
    """
    metrics: dict[str, Any] = {
        "state_visits": [],
        "extractions_per_state": {},
        "total_context_keys": [],
    }
    context: dict[str, Any] = {}  # the extracted values so far
    for event in log.read(conv_id):
        if event["type"] == "transition" and event["executed"]:
            metrics["state_visits"].append(event["to_state"])
        elif event["type"] == "extraction":
            context.update(log.get_json(event["delta_ref"]))
            metrics["total_context_keys"].append(len(context))
        elif event["type"] == "turn/end":
            state = log.get_json(event["state_ref"])
            metrics["extractions_per_state"][state["current_state"]] = len(
                state["context_data"]
            )
    return metrics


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
    print("Customer Feedback Pipeline -- Event Log Analytics")
    print("=" * 60)
    print(f"Model: {model}\n")

    # The API writes this log; the analytics below are read from it after the run.
    log = EventLog()
    fsm = API.from_definition(
        definition=build_fsm(),
        model=model,
        api_key=api_key,
        temperature=0.5,
        event_log=log,
    )

    conv_id, response = fsm.start_conversation()
    print(f"Bot: {response}")

    messages = [
        "I'm reviewing the Nova Pro X smartphone. I'd give it a solid 4 out of 5",
        "The camera quality is outstanding, best I've owned. But the battery only lasts about 6 hours with heavy use",
        "I'd love to see a battery optimization mode for power users. And yes, I would definitely recommend it",
        "Yes, I'm a loyalty member. I buy a new NovaTech product about once a year",
    ]

    expected_keys = [
        "product_name",
        "overall_rating",
        "best_feature",
        "biggest_issue",
        "suggestion",
        "would_recommend",
        "loyalty_member",
        "purchase_frequency",
    ]

    processing_times: list[float] = []
    for msg in messages:
        print(f"\nYou: {msg}")
        t0 = time.time()
        response = fsm.converse(msg, conv_id)
        elapsed = time.time() - t0
        processing_times.append(elapsed)
        print(f"Bot: {response}")
        state = fsm.get_current_state(conv_id)
        print(f"  State: {state} ({elapsed:.1f}s)")

        if fsm.has_conversation_ended(conv_id):
            break

    # Final summary
    print("\n" + "=" * 60)
    print("FEEDBACK SUMMARY")
    print("=" * 60)
    data = fsm.get_data(conv_id)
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

    # Event log metrics
    metrics = read_metrics(log, conv_id)
    print("\n" + "=" * 60)
    print("EVENT LOG ANALYTICS")
    print("=" * 60)
    print(f"  State visits: {metrics['state_visits']}")
    print(f"  Processing times: {[f'{t:.1f}s' for t in processing_times]}")
    print(
        f"  Avg processing time: {sum(processing_times) / max(len(processing_times), 1):.1f}s"
    )
    print(f"  Context growth: {metrics['total_context_keys']}")
    state_counts = Counter(metrics["state_visits"])
    print(f"  State distribution: {dict(state_counts)}")

    fsm.end_conversation(conv_id)


if __name__ == "__main__":
    main()
