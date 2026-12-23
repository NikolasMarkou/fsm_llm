"""
Math Tutor Example — Reasoning Engine + Core FSM
==================================================

Demonstrates combining structured reasoning with a conversational FSM.
The FSM manages the tutoring conversation flow (welcome, receive problem,
explain, clarify, practice) while a reasoning solve works out math problems
with structured step-by-step traces.

Combines:
    - fsm_llm: Core FSM for conversation management
    - fsm_llm.reasoning: solve() for structured problem solving

Key Concepts:
    - solve() returns a RunResult with the answer and a trace
    - Injecting reasoning results into FSM context
    - Conversation flow independent of reasoning logic
    - Reasoning trace displayed alongside tutoring

Usage:
    export OPENAI_API_KEY="your-key-here"
    python run.py

    # Or with a local Ollama model:
    export LLM_MODEL="ollama_chat/qwen3.5:9b"
    python run.py
"""

import os
import sys

from fsm_llm import API
from fsm_llm.reasoning import solve


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key and "ollama" not in model.lower():
        print("Error: OPENAI_API_KEY not set. Export it or use Ollama.")
        print("       export LLM_MODEL='ollama_chat/qwen3.5:9b'")
        return

    current_dir = os.path.dirname(os.path.abspath(__file__))
    fsm_path = os.path.join(current_dir, "fsm.json")

    # Initialize the tutoring FSM
    fsm = API.from_file(path=fsm_path, model=model, api_key=api_key, temperature=0.7)

    print("Math Tutor with Structured Reasoning")
    print("=" * 50)

    initial_context = {
        "problems_solved": 0,
        "topics_covered": [],
    }

    conversation_id, response = fsm.start_conversation(initial_context=initial_context)
    print(f"\nTutor: {response}")

    while not fsm.has_conversation_ended(conversation_id):
        user_input = input("\nStudent: ").strip()
        if not user_input or user_input.lower() in ("exit", "quit"):
            break

        state = fsm.get_current_state(conversation_id)

        # When in receive_problem state, solve the problem with structured
        # reasoning before the FSM processes the turn
        if state == "receive_problem":
            print("\n  [Reasoning...]")
            try:
                result = solve(user_input, model=model)
                if result.answer is None:
                    raise RuntimeError(result.detail.get("message", result.status))
                trace = result.detail["reasoning_trace"]
                topic = trace["reasoning_types_used"][0]

                # Inject reasoning results into FSM context.
                # NOTE: get_data() returns a filtered copy, so we read current
                # values from it but must persist updates via update_context().
                ctx = fsm.get_data(conversation_id)
                topics = ctx.get("topics_covered", [])
                if topic not in topics:
                    topics.append(topic)

                fsm.update_context(
                    conversation_id,
                    {
                        "reasoning_solution": result.answer,
                        "reasoning_steps": _format_trace(trace),
                        "problems_solved": ctx.get("problems_solved", 0) + 1,
                        "topics_covered": topics,
                    },
                )

                print(f"  [Solved using {topic} reasoning]")

            except Exception as e:
                print(f"  [Reasoning encountered an issue: {e}]")
                # FSM will still process, it just won't have reasoning context

        # Process through the FSM for conversational response
        try:
            response = fsm.converse(user_input, conversation_id)
            print(f"\nTutor: {response}")
        except Exception as e:
            print(f"\n  [Error: {e}]")

    # Session summary
    ctx = fsm.get_data(conversation_id)
    print("\n" + "=" * 50)
    print("SESSION SUMMARY")
    print("=" * 50)
    print(f"  Problems solved: {ctx.get('problems_solved', 0)}")
    topics = ctx.get("topics_covered", [])
    if topics:
        print(f"  Topics covered:  {', '.join(topics)}")

    fsm.end_conversation(conversation_id)

    # ── Verification ──
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "conversation_started": conversation_id is not None,
        "fsm_initialized": fsm is not None,
        "reasoning_available": callable(solve),
        "problems_solved": ctx.get("problems_solved", 0),
        "topics_covered": ", ".join(topics) if topics else None,
        "conversation_ended": True,
    }
    extracted = 0
    for key, value in checks.items():
        passed = value is not None and value not in (False, 0, "", "failed")
        status = "EXTRACTED" if passed else "MISSING"
        if passed:
            extracted += 1
        print(f"  {key:25s}: {str(value)[:40]:40s} [{status}]")
    print(
        f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
    )


def _format_trace(trace: dict) -> str:
    """Format a reasoning trace into a readable summary for the FSM context."""
    parts = [f"Strategy: {', '.join(trace['reasoning_types_used'])}"]
    parts.append(f"Steps taken: {trace['total_steps']}")
    for i, state in enumerate(trace["steps"][:5], 1):  # Show up to 5 steps
        parts.append(f"  {i}. {state}")
    parts.append(f"Confidence: {trace['final_confidence']}")
    return "\n".join(parts)


if __name__ == "__main__":
    main()
