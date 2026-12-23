"""
Adaptive Quiz Example: `set` and `clear` on arrival
====================================================

The quiz keeps its own score: every count is a `set` binding (a JsonLogic
expression over the context) that a state applies when the quiz arrives in it.
No Python runs between two states.

Key Concepts:
    - `set`: bind a context key on arrival (count a question, add a point,
      extend a history, move the difficulty one step)
    - `clear`: drop a key on arrival, so the state extracts it again
    - Routing reads the same keys (`questions_asked` decides when the quiz ends)
    - JsonLogic numbers are floats: the script prints them as whole numbers

The bindings are added to the document of `fsm.json` below, where they are easy
to read. An answer is graded while the quiz master gives the feedback; its point
is added when the quiz moves on, so the feedback reply sees the score so far.

Usage:
    export OPENAI_API_KEY="your-key-here"
    python run.py

    # Or with a local Ollama model:
    export LLM_MODEL="ollama_chat/qwen3.5:9b"
    python run.py
"""

import json
import os
import sys

from fsm_llm import API

# True when an answer was counted that the history does not hold yet, and it was graded
# (false on the first question, and for an answer the model could not grade).
_GRADED = {
    "and": [
        {"!=": [{"var": "answer_correct"}, None]},
        {
            ">": [
                {"var": ["questions_asked", 0]},
                {
                    "reduce": [
                        {"var": ["answer_history", []]},
                        {"+": [{"var": "accumulator"}, 1]},
                        0,
                    ]
                },
            ]
        },
    ]
}
_RIGHT = {"!!": [{"var": "answer_correct"}]}
_STREAK = {"var": ["streak", 0]}
_LEVEL = {"var": ["difficulty", "medium"]}
# "Every one of the last three answers" (of all of them while fewer were given).
_WINDOW = {"min": [3, {"var": ["questions_asked", 0]}]}


def _when_graded(updated: dict, key: str, default: object) -> dict:
    """*updated* once an answer was graded, else the key as it is (or *default*)."""
    return {"if": [_GRADED, updated, {"var": [key, default]}]}


# Applied in order on arrival, each binding seeing the ones before it.
TALLY = {
    "score": _when_graded(
        {"+": [{"var": ["score", 0]}, {"if": [_RIGHT, 1, 0]}]}, "score", 0
    ),
    # above zero: correct answers in a row; below zero: wrong answers in a row
    "streak": _when_graded(
        {
            "if": [
                _RIGHT,
                {"+": [{"max": [_STREAK, 0]}, 1]},
                {"-": [{"min": [_STREAK, 0]}, 1]},
            ]
        },
        "streak",
        0,
    ),
}

# Bound last: the guard counts this list, so the bindings before it must see it unchanged.
HISTORY = {
    "answer_history": _when_graded(
        {"merge": [{"var": ["answer_history", []]}, _RIGHT]}, "answer_history", []
    ),
}

# One step harder after a window of correct answers, one step easier after a window
# of wrong ones.
ADAPT = {
    "difficulty": _when_graded(
        {
            "if": [
                {">=": [_STREAK, _WINDOW]},
                {"if": [{"==": [_LEVEL, "easy"]}, "medium", "hard"]},
                {">=": [{"-": [0, _STREAK]}, _WINDOW]},
                {"if": [{"==": [_LEVEL, "hard"]}, "medium", "easy"]},
                _LEVEL,
            ]
        },
        "difficulty",
        "medium",
    ),
    "difficulty_history": _when_graded(
        {"merge": [{"var": ["difficulty_history", []]}, {"var": "difficulty"}]},
        "difficulty_history",
        [],
    ),
}


def build_definition(path: str) -> dict:
    """The quiz of *path* with its arrival bindings."""
    with open(path, encoding="utf-8") as handle:
        definition = json.load(handle)
    definition["description"] = (
        "An adaptive quiz that adjusts difficulty based on user performance, "
        "counted by set bindings"
    )
    states = definition["states"]
    # A new question: forget the last one so the state writes another, count the
    # answer just graded and adapt the difficulty.
    states["ask_question"]["clear"] = ["current_question", "correct_answer"]
    states["ask_question"]["set"] = {**TALLY, **ADAPT, **HISTORY}
    # A new answer: forget the last grading so this one is extracted, count it.
    states["evaluate_answer"]["clear"] = ["user_answer", "answer_correct"]
    states["evaluate_answer"]["set"] = {
        "questions_asked": {"+": [{"var": ["questions_asked", 0]}, 1]}
    }
    # The end: count the last answer.
    states["quiz_summary"]["set"] = {**TALLY, **HISTORY}
    return definition


def best_streak(history: list) -> int:
    """The longest run of correct answers in *history*."""
    best = run = 0
    for correct in history:
        run = run + 1 if correct else 0
        best = max(best, run)
    return best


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

    fsm = API.from_definition(
        build_definition(fsm_path), model=model, api_key=api_key, temperature=0.7
    )

    # ------------------------------------------------------------------
    # Start the quiz
    # ------------------------------------------------------------------
    initial_context = {
        "score": 0,
        "questions_asked": 0,
        "difficulty": "medium",
        "answer_history": [],  # list of booleans
        "difficulty_history": [],  # tracks difficulty changes
        "streak": 0,  # above zero: correct in a row; below zero: wrong in a row
    }

    print("Adaptive Trivia Quiz")
    print("=" * 50)

    conversation_id, response = fsm.start_conversation(initial_context=initial_context)
    print(f"\nQuiz Master: {response}")

    while not fsm.has_conversation_ended(conversation_id):
        user_input = input("\nYou: ").strip()
        if not user_input or user_input.lower() in ("exit", "quit"):
            break

        response = fsm.converse(user_input, conversation_id)
        print(f"  State: {fsm.get_current_state(conversation_id)}")

        # Show current stats inline
        ctx = fsm.get_data(conversation_id)
        state = fsm.get_current_state(conversation_id)
        if state == "ask_question":
            print(
                f"  [Score: {int(ctx.get('score', 0))}/"
                f"{int(ctx.get('questions_asked', 0))} | "
                f"Difficulty: {ctx.get('difficulty', 'medium')}]"
            )

        print(f"\nQuiz Master: {response}")

    # Final summary
    ctx = fsm.get_data(conversation_id)
    asked = int(ctx.get("questions_asked", 0))
    score = int(ctx.get("score", 0))

    print("\n" + "=" * 50)
    print("FINAL RESULTS")
    print("=" * 50)
    print(f"  Questions answered: {asked}")
    print(f"  Correct answers:   {score}")
    if asked > 0:
        print(f"  Accuracy:          {score / asked * 100:.0f}%")
    print(f"  Difficulty history: {' -> '.join(ctx.get('difficulty_history', []))}")
    print(f"  Best streak:        {best_streak(ctx.get('answer_history', []))}")

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    data = fsm.get_data(conversation_id)
    expected_keys = [
        "player_name",
        "current_question",
        "correct_answer",
        "wants_to_stop",
        "answer_correct",
        "user_answer",
        "player_feedback",
        "score",
        "questions_asked",
        "difficulty",
        "answer_history",
        "difficulty_history",
    ]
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
    print(f"Final state: {fsm.get_current_state(conversation_id)}")

    fsm.end_conversation(conversation_id)


if __name__ == "__main__":
    main()
