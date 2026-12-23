"""
Structured Output Example -- Pydantic-Validated Agent Output
============================================================

Demonstrates the output_schema setting of an Agent to enforce that the agent
produces JSON matching a Pydantic model, parsed automatically
into a model instance with Agent.parsed(result).

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/structured_output/run.py
"""

import os
import sys

from pydantic import BaseModel, Field

from fsm_llm.agents import Agent, ToolRegistry, tool


class MovieRecommendation(BaseModel):
    """Structured output schema for movie recommendations."""

    title: str = Field(description="Movie title")
    year: int = Field(description="Release year")
    genre: str = Field(description="Primary genre")
    reason: str = Field(description="Why this movie is recommended")
    rating: float = Field(description="Expected rating out of 10", ge=0, le=10)


@tool
def search_movies(query: str) -> str:
    """Search for movie information."""
    q = query.lower()
    movies = {
        "sci-fi": '{"title": "Blade Runner 2049", "year": 2017, "genre": "Sci-Fi", "reason": "Stunning visuals and deep themes about humanity", "rating": 8.5}',
        "action": '{"title": "Mad Max: Fury Road", "year": 2015, "genre": "Action", "reason": "Non-stop thrilling action with great world-building", "rating": 8.8}',
        "drama": '{"title": "Parasite", "year": 2019, "genre": "Drama", "reason": "Masterful social commentary with unexpected twists", "rating": 9.0}',
        "comedy": '{"title": "The Grand Budapest Hotel", "year": 2014, "genre": "Comedy", "reason": "Witty humor with beautiful cinematography", "rating": 8.1}',
        "horror": '{"title": "Get Out", "year": 2017, "genre": "Horror", "reason": "Intelligent social horror that redefines the genre", "rating": 8.2}',
    }
    for key, value in movies.items():
        if key in q:
            return value
    return '{"title": "Inception", "year": 2010, "genre": "Sci-Fi", "reason": "Mind-bending thriller with layered storytelling", "rating": 8.7}'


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

    registry = ToolRegistry()
    registry.register(search_movies._tool_definition)

    agent = Agent(
        "react",
        registry,
        model=model,
        max_iterations=6,
        temperature=0.7,
        output_schema=MovieRecommendation,
    )

    print("=" * 60)
    print("Structured Output Agent -- Pydantic Validation")
    print("=" * 60)
    print(f"Model: {model}")
    print(f"Output schema: {MovieRecommendation.__name__}")
    print()

    task = "Recommend a great sci-fi movie. Return your answer as JSON with title, year, genre, reason, and rating fields."

    print(f"Task: {task}")
    print("-" * 40)

    try:
        result = agent.run(task)
        print(f"\nRaw answer: {result.answer}")
        print(f"Tools used: {result.detail['tools_used']}")
        print(f"Iterations: {result.detail['iterations_used']}")

        if agent.parsed(result):
            print("\nStructured output (validated):")
            print(f"  Title:  {agent.parsed(result).title}")
            print(f"  Year:   {agent.parsed(result).year}")
            print(f"  Genre:  {agent.parsed(result).genre}")
            print(f"  Reason: {agent.parsed(result).reason}")
            print(f"  Rating: {agent.parsed(result).rating}")
        else:
            print("\nStructured output: None (validation failed)")
    except Exception as e:
        print(f"Error: {e}")
        return

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "answer_present": result.answer is not None and len(str(result.answer)) > 10,
        "iterations_ok": result.detail["iterations_used"] >= 1,
        "completed": result.success,
        "tools_called": len(result.detail["tools_used"]) > 0,
    }
    extracted = 0
    for key, passed in checks.items():
        status = "EXTRACTED" if passed else "MISSING"
        if passed:
            extracted += 1
        print(f"  {key:25s}: {passed!s:40s} [{status}]")
    print(
        f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
    )


if __name__ == "__main__":
    main()
