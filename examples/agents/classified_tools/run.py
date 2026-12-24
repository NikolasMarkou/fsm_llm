"""
Method 2: Classification for Tool Selection
=============================================

Uses ``ToolRegistry.to_classification_schema()`` to build a
``Classifier`` from the tool schema. The classifier pre-selects
the best tool before the agent runs, passing the classification
result as initial context to improve tool selection accuracy.

Run:
    export OPENAI_API_KEY=your-key-here
    python examples/agents/classified_tools/run.py

    # Or with Ollama:
    export LLM_MODEL=ollama_chat/qwen3.5:9b
    python examples/agents/classified_tools/run.py
"""

import os
import sys

from fsm_llm import (
    ClassificationSchema,
    Classifier,
    IntentDefinition,
)
from fsm_llm.agents import Agent, ToolRegistry
from fsm_llm.reasoning.calculator import evaluate_expression

# ──────────────────────────────────────────────
# Tool Definitions
# ──────────────────────────────────────────────


def search(params: dict) -> str:
    """Search the web for information about a topic."""
    query = params.get("query", "")
    q = query.lower()

    results = {
        "population": "France: ~68.4 million. Germany: ~84.4 million. Japan: ~125 million.",
        "capital": "France: Paris. Germany: Berlin. Japan: Tokyo.",
        "weather": "Current weather conditions vary by location. Check local forecasts.",
    }

    for key, value in results.items():
        if key in q:
            return value
    return f"No results for '{query}'."


def calculate(params: dict) -> str:
    """Evaluate a mathematical expression safely using AST parsing."""
    expression = params.get("expression", "")
    if not expression or not expression.strip():
        return "Error: Empty expression"

    try:
        result = evaluate_expression(expression)
        return f"{expression} = {result}"
    except ValueError as e:
        return f"Error: {e}"


def translate(params: dict) -> str:
    """Translate text between languages (simulated)."""
    text = params.get("text", "")
    target = params.get("target_language", "Spanish")
    translations = {
        "hello": {"spanish": "hola", "french": "bonjour", "german": "hallo"},
        "goodbye": {
            "spanish": "adios",
            "french": "au revoir",
            "german": "auf wiedersehen",
        },
        "thank you": {"spanish": "gracias", "french": "merci", "german": "danke"},
    }

    for key, langs in translations.items():
        if key in text.lower():
            translated = langs.get(target.lower(), text)
            return f"'{text}' in {target}: '{translated}'"
    return f"Translation of '{text}' to {target}: [simulated translation]"


def summarize(params: dict) -> str:
    """Summarize a block of text."""
    text = params.get("text", "")
    if len(text) < 50:
        return f"Summary: {text}"
    return f"Summary: {text[:100]}... (key points extracted)"


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────


def main() -> None:
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )

    # Build tool registry
    registry = ToolRegistry()
    registry.register_function(
        search,
        name="search",
        description="Search the web for factual information",
        parameter_schema={
            "properties": {"query": {"type": "string", "description": "Search query"}}
        },
    )
    registry.register_function(
        calculate,
        name="calculate",
        description="Evaluate a mathematical expression (arithmetic, percentages)",
        parameter_schema={
            "properties": {
                "expression": {"type": "string", "description": "Math expression"}
            }
        },
    )
    registry.register_function(
        translate,
        name="translate",
        description="Translate text from English to another language",
        parameter_schema={
            "properties": {
                "text": {"type": "string", "description": "Text to translate"},
                "target_language": {"type": "string", "description": "Target language"},
            }
        },
    )
    registry.register_function(
        summarize,
        name="summarize",
        description="Summarize a block of text into key points",
        parameter_schema={
            "properties": {
                "text": {"type": "string", "description": "Text to summarize"}
            }
        },
    )

    # Build classifier from tool registry schema
    schema_dict = registry.to_classification_schema()
    schema = ClassificationSchema(
        intents=[IntentDefinition(**i) for i in schema_dict["intents"]],
        fallback_intent=schema_dict["fallback_intent"],
        confidence_threshold=schema_dict["confidence_threshold"],
    )
    classifier = Classifier(schema, model=model)

    print("=" * 60)
    print("Method 2: Classification for Tool Selection")
    print("=" * 60)
    print(f"Model: {model}")
    print(f"Tools: {', '.join(registry.tool_names)}")
    print("Type a question or 'quit' to exit.\n")

    last_result = None
    tasks_completed = 0

    while True:
        task = input("Task: ").strip()
        if task.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not task:
            continue

        print("\nClassifying task...")

        # Classify first to suggest the best tool
        try:
            classification = classifier.classify(task)
            print(
                f"  Suggested tool: {classification.intent} "
                f"(confidence: {classification.confidence:.2f})"
            )
            print(f"  Reasoning: {classification.reasoning}")

            # Pass classification as initial context hint
            initial_context = {
                "suggested_tool": classification.intent,
                "tool_confidence": classification.confidence,
                "classification_reasoning": classification.reasoning,
            }
        except Exception as e:
            print(f"  Classification failed: {e}, running without hint")
            initial_context = {}

        print(f"\nAgent working on: {task}")
        print("-" * 40)

        try:
            agent = Agent(
                "react", registry, model=model, max_iterations=5, temperature=0.7
            )
            result = agent.run(task, initial_context=initial_context)
            print(f"\nAnswer: {result.answer}")
            print(f"Tools used: {result.detail['tools_used']}")
            print(f"Iterations: {result.detail['iterations_used']}")
            last_result = result
            tasks_completed += 1
        except Exception as e:
            print(f"Error: {e}")
        print()

    print("\n" + "=" * 60)
    print("VERIFICATION")
    print("=" * 60)
    checks = {
        "answer_present": last_result is not None and len(str(last_result.answer)) > 10,
        "iterations_ok": last_result is not None
        and last_result.detail["iterations_used"] >= 1,
        "tools_called": last_result is not None
        and len(last_result.detail["tools_used"]) > 0,
        "completed": tasks_completed >= 1,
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
