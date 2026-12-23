"""
Product Recommendation System using FSM-LLM

This script implements a tech product recommendation system that helps users
find the right smartphone or laptop based on their preferences and budget.
"""

import json
import os
import sys

from fsm_llm import API


def main():
    # Get model and API key from environment
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit(
            "LLM_MODEL is not set: export it (for example ollama_chat/<your-model>), "
            "or run `python scripts/eval_examples.py`, which passes it."
        )
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key and "ollama" not in model.lower():
        print("Please set your OPENAI_API_KEY environment variable")
        print("Example: export OPENAI_API_KEY=your-api-key-here")
        print("Or use Ollama: export LLM_MODEL=ollama_chat/<your-model>")
        return

    # Load the FSM definition from the JSON file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    fsm_path = os.path.join(current_dir, "fsm.json")

    try:
        # Create the FSM-LLM instance using the simplified API
        fsm = API.from_file(
            path=fsm_path,
            model=model,
            api_key=api_key,
            temperature=0.7,  # Balanced temperature for recommendations
        )

        # Store user preferences for summary
        user_preferences = {}

        print("\nTECH PRODUCT RECOMMENDATION SYSTEM")
        print("=" * 60)

        # Start a new conversation with an empty message
        # This will trigger the initial welcome message
        conversation_id, response = fsm.start_conversation()
        print(f"Advisor: {response}")

        # Main conversation loop
        while not fsm.has_conversation_ended(conversation_id):
            # Get user input
            user_input = input("\nYou: ")

            # Check for manual exit command
            if user_input.lower() in ["exit", "quit", "stop"]:
                print("Exiting conversation.")
                break

            # Process the user input
            try:
                response = fsm.converse(user_input, conversation_id)
                print(f"  State: {fsm.get_current_state(conversation_id)}")
                print(f"\nAdvisor: {response}")

                # Track user preferences for summary
                context = fsm.get_data(conversation_id)
                current_state = fsm.get_current_state(conversation_id)

                # Save key preferences
                if "device_type" in context and "device_type" not in user_preferences:
                    user_preferences["device_type"] = context["device_type"]
                if "budget" in context and "budget" not in user_preferences:
                    user_preferences["budget"] = context["budget"]

                # Track current state for the recommendation
                if (
                    current_state.startswith("recommend_")
                    and "recommendation_state" not in user_preferences
                ):
                    user_preferences["recommendation_state"] = current_state

                # Check if we've reached the end state
                if fsm.has_conversation_ended(conversation_id):
                    print("\n" + "=" * 60)
                    print("RECOMMENDATION COMPLETE")

                    # Display summary of preferences and recommendation
                    print("\nYour Technology Preferences:")

                    device = user_preferences.get("device_type")
                    if device:
                        print(f"• Device Type: {str(device).capitalize()}")

                    budget = user_preferences.get("budget")
                    if budget:
                        print(f"• Budget Range: {str(budget).capitalize()}")

                    print("\nThank you for using our Product Recommendation System!")

            except Exception as e:
                print(f"Error: {e!s}")

        # ----------------------------------------------------------
        # Verification
        # ----------------------------------------------------------
        print("\n" + "=" * 60)
        print("VERIFICATION")
        print("=" * 60)
        data = fsm.get_data(conversation_id)
        expected_keys = [
            "device_type",
            "budget",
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

        # Clean up
        fsm.end_conversation(conversation_id)

    except FileNotFoundError:
        print(f"Error: Could not find FSM definition at {fsm_path}")
        print(
            "Make sure to create fsm.json with the Product Recommendation System definition"
        )
    except json.JSONDecodeError:
        print("Error: The FSM definition file contains invalid JSON")
    except Exception as e:
        print(f"Error: {e!s}")


if __name__ == "__main__":
    main()
