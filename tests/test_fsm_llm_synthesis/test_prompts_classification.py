"""
Tests for the classification rule of the compile prompt (plan 51fde95b D-027,
part 4a, D-030): ``policy.allow_classification`` decides whether the prompt
names ``classification_extractions``; G5 reads nothing of it.
"""

from fsm_llm.core.verify.executable_model import MODEL_SETTING_KEYS
from fsm_llm.synthesis import SynthesisPolicy
from fsm_llm.synthesis.policy import _CLASSIFICATION_KEYS
from fsm_llm.synthesis.prompts import (
    CLASSIFICATION_RULE,
)

OFF, ON = SynthesisPolicy(), SynthesisPolicy(allow_classification=True)


def _routing_fsm() -> dict:
    """The shape the rule describes: classify, then route on the intent name."""
    ask = {
        "id": "ask",
        "description": "ask",
        "conversation": {
            "purpose": "ask",
            "response_instructions": "Ask what the user wants.",
            "classification_extractions": [
                {
                    "field_name": "intent",
                    "intents": [
                        {"name": "buy", "description": "wants to buy"},
                        {"name": "browse", "description": "is looking"},
                    ],
                    "fallback_intent": "browse",
                    "confidence_threshold": 0.6,
                }
            ],
        },
        "transitions": [
            {
                "target_state": "done",
                "description": "an intent is known",
                "priority": 1,
                "conditions": [
                    {
                        "description": "an intent is known",
                        "requires_context_keys": ["intent"],
                        "logic": {"in": [{"var": "intent"}, ["buy", "browse"]]},
                    }
                ],
            }
        ],
    }
    done = {
        "id": "done",
        "description": "d",
    }
    return {
        "name": "Route",
        "description": "route",
        "initial_state": "ask",
        "states": {"ask": ask, "done": done},
    }


class TestThePromptRule:
    def test_the_rule_names_keys_g5_accepts_and_refuses_the_model_settings(self):
        keys = {"field_name", "intents", "fallback_intent", "confidence_threshold"}
        assert keys <= _CLASSIFICATION_KEYS
        assert all(k in CLASSIFICATION_RULE for k in keys)
        assert MODEL_SETTING_KEYS == {"model", "prompt_config"}
        assert "Never set model or prompt_config" in CLASSIFICATION_RULE
