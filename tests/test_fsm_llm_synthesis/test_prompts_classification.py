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


class TestThePromptRule:
    def test_the_rule_names_keys_g5_accepts_and_refuses_the_model_settings(self):
        keys = {"field_name", "intents", "fallback_intent", "confidence_threshold"}
        assert keys <= _CLASSIFICATION_KEYS
        assert all(k in CLASSIFICATION_RULE for k in keys)
        assert MODEL_SETTING_KEYS == {"model", "prompt_config"}
        assert "Never set model or prompt_config" in CLASSIFICATION_RULE
