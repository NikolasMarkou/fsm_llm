from __future__ import annotations

"""Unit tests for fsm_llm.llm.ollama: Ollama-specific helpers."""

import json
from unittest.mock import patch

from fsm_llm.llm.ollama import (
    FIELD_EXTRACTION_JSON_SCHEMA,
    build_ollama_response_format,
    is_ollama_model,
)
from tests.test_fsm_llm.support import _fake_response

# ------------------------------------------------------------------
# is_ollama_model
# ------------------------------------------------------------------


class TestIsOllamaModel:
    def test_non_ollama_models_rejected(self, subtests):
        for model in [
            "gpt-4o",
            "gpt-4o-mini",
            "claude-3-opus",
            "anthropic/claude-3-sonnet",
            "together_ai/llama-3",
        ]:
            with subtests.test(model=model):
                assert is_ollama_model(model) is False


# ------------------------------------------------------------------
# apply_ollama_params
# ------------------------------------------------------------------


# ------------------------------------------------------------------
# build_ollama_response_format
# ------------------------------------------------------------------


class TestBuildOllamaResponseFormat:
    def test_transition_decision_has_no_schema(self):
        """The transition schema was removed (step 9.2): a transition_decision
        call type gets the documented unknown-call-type fallback, ``None``.
        """
        assert build_ollama_response_format("transition_decision") is None

    def test_response_generation_returns_none(self):
        assert build_ollama_response_format("response_generation") is None

    def test_unknown_call_type_returns_none(self):
        assert build_ollama_response_format("unknown") is None


class TestFieldExtractionValueTypes:
    """LV-01: the `value` TYPE (not a description) steers the model."""

    @staticmethod
    def _value_type(field_type):
        fmt = build_ollama_response_format("field_extraction", field_type)
        assert fmt is not None
        return fmt["json_schema"]["schema"]["properties"]["value"]["type"]

    def test_every_type_allows_null(self):
        for ft in (None, "any", "str", "int", "float", "bool", "list", "dict"):
            assert "null" in self._value_type(ft)

    def test_unknown_field_type_falls_back_to_default_union(self):
        assert self._value_type("weird") == self._value_type(None)

    def test_default_has_no_empty_value_schema(self):
        assert FIELD_EXTRACTION_JSON_SCHEMA["properties"]["value"] != {}


# ------------------------------------------------------------------
# JSON Schema constants
# ------------------------------------------------------------------


def _memo_fsm(retries: int) -> dict:
    """One state, three required keys (all per-field), transition reads ``k1``."""
    return {
        "name": "F",
        "description": "d",
        "version": "4.1",
        "initial_state": "a",
        "persona": "p",
        "states": {
            "a": {
                "id": "a",
                "description": "d",
                "conversation": {
                    "purpose": "p",
                    "required_context_keys": ["k1", "k2", "k3"],
                    "extraction_retries": retries,
                    "response_instructions": "Reply.",
                },
                "transitions": [
                    {
                        "target_state": "b",
                        "description": "x",
                        "priority": 1,
                        "conditions": [
                            {
                                "description": "n",
                                "requires_context_keys": ["k1"],
                                "logic": {"has_context": "k1"},
                            }
                        ],
                    }
                ],
            },
            "b": {
                "id": "b",
                "description": "d",
                "conversation": {
                    "purpose": "p",
                    "response_instructions": "r",
                },
                "transitions": [],
            },
        },
    }


def _field_calls(model: str, retries: int, succeed: str | None = None):
    """(calls, unique prompts) of per-field provider calls for one turn."""
    prompts: list[str] = []

    def comp(**kw):
        system = kw["messages"][0]["content"]
        if kw.get("response_format") is not None and "Extract the field" in system:
            prompts.append(system)
            if succeed and f"'{succeed}'" in system:
                return _fake_response(
                    json.dumps({"field_name": succeed, "value": "v", "confidence": 0.9})
                )
            return _fake_response(
                json.dumps({"field_name": "x", "value": None, "confidence": 0.0})
            )
        return _fake_response(json.dumps({"message": "ok", "reasoning": ""}))

    with (
        patch("fsm_llm.llm.providers.litellm.completion", side_effect=comp),
        patch(
            "fsm_llm.llm.providers.litellm.get_supported_openai_params",
            return_value=["response_format"],
        ),
    ):
        from fsm_llm import API

        api = API.from_definition(_memo_fsm(retries), model=model, api_key="x")
        cid, _ = api.start_conversation()
        api.converse("hello", cid)
    return len(prompts), len(set(prompts))


class TestOllamaNullExtractionMemo:
    def test_three_null_keys_cost_one_call_each_on_ollama(self):
        # RED on HEAD: 12 calls (1 + 3 retries) for 3 unique prompts
        assert _field_calls("ollama_chat/qwen3.5:9b", 3) == (3, 3)

    def test_the_default_single_retry_no_longer_doubles_a_null_field(self):
        assert _field_calls("ollama_chat/qwen3.5:9b", 1) == (3, 3)

    def test_one_success_seeds_the_retry_so_the_null_prompts_hit_the_memo(self):
        # first pass 3 calls (k1 succeeds, k2 and k3 are null and their prompts
        # carry k1). The retry is seeded with the same-turn k1 (plan 0bcc06f1
        # step 15), so the retry prompts of k2 and k3 equal the first ones and
        # every retry hits the D-035 memo: 3 calls, 3 unique prompts. Before the
        # seed the retry prompt lost k1 and cost 2 more calls (5, 5).
        assert _field_calls("ollama_chat/qwen3.5:9b", 3, succeed="k1") == (3, 3)

    def test_a_non_ollama_provider_keeps_every_retry_as_a_resample(self):
        assert _field_calls("gpt-4o", 3) == (12, 3)
        # 3 first-pass calls + 3 retry rounds of the 2 null fields; the seeded
        # retry prompts repeat the first ones, so 3 unique prompts (was 5)
        assert _field_calls("gpt-4o", 3, succeed="k1") == (9, 3)
