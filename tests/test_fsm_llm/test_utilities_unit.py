"""
Unit tests for the helpers of the old fsm_llm.utilities module, split at step 72 into
fsm_llm.llm.json_extraction, fsm_llm.llm.text, fsm_llm.core.coerce, fsm_llm.core.loaders and
fsm_llm.context.filtering.

Tests cover:
- extract_json_from_text: multiple extraction strategies
- load_fsm_from_file: file loading and validation
- load_fsm_definition: path vs ID dispatch
- truncate_text: truncation logic
"""

from __future__ import annotations

import pytest

from fsm_llm.core.loaders import load_fsm_definition, load_fsm_from_file
from fsm_llm.llm.json_extraction import extract_json_from_text
from tests.conftest import cpu_timer

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _minimal_fsm_dict():
    """Return the smallest valid FSM definition dict."""
    return {
        "name": "mini",
        "description": "Minimal FSM",
        "version": "4.1",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "Start state",
                "conversation": {
                    "purpose": "Begin",
                },
                "transitions": [
                    {
                        "target_state": "end",
                        "description": "Go to end",
                    }
                ],
            },
            "end": {
                "id": "end",
                "description": "End state",
                "conversation": {
                    "purpose": "Finish",
                },
                "transitions": [],
            },
        },
    }


# ==================================================================
# extract_json_from_text
# ==================================================================


class TestExtractJsonFromText:
    def test_json_in_markdown_code_block(self):
        text = 'Here is the data:\n```json\n{"answer": 42}\n```\nDone.'
        result = extract_json_from_text(text)
        assert result == {"answer": 42}

    def test_json_in_plain_code_block(self):
        text = 'Result:\n```\n{"x": 1}\n```'
        result = extract_json_from_text(text)
        assert result == {"x": 1}

    def test_completely_invalid_text(self):
        result = extract_json_from_text("no json here at all")
        assert result is None

    def test_empty_string(self):
        result = extract_json_from_text("")
        assert result is None

    def test_none_input(self):
        result = extract_json_from_text(None)
        assert result is None

    # --------------------------------------------------------------
    # Strategy 3 (balanced-brace scan): complexity + tie-break pinning.
    # The complexity fix must NOT move the FIRST-wins tie-break (D-023).
    # --------------------------------------------------------------

    def test_unbalanced_braces_do_not_scale_quadratically(self, timing_factor):
        """20k bare `{` must not stall the caller (was 18.2s, O(n^2))."""
        with cpu_timer() as timer:
            result = extract_json_from_text("{" * 20_000)
        elapsed = timer.elapsed
        assert result is None
        assert elapsed < 0.5 * timing_factor, (
            f"took {elapsed:.2f}s: Strategy 3 regressed to O(n^2)"
        )

    def test_invalid_span_is_skipped_and_next_valid_span_wins(self):
        """`skip_until` behavior: a complete-but-invalid span yields to the next."""
        text = '{"a": bad, "nested": {"x": 1}} then {"b": 2}'
        assert extract_json_from_text(text) == {"b": 2}

    # --------------------------------------------------------------
    # Strategy 4 (regex key-value fallback): intent/confidence capture.
    # The `meaningful_keys` gate lists intent+confidence, but Strategy 4
    # never CAPTURED them (finding G4). Recover them from garbled text
    # when strategies 1-3 cannot parse a balanced top-level object.
    # --------------------------------------------------------------

    def test_strategy4_lone_stray_confidence_returns_none(self):
        """CF5: a LONE stray `"confidence"` (no primary/classification key) must
        NOT flip a previously-None result to a dict.

        G4 loosened the SHARED parser so garbled free text mentioning only a
        confidence key produced `{'confidence': N}`, which a lenient
        all-optional structured-output schema in a non-classification caller
        would then build a partial model from. The pre-G4 None contract is
        restored for the lone-auxiliary case.
        """
        text = 'I am fairly sure — "confidence": 0.8 — but the object never closes {'
        assert extract_json_from_text(text) is None

    def test_strategy4_lone_stray_intent_returns_none(self):
        """CF5: a LONE stray `"intent"` (no primary/confidence key) returns None."""
        text = 'the label here is "intent": "buy" but nothing else parses {'
        assert extract_json_from_text(text) is None


class TestExtractJsonFenceSpanSkip:
    """RB-10 (D-029): a fenced non-object is blanked, not truncated to.

    The brace scan and the regex fallback must read the SAME string, with the
    fence span skipped in place so an object BEFORE the fence is still found.
    """

    def test_a_hundred_thousand_open_brackets_do_not_raise(self):
        assert extract_json_from_text("[" * 100000) is None


# ==================================================================
# load_fsm_from_file
# ==================================================================


class TestLoadFsmFromFile:
    def test_missing_file(self):
        with pytest.raises(FileNotFoundError):
            load_fsm_from_file("/nonexistent/path/fsm.json")

    def test_invalid_json(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("not valid json {{{", encoding="utf-8")

        with pytest.raises(ValueError, match="Invalid JSON"):
            load_fsm_from_file(str(path))


# ==================================================================
# load_fsm_definition
# ==================================================================


class TestLoadFsmDefinition:
    def test_unknown_id_raises(self):
        with pytest.raises(ValueError, match="Unknown FSM ID"):
            load_fsm_definition("some_nonexistent_id")


# ==================================================================
# redacting_json_default (shared json.dumps default= hook)
# ==================================================================


class TestRedactingJsonDefault:
    """The one `default=` hook for every writer that emits context values out
    of the process: disk, LLM prompt, dashboard websocket.
    """


class TestExtractJsonFencedNonDictAndDepth:
    def test_deep_array_does_not_raise(self):
        from fsm_llm.llm.json_extraction import extract_json_from_text

        # RA-06: json.loads raises RecursionError on deeply nested input
        assert extract_json_from_text("[" * 100000) is None

    def test_deep_dict_does_not_raise(self):
        from fsm_llm.llm.json_extraction import extract_json_from_text

        deep = '{"a":' * 100000 + "1" + "}" * 100000
        result = extract_json_from_text(deep)
        assert result is None or isinstance(result, dict)

    def test_deep_fenced_body_does_not_raise(self):
        from fsm_llm.llm.json_extraction import extract_json_from_text

        deep = "```json\n" + "[" * 100000 + "\n```"
        assert extract_json_from_text(deep) is None
