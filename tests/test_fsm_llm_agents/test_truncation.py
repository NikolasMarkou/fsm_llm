"""Tests for smart_truncate — structure-aware text truncation."""

import json

from fsm_llm.tools import smart_truncate


class TestSmartTruncateBasics:
    """Basic behavior: under limit, at limit, empty."""

    def test_under_limit_unchanged(self):
        text = "short text"
        assert smart_truncate(text, 100) == text

    def test_at_limit_unchanged(self):
        text = "x" * 2000
        assert smart_truncate(text, 2000) == text

    def test_empty_string(self):
        assert smart_truncate("", 100) == ""

    def test_over_limit_truncated(self):
        text = "x" * 3000
        result = smart_truncate(text, 2000)
        assert len(result) <= 2100  # allow marker overhead
        assert "truncated" in result


class TestSmartTruncateHeadTail:
    """Head+tail preservation."""

    def test_error_at_end_preserved(self):
        trace = "  at module.function(file.py:10)\n" * 100
        text = trace + "RuntimeError: connection refused"
        result = smart_truncate(text, 2000)
        assert "RuntimeError: connection refused" in result


class TestSmartTruncateLineAwareness:
    """Line-boundary truncation."""


class TestSmartTruncateJSON:
    """JSON-like content handling."""

    def test_json_tail_has_closing_brace(self):
        data = {f"key_{i}": f"value_{i}" * 20 for i in range(50)}
        text = json.dumps(data, indent=2)
        result = smart_truncate(text, 2000)
        # Tail should include the closing brace
        assert result.rstrip().endswith("}")


class TestSmartTruncateNumberedList:
    """Numbered/bulleted list handling."""


class TestSmartTruncateDefaultLimit:
    """Default MAX_OBSERVATION_LENGTH behavior."""

    def test_default_limit_is_2000(self):
        text = "x\n" * 2000
        result = smart_truncate(text)
        assert len(result) <= 2100
