"""``fitted_value``, ``_cut_text`` and ``needs_approval`` (plan e2f26d0e step 9.5: D-053, D-054)."""

from __future__ import annotations

import json
from typing import Any

from fsm_llm.engine.kinds.call_records import (
    _cut_text,
    branch_value_limit,
    fitted_value,
    within_return_cap,
)
from fsm_llm.engine.kinds.primitives import needs_approval


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


class TestFittedValue:
    def test_a_value_that_fits_is_returned_whole_and_not_cut(self):
        assert fitted_value({"a": "b"}, 100) == ({"a": "b"}, False)

    def test_one_escape_costs_one_character_not_a_quarter_of_the_share(self):
        limit = branch_value_limit(64)
        text = "x" * 20_000 + "\n" + "y" * 10
        cut, was_cut = fitted_value(text, limit)
        assert was_cut and _size(cut) <= limit
        kept = len(cut) - len(f" [cut: over {limit} characters] ")
        assert kept >= limit - 40  # the old 3/4 loop kept 11,580 of 15,497

    def test_a_dict_with_two_long_fields_keeps_a_head_in_each(self):
        limit = branch_value_limit(3)
        value = {"url": "u", "content": "c" * 300_000, "raw": "r" * 300_000}
        cut, was_cut = fitted_value(value, limit)
        assert was_cut and isinstance(cut, dict) and _size(cut) <= limit
        assert cut["url"] == "u"
        assert cut["content"].startswith("c" * 1000)
        assert cut["raw"].startswith("r" * 1000)

    def test_short_texts_are_not_touched_beside_a_long_one(self):
        value = {"a": "short", "b": "z" * 400_000}
        cut, _ = fitted_value(value, branch_value_limit(3))
        assert cut["a"] == "short" and " [cut: over " in cut["b"]

    def test_a_list_of_short_rows_becomes_text_with_its_head(self):
        value = [f"row {n}" for n in range(60_000)]
        cut, was_cut = fitted_value(value, branch_value_limit(3))
        assert was_cut and isinstance(cut, str)
        assert cut.startswith('["row 0","row 1"') and _size(cut) <= branch_value_limit(
            3
        )

    def test_the_result_always_fits(self, subtests):
        for fill in ["x", "\x01", "中"]:
            with subtests.test(fill=fill):
                for limit in (200, 15_497, 333_205):
                    cut, _ = fitted_value({"k": [fill * 500_000]}, limit)
                    assert _size(cut) <= limit

    def test_cut_text_keeps_the_end(self):
        text = "a" * 50_000 + "\nAnswer: 42"
        assert _cut_text(text, 1000).endswith("Answer: 42")

    def test_within_return_cap(self):
        assert within_return_cap("x" * 999_990)
        assert not within_return_cap("x" * 1_000_000)


class _Primitive:
    requires_approval = False


class _Source:
    """A tool source whose reads are scripted."""

    def __init__(self, *, has: Any = True, flag: Any = False, error: bool = False):
        self._has, self._flag, self._error = has, flag, error

    def __contains__(self, name: str) -> bool:
        if isinstance(self._has, Exception):
            raise self._has
        return bool(self._has)

    def get(self, name: str) -> Any:
        if self._error:
            raise ConnectionError("lazy source is offline")
        tool = _Primitive()
        tool.requires_approval = self._flag
        return tool


class TestNeedsApprovalFailsClosed:
    def test_a_source_whose_get_raises_counts_as_flagged(self):
        assert needs_approval(_Source(error=True), "search", _Primitive()) is True

    def test_a_source_whose_contains_raises_counts_as_flagged(self):
        source = _Source(has=ConnectionError("offline"))
        assert needs_approval(source, "search", _Primitive()) is True

    def test_a_name_the_source_does_not_hold_is_not_flagged(self):
        assert needs_approval(_Source(has=False), "search", _Primitive()) is False

    def test_a_flag_on_the_source_or_the_primitive_is_flagged(self):
        assert needs_approval(_Source(flag=True), "search", _Primitive()) is True
        primitive = _Primitive()
        primitive.requires_approval = True
        assert needs_approval(_Source(), "search", primitive) is True

    def test_nothing_flagged_is_not_flagged(self):
        assert needs_approval(_Source(), "search", _Primitive()) is False
