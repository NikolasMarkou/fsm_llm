"""``fitted_value``, ``_cut_text`` and ``needs_approval`` (plan e2f26d0e step 9.5: D-053, D-054)."""

from __future__ import annotations

import json
from typing import Any

from fsm_llm.engine.kinds.call_records import (
    branch_value_limit,
    fitted_value,
)
from fsm_llm.engine.kinds.primitives import needs_approval


def _size(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


class TestFittedValue:
    def test_one_escape_costs_one_character_not_a_quarter_of_the_share(self):
        limit = branch_value_limit(64)
        text = "x" * 20_000 + "\n" + "y" * 10
        cut, was_cut = fitted_value(text, limit)
        assert was_cut and _size(cut) <= limit
        kept = len(cut) - len(f" [cut: over {limit} characters] ")
        assert kept >= limit - 40  # the old 3/4 loop kept 11,580 of 15,497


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
