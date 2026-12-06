"""The eager array operator ``merge`` and the array helpers of the lambda operators."""

from __future__ import annotations

from typing import Any

from fsm_llm.constants import MAX_JSONLOGIC_RESULT_ITEMS
from fsm_llm.core.definitions import TransitionEvaluationError


def is_array(value: Any) -> bool:
    """True for a JSON array (list or tuple). A string and a dict are not arrays."""
    return isinstance(value, list | tuple)


def check_result_items(count: int, operator: str) -> None:
    """Raise ``TransitionEvaluationError`` when ``count`` items exceed
    ``MAX_JSONLOGIC_RESULT_ITEMS``.

    Contract: ``count`` is the length of the array ``operator`` is about to
    return (or has built so far); the error names the operator and the cap only.
    """
    if count > MAX_JSONLOGIC_RESULT_ITEMS:
        raise TransitionEvaluationError(
            f"JsonLogic '{operator}' result exceeds {MAX_JSONLOGIC_RESULT_ITEMS} items"
        )


def merge(*args: Any) -> list[Any]:
    """Implement ``merge``: flatten its arguments one level into one list.

    An array argument contributes its elements, any other argument (a string, a
    number, ``None``, a dict) is one element, as in json-logic-js. The result is
    capped at ``MAX_JSONLOGIC_RESULT_ITEMS``; past it the call raises
    ``TransitionEvaluationError`` before the elements are copied.

    >>> merge([1, 2], 3, [[4]])
    [1, 2, 3, [4]]
    """
    merged: list[Any] = []
    for arg in args:
        if is_array(arg):
            check_result_items(len(merged) + len(arg), "merge")
            merged.extend(arg)
        else:
            check_result_items(len(merged) + 1, "merge")
            merged.append(arg)
    return merged
