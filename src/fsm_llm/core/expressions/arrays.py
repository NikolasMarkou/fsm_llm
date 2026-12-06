"""The eager constructors ``merge`` (array) and ``obj`` (object) and the array helpers of
the lambda operators."""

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


def obj(*args: Any) -> dict[str, Any]:
    """Implement ``obj``: build an object from alternating key and value arguments.

    ``{"obj": ["k1", expr1, "k2", expr2]}``. The evaluator has already evaluated every
    argument, so a key may be computed; a value may be any JSON. ``{"obj": []}`` is the
    empty object (a literal ``{}`` is not valid logic). Pure: no clock, no effect.

    Failure mode: ``TransitionEvaluationError`` for an odd number of arguments, a key
    that is not a non-empty string, a duplicate key (never "last wins"), or more than
    ``MAX_JSONLOGIC_RESULT_ITEMS`` pairs (checked before anything is built). The
    messages name the operator and the position, never an operand (a key or a value may
    be extracted user text).

    >>> obj("a", 1, "b", [2])
    {'a': 1, 'b': [2]}
    """
    if len(args) % 2:
        raise TransitionEvaluationError(
            "JsonLogic 'obj' takes alternating key and value arguments "
            f"(got an odd count, {len(args)})"
        )
    check_result_items(len(args) // 2, "obj")
    built: dict[str, Any] = {}
    for position in range(0, len(args), 2):
        key = args[position]
        if not isinstance(key, str) or not key:
            raise TransitionEvaluationError(
                f"JsonLogic 'obj' key at argument {position} is not a non-empty string"
            )
        if key in built:
            raise TransitionEvaluationError(
                f"JsonLogic 'obj' has a duplicate key at argument {position}"
            )
        built[key] = args[position + 1]
    return built
