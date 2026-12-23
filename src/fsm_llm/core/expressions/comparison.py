"""Equality and ordering operators: ``==``, ``===``, ``<``, ``<=``, ``>``, ``>=``."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any


def soft_equals(a: Any, b: Any) -> bool:
    """The ``==`` operator: loose equality. The first rule that matches wins.

    1. Either value is a ``bool``: against ``None`` it is identity; against a ``str`` both
       are rendered with ``str()`` and compared lowercased (``True == "true"`` is True,
       ``True == "1"`` is False); otherwise both go through ``bool()`` (``True == 1``).
    2. Both are ``str``: case-insensitive (model casing varies; ``===`` is exact).
    3. Exactly one is a ``str``: False when the other is ``None`` (an unset variable never
       equals the string ``"None"``), else ``str(a) == str(b)`` or numeric equality.
    4. Otherwise Python equality or numeric equality (``1.0 == "1"``).

    A ``bool`` and two strings are never numerically coerced: ``"01" == "1"`` is False,
    because zip codes and account numbers are strings whose leading zeros matter.
    """
    if isinstance(a, bool) or isinstance(b, bool):
        if a is None or b is None:
            return a is b
        # A bool against a string: compared as lowercase text (JSON booleans are lowercase).
        if isinstance(a, str) or isinstance(b, str):
            return str(a).lower() == str(b).lower()
        return bool(a) == bool(b)

    # Two strings compare case-insensitively on purpose (model casing varies).
    # Numerically equal operands are equal (`1.0 == "1"`), but never above the bool branch, never for two strings (`"01" != "1"`), never for None.
    if isinstance(a, str) and isinstance(b, str):
        return a.lower() == b.lower()
    if isinstance(a, str) or isinstance(b, str):
        # Keep this guard: without it a missing variable (None) compares equal to the string "None"; `None == None` stays True below.
        if a is None or b is None:
            return False
        return str(a) == str(b) or _numeric_equal(a, b)

    return bool(a == b) or _numeric_equal(a, b)


def hard_equals(a: Any, b: Any) -> bool:
    """The ``===`` operator: True only for the same type and an equal value."""
    if type(a) is not type(b):
        return False

    return bool(a == b)


def less(a: Any, b: Any, *args: Any) -> bool:
    """The ``<`` operator, chained: ``less(a, b, c)`` is ``a < b < c``.

    A pair is compared as numbers when every string side is a plain number after
    ``strip()`` (``_PLAIN_NUMBER_RE``: not "inf", "1_000" or non-ASCII digits), so
    ``less("10", "2")`` is False; otherwise natively (``less("abc", "def")`` is True).
    Never raises: operands that cannot be ordered give False.
    """
    # A loop with an early exit, never a recursion (a long chain would raise RecursionError); the coerced right side carries to the next pair.
    previous, current = a, b
    for position in range(len(args) + 1):
        previous, current = _coerce_for_order(previous, current)
        try:
            ordered = previous < current
        except TypeError:
            return False
        if not ordered:
            return False
        if position < len(args):
            previous, current = current, args[position]
    return True


def _coerce_for_order(a: Any, b: Any) -> tuple[Any, Any]:
    """The numeric coercion of one ordered pair, shared by every chain operator.

    Returns the pair as floats (or the exact ``int`` past float range, ``as_float``) when
    each string side is a plain number after ``strip()``, else unchanged. Never raises.
    """
    # Never bare `float()` on a string side: it accepts "inf", "1_000" and non-ASCII
    # digits that `==` refuses. Padding is trimmed, so " 25" still orders.
    if all(
        not isinstance(side, str) or _PLAIN_NUMBER_RE.fullmatch(side.strip())
        for side in (a, b)
    ):
        try:
            return as_float(a), as_float(b)
        except (TypeError, ValueError):
            pass  # Fall back to native comparison
    return a, b


def _holds_pairwise(
    pair: Callable[[Any, Any], bool], a: Any, b: Any, args: tuple[Any, ...]
) -> bool:
    """True when ``pair`` holds for every adjacent pair of ``a, b, *args``.

    ``pair`` must never raise. The walk stops at the first pair that fails.
    """
    # A loop with an early exit, as in `less`; never a recursive call per pair.
    if not pair(a, b):
        return False
    previous = b
    for current in args:
        if not pair(previous, current):
            return False
        previous = current
    return True


def _numeric_equal(a: Any, b: Any) -> bool:
    """True when both sides are numbers and equal (``1`` and ``"1.0"``). Never raises.

    ``soft_equals`` calls it only for its rules 3 and 4; ``<=`` and ``>=`` call it for any
    pair, so they accept ``"01" <= "1"`` and ``True <= "1"``, which ``==`` rejects.
    """
    # A string operand must be a plain decimal or scientific literal; never bare `float()` (it accepts "1_000", " 1 ", "inf" and "nan").
    for side in (a, b):
        if isinstance(side, str) and not _PLAIN_NUMBER_RE.fullmatch(side):
            return False
    try:
        return bool(as_float(a) == as_float(b))
    except (TypeError, ValueError):
        return False


def as_float(value: Any) -> Any:
    """``float(value)``, or the same ``int`` when it is past float range.

    Python compares an ``int`` with a ``float`` exactly, so the callers stay correct. A
    ``TypeError`` or ``ValueError`` of ``float()`` is the caller's to catch.
    """
    try:
        return float(value)
    except OverflowError:
        return value


# JSON-style number text only: optional sign, digits with an optional
# fraction (or a leading-dot fraction), optional exponent. No `_`, no
# surrounding whitespace, no inf/nan, no hex. Used with `fullmatch`.
# `re.ASCII`: `\d` must not match Unicode digits.
_PLAIN_NUMBER_RE = re.compile(
    r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", re.ASCII
)


def _number(value: Any) -> float:
    """The one operand coercion of the arithmetic operators.

    A ``str`` must be a plain number after ``strip()`` (``_PLAIN_NUMBER_RE``), else
    ``ValueError`` whose text names no value. Every other type goes through ``float()``,
    so ``None`` and containers raise ``TypeError``. ``evaluate_logic`` reads either
    error as UNDEFINED.
    """
    # One numeric-string rule for every operand: never bare `float()`, never the offending value in the error text, never `core/coerce.py`.
    if isinstance(value, str):
        text = value.strip()
        if not _PLAIN_NUMBER_RE.fullmatch(text):
            raise ValueError("operand is not a plain number")
        return float(text)
    return float(value)


def less_or_equal(a: Any, b: Any, *args: Any) -> bool:
    """The ``<=`` operator, chained: a pair holds by ``<``, ``==`` or numeric equality.

    So ``1 <= "1.0"`` is True. The coercion is that of ``less``.
    """
    return _holds_pairwise(_less_or_equal_pair, a, b, args)


def _less_or_equal_pair(a: Any, b: Any) -> bool:
    """One ``a <= b`` pair: ``<``, ``==`` or numeric equality."""
    # The third term is kept on purpose (`"01" <= "1"` is True while `"01" == "1"` is False); never drop it and never add it to `==`.
    return less(a, b) or soft_equals(a, b) or _numeric_equal(a, b)


def _greater_pair(a: Any, b: Any) -> bool:
    """One ``a > b`` pair."""
    return less(b, a)


def _greater_or_equal_pair(a: Any, b: Any) -> bool:
    """One ``a >= b`` pair: ``>``, ``==`` or numeric equality."""
    # The same kept third term as `_less_or_equal_pair`.
    return less(b, a) or soft_equals(a, b) or _numeric_equal(a, b)


def greater(a: Any, b: Any, *args: Any) -> bool:
    """The ``>`` operator, chained: ``greater(a, b, c)`` is ``a > b > c``."""
    return _holds_pairwise(_greater_pair, a, b, args)


def greater_or_equal(a: Any, b: Any, *args: Any) -> bool:
    """The ``>=`` operator, chained: a pair holds by ``>``, ``==`` or numeric equality."""
    return _holds_pairwise(_greater_or_equal_pair, a, b, args)
