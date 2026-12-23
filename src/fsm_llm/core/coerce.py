"""Coercion of model-supplied values: confidence, numbers and bool words.

Layer ``core``, standard library only.
"""

from __future__ import annotations

import math
from typing import Any


def coerce_confidence(raw: Any, default: float) -> float:
    """Coerce a model-supplied confidence to a clamped ``[0, 1]`` float.

    ``NaN``, an infinity and an integer past float range give ``default``.
    ``float(raw)`` still raises ``TypeError`` or ``ValueError`` for a value such as
    ``{...}`` or ``None``: the caller's parse-fallback ladder catches those, so this
    helper deliberately does NOT swallow them.

    Never remove the NaN/inf guard or go back to a bare ``min(max(float(raw), 0.0), 1.0)`` per call site: ``min``/``max`` leave NaN un-clamped.
    """
    try:
        value = float(raw)  # may raise TypeError/ValueError on purpose
    except OverflowError:  # an integer past float range is as unreadable as inf
        return default
    if math.isnan(value) or math.isinf(value):
        return default
    return min(max(value, 0.0), 1.0)


def coerce_int(v: Any) -> int:
    """``v`` as an ``int``; ``ValueError`` for a bool, a non-integral or non-finite float.

    A ``bool`` is not a count, ``3.7`` is not 3, and ``inf`` and ``nan`` have no
    integer value. ``"12"`` and ``3.0`` convert. ``TypeError`` for a value
    ``int()`` cannot take (``None``, a list).
    """
    if isinstance(v, bool):
        raise ValueError(f"expected an integer, got {v!r}")
    if isinstance(v, int):
        return v
    if isinstance(v, float) and not (math.isfinite(v) and v == int(v)):
        raise ValueError(f"expected an integer, got {v!r}")
    try:
        return int(v)
    except OverflowError:  # int(Decimal("Infinity")): no integer value either
        raise ValueError(f"expected an integer, got {v!r}") from None


def coerce_float(v: Any) -> float:
    """``v`` as a finite ``float``; ``ValueError`` for a bool, ``inf`` or ``nan``.

    The strings ``"nan"``, ``"inf"`` and ``"1e999"`` are refused like the floats
    they spell, and so is an integer too large for a float. ``TypeError`` as for
    ``coerce_int``.
    """
    if isinstance(v, bool):
        raise ValueError(f"expected a number, got {v!r}")
    try:
        result = v if isinstance(v, float) else float(v)
    except OverflowError:  # float(10**400): too large for a float
        raise ValueError(f"expected a finite number, got {str(v)[:40]!r}") from None
    if not math.isfinite(result):
        raise ValueError(f"expected a finite number, got {v!r}")
    return result


_BOOL_TRUE_WORDS = frozenset({"true", "yes", "y", "1"})
_BOOL_FALSE_WORDS = frozenset({"false", "no", "n", "0"})


def parse_bool_word(text: str) -> bool | None:
    """Read a model-supplied string as a bool, or ``None`` when it is not one.

    ``True`` for ``true/yes/y/1`` and ``False`` for ``false/no/n/0``, after
    stripping whitespace, surrounding quotes and trailing ``.!?,;:`` and
    case-folding; ``None`` for anything else (``""`` included). Never raises on a
    ``str``.

    The vocabulary is closed: never add more words or an "anything else is False" default, so an unknown word stays invalid and the ladder re-asks.
    """
    word = text.strip()
    previous = None
    while word != previous:
        previous = word
        word = word.rstrip(".!?,;:").strip().strip("'\"`").strip()
    word = word.casefold()
    if word in _BOOL_TRUE_WORDS:
        return True
    if word in _BOOL_FALSE_WORDS:
        return False
    return None
