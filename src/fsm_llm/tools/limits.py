"""Constructor-limit checks and the bounded ``repr`` the tool-layer messages use."""

from __future__ import annotations

import numbers
import operator
from typing import Any

from fsm_llm.core.definitions import AgentError

from .constants import Defaults

# --- constructor limits -------------------------------------------------------
# One rule for every `max_*`/`num_*` constructor limit, `require_int_limit`: never clamp silently, re-inline a check or f-string the value (use `bounded_repr`).


def bounded_repr(value: Any, limit: int = 40) -> str:
    """A short, safe ``repr`` of *value* for an error message.

    At most ``limit`` characters plus a trailing ``...`` when cut. Never raises:
    an int past 64 bits is shown as ``<int, N bits>`` (its decimal text may
    exceed Python's digit conversion limit), and an object whose ``repr`` raises
    is shown by type name.
    """
    if isinstance(value, int) and not isinstance(value, bool):
        bits = value.bit_length()
        if bits > 64:
            return f"<int, {bits} bits>"
    try:
        text = repr(value)
    except Exception:
        return f"<{type(value).__name__}>"
    return text if len(text) <= limit else text[:limit] + "..."


def require_int_limit(
    name: str,
    value: Any,
    *,
    minimum: int,
    error: type[Exception] = AgentError,
) -> int:
    """Return *value* as an ``int`` when it is an integer limit ``>= minimum``.

    *value* must be an ``int`` or another ``numbers.Integral`` (a numpy
    integer); it is returned as a plain ``int``. A ``bool``, a ``float`` (also
    ``1.0``, NaN, inf), a ``str``, ``None`` and every other type raise *error*
    (``AgentError`` by default); so does an integer below *minimum* or above
    ``Defaults.MAX_INT_LIMIT``, which is refused, never clamped. The message
    names *name* and ``bounded_repr(value)``, so a huge int cannot make the
    error path raise.
    """
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Integral)
        or not minimum <= operator.index(value) <= Defaults.MAX_INT_LIMIT
    ):
        raise error(
            f"{name} must be an int from {minimum} to {Defaults.MAX_INT_LIMIT}, "
            f"got {type(value).__name__} {bounded_repr(value)}"
        )
    return operator.index(value)
