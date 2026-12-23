"""Variable access: ``get_var``, the one "missing" predicate and the data-access operator handlers."""

from __future__ import annotations

from typing import Any, cast

from fsm_llm.core.definitions import TransitionEvaluationError
from fsm_llm.core.expressions.undefined import _UNDEFINED
from fsm_llm.logging import logger


def get_var(data: dict[str, Any], var_name: str, not_found: Any = None) -> Any:
    """The value at a dotted path of ``data``, or ``not_found``.

    Each segment is tried as a key first, then as ``int(segment)`` on any sequence, so a
    numeric segment indexes a list or a string (``code.0`` is its first character), a
    negative index counts from the end (``items.-1``) and Python's ``int()`` leniency
    applies (``items.+1`` is ``items.1``). An empty or ``None`` name returns ``data``.
    """
    if var_name == "" or var_name is None:
        return data

    current_data: Any = data
    keys = str(var_name).split(".")

    for _i, key in enumerate(keys):
        try:
            current_data = current_data[key]
        except (TypeError, KeyError):
            try:
                current_data = current_data[int(key)]
            except (ValueError, IndexError, TypeError, KeyError):
                return not_found

    return current_data


_ABSENT = object()


def is_missing(data: dict[str, Any], var_name: Any) -> bool:
    """True when ``var_name`` is absent from ``data``, or holds ``None`` or ``""``.

    Never raises. ``0``, ``False`` and empty containers are present. This is the one
    "missing" predicate behind the ``missing`` and ``missing_some`` operators and
    ``TransitionCondition.requires_context_keys``; do not write a second one.
    """
    value = get_var(data, var_name, _ABSENT)
    return value is _ABSENT or value is None or (isinstance(value, str) and not value)


def missing(data: dict[str, Any], *args: Any) -> list[str]:
    """The ``missing`` operator: the names that are missing per ``is_missing``.

    The names are the arguments, or the one list given as the first argument.
    """
    var_names: tuple[Any, ...] | list[Any] = args
    if args and isinstance(args[0], list):
        var_names = args[0]

    return [arg for arg in var_names if is_missing(data, arg)]


def missing_some(data: dict[str, Any], min_required: int, args: list[str]) -> list[str]:
    """The ``missing_some`` operator: ``[]`` when at least ``min_required`` names are
    present (always when it is below 1), else the names missing per ``is_missing``."""
    if min_required < 1:
        return []

    found = 0
    missing_vars = []

    # Guard: treat string arg as single var name, not iterable of chars
    if isinstance(args, str):
        args = [args]

    for arg in args:
        if is_missing(data, arg):
            missing_vars.append(arg)
        else:
            found += 1
            if found >= min_required:
                return []

    return missing_vars


# These operators need direct access to the data dict (no recursive
# evaluation of their arguments), so they are dispatched separately.


def _op_var(values: list, data: dict[str, Any], _depth: int) -> Any:
    """The ``var`` operator: variable access with dot notation."""
    if not values:
        logger.error("var operator requires at least one argument")
        return None
    # Extra `var` arguments are logged and dropped; never return None or raise here (a typo in a rare condition would break the conversation).
    if len(values) > 2:
        logger.error(f"var operator requires 1 or 2 arguments, got {len(values)}")
    var_name = values[0]
    default = values[1] if len(values) > 1 else None
    value = get_var(data, var_name, default)
    if value is data and isinstance(data, dict):
        # The `reduce` scope is the one dict holding a raw accumulator: hand out a copy.
        if any(v is _UNDEFINED for v in data.values()):
            return {k: None if v is _UNDEFINED else v for k, v in data.items()}
    return value


def _op_missing(values: list, data: dict[str, Any], _depth: int) -> list[str]:
    """The ``missing`` operator over its raw arguments."""
    return missing(data, *values)


def _op_missing_some(values: list, data: dict[str, Any], _depth: int) -> list[str]:
    """The ``missing_some`` operator over its raw arguments."""
    if len(values) != 2:
        logger.error(f"missing_some requires exactly 2 arguments, got {len(values)}")
        return []
    minimum = values[0]
    if isinstance(minimum, float) and minimum.is_integer():
        minimum = int(minimum)
    if not isinstance(minimum, int) or isinstance(minimum, bool):
        # A clean, catchable error (the condition fails), never a bare TypeError
        # from `min_required < 1`.
        raise TransitionEvaluationError(
            f"missing_some minimum must be an integer, got {type(values[0]).__name__}"
        )
    if not isinstance(values[1], list | tuple | str | dict):
        # A raise, never `[]`: `[]` reads "nothing missing", so a negated gate
        # (`{"!": [{"missing_some": ...}]}`) would pass on a malformed list.
        raise TransitionEvaluationError(
            f"missing_some names must be a list of keys, got {type(values[1]).__name__}"
        )
    return missing_some(data, minimum, cast("list[str]", values[1]))
