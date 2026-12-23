"""The remaining eager operators: ``!``, ``in`` / ``contains`` and ``cat``."""

from __future__ import annotations

from typing import Any

from fsm_llm.logging import logger


def _type_names(values: Any) -> str:
    """The distinct type names of ``values``, in first-seen order, for a log line.

    The evaluator logs an operand's TYPE and never the operand: a context holds
    extracted user text and credentials.
    """
    return ", ".join(dict.fromkeys(type(value).__name__ for value in values))


def cat(*args: Any) -> str:
    """The ``cat`` operator: the ``str()`` of every argument, joined with no separator."""
    return "".join(str(arg) for arg in args)


def _membership(needle: Any, haystack: Any) -> bool:
    """``in``: is *needle* in *haystack*.

    On a ``str`` haystack an ``int`` needle (never a ``bool``) is matched by its decimal text,
    as JavaScript does (``{"in": [5, "a5b"]}`` is True); any other non-``str`` needle is False
    there. Elsewhere Python membership, False for a haystack without ``__contains__`` or an
    unhashable probe. Never raises.
    """
    if isinstance(haystack, str):
        if isinstance(needle, int) and not isinstance(needle, bool):
            needle = str(needle)
        return isinstance(needle, str) and needle in haystack
    if not hasattr(haystack, "__contains__"):
        return False
    try:
        return needle in haystack
    except TypeError:
        return False


def _logical_not(*args: Any) -> bool:
    """``!``: negate the FIRST argument only (True with no argument). Never raises.

    ``!`` is unary. Extra arguments are discarded with a WARNING, so an author who wrote
    ``{"!": [a, b]}`` expecting "neither a nor b" sees the mistake.
    """
    if not args:
        return True
    if len(args) > 1:
        # Extra operands of `!` are warned about and ignored; never raise or fold them in (it would change the result of deployed FSMs).
        logger.warning(
            f"JsonLogic '!' takes a single operand but received {len(args)}; "
            f"negating the first and discarding {len(args) - 1} argument(s) of type "
            f"{_type_names(args[1:])}. Use 'and'/'or' to combine multiple conditions."
        )
    return not args[0]
