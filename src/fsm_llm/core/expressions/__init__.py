"""JsonLogic evaluator for transition conditions and state expressions.

JsonLogic writes a logical expression as a JSON object, so a condition is stored with its
FSM definition. ``evaluate_logic(logic, data)`` runs one; the operators are the allow-list
``constants.ALLOWED_JSONLOGIC_OPERATIONS`` (comparison, logic, arithmetic, text, arrays and
context access)::

    from fsm_llm.core.expressions import evaluate_logic

    logic = {
        "and": [
            {"==": [{"var": "customer.status"}, "vip"]},
            {"==": [{"var": "issue.priority"}, "high"]},
        ]
    }
    context = {"customer": {"status": "vip"}, "issue": {"priority": "high"}}
    evaluate_logic(logic, context)  # True

None, UNDEFINED and missing (applied by ``evaluate_logic``):

* ``{"var": ...}`` resolves an absent key to ``None``, so "unset" and "explicitly None"
  behave the same in every operator below.
* Arithmetic (``+``, ``-``, ``*``, ``/``, ``%``, ``min``, ``max``) that cannot compute (a
  ``None`` operand, a non-numeric one such as an extracted ``"N/A"``, a wrong arity) yields
  a module-private UNDEFINED value, never ``False``; it propagates through nested
  arithmetic. Division or modulo by zero raises.
* Every comparison, equality and membership operator (``==``, ``!=``, ``===``, ``!==``,
  ``<``, ``<=``, ``>``, ``>=``, ``in``, ``contains``) is ``False`` when an operand is
  UNDEFINED; ``!``, ``!!``, ``and``, ``or`` and ``if`` treat it as falsy; any other operator
  (``cat``) sees ``None``. A top-level UNDEFINED is returned as ``None``. So
  ``{"<": [{"-": [total, discount]}, 100]}`` and ``{"!=": [{"-": [balance, paid]}, 0]}``
  with the second operand unset are both ``False``. Gate arithmetic operands with
  ``requires_context_keys`` when "unset" should mean something specific.
* Ordering (``<``, ``<=``, ``>``, ``>=``) is ``False`` when ANY operand is ``None``.
  ``-`` is unary only with exactly one operand (``{"-": [5]}`` is ``-5``);
  ``{"-": [5, null]}`` is undefined.
* ``==``/``!=`` keep ``null == null`` True (for real nulls, never for UNDEFINED); a
  ``None`` equals no other value (an unset var never equals the string ``"None"``), and a
  number equals a numeric string (``{"==": [1.0, "1"]}`` is True). A ``bool`` is never
  numerically coerced (``true == "1"`` is False; ``true == 1`` is True through ``bool()``),
  and neither are two strings (``"01" == "1"`` is False, as in JavaScript).
* Only plain ASCII decimal or scientific strings are numbers (``"1"``, ``"-2.5"``,
  ``"1e3"``, ``".5"``); ``"1_000"``, ``" 1 "``, ``"inf"``, ``"nan"`` and non-ASCII digits are
  not. (The ordering and arithmetic operators strip surrounding space first.)
* ``<=`` and ``>=`` also accept numerically equal operands that ``==`` refuses:
  ``"01" <= "1"``, ``"01" >= "1"`` and ``true <= "1"`` are True. ``<`` and ``>`` compare two
  numeric strings as numbers (``"10" < "9"`` is False). So a gate ``>= "50"`` accepts
  ``"50.0"``; use ``==`` only where the spelling is the identity (zip codes, ids).
* "Missing" means absent, ``None`` or ``""`` (``is_missing``), the one predicate behind
  ``missing``, ``missing_some`` and a condition's ``requires_context_keys``. ``0``,
  ``False`` and ``[]`` are present. ``has_context`` differs on purpose: pure key existence.
"""

from __future__ import annotations

from .access import get_var, is_missing, missing, missing_some
from .comparison import (
    as_float,
    greater,
    greater_or_equal,
    hard_equals,
    less,
    less_or_equal,
    soft_equals,
)
from .evaluator import evaluate_logic
from .logic_and_text import cat
from .registry import operations

__all__ = [
    "as_float",
    "cat",
    "evaluate_logic",
    "get_var",
    "greater",
    "greater_or_equal",
    "hard_equals",
    "is_missing",
    "less",
    "less_or_equal",
    "missing",
    "missing_some",
    "operations",
    "soft_equals",
]
