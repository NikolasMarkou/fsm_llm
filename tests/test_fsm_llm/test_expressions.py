"""
Tests for the JsonLogic expression evaluator module.

This test suite thoroughly tests the functionality of the JsonLogic expression evaluator,
covering all operators, error handling, and complex expressions that would be used in
real FSM transitions.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, ClassVar

import pytest

from fsm_llm.core import expressions
from fsm_llm.core.definitions import (
    FSMContext,
    Transition,
    TransitionCondition,
    TransitionEvaluation,
    TransitionEvaluationError,
    TransitionEvaluationResult,
)
from fsm_llm.core.expressions import (
    comparison,
    evaluate_logic,
    soft_equals,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.logging import logger
from tests.test_fsm_llm.support import _a2_state, _gate_fsm


class TestExpressionEvaluator:
    """Test suite for JsonLogic expression evaluator."""

    def test_missing_operators(self):
        """Test missing and missing_some operators."""
        data = {"user": {"name": "Alice", "age": 30}, "items": [10, 20, 30]}

        # Missing operator
        assert evaluate_logic({"missing": ["user.name", "user.email"]}, data) == [
            "user.email"
        ]
        assert evaluate_logic({"missing": ["user.name", "user.age"]}, data) == []
        assert evaluate_logic({"missing": ["missing.path"]}, data) == ["missing.path"]

        # missing_some operator (requires at least N elements to be present)
        # Here we require at least 2 of the 3 fields to be present
        assert (
            evaluate_logic(
                {"missing_some": [2, ["user.name", "user.age", "user.email"]]}, data
            )
            == []
        )

        # Here we require at least 3 of the 3 fields to be present
        assert evaluate_logic(
            {"missing_some": [3, ["user.name", "user.age", "user.email"]]}, data
        ) == ["user.email"]

        # min_required = 0 always returns empty list (no missing fields reported)
        assert evaluate_logic({"missing_some": [0, ["missing.path"]]}, data) == []

    def test_error_handling(self):
        """Test error handling in expression evaluation."""
        # Unsupported operator raises TransitionEvaluationError
        import pytest

        from fsm_llm.core.definitions import TransitionEvaluationError

        with pytest.raises(
            TransitionEvaluationError, match="Disallowed JsonLogic operation"
        ):
            evaluate_logic({"unsupported_op": [1, 2]})

        # Division by zero raises TransitionEvaluationError
        with pytest.raises(TransitionEvaluationError, match="Division by zero"):
            evaluate_logic({"/": [1, 0]})

        # Invalid types in operations
        assert evaluate_logic({"<": ["not_a_number", 5]}) is False

        # Accessing properties of non-objects
        assert evaluate_logic({"var": "a.b.c"}, {"a": 5}) is None


class TestMissingVarNeverEqualsTheStringNone:
    """T5 / D-017: an unset context var must not compare equal to the literal "None".

    `get_var` resolves a missing key to `None` (`not_found=None`), and
    `soft_equals`'s mixed str/non-str branch used to do `str(a) == str(b)`, so
    `str(None) == "None"` was True. An FSM author checking a field against the
    string "None" could not tell "never extracted" from "the LLM said None".
    """

    # --- the defect itself, at the `soft_equals` unit ---

    def test_none_is_not_the_string_none(self):
        assert soft_equals(None, "None") is False

    def test_the_string_none_is_not_none_reversed_operands(self):
        assert soft_equals("None", None) is False

    def test_none_still_equals_none(self):
        """The guard is scoped to the MIXED branch; None == None stays True."""
        assert soft_equals(None, None) is True

    # --- the seam that matters: the real `evaluate_logic` entry point ---

    def test_missing_var_does_not_match_the_string_none_through_evaluate_logic(self):
        assert evaluate_logic({"==": [{"var": "missing_key"}, "None"]}, {}) is False

    def test_missing_var_not_equal_the_string_none_is_true(self):
        """`!=` is `not soft_equals`, so it inherits the fix at the same choke point."""
        assert evaluate_logic({"!=": [{"var": "missing_key"}, "None"]}, {}) is True

    def test_a_real_none_valued_key_still_matches_the_string_none(self):
        """Do not over-correct: an explicitly-set "None" string must still match."""
        assert (
            evaluate_logic({"==": [{"var": "status"}, "None"]}, {"status": "None"})
            is True
        )

    def test_explicit_python_none_value_still_does_not_match(self):
        """A key present but holding a real None is still 'unset' for this purpose."""
        assert (
            evaluate_logic({"==": [{"var": "status"}, "None"]}, {"status": None})
            is False
        )

    # --- non-regression: every other coercion is intentional and unchanged ---

    def test_falsy_values_are_not_conflated_with_none(self):
        assert soft_equals(None, "") is False
        assert soft_equals(None, 0) is False
        assert soft_equals(None, False) is False
        assert soft_equals("", "") is True
        assert soft_equals(0, "0") is True


# ---------------------------------------------------------------------------
# F-20: the unary `!` operator silently discarded extra arguments
# ---------------------------------------------------------------------------


@contextmanager
def _captured_fsm_llm_warnings():
    """Capture fsm_llm WARNING records the way an embedding app would see them.

    `fsm_llm.logging` calls `logger.disable("fsm_llm")` at import time, so a
    naive sink captures NOTHING and every "no warning was emitted" assertion
    would pass for the wrong reason. This enables the package for the duration
    and restores the import-time default afterwards.
    """
    records: list[str] = []
    logger.enable("fsm_llm")
    sink_id = logger.add(lambda msg: records.append(str(msg)), level="WARNING")
    try:
        yield records
    finally:
        logger.remove(sink_id)
        logger.disable("fsm_llm")


class TestLogicalNotArgumentArity:
    """F-20: `{"!": [a, b]}` negates `a` and drops `b` — now audibly."""

    def test_empty_operand_list_is_unchanged_and_silent(self):
        """`{"!": []}` returned True before and must keep doing so."""
        with _captured_fsm_llm_warnings() as records:
            assert evaluate_logic({"!": []}) is True
        assert [r for r in records if "'!'" in r] == []


# ---------------------------------------------------------------------------
# F-22: soft_equals' documented coercion rule vs. its actual one
# ---------------------------------------------------------------------------


class TestSoftEqualsBoolVersusStringRule:
    """F-22: a bool-vs-string pair is compared as LOWERCASED STRINGS.

    The docstring used to claim "if either value is a boolean, both are
    converted to booleans", which would make `soft_equals(True, "1")` True.
    It is False. These pin the rule the code actually implements.
    """

    def test_bool_against_none_is_identity(self):
        """SC-21 / D-017 neighbourhood: no bool coercion of None."""
        assert soft_equals(True, None) is False
        assert soft_equals(False, None) is False
        assert soft_equals(None, "None") is False


# ---------------------------------------------------------------------------
# G-21: `_op_var` silently dropped `values[2:]`, unlike its three siblings
# ---------------------------------------------------------------------------


class TestVarArgumentArity:
    """SC-16: `{"var": [name, default, junk]}` drops `junk` — now audibly.

    `_op_var` was the only one of the four data-access operator handlers with no
    arity bound and no log line; `_op_missing_some`, `_op_has_context` and
    `_op_context_length` all bound theirs and `logger.error` on violation. This
    is convergence on that in-file pattern, not a new rule.
    """

    def test_extra_args_emit_an_error_naming_the_argument_count(self):
        """SC-16: the drop is reported, and the message names how many arrived."""
        with _captured_fsm_llm_warnings() as records:
            result = evaluate_logic({"var": ["x", "d", "junk"]}, {})

        assert result == "d"
        errors = [r for r in records if "var operator" in r]
        assert len(errors) == 1, records
        assert "ERROR" in errors[0], errors[0]
        assert "got 3" in errors[0], errors[0]


class TestShortCircuitEvaluation:
    """H5: `and`/`or`/`if` evaluate ONLY the taken branch (reference JsonLogic).

    A guard idiom whose UNTAKEN branch would raise (div-by-zero / missing var)
    must return a clean verdict without ever evaluating that branch. The
    TAKEN-branch total contract is unchanged: a div-by-zero on the taken path
    still raises `TransitionEvaluationError` (see `test_error_handling`).
    """

    def test_and_short_circuits_before_div_by_zero_guard(self):
        # x=0: the `!=` guard is False, so the second operand (100/x) is never
        # evaluated. Before the fix this raised TransitionEvaluationError.
        logic = {
            "and": [
                {"!=": [{"var": "x"}, 0]},
                {"<": [{"/": [100, {"var": "x"}]}, 5]},
            ]
        }
        assert evaluate_logic(logic, {"x": 0}) is False

    def test_or_short_circuits_before_div_by_zero_guard(self):
        # x=0: the first operand is True, so 100/x is never evaluated.
        logic = {
            "or": [
                {"==": [{"var": "x"}, 0]},
                {"<": [{"/": [100, {"var": "x"}]}, 5]},
            ]
        }
        assert evaluate_logic(logic, {"x": 0}) is True


class TestFailedArithmeticIsUndefined:
    """F-DV-02: an arithmetic operator that cannot compute (non-numeric operand,
    wrong arity) is UNDEFINED, exactly like the None-operand twin, so the
    enclosing comparison can never read it as 0."""

    def test_none_operand_twin_stays_false(self):
        logic = {"<": [{"-": [{"var": "t"}, 1]}, 5]}
        assert evaluate_logic(logic, {"t": None}) is False

    def test_bare_failed_arithmetic_is_none_at_the_public_boundary(self):
        assert evaluate_logic({"+": ["abc", 1]}) is None
        assert evaluate_logic({"-": [1, 2, 3]}) is None

    def test_failed_arithmetic_is_falsy_in_boolean_context(self):
        assert evaluate_logic({"!": [{"+": ["abc", 1]}]}) is True
        assert evaluate_logic({"!!": [{"+": ["abc", 1]}]}) is False
        assert evaluate_logic({"or": [{"+": ["abc", 1]}, "fallback"]}) == "fallback"

    def test_failed_arithmetic_propagates_through_nesting(self):
        logic = {"<": [{"*": [{"+": ["abc", 1]}, 2]}, 5]}
        assert evaluate_logic(logic) is False

    def test_non_propagating_operator_failure_stays_false(self):
        assert evaluate_logic({"in": [{"var": "x"}, "abc"]}, {"x": [1]}) is False
        logic = {"in": [{"var": "x"}, {"var": "y"}]}
        assert evaluate_logic(logic, {"x": [1], "y": {"a": 1}}) is False

    def test_division_by_zero_still_raises(self):
        import pytest

        from fsm_llm.core.definitions import TransitionEvaluationError

        with pytest.raises(TransitionEvaluationError):
            evaluate_logic({"/": [1, 0]})
        with pytest.raises(TransitionEvaluationError):
            evaluate_logic({"%": [1, 0]})


class TestNumericStringOrdering:
    """F-DV-06 (D-005): ``<=``/``>=`` also accept numerically equal operands
    that ``==`` refuses. The behaviour is kept; these tests state it."""


def _level_gate_fsm(op: str) -> dict:
    fsm = _gate_fsm()
    gate = fsm["states"]["gate"]
    gate["required_context_keys"] = ["level"]
    cond = gate["transitions"][0]["conditions"][0]
    cond["requires_context_keys"] = ["level"]
    cond["logic"] = (
        {op: [{"var": "level"}, 2]} if op == ">=" else {op: [2, {"var": "level"}]}
    )
    return fsm


def _b4_evaluate(
    condition: TransitionCondition,
    data: dict[str, Any],
    extracted: dict[str, Any] | None = None,
) -> TransitionEvaluation:
    context = FSMContext()
    context.data.update(data)
    return TransitionEvaluator().evaluate_transitions(
        _a2_state(
            [Transition(target_state="next", description="go", conditions=[condition])]
        ),
        context,
        extracted,
    )


class TestStep09B1B4:
    """B1-B4: None/missing is one documented rule across every operator family."""

    def test_b1_minus_with_none_second_operand_is_none(self):
        """Never ``-total`` (the pre-fix unary reading). Step 9.2 (D-048):
        None, not False, so an enclosing comparison cannot read it as 0."""
        from fsm_llm.core.expressions import evaluate_logic

        logic = {"-": [{"var": "total"}, {"var": "discount"}]}
        assert evaluate_logic(logic, {"total": 50}) is None
        assert evaluate_logic(logic, {"total": 50, "discount": None}) is None
        assert evaluate_logic({"-": [5, None]}) is None
        # Guard: the rest of the arithmetic family is None on a None operand too.
        for op in ("+", "*", "/", "%", "min", "max"):
            assert evaluate_logic({op: [{"var": "a"}, 2]}, {}) is None, op

    def test_b2_null_eq_null_still_true(self):
        from fsm_llm.core.expressions import evaluate_logic, soft_equals

        assert soft_equals(None, None) is True
        assert evaluate_logic({"==": [{"var": "x"}, {"var": "y"}]}, {}) is True
        assert evaluate_logic({"!=": [{"var": "x"}, {"var": "y"}]}, {}) is False
        assert evaluate_logic({"==": [{"var": "x"}, 0]}, {}) is False

    def test_b3_missing_var_never_equals_string_None(self):
        from fsm_llm.core.expressions import evaluate_logic, soft_equals

        for probe in ("None", "none", "NONE", "nan", ""):
            assert evaluate_logic({"==": [{"var": "x"}, probe]}, {}) is False, probe
            assert evaluate_logic({"!=": [{"var": "x"}, probe]}, {}) is True, probe
            assert soft_equals(None, probe) is False, probe

    def test_b4_missing_treats_none_and_empty_as_missing(self):
        from fsm_llm.core.expressions import evaluate_logic

        data = {"a": None, "b": "", "c": 0, "d": False, "e": [], "f": "x"}
        assert evaluate_logic(
            {"missing": ["a", "b", "c", "d", "e", "f", "g"]}, data
        ) == [
            "a",
            "b",
            "g",
        ]
        assert evaluate_logic({"missing_some": [2, ["a", "b", "f"]]}, data) == [
            "a",
            "b",
        ]
        assert evaluate_logic({"missing_some": [1, ["a", "b", "f"]]}, data) == []
        nested = {"user": {"email": "", "name": "Ada"}}
        assert evaluate_logic({"missing": ["user.email", "user.name"]}, nested) == [
            "user.email"
        ]

    def test_b4_requires_context_keys_none_and_empty_block(self):
        condition = TransitionCondition(
            description="email known", requires_context_keys=["email"]
        )
        for value in (None, ""):
            result = _b4_evaluate(condition, {"email": value})
            assert result.result_type == TransitionEvaluationResult.BLOCKED, value
        for value in ("a@b.c", 0, False):
            result = _b4_evaluate(condition, {"email": value})
            assert result.result_type == TransitionEvaluationResult.DETERMINISTIC, value

    def test_b4_requires_context_keys_shares_the_missing_helper(self):
        """Guard: one predicate, not three copies of the sentinel idiom."""
        import importlib
        import inspect
        import pkgutil

        from fsm_llm.core import transition_evaluator

        assert transition_evaluator.is_missing is expressions.is_missing
        # The old module is now the union of the package's modules.
        source = inspect.getsource(expressions) + "".join(
            inspect.getsource(
                importlib.import_module(f"{expressions.__name__}.{info.name}")
            )
            for info in pkgutil.iter_modules(expressions.__path__)
        )
        source += inspect.getsource(transition_evaluator)
        assert "_not_found = object()" not in source
        assert "not_found = object()" not in source

    def test_b4_extracted_none_does_not_overwrite_stored(self):
        condition = TransitionCondition(
            description="email is ada",
            requires_context_keys=["email"],
            logic={"==": [{"var": "email"}, "ada@example.com"]},
        )
        result = _b4_evaluate(
            condition, {"email": "ada@example.com"}, extracted={"email": None}
        )
        assert result.result_type == TransitionEvaluationResult.DETERMINISTIC
        # A non-None extracted value still overrides the stored one.
        result = _b4_evaluate(
            condition, {"email": "ada@example.com"}, extracted={"email": "bob@x.y"}
        )
        assert result.result_type == TransitionEvaluationResult.BLOCKED


class TestStep09_2:
    """B1/B3 completion: arithmetic on a None operand is None (not False, which
    ordering operators coerced to 0), so an enclosing comparison stays False;
    ``==`` coerces only plain decimal/scientific numeric strings
    (plan-2026-09-21T203800-8a03483a/D-048)."""

    def test_b1_bare_arithmetic_condition_with_unset_operand_fails(self):
        """A bare arithmetic condition is None -> falsy -> the gate stays shut."""
        condition = TransitionCondition(
            description="net positive",
            logic={"-": [{"var": "total"}, {"var": "discount"}]},
        )
        result = _b4_evaluate(condition, {"total": 150})
        assert result.result_type == TransitionEvaluationResult.BLOCKED


_B93_A = {"-": [{"var": "a"}, 5]}  # arithmetic on an unset operand


class TestStep09_3:
    """Review pass 2 concern 2: arithmetic on a missing operand is an internal
    UNDEFINED value that no comparison (``==``, ``!=``, ``===``, ``!==``,
    ordering, ``in``, ``contains``) can satisfy; logical operators treat it as
    falsy; ``evaluate_logic`` returns it as None. ``_PLAIN_NUMBER_RE`` is ASCII
    (plan-2026-09-21T203800-8a03483a/D-054)."""

    def test_b1_real_nulls_unchanged(self):
        """Guard (passes on the pre-step source): D-017 ``null == null`` for
        real nulls and set arithmetic are unchanged."""
        from fsm_llm.core.expressions import evaluate_logic

        assert evaluate_logic({"==": [{"var": "x"}, None]}, {}) is True
        assert evaluate_logic({"==": [{"var": "x"}, {"var": "y"}]}, {}) is True
        assert evaluate_logic({"!=": [{"var": "x"}, None]}, {}) is False
        assert evaluate_logic({"in": [{"var": "x"}, [None, 1]]}, {}) is True
        assert evaluate_logic({"!=": [_B93_A, 0]}, {"a": 6}) is True
        assert evaluate_logic({"==": [_B93_A, 1]}, {"a": 6}) is True


_BIG = 10**400

#: The 33 operand shapes of the plan's fuzz: huge ints, NaN, inf, bool, digit
#: strings, lists, dicts, None and nested logic.
_FUZZ_SHAPES: list[Any] = [
    None, True, False, 0, 1, 2, -1, 1.5, _BIG, -_BIG, float("nan"), float("inf"),
    "a", "", "5", "1.a", [], ["a"], [1], [[1]], [["a"]], [None], [{"var": "x"}],
    {}, {"var": "a"}, {"var": []}, {"var": "lst"}, {"var": "d"}, {"var": "x"},
    {"var": "nokey"}, {"cat": ["a", "b"]}, {"missing": ["a"]}, {"merge": [[1], [2]]},
]  # fmt: skip


def _shape_id(shape: Any) -> str:
    return repr(shape)[:24]


_FUZZ_DATA = {"x": "a", "lst": ["a"], "d": {"a": 1}, "a": 1, "s": "x"}


class TestHugeIntOrdering:
    """C1: an int past float range (reachable from an LLM extraction: json.loads
    accepts 4300 digits) used to raise OverflowError inside ``float()``, so every
    ordering, ``!=`` and mixed ``==`` with it answered a silent wrong False."""

    def test_the_comparison_functions_never_raise(self):
        assert comparison.less(_BIG, _BIG * 10) is True
        assert comparison.soft_equals(_BIG, "100") is False
        assert comparison._numeric_equal(_BIG, _BIG) is True
        assert comparison._numeric_equal(_BIG, "100") is False


class TestLogicRaisesOnlyTransitionEvaluationError:
    """C1: ``evaluate_logic`` is public and logs, never leaks a bare TypeError."""

    def test_missing_some_non_list_names_raises_not_empty(self, subtests):
        for names in [None, True, 0, 5, 1.5, _BIG, float("nan")]:
            with subtests.test(msg=str(_shape_id(names)), names=names):
                with pytest.raises(TransitionEvaluationError, match="missing_some"):
                    evaluate_logic({"missing_some": [1, names]}, {})

    def test_a_negated_missing_some_gate_does_not_pass_on_bad_names(self):
        """Why it raises: returning ``[]`` would read as "nothing missing"."""
        gate = {"!": [{"missing_some": [1, 5]}]}
        with pytest.raises(TransitionEvaluationError):
            evaluate_logic(gate, {})

    def test_sweep_the_comparison_functions_never_raise(self, subtests):
        for a in _FUZZ_SHAPES:
            with subtests.test(msg=str(_shape_id(a)), a=a):
                for b in (_BIG, -_BIG, "5", None, a):
                    for fn in (
                        comparison.less,
                        comparison.less_or_equal,
                        comparison.greater,
                        comparison.greater_or_equal,
                        comparison.soft_equals,
                        comparison.hard_equals,
                    ):
                        assert isinstance(fn(a, b), bool)


class TestOrderingUsesThePlainNumberGate:
    """C2: ``<``/``>``/``<=``/``>=`` coerced a string with bare ``float()``, so
    ``"inf"``, ``"1_000"`` and non-ASCII digits passed ``>=`` while ``==``
    refused them (D-048). Padding stays allowed (``" 25"``)."""


_SECRET_CONTEXT = {"api_key": "sk-LEAK-4242", "password": "hunter2-LEAK"}
_SECRET_TEXTS = ("sk-LEAK-4242", "hunter2-LEAK", "could not convert")


class TestOperatorLogLinesCarryNoValues:
    """C4: the WARNING of a failed operator and of a surplus ``!`` operand
    named every evaluated operand and the exception text, so a secret-bearing
    context reached the log of a host that enabled library logging. Only the
    operator, the count, the type names and the exception class may appear."""

    def test_the_failed_operator_line_names_operator_count_types_and_class(self):
        with _captured_fsm_llm_warnings() as records:
            evaluate_logic({"-": [{"var": "api_key"}, 1]}, _SECRET_CONTEXT)
        (line,) = [r for r in records if "'-'" in r]
        assert "2" in line
        assert "str" in line and "int" in line
        assert "ValueError" in line


def _chain(op: str, n: int, *, violation_at: int | None = None) -> dict:
    """An ``n``-argument chain that is TRUE for ``op`` (equal pairs for the
    inclusive operators), with one value pushed past its neighbours on demand."""
    ascending = op in ("<", "<=")
    inclusive = op in ("<=", ">=")
    values = [i // 2 if inclusive else i for i in range(n)]
    if not ascending:
        values.reverse()
    if violation_at is not None:
        values[violation_at] = -1 if ascending else n + 10
    return {op: values}


class TestLongChainsAreLengthSafe:
    """C5: a chained comparison recursed once per argument, so a TRUE chain of
    1000 or more arguments hit ``RecursionError`` and silently became False."""


_ARITHMETIC_CALLS = {
    "+": lambda x, y: {"+": [x, y]},
    "-": lambda x, y: {"-": [x, y]},
    "*": lambda x, y: {"*": [x, y]},
    "/": lambda x, y: {"/": [x, y]},
    "%": lambda x, y: {"%": [x, y]},
    "min": lambda x, y: {"min": [x, y]},
    "max": lambda x, y: {"max": [x, y]},
}


_BAD_OPERANDS = [
    "inf",
    "-inf",
    "Infinity",
    "nan",
    "NaN",
    "1_000",
    "١٠٠٠",
    "1,5",
    "0x10",
]


class TestArithmeticOperandsUseThePlainNumberRule:
    """C8: ``+ - * / % min max`` coerced with bare ``float()``, so ``"inf"``,
    ``"nan"``, ``"1_000"`` and non-ASCII digits became numbers although the
    comparisons refuse them (D-048). A refused operand is UNDEFINED, as any
    other operand that cannot compute."""

    def test_a_refused_operand_is_undefined_in_either_position(self, subtests):
        for bad in _BAD_OPERANDS:
            for op in sorted(_ARITHMETIC_CALLS):
                with subtests.test(bad=bad, op=op):
                    make = _ARITHMETIC_CALLS[op]
                    assert evaluate_logic(make(bad, 2)) is None
                    assert evaluate_logic(make(2, bad)) is None

    def test_a_refused_operand_never_satisfies_the_enclosing_comparison(self, subtests):
        for bad in _BAD_OPERANDS:
            with subtests.test(bad=bad):
                assert evaluate_logic({">": [{"+": [bad, 1]}, 5]}) is False
                assert evaluate_logic({"<": [{"*": [bad, 1]}, 5]}) is False
                assert evaluate_logic({"==": [{"max": [bad, 1]}, 1]}) is False
                assert (
                    evaluate_logic({">": [{"+": [{"var": "v"}, 1]}, 5]}, {"v": bad})
                    is False
                )

    def test_a_refused_unary_minus_is_undefined(self):
        assert evaluate_logic({"-": ["inf"]}) is None
        assert evaluate_logic({"-": ["١"]}) is None

    def test_numbers_bools_and_the_empty_forms_keep_their_results(self):
        assert evaluate_logic({"+": [1, 2.5, True]}) == pytest.approx(4.5)
        assert evaluate_logic({"-": [True, 1]}) == 0.0
        assert evaluate_logic({"*": []}) == 1.0
        assert evaluate_logic({"+": []}) == 0
        assert evaluate_logic({"min": []}) is None
        assert evaluate_logic({"max": [1, 5, "3"]}) == 5.0

    def test_division_by_zero_still_raises_its_own_error(self):
        with pytest.raises(TransitionEvaluationError):
            evaluate_logic({"/": [1, "0"]})
        with pytest.raises(TransitionEvaluationError):
            evaluate_logic({"%": [1, 0]})

    def test_the_refusal_names_no_value(self):
        with pytest.raises(ValueError) as caught:
            comparison._number("SECRET-1_000")
        assert "SECRET" not in str(caught.value)


class _CountingProbe:
    """An operand that counts every ordering comparison made against it."""

    touched = 0

    def __lt__(self, other):
        type(self).touched += 1
        return True

    __gt__ = __le__ = __ge__ = __lt__


class TestChainsStopAtTheFirstBrokenPair:
    """C5: the loop returns at the first pair that fails (no pass over the
    rest of a long chain) for every chain operator."""


class TestGetVarIndexing:
    """The indexing rules of ``get_var`` that its docstring states (audit B3.4, plan d8354ea3
    step 16): PINS of the json-logic-py behaviour, green on the parent by nature."""

    _DATA: ClassVar[dict[str, Any]] = {
        "code": "abc",
        "items": [1, 2, 3],
        "keyed": {"0": "zero-key"},
    }


class TestThePackageIsTheOneImportSurface:
    """R2-07: ``as_float`` was public and the engine imported it from the submodule."""


_ESC_UNDEF = {"+": ["x", 1]}  # arithmetic that fails, so UNDEFINED
_ESC_SCOPE = {"reduce": [[1], {"var": ""}, _ESC_UNDEF]}
_ESC_VALUE = {"current": 1, "accumulator": None}


class TestLambdaScopeNeverHandsOutUndefined:
    """``{"var": ""}`` in a ``reduce`` body returns the scope dict: an undefined
    accumulator is ``None`` there, so no result holds the sentinel at any depth."""

    def test_the_whole_scope_compares_like_an_obj_holding_null(self):
        body = {"==": [{"var": ""}, {"obj": ["current", 1, "accumulator", None]}]}
        assert evaluate_logic({"reduce": [[1], body, _ESC_UNDEF]}, {}) is True

    def test_missing_of_an_undefined_accumulator_is_unchanged(self):
        body = {"missing": ["accumulator"]}
        assert evaluate_logic({"reduce": [[1], body, _ESC_UNDEF]}, {}) == []
