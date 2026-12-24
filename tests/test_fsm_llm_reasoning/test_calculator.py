"""The calculator's evaluator is total: a number or a ``ValueError``, never anything else."""

from __future__ import annotations

import ast
import math

import pytest

from fsm_llm.reasoning import calculator
from fsm_llm.reasoning.calculator import (
    evaluate_expression,
)

# Every input ends in a value or a ValueError (``;`` separates the plain ones).
_PLAIN = """
9**9**9;(9**1000)**1000;10**1000 * 10**1000;2**1000 ** 1000;1e308*10;(-8)**0.5;0**-1;0.0**-1
1//0;1%0;1/0;1.0//0;True+1;0x10;0b11;1j;x;abs(1);(1).real;(lambda: 1)();f"{1}";(x:=1)
[i for i in range(3)];not 1;1<2;1 if 1 else 2;-True;+True;"a";"a"*3;b"a";None;...;1 and 2
2^3;6&3;6|3;~1;1<<5;2@3;1,2;[1];1e999;1e-999;.5;5.;3 4;1 +;;15% of 240;1,000+1;import os
__import__('os');nan;1e200**1000;10.0**1000;10**400*1.5;10**400/1;10**400//1.5
((9**100)**100)**100;(9**100)**100;2**1001;(-2)**1000;2**-1000;2**-1001;2**0.5;(-1)**0.5
(-1)**2.5;0**0;9**999 * 9**999;2**2047+2**2047;2**2048*2;2**1000*2**1000*2**1000
1e308 % 1e-308;1e308 // 1e-308;1e308 / 1e-308;1.7e308+1.7e308;-0.0;5.5//2;1/3;2/3*3
10**-1001;2**1000.5;2**-1e9;2**1e999;1.0000001**1000;10**616;10**617;3**1000;7**1000
(2**1000)**2;1e308+1e308-1e308;1e308*10-1e308*10;1e16;2.0**1000**1;1 + 1 +1+1
"""
_TEXTS = [t for line in _PLAIN.strip().splitlines() for t in line.split(";")] + [
    "9" * 4300,
    "9" * 100_000 + " + 1",
    "9" * 190 + " ** 1000",
    "0x" + "f" * 100_000,
    "0x" + "f" * 190 + " ** 1000",
    "(" * 201 + "1" + ")" * 201,
    "(" * 100_000 + "1" + ")" * 100_000,
    "-" * 1_000_000 + "1",
    "1 + " * 500_000 + "1",
    "2 ** " * 300_000 + "2",
    " " * 1_000_000 + "1",
    "1\n+ 2",
    "1 + \x00 1",
    "١ + ٢",
    "5 − 3",
    "5 × 3",
]


_REFUSED = """
15% of 240;1 +;x;abs(1);(1).real;1 < 2;'a' * 3;True + 1;-True;None;1j;2 ^ 3;1 << 5
(-8) ** 0.5;1 / 0;1 // 0;1 % 0;0 ** -1;1e999;10.0 ** 1000;10 ** 400 * 1.5;2 ** 1001
9 ** 9 ** 9;(9 ** 1000) ** 1000;10 ** 617;2 ** 1000 * 2 ** 1000 * 2 ** 48
"""


@pytest.mark.parametrize("text", _TEXTS, ids=lambda text: repr(text[:24]))
def test_every_text_gives_a_finite_number_or_a_value_error(text):
    try:
        value = evaluate_expression(text)
    except ValueError:
        return
    assert type(value) in (int, float) and abs(value) < math.inf
    str(value)  # never trips the int-to-str limit


@pytest.mark.parametrize("text", _REFUSED.strip().replace("\n", ";").split(";"))
def test_what_is_no_plain_arithmetic_is_refused(text):
    with pytest.raises(ValueError):
        evaluate_expression(text)


def test_a_power_that_cannot_fit_is_refused_before_it_is_computed(monkeypatch):
    """Computing ``(2 ** 1000) ** 1000`` takes ~0.2 s and 1 Mbit; the bound refuses it first."""
    real = calculator._OPERATORS[ast.Pow]

    def guarded(left, right):
        assert not (isinstance(left, int) and left.bit_length() * right > 4096)
        return real(left, right)

    monkeypatch.setitem(calculator._OPERATORS, ast.Pow, guarded)
    with pytest.raises(ValueError, match="out of range"):
        evaluate_expression("(2 ** 1000) ** 1000")


def _never(*_: object, **__: object) -> None:
    raise AssertionError("the text was parsed")


def test_a_text_over_the_cap_is_refused_before_it_is_parsed(monkeypatch):
    monkeypatch.setattr(calculator.ast, "parse", _never)
    with pytest.raises(ValueError, match="too long"):
        calculator.evaluate_expression("1" * (calculator.MAX_EXPRESSION_CHARS + 1))


@pytest.mark.parametrize("error", [ValueError, RecursionError, MemoryError])
def test_whatever_the_parser_raises_is_the_one_refusal(monkeypatch, error):
    def refuses(*_: object, **__: object) -> None:
        raise error("parser detail")

    monkeypatch.setattr(calculator.ast, "parse", refuses)
    with pytest.raises(ValueError, match=r"^not an arithmetic expression$"):
        calculator.evaluate_expression("1 + 1")
