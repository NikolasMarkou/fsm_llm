# expressions

This package (`src/fsm_llm/core/expressions/`, import path `fsm_llm.core.expressions`) evaluates JsonLogic. JsonLogic is a way to write a logical expression as a JSON object, for example `{"==": [{"var": "status"}, "vip"]}`. It is part of the bottom layer (`core`) of FSM-LLM, a framework that runs chatbots described as finite state machines (FSMs) stored in JSON files.

## What it is for

An FSM file says when the bot moves from one state to the next. Those rules must live in the JSON file, so they cannot be Python code. This package runs them against the conversation's context (a dict of the values collected so far). It makes no model call and reads nothing but the data it is given. Only a fixed list of operators is allowed, and the nesting depth, the amount of work and the size of built results are all bounded.

## How it works

```text
            evaluate_logic(logic, data)
                        │
                        ▼
             ┌─────────────────────┐   not a dict
             │ one operator object │──────────────> returned as is
             │ allowed? in bounds? │
             └─────────────────────┘
                        │
       ┌────────────────┼────────────────┐
       ▼                ▼                ▼
 ┌────────────┐   ┌────────────┐   ┌────────────┐
 │ data ops   │   │ and or if  │   │ all others │
 │ var, map,  │   │ evaluate   │   │ evaluate   │
 │ missing... │   │ only what  │   │ every arg, │
 │ raw args   │   │ is needed  │   │ then apply │
 └────────────┘   └────────────┘   └────────────┘
       │                │                │
       └────────────────┼────────────────┘
                        ▼
              result (True, False,
              a value, or None)
```

An expression is a dict with exactly one key. The key is the operator and the value is its argument or list of arguments. Arguments can themselves be expressions, so evaluation is recursive.

## Operators

The 36 allowed operators are listed in `ALLOWED_JSONLOGIC_OPERATIONS` in `src/fsm_llm/constants.py`:

- Context access: `var`, `missing`, `missing_some`, `has_context`, `context_length`
- Logic: `and`, `or`, `if`, `!`, `!!`
- Comparison: `==`, `!=`, `===`, `!==`, `<`, `<=`, `>`, `>=`
- Membership: `in`, `contains`
- Arithmetic: `+`, `-`, `*`, `/`, `%`, `min`, `max`
- Text: `cat`
- Arrays: `map`, `filter`, `reduce`, `all`, `some`, `none`, `merge`
- Objects: `obj`

## Files

- `__init__.py` - the public surface (`__all__`) and the written rules for unset values.
- `evaluator.py` - `evaluate_logic`, the work counter, `and`/`or`/`if`, the array lambda operators, `has_context`, `context_length`.
- `access.py` - `get_var` (dotted path lookup), `is_missing`, `missing`, `missing_some`.
- `comparison.py` - equality and ordering operators, and the rule for when a string counts as a number.
- `arithmetic.py` - division, modulo and minus.
- `arrays.py` - `merge`, `obj` and the result size check.
- `logic_and_text.py` - `!`, `in`/`contains`, `cat`.
- `registry.py` - the `operations` table that maps eagerly evaluated operators to functions.
- `undefined.py` - the private "could not compute" value and which operators treat it how.

## How to use it

From the repository root, with `.venv/bin/python`:

```python
from fsm_llm.core.expressions import evaluate_logic

logic = {
    "and": [
        {"==": [{"var": "customer.status"}, "vip"]},
        {">=": [{"var": "order.total"}, "50"]},
    ]
}
evaluate_logic(logic, {"customer": {"status": "VIP"}, "order": {"total": "50.0"}})
# True

evaluate_logic({"<": [{"-": [{"var": "total"}, {"var": "discount"}]}, 100]}, {"total": 150})
# False: discount is unset, so the subtraction cannot be computed

evaluate_logic({"map": [{"var": "xs"}, {"*": [{"var": ""}, 2]}]}, {"xs": [1, 2, 3]})
# [2.0, 4.0, 6.0]
```

Tests:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_expressions.py \
    tests/test_fsm_llm/test_one_graph_array_ops.py tests/test_fsm_llm/test_one_graph_obj.py
```

## Things to know

- A key that is not in the data reads as `None`. "Unset" and "explicitly null" behave the same.
- `<`, `<=`, `>`, `>=` are `False` if any operand is `None`. `null == null` is `True`.
- Arithmetic on an unset or non-numeric value (such as `"N/A"`) gives a private UNDEFINED value. Every comparison, equality and membership test on it is `False`. If it is the final result, you get `None`.
- `==` ignores the case of two strings (`"Yes" == "yes"`). Use `===` for an exact match.
- `"01" == "1"` is `False` (ids and zip codes), but `"01" <= "1"` and `"01" >= "1"` are `True`.
- `"inf"`, `"nan"` and `"1_000"` are not numbers here.
- Inside `map`, `filter`, `all`, `some`, `none` the only data is the current element; inside `reduce` it is `{"current": ..., "accumulator": ...}`. The body cannot read the outer context.
- `%` follows Python, not JavaScript: `{"%": [-7, 3]}` is `2.0`.
- Limits: nesting depth 50, 10,000 operations per call, 1,000 items in a built array or object, 100,000 characters in a string accumulator of `reduce`.
- Some failures raise `TransitionEvaluationError` (for example a disallowed operator or division by zero). Most other operator errors are logged and give `False`.
