# core/expressions

Path: `src/fsm_llm/core/expressions`
Purpose: Pure, bounded JsonLogic evaluator for FSM transition conditions, state expressions, call inputs and template expansion.

## Scope

- In: `evaluate_logic`, the operator implementations, dotted-path lookup, the "missing" predicate, and the None / UNDEFINED semantics.
- Out: the allow-list and all bounds (defined in `src/fsm_llm/constants.py`), load-time validation and read-key walks of expressions (`src/fsm_llm/core/definitions/transition.py`), choosing a transition winner (`src/fsm_llm/core/transition_evaluator.py`), coercion of extracted field values (`src/fsm_llm/core/coerce.py`, deliberately a different numeric rule).
- Part of the layer package `fsm_llm.core` (bottom layer). It imports only `fsm_llm.constants`, `fsm_llm.logging`, `fsm_llm.core.definitions` (for `TransitionEvaluationError`), its own modules and the standard library.

## Architecture

```mermaid
flowchart TD
    A[evaluate_logic logic, data, _depth] -->|_depth == 0| B[set _WORK ContextVar counter]
    A -->|_depth > 0| C[_evaluate_logic]
    B --> C
    C -->|depth > MAX_JSONLOGIC_DEPTH| E[raise TransitionEvaluationError]
    C -->|not a dict| R[return value as is]
    C -->|empty dict| N[warn, return None]
    C -->|more than one key or operator not allowed| E
    C --> K[_charge one unit of work]
    K -->|in _data_operators| D[var missing missing_some has_context context_length map filter reduce all some none]
    K -->|in _SHORT_CIRCUIT_OPERATORS| S[_evaluate_short_circuit: and or if]
    K -->|otherwise| G[evaluate every argument]
    G --> U{any operand UNDEFINED?}
    U -->|yes, comparison equality or membership| RF[return False]
    U -->|yes, arithmetic| RU[return UNDEFINED]
    U -->|yes, any other operator| RN[replace UNDEFINED operands with None]
    U -->|no| NC{any operand None?}
    RN --> NC
    NC -->|yes, ordering| RF
    NC -->|yes, arithmetic| RU
    NC -->|otherwise| O[call the function from operations with args]
    O -->|TransitionEvaluationError| E
    O -->|other Exception, arithmetic| V[log, return UNDEFINED]
    O -->|other Exception, rest| F[log, return False]
    B -.->|top-level UNDEFINED| Z[returned as None]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public surface, static `__all__` | Docstring is the specification of the None / UNDEFINED / missing rules |
| `evaluator.py` | `evaluate_logic`, `_evaluate_logic`, `_evaluate_short_circuit`, `_data_operators`, lambda operators, `_op_has_context`, `_op_context_length`, `_WORK` counter | Read the `# DECISION` anchors (D-006, D-013, D-048, D-054, D-007) before editing dispatch |
| `access.py` | `get_var`, `is_missing`, `missing`, `missing_some`, `_op_var`, `_op_missing`, `_op_missing_some` | `is_missing` is the one missing predicate |
| `comparison.py` | `soft_equals`, `hard_equals`, `less`, `less_or_equal`, `greater`, `greater_or_equal`, `as_float`, `_number`, `_numeric_equal`, `_PLAIN_NUMBER_RE` | `_PLAIN_NUMBER_RE` (ASCII) is the one numeric-string grammar |
| `arithmetic.py` | `_safe_div`, `_safe_mod`, `_minus` | Operands go through `comparison._number` |
| `arrays.py` | `merge`, `obj`, `is_array`, `check_result_items` | `is_array` is list or tuple only |
| `logic_and_text.py` | `cat`, `_membership`, `_logical_not`, `_type_names` | `_type_names` is how operands are described in logs |
| `registry.py` | `operations` table, `_SHORT_CIRCUIT_OPERATORS` | Raises `RuntimeError` at import if `and`/`or`/`if` appear in `operations` |
| `undefined.py` | `_UNDEFINED` sentinel and the three operator sets applying it | Falsy, module-private |

## Public interface

Import from `fsm_llm.core.expressions` (`__all__`); `evaluate_logic` is also re-exported by `fsm_llm`.

- `evaluate_logic(logic: Any, data: dict[str, Any] | None = None, _depth: int = 0) -> Any`
- `get_var(data: dict[str, Any], var_name: str, not_found: Any = None) -> Any`
- `is_missing(data: dict[str, Any], var_name: Any) -> bool`: absent, `None` or `""`.
- `missing(data: dict[str, Any], *args: Any) -> list[str]`
- `missing_some(data: dict[str, Any], min_required: int, args: list[str]) -> list[str]`
- `soft_equals(a, b) -> bool`, `hard_equals(a, b) -> bool`
- `less`, `less_or_equal`, `greater`, `greater_or_equal`: `(a, b, *args) -> bool`, chained over adjacent pairs with early exit.
- `as_float(value: Any) -> Any`: `float(value)`, or the same `int` on `OverflowError`; other `float()` errors propagate.
- `cat(*args: Any) -> str`
- `operations: dict[str, Callable[..., Any]]`: eager operators only.

Known consumers: `core/transition_evaluator.py` (`evaluate_logic`, `is_missing`), `core/definitions/expand.py`, `engine/turn/arrival.py`, `engine/api/eval_run.py`, `engine/kinds/call_inputs.py` (`evaluate_logic`), `engine/kinds/conversation/fields.py` (`as_float`), `synthesis/simulation.py` (`is_missing`).

## Data shapes

Expression: a dict with exactly one key (the operator); the value is one argument or a list/tuple of arguments. Any non-dict value is a literal.

Dispatch tables (every allowed operator is in exactly one):

| Table | Operators | Argument handling |
| --- | --- | --- |
| `evaluator._data_operators` | `var`, `missing`, `missing_some`, `has_context`, `context_length`, `map`, `filter`, `reduce`, `all`, `some`, `none` | Receive raw args and data. `var`, `missing`, `missing_some` never evaluate args (including the `var` default). Lambda ops evaluate arg 0 in outer scope and arg 1 per element |
| `registry._SHORT_CIRCUIT_OPERATORS` | `and`, `or`, `if` | Lazy; return the decisive operand value; `and: []` is True, `or: []` is False, `if` without a match or default is None |
| `registry.operations` | `==` `===` `!=` `!==` `<` `<=` `>` `>=` `!` `!!` `in` `contains` `+` `-` `*` `/` `%` `min` `max` `cat` `merge` `obj` | All args evaluated first |

Bounds (from `fsm_llm.constants`): `MAX_JSONLOGIC_DEPTH = 50`, `MAX_JSONLOGIC_ITERATIONS = 10_000`, `MAX_JSONLOGIC_RESULT_ITEMS = 1_000`, `MAX_JSONLOGIC_RESULT_CHARS = 100_000` (checked on a string accumulator of `reduce`), `JSONLOGIC_LAMBDA_ARGUMENT_INDEX = 1`.

## Invariants and constraints

- A `var` miss is `None`, never UNDEFINED.
- At `_depth == 0`, `evaluate_logic` replaces a result that is itself `_UNDEFINED` with `None`, and `map` replaces an element result that is `_UNDEFINED` with `None`. There is no deep conversion: `_UNDEFINED` nested inside a returned container can leave the evaluator. Example: `{"reduce": [[1, 2], {"if": [{"==": [{"var": "current"}, 1]}, {"+": ["x", 1]}, {"var": ""}]}]}` returns `{"current": 2, "accumulator": <undefined>}`. The docstring of `_Undefined` in `undefined.py` states the stronger rule; the code does not enforce it.
- An UNDEFINED operand gives False for `==` `!=` `===` `!==` `<` `<=` `>` `>=` `in` `contains`, UNDEFINED for `+` `-` `*` `/` `%` `min` `max`, and is replaced by `None` for other eager operators.
- A `None` operand gives False for `<` `<=` `>` `>=` and UNDEFINED for arithmetic. `==`/`!=` are not short-circuited by None: `null == null` is True; `None` against a string is False.
- A failed arithmetic operator returns UNDEFINED, not False: False would be read as 0 by an enclosing comparison.
- `and`/`or`/`if` stay lazy so guards like `x != 0 and 100/x < 5` work. Never add them to `operations`.
- `soft_equals`: two strings compare case-insensitively and are never numerically coerced; a bool against a string compares lowercased `str()`; a bool against another non-None value compares by `bool()`.
- `<=` and `>=` keep the `_numeric_equal` term (`"01" <= "1"` is True). `==` must not get it for two strings.
- Numeric strings must match `_PLAIN_NUMBER_RE`. Ordering and arithmetic strip surrounding whitespace first; `_numeric_equal` does not. Do not use bare `float()` on strings (`"inf"`, `"nan"`, `"1_000"`).
- Comparison chains are loops, not recursion, and stop at the first failing pair.
- Lambda bodies see only the element (or `{"current", "accumulator"}`), never the context. `core/definitions/transition.py` relies on this when it skips bodies in its read-key walk.
- Work is counted per top-level call in the `_WORK` ContextVar (set at depth 0, reset in `finally`); each operator evaluation and each lambda invocation is one unit.
- Log lines and `merge`/`obj` error texts carry operator names, counts, positions, type names or exception class names. Operand values (user text, credentials) and `{e}` of a caught operator exception must not be logged.
- `get_var` indexing is Python-like on purpose: numeric segments index strings and lists, negative indexes count from the end.
- `%` is Python floored modulo (sign of the divisor). Kept on purpose.

## Dependencies

- `fsm_llm.constants`: allow-list, bounds, lambda argument index.
- `fsm_llm.core.definitions`: `TransitionEvaluationError`.
- `fsm_llm.logging`: `logger`.
- No third-party packages beyond what those import.

## Failure modes

- `TransitionEvaluationError`: depth exceeded, operation count exceeded, operator not in the allow-list, dict with more than one key, division or modulo by zero (on an evaluated path with non-None operands), wrong argument count of a lambda operator, `missing_some` with a non-integer minimum or a names argument that is not a list, tuple, str or dict, `obj` with an odd count, a non-string or empty key or a duplicate key, `map`/`filter`/`merge`/`obj` results over `MAX_JSONLOGIC_RESULT_ITEMS`, `reduce` string accumulator over `MAX_JSONLOGIC_RESULT_CHARS`.
- Other exceptions from a function in `operations`: caught, one WARNING, result is UNDEFINED for arithmetic and False otherwise. The `_data_operators` and short-circuit paths are not inside that `try`.
- Logged and neutral, no raise: empty dict `{}` (None), `var` with no arguments (None), `var` with more than 2 arguments (extra ignored), `missing_some` with an argument count other than 2 (`[]`), `has_context` with bad arity or non-string key (False), `context_length` with bad arity or non-dict object (0), `!` with more than one operand (negates the first).
- `min`/`max` with no arguments return None.

## Working here

- Adding an operator: add it to `ALLOWED_JSONLOGIC_OPERATIONS` in `src/fsm_llm/constants.py` and to exactly one of `operations`, `_data_operators` or `_SHORT_CIRCUIT_OPERATORS`. `TestOperatorSweep` in `tests/test_fsm_llm/test_expressions.py` pins this. Decide its membership in the sets of `undefined.py`.
- An operator that takes raw arguments or a lambda body also needs `JSONLOGIC_RAW_ARGUMENT_OPERATIONS` or `JSONLOGIC_LAMBDA_OPERATIONS` in `constants.py` kept in step, because the load-time walk in `core/definitions/transition.py` reads them.
- Keep operators pure: no clock, no I/O, no model call. Bound anything that builds a collection or a string.
- New public names go in `__init__.py` `__all__`; the repo's public API snapshot is regenerated with `make api-snapshot`.
- `# DECISION plan-.../D-NNN` comments state what not to do. Keep them with the code they guard; `tests/fixtures/anchor_multiset.json` tracks them.
- Semantics changes alter how deployed FSM definitions route. Write a test that fails before the change.
- Tests, from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_expressions.py \
    tests/test_fsm_llm/test_one_graph_array_ops.py tests/test_fsm_llm/test_one_graph_obj.py
```
