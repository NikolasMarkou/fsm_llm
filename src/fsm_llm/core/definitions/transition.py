"""Transition models: options, conditions, transitions and the JsonLogic walk helpers."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from pydantic import BaseModel, Field, model_validator

from fsm_llm.constants import (
    ALLOWED_JSONLOGIC_OPERATIONS,
    CONTEXT_KEY_VISITS,
    JSONLOGIC_LAMBDA_ARGUMENT_INDEX,
    JSONLOGIC_LAMBDA_OPERATIONS,
    JSONLOGIC_RAW_ARGUMENT_OPERATIONS,
    MAX_JSONLOGIC_DEPTH,
)

from .limits import ASCII_IDENTIFIER_PATTERN, MAX_PRIORITY


class TransitionOption(BaseModel):
    """
    A possible transition option for LLM evaluation.

    Contains minimal information needed for transition decisions
    without exposing internal FSM structure.
    """

    target_state: str = Field(
        ...,
        description="Target state identifier",
        min_length=1,
        max_length=100,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )

    description: str = Field(
        ...,
        description="Human-readable description of when this transition applies",
        min_length=1,
        max_length=500,
    )

    priority: int = Field(
        default=100,
        description="Priority for this transition (lower = higher priority)",
        ge=0,
        le=MAX_PRIORITY,
    )


def _walk_logic_nodes(node: Any, _depth: int = 0) -> Iterator[tuple[str, Any]]:
    """Yield every `(operator, arguments)` pair in a JsonLogic `node`, visiting
    exactly the positions `evaluate_logic` evaluates as logic.

    A JsonLogic object is a dict whose single key is an operator mapping to its
    argument value(s): a list/tuple of arguments, or one bare argument. Each
    argument is evaluated as logic one level deeper. A list or tuple met AS an
    argument is DATA (`evaluate_logic` returns it unevaluated), so its elements,
    dicts included, are never walked; nor are the raw arguments of the
    `JSONLOGIC_RAW_ARGUMENT_OPERATIONS` (`var`, `missing`, `missing_some`).

    # DECISION plan-2026-09-21T203800-8a03483a/D-014
    # This supersedes D-007's "recurse into list/tuple ELEMENTS" clause below
    # (B9): walking data-list elements rejected `{"in":[{"var":"x"},[{"foo":1}]]}`,
    # which evaluates fine. Do NOT recurse into data lists or raw-argument
    # operators again, and do NOT drop the depth or single-key checks (B5):
    # without them over-deep or multi-key logic loads clean and is silently
    # False at every turn (`evaluate_logic` raises, the evaluator swallows it).
    # The depth bound is `evaluate_logic`'s own (every evaluated position at
    # depth > MAX_JSONLOGIC_DEPTH raises there), so load and runtime agree.
    # D-007's empty-dict rejection is kept. See decisions.md D-014.

    # DECISION plan-2026-07-21T045419-9925aa3a/D-007
    # An EMPTY dict is malformed JsonLogic (an operator object with zero operator
    # keys), so this RAISES ValueError — that is how H6 rejects both a top-level
    # `logic: {}` and a nested `{"and": [{}]}`. Do NOT "soften" this to silently
    # skip empty dicts: `logic: {}` previously meant "always fail" while
    # `logic: null` means "always pass", a silent divergence this guard closes.
    # Do NOT recurse into a dict's KEYS (they are operators, already yielded) —
    # only into its VALUES and into list/tuple ELEMENTS [superseded by D-014:
    # only an operator's ARGUMENT list is walked, never a data list]. Primitives,
    # including the literal strings in a data-list arg such as
    # `{"in":[{"var":"x"},["a","b"]]}`, are DATA not operators and are ignored
    # (false-reject trap). This
    # helper lives here, NOT in expressions.py, because expressions.py imports
    # FROM definitions.py — the reverse edge would be a circular import.
    # See decisions.md D-007.

    Contract:
        node: a JsonLogic position that `evaluate_logic` evaluates (the root
            logic dict, or one operator argument).
        _depth: the `evaluate_logic` depth of `node` (0 for the root).
    Yields: each `(operator key, raw argument value)` pair encountered, in
        traversal order. Callers: `TransitionCondition._validate_logic` (load-time operator
        allow-list) and `logic_referenced_keys` (validator gating checks).
    Raises: ValueError if an evaluated position is deeper than
        MAX_JSONLOGIC_DEPTH, or an operator dict has zero keys (D-007) or more
        than one key.
    """
    for operator, arguments, _in_lambda in _walk_logic_scoped(node, _depth, False):
        yield operator, arguments


def _walk_logic_scoped(
    node: Any, _depth: int, in_lambda: bool
) -> Iterator[tuple[str, Any, bool]]:
    """`_walk_logic_nodes` with the scope of each node: the third item is True
    when the node sits in a lambda body (argument `JSONLOGIC_LAMBDA_ARGUMENT_INDEX`
    of `map`, `filter`, `reduce`, `all`, `some`, `none`, and everything below it),
    where `var` reads the element and not a context key. The one traversal: the
    checks (depth, one key, no empty dict) are the same for both views.
    """
    if _depth > MAX_JSONLOGIC_DEPTH:
        raise ValueError(
            f"JsonLogic nesting exceeds the maximum depth ({MAX_JSONLOGIC_DEPTH})"
        )
    if not isinstance(node, dict):
        # Primitives and lists at an evaluated position are data.
        return
    if not node:
        raise ValueError("Empty JsonLogic object '{}' is not a valid condition")
    if len(node) != 1:
        raise ValueError(
            f"JsonLogic object has keys {sorted(map(str, node))}; each operator "
            "object must have exactly one key"
        )
    operator, arguments = next(iter(node.items()))
    yield operator, arguments, in_lambda
    if operator in JSONLOGIC_RAW_ARGUMENT_OPERATIONS:
        return
    if not isinstance(arguments, (list, tuple)):
        arguments = [arguments]
    is_lambda_operator = operator in JSONLOGIC_LAMBDA_OPERATIONS
    for index, argument in enumerate(arguments):
        body = is_lambda_operator and index == JSONLOGIC_LAMBDA_ARGUMENT_INDEX
        yield from _walk_logic_scoped(argument, _depth + 1, in_lambda or body)


def _logic_read_names(logic: Any) -> Iterator[Any]:
    """Yield the raw name value of every context read in `logic`: the first
    argument of `var` (None when it has none), every name of `missing` and
    `missing_some`, and the argument of the one-argument `has_context`.

    The one place that says which positions of a JsonLogic tree name a context
    key; `logic_referenced_keys` and `logic_has_unresolvable_reads` read it, so
    the two cannot disagree. A yielded value is whatever the definition holds
    (a string, a computed `{"cat": ...}` dict, a number); the callers judge it.
    A read inside a lambda body (`map`, `filter`, `reduce`, `all`, `some`,
    `none`) is a read of the element, never of the context, and is not yielded;
    the array argument and the `reduce` initial value are outer scope and are.
    Raises ValueError exactly when `_walk_logic_nodes` does.
    """
    for operator, arguments, in_lambda in _walk_logic_scoped(logic, 0, False):
        if in_lambda:
            continue
        args = list(arguments) if isinstance(arguments, (list, tuple)) else [arguments]
        if operator == "var":
            yield args[0] if args else None
        elif operator == "missing":
            for arg in args:
                yield from arg if isinstance(arg, (list, tuple)) else [arg]
        elif operator == "missing_some" and len(args) == 2:
            names = args[1]
            yield from names if isinstance(names, (list, tuple)) else [names]
        elif operator == "has_context" and len(args) == 1:
            yield args[0]


def logic_referenced_keys(logic: Any) -> set[str]:
    """Return the top-level context keys a JsonLogic expression reads.

    A key counts when it is named literally by `var` (a dotted path counts as
    its first segment: `profile.email` reads `profile`), by `missing` /
    `missing_some`, or by the one-argument `has_context` shorthand. A value
    that only appears as a compared literal is not a reference, and a computed
    name (`{"var": {"cat": ...}}`) cannot be resolved statically and is skipped
    (`logic_has_unresolvable_reads` reports it).

    Contract:
        logic: a `TransitionCondition.logic` value (dict, or None/falsy).
    Returns: the set of referenced first-segment key names (empty for None).
    Raises: ValueError exactly when `_walk_logic_nodes` does (malformed logic,
        which the loader already rejects).
    """
    if not logic:
        return set()
    return {
        name.split(".", 1)[0]
        for name in _logic_read_names(logic)
        if isinstance(name, str) and name
    }


# DECISION plan-2026-12-08T081741-86494fb1/D-014
# Do NOT judge a model-written expression by first segments alone: `{"var": "cfg.api_key"}` reads
# `cfg` and hands the credential on. Do NOT skip lambda bodies either (`{"var": "api_key"}` under
# `map` reads that field of every element).
def logic_model_reads(logic: Any, *, visits: bool = True) -> set[str]:
    """The names a model-written expression is judged by (V7, synthesis G5 and the `call.eval`
    gate): `logic_referenced_keys` plus EVERY segment of every `var` path, lambda bodies
    included, so `cfg._hidden` is judged as `_hidden` too and `cfg.api_key` as `api_key`.

    Contract: `logic` is a condition, a `set` or a `call` input expression (any value; falsy
    reads nothing). With `visits` false a path into `visits` is left out: the visit counter is
    the engine's to give. Returns: a set of names. A `var` of a whole object (`{"var": "cfg"}`)
    is not seen through: what the object holds is known only at run time.
    Raises: ValueError exactly when `_walk_logic_nodes` does.
    """
    paths = list(logic_referenced_keys(logic))
    if not logic:
        return set()
    for operator, arguments in _walk_logic_nodes(logic):
        listed = isinstance(arguments, (list, tuple))
        path = next(iter(arguments), None) if listed else arguments
        if operator == "var" and isinstance(path, str):
            paths.append(path)
    names: set[str] = set()
    for path in paths:
        parts = [part for part in path.split(".") if part]
        if parts and (visits or parts[0] != CONTEXT_KEY_VISITS):
            names.update(parts)
    return names


def logic_has_unresolvable_reads(logic: Any) -> bool:
    """Say whether `logic` reads a context key whose name cannot be resolved
    statically: a computed name (`{"var": {"cat": ...}}`), an empty name, a
    non-string name, a name with a leading dot (`.a`), or a `var` with no
    argument. Fails closed: such a read may touch any key, so an analysis that
    needs the exact key set must treat the whole expression as unknown.

    Only the positions `logic_referenced_keys` reads are judged: the raw
    arguments of `var`, `missing` and `missing_some` (a default value, say) and
    data lists are not logic, so a dict inside them never counts.

    Contract:
        logic: a `TransitionCondition.logic` value (dict, or None/falsy).
    Returns: True when any read name is unresolvable; False for None/falsy.
    Raises: ValueError exactly when `_walk_logic_nodes` does.
    """
    if not logic:
        return False
    return any(
        not isinstance(name, str) or not name or name.startswith(".")
        for name in _logic_read_names(logic)
    )


def logic_has_extra_negation_operands(logic: Any) -> bool:
    """True when a `!` or `!!` node of `logic` holds two or more operands.

    `!` reads only its first operand, so the second does nothing; `!!` with more than
    one operand is always false (`bool()` refuses the extra arguments). Contract: `logic`
    is a `TransitionCondition.logic` value; None or malformed logic is False.
    """
    try:
        return any(
            op in ("!", "!!") and isinstance(args, (list, tuple)) and len(args) > 1
            for op, args in _walk_logic_nodes(logic)
        )
    except ValueError:
        return False


def check_logic_operators(logic: Any) -> None:
    """Raise ``ValueError`` unless `logic` is well-formed JsonLogic over the allow-list.

    The one load-time rule of a JsonLogic expression, read by `TransitionCondition` (a gate)
    and by the `set` expressions of a state: an empty or multi-key operator object, nesting
    deeper than `MAX_JSONLOGIC_DEPTH` and an operator outside `ALLOWED_JSONLOGIC_OPERATIONS`
    are refused (`_walk_logic_nodes` raises the first two). Contract: `logic` is any value; a
    primitive or a list is data and passes. Never mutates it.
    """
    unknown = sorted(
        {
            op
            for op, _arguments in _walk_logic_nodes(logic)
            if op not in ALLOWED_JSONLOGIC_OPERATIONS
        }
    )
    if unknown:
        raise ValueError(
            f"Unsupported JsonLogic operator(s): {unknown}. "
            f"Allowed: {sorted(ALLOWED_JSONLOGIC_OPERATIONS)}"
        )


class TransitionCondition(BaseModel):
    """
    Enhanced transition condition with evaluation capabilities.

    Supports both simple key-based and complex JsonLogic conditions.
    """

    description: str = Field(
        ...,
        description="Human-readable description of this condition",
        min_length=1,
        max_length=500,
    )

    requires_context_keys: list[str] | None = Field(
        default=None,
        description=(
            "Context keys required for evaluation; a key that is absent, None "
            "or an empty string is missing and fails the condition"
        ),
    )

    logic: dict[str, Any] | None = Field(
        default=None, description="JsonLogic expression for complex evaluation"
    )

    evaluation_priority: int = Field(
        default=100,
        description="Priority for condition evaluation (lower = earlier)",
        ge=0,
        le=MAX_PRIORITY,
    )

    @model_validator(mode="after")
    def _validate_logic(self) -> TransitionCondition:
        """Reject an empty/nested-empty (H6), non-allow-listed-operator (H8),
        multi-key or over-deep (B5, D-014) `logic` dict at LOAD time, so `API.from_file` and `fsm-llm-validate`
        both fail on a malformed condition instead of blowing up mid-conversation.

        # DECISION plan-2026-07-21T045419-9925aa3a/D-007
        # Raise a plain ValueError (surfaces as pydantic error type `value_error`,
        # already promoted to ERROR by validator.py's allow-list) so the
        # validator/loader agreement IFF is preserved. Do NOT switch this to a
        # different exception type or add `extra="forbid"` — either would break
        # `test_constraint_sweep_validator_agrees_with_loader`. `logic is None`
        # (absent) stays valid: it means "pass if required keys present".
        # See decisions.md D-007.
        """
        if self.logic is None:
            return self
        check_logic_operators(self.logic)
        return self


class Transition(BaseModel):
    """
    Enhanced transition definition with evaluation metadata.

    Supports priority-based and condition-based transition logic.
    """

    target_state: str = Field(
        ...,
        description="Target state identifier",
        min_length=1,
        max_length=100,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )

    description: str = Field(
        ...,
        description="When this transition should occur",
        min_length=1,
        max_length=500,
    )

    conditions: list[TransitionCondition] | None = Field(
        default=None, description="Conditions that must be satisfied"
    )

    priority: int = Field(
        default=100,
        description="Priority for transition selection",
        ge=0,
        le=MAX_PRIORITY,
    )

    llm_description: str | None = Field(
        None,
        description="Description for LLM when choosing between transitions",
        max_length=300,
    )
