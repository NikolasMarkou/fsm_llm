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

    Only an operator's argument list is walked, never a data list or a raw-argument operator, and the depth and single-key checks stay so that load and ``evaluate_logic`` agree.

    Raises ValueError for a position deeper than MAX_JSONLOGIC_DEPTH, an empty operator
    dict (malformed JsonLogic, never skipped) or one with more than one key.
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

    The one place that says which positions of a JsonLogic tree name a context key. A
    yielded value is whatever the definition holds (a string, a computed dict, a
    number); the callers judge it. A read inside a lambda body is a read of the
    element and is not yielded; the array argument and the `reduce` initial value are
    outer scope and are. Raises ValueError exactly when `_walk_logic_nodes` does.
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
    """The top-level context keys a JsonLogic expression reads (empty for None).

    A key counts when it is named literally by `var` (a dotted path counts as its first
    segment: `profile.email` reads `profile`), by `missing` or `missing_some`, or by the
    one-argument `has_context`. A computed name (`{"var": {"cat": ...}}`) is skipped
    (`logic_has_unresolvable_reads` reports it). Raises ValueError for malformed logic.
    """
    if not logic:
        return set()
    return {
        name.split(".", 1)[0]
        for name in _logic_read_names(logic)
        if isinstance(name, str) and name
    }


def logic_read_paths(logic: Any) -> set[str]:
    """The full path of every literal ``var`` of a JsonLogic expression, lambda bodies
    included (empty for None)."""
    if not logic:
        return set()
    paths = set()
    for operator, arguments in _walk_logic_nodes(logic):
        listed = isinstance(arguments, (list, tuple))
        path = next(iter(arguments), None) if listed else arguments
        if operator == "var" and isinstance(path, str):
            paths.add(path)
    return paths


# A model-written expression is judged by every segment of every `var` path, lambda bodies included: `cfg.api_key` reads the credential, first segments alone miss it.
def logic_model_reads(logic: Any, *, visits: bool = True) -> set[str]:
    """The names a model-written expression is judged by (V7, synthesis G5 and the `call.eval`
    gate): `logic_referenced_keys` plus EVERY segment of every `var` path, lambda bodies
    included, so `cfg._hidden` is judged as `_hidden` too and `cfg.api_key` as `api_key`.

    With `visits` false a path into `visits` is left out: the visit counter is the engine's
    to give. A `var` of a whole object (`{"var": "cfg"}`) is not seen through. Raises
    ValueError for malformed logic.
    """
    paths = [*logic_referenced_keys(logic), *logic_read_paths(logic)]
    names: set[str] = set()
    for path in paths:
        parts = [part for part in path.split(".") if part]
        if parts and (visits or parts[0] != CONTEXT_KEY_VISITS):
            names.update(parts)
    return names


def logic_has_unresolvable_reads(logic: Any) -> bool:
    """True when `logic` reads a context key whose name cannot be resolved statically: a
    computed name (`{"var": {"cat": ...}}`), an empty or non-string name, a name with a
    leading dot, or a `var` with no argument.

    Fails closed: such a read may touch any key, so an analysis that needs the exact key
    set must treat the whole expression as unknown. Only the positions
    `logic_referenced_keys` reads are judged. Raises ValueError for malformed logic.
    """
    if not logic:
        return False
    return any(
        not isinstance(name, str) or not name or name.startswith(".")
        for name in _logic_read_names(logic)
    )


def logic_has_extra_negation_operands(logic: Any) -> bool:
    """True when a `!` or `!!` node of `logic` holds two or more operands.

    `!` reads only its first operand; `!!` with more than one is always false. None or
    malformed logic is False.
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

    The one load-time rule of a JsonLogic expression (a gate, a `set` expression): an
    empty or multi-key operator object, nesting deeper than `MAX_JSONLOGIC_DEPTH` and an
    operator outside `ALLOWED_JSONLOGIC_OPERATIONS` are refused. A primitive or a list is
    data and passes.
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


def check_named_reads(logic: Any, what: str, reads: str) -> None:
    """``ValueError`` unless *logic* is valid (`check_logic_operators`) and names every key it
    reads. *what* names the expression and *reads* its keys in the message."""
    try:
        check_logic_operators(logic)
        computed = logic_has_unresolvable_reads(logic)
    except ValueError as error:
        raise ValueError(f"{what} is not valid JsonLogic: {error}") from error
    if computed:
        raise ValueError(
            f"{what} reads a key by a computed or empty name (the {reads} must be named "
            "in the expression)"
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
        """Refuse a malformed `logic` at LOAD time (`check_logic_operators`).

        ``logic is None`` stays valid.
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
