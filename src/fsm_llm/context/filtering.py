"""Context filtering: the shared depth-bounded context-tree filter (``filter_context_tree``) and
the redaction of leaves that are not JSON-native, also as a ``json.dumps`` ``default=`` hook.

The redaction walk by key name is ``fsm_llm.core.redaction``.
"""

from __future__ import annotations

import datetime
import decimal
import uuid
from collections.abc import Callable
from typing import Any

from fsm_llm.constants import (
    CONTEXT_FILTER_CYCLIC_WORK_FACTOR,
    MAX_CONTEXT_FILTER_NODES,
)
from fsm_llm.core.definitions import FSMError

# --------------------------------------------------------------
# Depth-bounded context-filter tree walker
# --------------------------------------------------------------

# Sentinels for a value the walker itself drops, keyed to the ``on_drop``
# reason reported for it. Module-private -- callers never see these values,
# only the filtered result and the reason string.
_TOO_DEEP = object()
_CYCLE = object()
_DROP_REASONS = ((_TOO_DEEP, "too_deep"), (_CYCLE, "cycle"))


class ContextFilterError(FSMError, ValueError):
    """``filter_context_tree`` refused a cyclic input aliased past its work ceiling.

    Raised instead of returning a partial value.
    """


def _cycle_reaching_containers(source: Any) -> tuple[set[int], int]:
    """Return ``(reaching, distinct_items)`` for the dict/list/tuple graph under *source*.

    ``reaching`` holds the ``id()`` of every container that lies on a cycle or
    can reach one; the subtree of every other container is acyclic.
    ``distinct_items`` is the summed length of every DISTINCT container.
    Iterative Tarjan SCC, linear in the distinct graph; never calls anything on
    a leaf.
    """
    containers = (dict, list, tuple)
    index: dict[int, int] = {}
    low: dict[int, int] = {}
    on_stack: set[int] = set()
    scc: list[int] = []
    # `hot`: the container has an edge into its own SCC-in-progress (a cycle)
    # or into a finished container that reaches one.
    hot: set[int] = set()
    reaching: set[int] = set()
    distinct_items = 0
    stack: list[tuple[int, Any]] = []

    def _enter(node: Any) -> None:
        nonlocal distinct_items
        node_id = id(node)
        index[node_id] = low[node_id] = len(index)
        on_stack.add(node_id)
        scc.append(node_id)
        distinct_items += len(node)
        children = node.values() if isinstance(node, dict) else node
        stack.append((node_id, iter(children)))

    _enter(source)
    while stack:
        node_id, children = stack[-1]
        descended = False
        for child in children:
            if not isinstance(child, containers):
                continue
            child_id = id(child)
            if child_id not in index:
                _enter(child)
                descended = True
                break
            if child_id in on_stack:
                low[node_id] = min(low[node_id], index[child_id])
                hot.add(node_id)
            elif child_id in reaching:
                hot.add(node_id)
        if descended:
            continue
        stack.pop()
        if low[node_id] == index[node_id]:
            members = []
            while True:
                member = scc.pop()
                on_stack.discard(member)
                members.append(member)
                if member == node_id:
                    break
            if len(members) > 1 or any(member in hot for member in members):
                reaching.update(members)
        if stack:
            parent_id = stack[-1][0]
            low[parent_id] = min(low[parent_id], low[node_id])
            if node_id in on_stack or node_id in reaching:
                hot.add(parent_id)
    return reaching, distinct_items


def _drop_reason(value: Any) -> str | None:
    """The ``on_drop`` reason for a walker sentinel (identity, never ``==``)."""
    for sentinel, reason in _DROP_REASONS:
        if value is sentinel:
            return reason
    return None


# The leaf types a prompt can render faithfully (``json.dumps`` without
# ``default=``). Containers (dict/list/tuple) are walked, never leaves.
_JSON_NATIVE_LEAF_TYPES = (str, int, float, bool)

# Stdlib value scalars whose ``str()`` IS the value (an ISO date, a number, a
# UUID) and carries no attribute fields. EXACT types only: a subclass can
# override ``__str__``.
_VALUE_SCALAR_TYPES = frozenset(
    {
        datetime.date,
        datetime.datetime,
        datetime.time,
        datetime.timedelta,
        decimal.Decimal,
        uuid.UUID,
    }
)


def redact_non_json_leaf(value: Any) -> Any:
    """Return *value* if it is a JSON-native leaf, else a type-name placeholder.

    ``None`` and instances of ``str``, ``int``, ``float`` and ``bool`` are returned
    unchanged, as are values whose EXACT type is a stdlib value scalar (a date,
    time, timedelta, ``Decimal`` or ``UUID``). Anything else becomes
    ``"<redacted:TypeName>"``.

    Redact, never drop (the model still learns the key exists), and never call
    ``str()`` or ``repr()`` on *value*: an object's ``__str__`` can carry its secret
    fields past every key filter. Never raises.
    """
    # The stdlib value scalars stay (a date in context is ordinary data): do NOT widen this to `isinstance` or to types with a "safe-looking" `__str__`.
    if (
        value is None
        or isinstance(value, _JSON_NATIVE_LEAF_TYPES)
        or type(value) in _VALUE_SCALAR_TYPES
    ):
        return value
    return f"<redacted:{type(value).__name__}>"


def redacting_json_default(value: Any) -> str:
    """``json.dumps`` ``default=`` hook for context or trace values leaving the process.

    Returns ``str(value)`` only for an exact stdlib value scalar (the keep-set
    of ``redact_non_json_leaf``), else ``"<redacted:TypeName>"``. Never raises.
    """
    # Do NOT go back to `default=str` (an object's `__str__` carried a secret to disk, a prompt and the dashboard) and do NOT copy the scalar type set here: reuse the leaf hook.
    redacted = redact_non_json_leaf(value)
    return str(value) if redacted is value else redacted


def filter_context_tree(
    source: dict[Any, Any],
    max_depth: int,
    should_drop: Callable[[Any, Any, str], str | None],
    on_drop: Callable[[str, str], None] = lambda _path, _reason: None,
    leaf: Callable[[Any], Any] | None = None,
) -> dict[Any, Any]:
    """Recursively filter a mapping's keys, bounded at ``max_depth``.

    The walker owns only the recursion shape, never a caller's policy.

    - ``source`` is rebuilt into a new dict, never mutated in place.
    - ``should_drop(key, value, full_key) -> reason | None`` is called once per key
      at every mapping level. A reason drops the key (its value is never visited).
    - ``on_drop(full_key, reason)`` is called for every drop. The walker's own
      reasons are the literal strings ``"too_deep"`` and ``"cycle"``.
    - ``leaf(value) -> value`` is applied to every kept non-container value.
    - Depth: the top-level mapping is depth 0 and a nested container sits one level
      deeper than its parent. One deeper than ``max_depth`` is dropped, never
      returned unfiltered.
    - A container already on the ACTIVE recursion path (a cycle) is dropped; a
      shared acyclic one is kept at every occurrence (never a global ``seen`` set).
    - Never truncates: no node budget. A container that cannot reach a cycle is
      memoised per ``(container, depth)``; one that can is walked per path, and
      past the work ceiling the call raises ``ContextFilterError``.
    """
    # A plain dict of leaves skips only the pre-scan: do NOT widen this to Mapping or dict subclasses (the pre-scan walks their keys) or add a truncating shortcut.
    reaching: set[int]
    if type(source) is dict and not any(
        isinstance(value, (dict, list, tuple)) for value in source.values()
    ):
        reaching, distinct_items = set(), len(source)
    else:
        reaching, distinct_items = _cycle_reaching_containers(source)
    active: set[int] = set()
    # (id, depth) -> filtered value, for containers that reach no cycle.
    memo: dict[tuple[int, int], Any] = {}
    remaining = [
        MAX_CONTEXT_FILTER_NODES + CONTEXT_FILTER_CYCLIC_WORK_FACTOR * distinct_items
    ]

    def _filter_value(value: Any, path: str, depth: int) -> Any:
        if not isinstance(value, (dict, list, tuple)):
            return value if leaf is None else leaf(value)
        if depth > max_depth:
            return _TOO_DEEP
        if id(value) in active:
            return _CYCLE
        memoisable = id(value) not in reaching
        memo_key = (id(value), depth)
        if memoisable and memo_key in memo:
            return memo[memo_key]
        if not memoisable:
            remaining[0] -= len(value) + 1
            if remaining[0] < 0:
                raise ContextFilterError(
                    "context has cyclic references aliased too heavily to "
                    f"filter (more than {CONTEXT_FILTER_CYCLIC_WORK_FACTOR}x "
                    "its distinct size); refusing to return a partial value"
                )
        active.add(id(value))
        try:
            if isinstance(value, dict):
                filtered: Any = _filter_mapping(value, path, depth)
            else:
                items = []
                for index, item in enumerate(value):
                    element_path = f"{path}[{index}]"
                    filtered_item = _filter_value(item, element_path, depth + 1)
                    dropped = _drop_reason(filtered_item)
                    if dropped is not None:
                        on_drop(element_path, dropped)
                        continue
                    items.append(filtered_item)
                filtered = tuple(items) if isinstance(value, tuple) else items
        finally:
            active.discard(id(value))
        if memoisable:
            memo[memo_key] = filtered
        return filtered

    def _filter_mapping(
        mapping: dict[Any, Any], path: str, depth: int
    ) -> dict[Any, Any]:
        result: dict[Any, Any] = {}
        for key, value in mapping.items():
            full_key = f"{path}.{key}" if path else str(key)
            reason = should_drop(key, value, full_key)
            if reason is not None:
                on_drop(full_key, reason)
                continue
            filtered = _filter_value(value, full_key, depth + 1)
            dropped = _drop_reason(filtered)
            if dropped is not None:
                on_drop(full_key, dropped)
                continue
            result[key] = filtered
        return result

    active.add(id(source))
    return _filter_mapping(source, "", 0)
