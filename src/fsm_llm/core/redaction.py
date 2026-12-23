"""The redaction walk: replace secret-shaped context values before they are logged.

``redact_context`` is the walk behind the CLI context dump, the tool and field debug logs
and the event log; it replaces a matched value and keeps the key. It lives in ``core`` so
the tool layer can use it without importing ``context``, a sibling layer. Imports the kernel
only (``constants``, ``logging``).
"""

from __future__ import annotations

from fsm_llm.constants import MAX_CONTEXT_FILTER_DEPTH, is_forbidden_context_entry
from fsm_llm.logging import logger

REDACTED = "<redacted>"
CYCLE_PLACEHOLDER = "<redacted:cycle>"


class _RedactionWalk:
    """Per-call state of one ``redact_context`` walk (never shared)."""

    def __init__(self) -> None:
        self.active: set[int] = set()  # ids of containers on the current path
        # (id, depth) -> redacted result, only for subtrees that met no cycle.
        self.memo: dict[tuple[int, int], object] = {}
        self.met_cycle = False


# Duplicates the prompt filter's key-matching loop on purpose (only the regex list is shared); values are replaced, not dropped.
# The recursion is required and fails closed at `MAX_CONTEXT_FILTER_DEPTH`: a subtree too deep to inspect is redacted whole.
# A cycle becomes `CYCLE_PLACEHOLDER`; the (id, depth) memo caches only placeholder-free subtrees; never use `filter_context_tree` (it drops).
def _redact_value(value: object, depth: int, walk: _RedactionWalk) -> object:
    """Redact one context value; recurses into dicts and into lists/tuples."""
    if not isinstance(value, (dict, list, tuple)):
        return value
    if depth > MAX_CONTEXT_FILTER_DEPTH:
        return REDACTED
    node = id(value)
    if node in walk.active:
        walk.met_cycle = True
        return CYCLE_PLACEHOLDER
    memo_key = (node, depth)
    if memo_key in walk.memo:
        return walk.memo[memo_key]
    # Each subtree reports its OWN cycle flag; it is OR-ed back into the
    # parent's afterwards, so an ancestor of a placeholder is never cached.
    outer_met_cycle, walk.met_cycle = walk.met_cycle, False
    walk.active.add(node)
    if isinstance(value, dict):
        result: object = _redact_mapping(value, depth, walk)
    else:
        items = [_redact_value(item, depth + 1, walk) for item in value]
        result = tuple(items) if isinstance(value, tuple) else items
    walk.active.discard(node)
    if not walk.met_cycle:
        walk.memo[memo_key] = result
    walk.met_cycle = walk.met_cycle or outer_met_cycle
    return result


def _redact_mapping(source: dict, depth: int, walk: _RedactionWalk) -> dict:
    """Apply the key match at one level, then recurse into the values kept."""
    result = {}
    for key, value in source.items():
        # See constants.py D-017: a non-str key cannot be pattern-matched, so it
        # bypasses redaction entirely. Log it rather than skipping silently --
        # a `bytes` key here means a secret is about to be written to a log
        # verbatim. Do NOT downgrade to debug.
        if not isinstance(key, str):
            logger.warning(
                f"Log-redaction skipped for context key {key!r} "
                f"({type(key).__name__}): only str keys can be pattern-matched"
            )
            result[key] = _redact_value(value, depth + 1, walk)
        elif is_forbidden_context_entry(key, value):
            result[key] = REDACTED
        else:
            result[key] = _redact_value(value, depth + 1, walk)
    return result


def redact_context(data: dict) -> dict:
    """Replace secret-shaped context values before they are written to a log.

    The match is applied at every nesting level — inside nested dicts and
    inside dicts nested in lists/tuples — so ``{"user": {"password": "x"}}``
    is redacted like its flat equivalent. Matched KEYS stay visible and only
    their values become ``"<redacted>"``. Recursion is bounded at
    ``MAX_CONTEXT_FILTER_DEPTH``; anything deeper is redacted wholesale. A
    container already on the recursion path (a cycle) becomes
    ``"<redacted:cycle>"``. On ACYCLIC input, work is linear in the distinct
    (container, depth) pairs, so aliased input does not blow up. A subtree
    that meets a cycle is not memoised, so input that aliases every level AND
    cycles can still cost exponential time; the CLI runner only redacts
    ``get_data()`` output, which is always acyclic. The result may share one
    redacted subtree between the places an input subtree was aliased.
    """
    walk = _RedactionWalk()
    walk.active.add(id(data))
    return _redact_mapping(data, 0, walk)
