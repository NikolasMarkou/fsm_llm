"""The policy gate of ``call.eval``: a graph that is a VALUE becomes a definition only here.

Interface contract (callers: ``engine/api/eval_run.py``):

- ``read_graph_value(value) -> GraphValue | str``: bound and digest a value, or the refusal code
  of one that cannot be read at all.
- ``judge_eval_graph(value, *, allow, inputs=()) -> GraphVerdict``: judge and load it. The
  predicates of a model-written state are those V7 and synthesis gate G5 share
  (``executable_model``); on top of them the closed allow-list of tool and executable names, the
  key-name rules over every place a graph names a context key, the loader, ``FSMValidator`` and
  the flow analyses (``check.check_fsm``). A verdict is cached by digest, allow-list and inputs.

Refusal codes are closed strings and never hold model text. Imports no engine module and no
``synthesis``; lazy like ``executable_model``: ``import fsm_llm`` loads neither.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.constants import CONTEXT_KEY_VISITS, DEFAULT_COMPLETION_MESSAGES_KEY
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.legacy import read_older_definition
from fsm_llm.core.definitions.limits import (
    EVAL_GRAPH_MAX_CHARS,
    EVAL_GRAPH_MAX_DEPTH,
    EVAL_GRAPH_MAX_NODES,
    EVAL_VERDICT_CACHE_SIZE,
)
from fsm_llm.core.definitions.transition import (
    _walk_logic_nodes,
    logic_referenced_keys,
)
from fsm_llm.logging import logger

from .executable_model import (
    declared_names,
    document_refusals,
    expression_reads,
    form_written_keys,
    items_of,
    refused_key_kinds,
    setting_refusals,
    state_claim_refusals,
    strings_of,
)

__all__ = [
    "EVAL_OFF_LIST",
    "GraphValue",
    "GraphVerdict",
    "judge_eval_graph",
    "read_graph_value",
]

#: The code of a graph that names a tool or an executable outside its allow-list; the engine
#: ends such a call ``unknown_target`` and every other code ``push_failed``.
EVAL_OFF_LIST = "off-list"

#: The keys of a ``call`` that only a host may write, refused by presence in a graph value.
_EVAL_CALL_SETTINGS = ("spawn", "inbox", "as", "handle_key", "preserve_history")

_VERDICTS: OrderedDict[tuple[Any, ...], tuple[str, ...]] = OrderedDict()
_VERDICTS_LOCK = threading.Lock()


@dataclass(frozen=True)
class GraphValue:
    """A graph value that was read: its digest and the canonical JSON text of it."""

    digest: str
    text: str


@dataclass(frozen=True)
class GraphVerdict:
    """What the gate says of a graph value: ``definition`` to push, or the refusal ``codes``."""

    codes: tuple[str, ...]
    definition: FSMDefinition | None = None


def _shape_problem(value: object) -> str | None:
    """Why *value* is too big, too deep or not JSON data, else ``None``. Iterative: a deep or a
    cyclic value ends at a bound and never at a ``RecursionError``."""
    if not isinstance(value, dict):
        return "not-a-graph"
    nodes = chars = 0
    stack: list[tuple[Any, int]] = [(value, 1)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > EVAL_GRAPH_MAX_NODES or chars > EVAL_GRAPH_MAX_CHARS:
            return "too-large"
        children: Collection[Any]
        if isinstance(node, dict):
            for key in node:
                if not isinstance(key, str):
                    return "not-a-graph"
                chars += len(key)
            children = node.values()
        elif isinstance(node, (list, tuple)):
            children = node
        elif isinstance(node, str):
            chars += len(node)
            continue
        elif node is None or isinstance(node, (bool, int)):
            continue
        elif isinstance(node, float):
            if not math.isfinite(node):
                return "not-a-graph"
            continue
        else:
            return "not-a-graph"
        if depth > EVAL_GRAPH_MAX_DEPTH:
            return "too-deep"
        if nodes + len(stack) + len(children) > EVAL_GRAPH_MAX_NODES:
            return "too-large"
        stack.extend((child, depth + 1) for child in children)
    return "too-large" if chars > EVAL_GRAPH_MAX_CHARS else None


def read_graph_value(value: object) -> GraphValue | str:
    """The digest and canonical text of a graph value, or the refusal code of one that cannot be
    read (``not-a-graph``, ``too-large``, ``too-deep``).

    Contract: bounded before anything walks the value recursively or serializes it, so a hostile
    value (deep, cyclic, huge) is a code and never an exception. The digest is the sha256 of the
    JSON text with sorted keys: two readings of one graph agree, whatever the key order."""
    problem = _shape_problem(value)
    if problem is not None:
        return problem
    try:
        text = json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False)
    except (ValueError, TypeError, RecursionError):  # an int too long to write
        return "not-a-graph"
    return GraphValue(hashlib.sha256(text.encode()).hexdigest(), text)


def _graph_reads(expression: object) -> Iterator[str]:
    """The names a graph's expression reads, for judgement: the keys it reads and EVERY segment
    of every ``var`` path (lambda bodies included), so ``cfg._hidden`` is judged as ``_hidden``
    too. ``visits`` paths are left out: the visit counter is the engine's to give and may be read.
    Malformed logic reads as nothing (the loader refuses it)."""
    try:
        paths = sorted(logic_referenced_keys(expression))
        for operator, arguments in _walk_logic_nodes(expression):
            listed = isinstance(arguments, (list, tuple))
            path = next(iter(arguments), None) if listed else arguments
            if operator == "var" and isinstance(path, str):
                paths.append(path)
    except (ValueError, TypeError, RecursionError):
        return
    for path in paths:
        parts = [part for part in path.split(".") if part]
        if parts and parts[0] != CONTEXT_KEY_VISITS:
            yield from parts


def _entry_names(state: Mapping[str, Any]) -> Iterator[str]:
    """The context key names a RAW state extracts, requires, scopes or gates on."""
    yield from strings_of(state.get("required_context_keys"))
    for channel in ("field_extractions", "classification_extractions"):
        for entry in items_of(state.get(channel)):
            if isinstance(entry, dict):
                if isinstance(entry.get("field_name"), str):
                    yield entry["field_name"]
                yield from strings_of(entry.get("context_keys"))
    scope = state.get("context_scope")
    if isinstance(scope, dict):
        yield from strings_of(scope.get("read_keys"))
        yield from strings_of(scope.get("write_keys"))
    for edge in items_of(state.get("transitions")):
        for condition in items_of(
            edge.get("conditions") if isinstance(edge, dict) else None
        ):
            if isinstance(condition, dict):
                yield from strings_of(condition.get("requires_context_keys"))
                yield from _graph_reads(condition.get("logic"))


def _written_names(state: Mapping[str, Any]) -> Iterator[str]:
    """The context key names a RAW state writes by itself: ``set``, ``clear`` and the parent side
    of a call's ``returns``, plus the result key of a call."""
    yield from strings_of(state.get("clear"))
    assignments = state.get("set")
    if isinstance(assignments, dict):
        yield from (str(key) for key in assignments)
    call = state.get("call")
    if isinstance(call, dict):
        returns = call.get("returns")
        if isinstance(returns, dict):
            yield from (str(key) for key in returns)
        if isinstance(call.get("result_key"), str):
            yield call["result_key"]


def _call_reads(call: Mapping[str, Any]) -> Iterator[str]:
    """The context key names a RAW call config reads or hands on."""
    inputs = call.get("inputs")
    if isinstance(inputs, dict):
        yield from (str(name) for name in inputs)
        for expression in inputs.values():
            yield from _graph_reads(expression)
    else:
        yield from strings_of(inputs)
    choose = call.get("choose")
    if isinstance(choose, dict) and isinstance(choose.get("key"), str):
        yield choose["key"]
    nested = call.get("eval")
    if isinstance(nested, dict):
        yield from _graph_reads(nested.get("graph"))
    returns = call.get("returns")
    for output in returns.values() if isinstance(returns, dict) else ():
        yield from (part for part in str(output).split(".") if part)


def _state_codes(
    state: Mapping[str, Any], allow: frozenset[str], handler_only: frozenset[str]
) -> Iterator[str]:
    """The refusal codes of one RAW state of a graph value."""
    yield from state_claim_refusals(state)
    for code, _key in setting_refusals(state):
        yield code
    for form in ("synthesize", "parallel", "wait"):
        if form in state:
            yield f"{form}-state"
    names = [*_entry_names(state), *_written_names(state)]
    assignments = state.get("set")
    for expression in assignments.values() if isinstance(assignments, dict) else ():
        if expression_reads(expression)[1]:
            yield "computed-read"
        names += _graph_reads(expression)
    llm = state.get("llm")
    if isinstance(llm, dict):
        if "response_format_key" in llm:
            yield "internal-key"
        messages_key = llm.get("messages_key", DEFAULT_COMPLETION_MESSAGES_KEY)
        if messages_key != DEFAULT_COMPLETION_MESSAGES_KEY:
            yield "internal-key"
        if isinstance(llm.get("result_key"), str):
            names.append(llm["result_key"])
    call = state.get("call")
    if isinstance(call, dict):
        for field in _EVAL_CALL_SETTINGS:
            if field in call:
                yield "call-setting"
        if isinstance(call.get("inputs"), str):
            yield "inputs-object"
        names += _call_reads(call)
        nested = call.get("eval")
        if nested is not None:
            listed = nested.get("allow", ()) if isinstance(nested, dict) else None
            if not isinstance(listed, (list, tuple)) or not all(
                isinstance(name, str) and name in allow for name in listed
            ):
                yield "eval-allow-wider"
    for name in dict.fromkeys(names):
        for code, _words in refused_key_kinds(name):
            yield code
    for name in (*_written_names(state), *form_written_keys(state)):
        if name in handler_only:
            yield "handler-only-key"


def _graph_codes(
    doc: Mapping[str, Any], allow: frozenset[str], inputs: tuple[str, ...]
) -> tuple[str, ...]:
    """Every refusal code of a graph value: the model-origin predicates and the allow-list on the
    raw value first, and only when they pass the loader, ``FSMValidator`` and the flow analyses."""
    codes = list(document_refusals(doc))
    handler_only = frozenset(strings_of(doc.get("handler_only_keys")))
    for name in handler_only:
        codes += [code for code, _words in refused_key_kinds(name)]
    states = doc.get("states")
    if not isinstance(states, dict):
        return tuple(dict.fromkeys([*codes, "schema"]))
    for state in states.values():
        if isinstance(state, dict):
            codes += _state_codes(state, allow, handler_only)
        else:
            codes.append("schema")
    for state in states.values():
        if not isinstance(state, dict):
            continue
        call = state.get("call")
        evaluates = isinstance(call, dict) and call.get("eval") is not None
        targets = (
            () if evaluates else tuple(declared_names(state, "raw_declared_targets"))
        )
        for used in (*declared_names(state, "raw_declared_tools"), *targets):
            if used is None:
                codes.append("unreadable-name")
            elif used not in allow:
                codes.append(EVAL_OFF_LIST)
    if codes:
        return tuple(dict.fromkeys(codes))
    from .check import check_fsm

    report = check_fsm(dict(doc), inputs=inputs)
    return tuple(
        dict.fromkeys(f.code for f in report.findings if f.severity == "error")
    )


# DECISION plan-2026-12-16T004830-b437dce8/D-014
# This is the ONE place a graph value becomes a definition that may run: the model-origin
# predicates V7 and G5 share, the closed allow-list, then the loader, `FSMValidator` and the flow
# analyses (`check_fsm`). Do NOT push a graph value that did not come back from here, do NOT judge
# it after loading only (the raw keys a model wrote are gone by then), do NOT expand it (template
# syntax is refused), do NOT put a value, a name or any other model text into a code (the codes
# reach a public record), do NOT key the cache without the allow-list and the inputs (the verdict
# depends on both), and do NOT merge this with G5 (G5 stays the stricter compile gate). The
# allow-list given here is the static bound only: the engine narrows the frame's resolver and tool
# source to it again at run time. See decisions.md D-014.
def judge_eval_graph(
    value: GraphValue, *, allow: Collection[str], inputs: Collection[str] = ()
) -> GraphVerdict:
    """Judge the graph *value* of a ``call`` state's ``eval`` and load it when it passes.

    Contract: *value* comes from ``read_graph_value``; *allow* is the effective closed list of tool
    and executable names (already intersected with the ambient role and with what the host
    offers); *inputs* are the names the call hands to the frame. Returns a ``GraphVerdict`` with
    ``definition`` set and no codes, or with closed refusal ``codes`` (``EVAL_OFF_LIST`` for a
    name outside *allow*) and no definition. Never raises for a graph. A verdict is cached by
    ``(digest, allow, inputs)`` in a bounded table, so a loop does not judge the same value twice;
    an analysis that raised is refused with ``check``, logged, and not cached (it is no verdict).
    """
    names = frozenset(allow)
    given = tuple(sorted(inputs))
    key = (value.digest, names, given)
    with _VERDICTS_LOCK:
        codes = _VERDICTS.get(key)
        if codes is not None:
            _VERDICTS.move_to_end(key)
    doc: dict[str, Any] = json.loads(value.text)
    try:
        doc = read_older_definition(doc)
    except ValueError:
        return GraphVerdict(("schema",))
    if codes is None:
        try:
            codes = _graph_codes(doc, names, given)
        except (
            Exception
        ) as error:  # fail closed, whatever a hostile shape does to an analysis
            logger.warning(
                f"the analysis of a graph value raised {type(error).__name__}; the value "
                "is refused"
            )
            return GraphVerdict(("check",))
        with _VERDICTS_LOCK:
            _VERDICTS[key] = codes
            while len(_VERDICTS) > EVAL_VERDICT_CACHE_SIZE:
                _VERDICTS.popitem(last=False)
    if codes:
        return GraphVerdict(codes)
    try:
        return GraphVerdict((), FSMDefinition(**doc))
    except Exception:
        return GraphVerdict(("schema",))
