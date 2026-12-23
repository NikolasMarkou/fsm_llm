"""G6a, the dead-edge dry run: edges the real evaluator can never take.

G3 and G4 count every value test as satisfiable, so a compile can pass them and
still hold an edge no context opens (a bool field gated on ``== "yes"``). This
gate searches a small, type-aware pool of values per key through
``TransitionEvaluator`` itself. Model-free, bounded (``MAX_ASSIGNMENTS`` per state,
``MAX_FALLBACK_ASSIGNMENTS`` per definition), no logging, no I/O.

A finding must never be a false reject: an edge is judged only inside a small
fragment, and priority, ties and target collapse come from
``evaluate_transitions``, never from a copy of its rule.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable
from operator import add, sub
from typing import Any

from fsm_llm.core.definitions import (
    FSMContext,
    FSMDefinition,
    State,
    Transition,
    TransitionEvaluationError,
    TransitionEvaluationResult,
    handler_only_names,
    reachable_from,
)
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.core.verify.flow import FlowFinding

from .constants import MAX_ASSIGNMENTS, MAX_FALLBACK_ASSIGNMENTS

_ABSENT: Any = object()  # a key left out of the context
_ORDER = frozenset({">", ">=", "<", "<="})
_EQUAL = frozenset({"==", "===", "!=", "!=="})
_LOGICAL = frozenset({"!", "!!", "and", "or", "if"})

# The pool of an untyped key holds every kind of value a model can extract; never trim the kinds (a missing kind is a false reject) or share the pool with the oracle.
#: What an untyped key gets first: a value that equals no literal of any gate.
FILLER = "sample"
#: Strings a model can extract that no other pool value spells: the
#: empty string is "missing" but not null, and the evaluator reads "true" and
#: "false" apart from the booleans.
POOL_STRINGS = ("", "true", "false")
#: Numeric literals of an unknown edge combined into extra values (sums and
#: differences) by ``fallback_witness``; a bound, so the pool stays small.
FALLBACK_LITERALS = 4


def _plain(name: Any) -> bool:
    return isinstance(name, str) and bool(name) and "." not in name


def _number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _scalar(value: Any, lits: list[Any]) -> bool:
    ok = value is None or isinstance(value, str | int | float)
    if ok:
        lits.append(value)
    return ok


def _operand(node: Any, lits: list[Any], reads: set[str]) -> bool:
    if isinstance(node, dict):
        return list(node) == ["var"] and _judge(node, lits, reads)
    return _scalar(node, lits)


def _judge(node: Any, lits: list[Any], reads: set[str]) -> bool:
    """Whether ``node`` lies in the fragment; fills ``lits`` (scalar literals)
    and ``reads`` (plain key names). Anything else is False: unknown."""
    if not isinstance(node, dict):
        return _scalar(node, lits)
    if len(node) != 1:
        return False
    op, args = next(iter(node.items()))
    args = args if isinstance(args, list) else [args]
    if op == "var":
        ok = 1 <= len(args) <= 2 and _plain(args[0])
        ok = ok and (len(args) == 1 or _scalar(args[1], lits))
        if ok:
            reads.add(args[0])
        return ok
    if op == "missing":
        names = [n for a in args for n in (a if isinstance(a, list) else [a])]
        ok = all(_plain(n) for n in names)
        if ok:
            reads.update(names)
        return ok
    if op in _LOGICAL:
        return all(_judge(a, lits, reads) for a in args)
    if len(args) != 2:
        return False
    if op in ("in", "contains"):
        needle, haystack = args if op == "in" else args[::-1]
        return (
            isinstance(haystack, list)
            and all(_scalar(h, lits) for h in haystack)
            and _operand(needle, lits, reads)
        )
    if op not in _EQUAL | _ORDER or not all(_operand(a, lits, reads) for a in args):
        return False
    if op in _ORDER:  # complete only against one number literal
        literal = [a for a in args if not isinstance(a, dict)]
        return len(literal) == 1 and _number(literal[0])
    return True


def _scan(edge: Transition) -> tuple[list[Any], set[str], set[str]] | None:
    """(literals, key names read, key names the logic tests) of ``edge``; None
    when a gate is unknown. A key only ``requires_context_keys`` names is read
    for its presence alone."""
    lits: list[Any] = []
    tested: set[str] = set()
    required: set[str] = set()
    for condition in edge.conditions or []:
        names = condition.requires_context_keys or []
        if not all(_plain(n) for n in names) or not _judge(
            condition.logic, lits, tested
        ):
            return None
        required.update(names)
    return lits, tested | required, tested


def _finite(value: Any) -> bool:
    """Whether a numeric literal is a finite number a float can hold (a huge
    ``int`` raises ``OverflowError`` in ``float``, ``math.isfinite`` included)."""
    try:
        return math.isfinite(float(value))
    except (ValueError, OverflowError):
        return False


def _numbers(lits: list[Any]) -> list[float]:
    """The numeric partition: each numeric literal (a numeric string as its
    number), 0 and 1, the midpoint of every adjacent pair and one step beyond both
    ends. From ``2**53`` up a float absorbs ``x + 1``, so the step beyond a large
    end doubles it as an ``int`` (also for an ``int`` no float can hold).
    """
    found = {0.0, 1.0}
    huge: list[int] = []
    bigs: list[int] = []
    for value in lits:
        if _number(value) or isinstance(value, str):
            if _finite(value):
                found.add(float(value))
            elif isinstance(value, int):
                huge.append(value * 2)
                bigs.append(value)
    # a band between two such literals holds an integer no float midpoint reaches
    huge += [(a + b) // 2 for a, b in itertools.pairwise(sorted(bigs))]
    points = sorted(found)
    mids = [a / 2 + b / 2 for a, b in itertools.pairwise(points)]
    below = points[0] - 1 if points[0] > -(2**53) else int(points[0]) * 2
    above = points[-1] + 1 if points[-1] < 2**53 else int(points[-1]) * 2
    return sorted([*points, *mids, below, above, *huge])


def _strings(lits: list[Any]) -> list[str]:
    """``"0"``, ``"1"`` and each numeric literal as a model writes it (``3``
    for 3.0, else the repr); a non-finite literal has none."""
    found = ["0", "1"]
    for value in lits:
        if _number(value) and _finite(value):
            found.append(str(int(value)) if value == int(value) else repr(float(value)))
    return found


def _pool(narrow: tuple[str, tuple[str, ...]] | None, lits: list[Any]) -> list[Any]:
    """The values tried for one key: absent first, then by kind. A string literal is
    also tried upper-cased (``==`` ignores case) and a numeric one as a string. The
    order picks the witness: a natural value before a coerced one."""
    kind, intents = narrow or ("any", ())
    exact = [v for v in lits if v is not None]
    points = _numbers(lits)
    upper = [v.upper() for v in exact if isinstance(v, str)]
    values: dict[str, list[Any]] = {
        "bool": [True, False],
        "intent": list(intents),
        "number": [v for v in exact if _number(v)] + points,
        "any": [
            *[FILLER, *exact, *upper, *points, *_strings(exact)],
            *[True, False, 0, 1, *POOL_STRINGS],
        ],
    }
    seen: set[Any] = set()
    pool = []
    for value in [_ABSENT, *values[kind]]:
        if (type(value), value) not in seen:
            seen.add((type(value), value))
            pool.append(value)
    return pool


# A field type to the kind of value the pool holds for it; any other field type is "any".
_TYPED_KINDS = {"bool": "bool", "int": "number", "float": "number"}


def _typed_keys(state: State) -> dict[str, tuple[str, tuple[str, ...]]]:
    """``{key: (kind, intents)}`` for the keys the state's own extraction types:
    "intent", "bool", "number" or "any". A later entry of the same name wins."""
    found: dict[str, tuple[str, tuple[str, ...]]] = {
        c.field_name: ("intent", tuple(i.name for i in c.intents))
        for c in state.classification_extractions or []
    }
    for f in state.field_extractions or []:
        found[f.field_name] = (_TYPED_KINDS.get(f.field_type, "any"), ())
    return found


def _mentioned_keys(state: State) -> tuple[str, ...]:
    """The keys the state declares or requires, duplicates kept (a read in a
    gate's logic is no mention, nor is a ``result_key``)."""
    return (
        *(state.required_context_keys or []),
        *(state.set or {}),
        *(f.field_name for f in state.field_extractions or []),
        *(c.field_name for c in state.classification_extractions or []),
        *(
            key
            for t in state.transitions or []
            for c in t.conditions or []
            for key in c.requires_context_keys or []
        ),
    )


def _narrowing(
    state: State, sid: str, mentions: dict[str, set[str]], outside: frozenset[str]
) -> dict[str, tuple[str, tuple[str, ...]]]:
    """Keys whose value the state's own extraction types: bool, number or
    intent name. Only a key no other state mentions, no input and no handler
    can supply (another producer could write another type)."""
    return {
        k: v
        for k, v in _typed_keys(state).items()
        if v[0] != "any" and mentions.get(k, set()) <= {sid} and k not in outside
    }


def _mentions(definition: FSMDefinition) -> dict[str, set[str]]:
    """key -> the states that declare or require it (a gate that only reads it
    in logic is not a producer; a ``result_key`` is ``handler_only_names``)."""
    mentions: dict[str, set[str]] = {}
    for sid, state in definition.states.items():
        for name in _mentioned_keys(state):
            mentions.setdefault(name, set()).add(sid)
    return mentions


def _first_fires(
    state: State,
    edges: list[Transition],
    wanted: list[int],
    keys: list[str],
    pools: list[list[Any]],
    evaluator: TransitionEvaluator,
    limit: int | None = None,
    spent: list[int] | None = None,
) -> dict[int, dict[str, Any]] | None:
    """Edge index -> the context (present keys only) of the first assignment of
    ``pools`` (at most ``limit``, in product order) under which the evaluator takes
    that edge's target and the edge passes, for the ``wanted`` edges that have one.
    ``None`` on an evaluator error. ``spent[0]`` gains one per assignment tried."""
    found: dict[int, dict[str, Any]] = {}
    for values in itertools.islice(itertools.product(*pools), limit):
        if spent is not None:
            spent[0] += 1
        data = {k: v for k, v in zip(keys, values, strict=True) if v is not _ABSENT}
        try:
            result = evaluator.evaluate_transitions(state, FSMContext(data=data))
        except TransitionEvaluationError:
            return None
        if result.result_type is TransitionEvaluationResult.DETERMINISTIC:
            wins = {result.deterministic_transition}
        else:
            wins = {o.target_state for o in result.available_options or ()}
        for i in wanted:
            if (
                i not in found
                and edges[i].target_state in wins
                and evaluator.transition_passes(edges[i], data)
            ):
                found[i] = data
        if len(found) == len(wanted):
            break
    return found


def _search(
    state: State,
    narrow: dict[str, tuple[str, tuple[str, ...]]],
    evaluator: TransitionEvaluator,
) -> tuple[dict[int, str], dict[int, dict[str, Any]]]:
    """``(dead, witness)`` for the edges of ``state``. ``dead``: edge index -> the
    keys it reads with their kinds, for each edge no assignment opens. ``witness``:
    edge index -> the context of the first assignment that opens it. An unknown
    edge is in neither, and only judged edges go to the search (a competitor left
    out can only make an edge easier to fire). A state of a kind with no
    ``dryrun_judged`` yields nothing.
    """
    edges = state.transitions or []
    scans = {i: _scan(t) for i, t in enumerate(edges)}
    judged = {i: s for i, s in scans.items() if s is not None}
    if not judged or not kind_of(state).dryrun_judged:
        return {}, {}
    lits = [v for found, _, _ in judged.values() for v in found]
    keys = sorted({k for _, reads, _ in judged.values() for k in reads})
    tested = {k for _, _, names in judged.values() for k in names}
    # a key no logic tests matters by presence alone: absent or any value
    pools = [
        _pool(narrow.get(k), lits) if k in tested else [_ABSENT, FILLER] for k in keys
    ]
    if math.prod(len(p) for p in pools) > MAX_ASSIGNMENTS:
        # Over the cap nothing is proven dead, but each judged edge still gets a witness from a prefix of its own product, judged by the whole state; never report a dead edge from a prefix.
        found: dict[int, dict[str, Any]] = {}
        for i, (own, reads, names) in judged.items():
            own_keys = sorted(reads)
            own_pools = [
                _pool(narrow.get(k), own) if k in names else [_ABSENT, FILLER]
                for k in own_keys
            ]
            found |= (
                _first_fires(
                    state, edges, [i], own_keys, own_pools, evaluator, MAX_ASSIGNMENTS
                )
                or {}
            )
        return {}, found
    probe = state.model_copy(update={"transitions": [edges[i] for i in judged]})
    witness = _first_fires(probe, edges, list(judged), keys, pools, evaluator)
    if witness is None:
        return {}, {}
    kinds = {k: narrow.get(k, ("any",))[0] for k in keys}
    return {
        i: ", ".join(f"{k} ({kinds[k]})" for k in sorted(judged[i][1])) or "any key"
        for i in judged
        if i not in witness
    }, witness


def _states(
    definition: FSMDefinition, inputs: Iterable[str]
) -> dict[str, tuple[dict[int, str], dict[int, dict[str, Any]]]]:
    """State id -> ``_search`` result for every state reachable over the edges, in
    definition order."""
    states = definition.states
    graph = {
        sid: [t.target_state for t in s.transitions or []] for sid, s in states.items()
    }
    reach = reachable_from(graph, [definition.initial_state]) & states.keys()
    outside = frozenset(inputs) | handler_only_names(definition)
    mentions = _mentions(definition)
    evaluator = TransitionEvaluator()
    return {
        sid: _search(
            states[sid], _narrowing(states[sid], sid, mentions, outside), evaluator
        )
        for sid in states
        if sid in reach
    }


# The fallback witness only feeds the G6b happy path, never the G6a verdict, a finding or the fragment, under one assignment budget per definition (``MAX_FALLBACK_ASSIGNMENTS``).
def fallback_witness(
    state: State,
    index: int,
    narrow: dict[str, tuple[str, tuple[str, ...]]],
    evaluator: TransitionEvaluator,
    spent: list[int] | None = None,
) -> dict[str, Any] | None:
    """A best-effort context under which the evaluator takes edge ``index`` of
    ``state``, for an edge outside the fragment (arithmetic, a key against a key).

    ``narrow`` is ``_narrowing`` of the state. At most ``MAX_ASSIGNMENTS``
    assignments are tried, and none once the shared counter ``spent`` reaches
    ``MAX_FALLBACK_ASSIGNMENTS``. Returns the present keys of the first that opens
    the edge, else None (also for a dotted read or a computed name). Never raises.
    """
    edges = state.transitions or []
    lits: list[Any] = []
    keys: set[str] = set()
    stack: list[Any] = [c.logic for c in edges[index].conditions or []]
    while stack:  # iterative: model-written logic has no depth we trust
        node = stack.pop()
        if isinstance(node, list):
            stack.extend(node)
        elif isinstance(node, dict):
            for op, args in node.items():
                if op == "var":  # a name is no value, its default is
                    args = args if isinstance(args, list) else [args]
                    if not args or not _plain(args[0]):
                        return None  # dotted (a nested value) or computed
                    keys.add(args[0])
                    args = args[1:]
                stack.append(args)
        elif _number(node) or isinstance(node, str):
            lits.append(node)
    for condition in edges[index].conditions or []:
        keys.update(condition.requires_context_keys or [])
    nums = [v for v in lits if _number(v) and _finite(v)][:FALLBACK_LITERALS]
    pool = lits + [f(a, b) for a in nums for b in nums for f in (add, sub)]
    names = sorted(keys)
    pools = [_pool(narrow.get(k), pool) for k in names]
    room = MAX_FALLBACK_ASSIGNMENTS - spent[0] if spent is not None else None
    limit = MAX_ASSIGNMENTS if room is None else max(0, min(MAX_ASSIGNMENTS, room))
    found = _first_fires(state, edges, [index], names, pools, evaluator, limit, spent)
    return (found or {}).get(index)


def edge_witnesses(
    definition: FSMDefinition,
    *,
    inputs: Iterable[str] = (),
    best_effort: bool = False,
) -> dict[str, dict[int, dict[str, Any] | None]]:
    """For each state reachable over the edges: edge index -> the context under
    which the evaluator takes that edge's target.

    The same search as ``analyze_dryrun``. A dead edge is absent; an edge outside
    the fragment maps to ``None``; every other edge maps to the present keys of the
    first assignment that opens it (plain Python scalars). ``best_effort`` fills
    each ``None`` from ``fallback_witness``: it adds a value and never removes a
    dead edge. Never raises.
    """
    found = {
        sid: {
            i: witness.get(i)
            for i in range(len(definition.states[sid].transitions or []))
            if i not in dead
        }
        for sid, (dead, witness) in _states(definition, inputs).items()
    }
    if best_effort:
        outside = frozenset(inputs) | handler_only_names(definition)
        mentions = _mentions(definition)
        evaluator = TransitionEvaluator()
        spent = [0]  # one budget for the whole definition
        for sid, edges in found.items():
            narrow = _narrowing(definition.states[sid], sid, mentions, outside)
            for i in [i for i, w in edges.items() if w is None]:
                edges[i] = fallback_witness(
                    definition.states[sid], i, narrow, evaluator, spent
                )
    return found


def analyze_dryrun(
    definition: FSMDefinition, *, inputs: Iterable[str] = ()
) -> list[FlowFinding]:
    """G6a: the dead edges of ``definition``, in definition order.

    ``inputs`` are the key names the driver provides (never narrowed). Returns
    ``FlowFinding`` rows of analysis ``"dry-run"`` whose messages quote state ids
    and key names only: ``edge-unfireable`` (no assignment of a judged edge's keys
    makes the evaluator choose its target) and ``terminal-unreachable`` (a terminal
    reachable over the edges but not over the edges that can fire). Logic outside
    the fragment is unknown and silent. Never raises.
    """
    states = definition.states
    initial = definition.initial_state
    findings: list[FlowFinding] = []
    live: dict[str, list[str]] = {}
    for sid, (dead, _) in _states(definition, inputs).items():
        edges = states[sid].transitions or []
        live[sid] = [t.target_state for i, t in enumerate(edges) if i not in dead]
        for i, keys in dead.items():
            findings.append(
                FlowFinding(
                    "dry-run",
                    "edge-unfireable",
                    sid,
                    f"edge '{sid}' -> '{edges[i].target_state}' can never fire: "
                    f"no value of {keys} lets the evaluator take it",
                )
            )
    firing = reachable_from(live, [initial])
    findings += [
        FlowFinding(
            "dry-run",
            "terminal-unreachable",
            sid,
            f"terminal '{sid}' cannot be reached over edges that can fire",
        )
        for sid in live
        if not states[sid].transitions and sid not in firing
    ]
    return findings
