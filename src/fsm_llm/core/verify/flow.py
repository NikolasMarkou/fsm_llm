"""Static analysis over FSM graphs: shared components, data flow, liveness.

The validator's trap detection and the data-flow and liveness analyses share one
graph primitive here, so a graph rule lives once. The analyses take a typed
``FSMDefinition`` and return plain findings; they never log and never raise on a
definition the loader accepted. ``FSMValidator.validate()`` calls neither analysis
(it must never be stricter than the loader).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from fsm_llm.constants import CONTEXT_KEY_LAST_REPLY, CONTEXT_KEY_VISITS
from fsm_llm.core.definitions import (
    FSMDefinition,
    State,
    Transition,
    handler_only_names,
    logic_has_unresolvable_reads,
    logic_referenced_keys,
    reachable_from,
    result_key_names,
)
from fsm_llm.core.state_kinds import kind_of


def strongly_connected_components(
    successors: Mapping[str, Sequence[str]], order: Mapping[str, int]
) -> list[list[str]]:
    """Every strongly connected component of the graph `successors`.

    `successors` maps a node to the nodes it points at; its keys are the node set
    and a target that is not a key raises `KeyError`. `order` maps every node to a
    position: the members of a component are sorted by it, so the result never
    depends on dict iteration or discovery order.

    Every node is in exactly one component, singletons and self-loops included (the
    caller decides which components "loop"). Components come in reverse topological
    order of the condensation: a component appears after every one it can reach.
    """
    # Iterative on purpose, never recursive: a long chained FSM hits the Python
    # recursion limit.
    # Work frames are (node, index of the next successor to visit).
    index: dict[str, int] = {}
    low: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    components: list[list[str]] = []
    for root in successors:
        if root in index:
            continue
        index[root] = low[root] = len(index)
        stack.append(root)
        on_stack.add(root)
        work = [(root, 0)]
        while work:
            node, i = work[-1]
            if i < len(successors[node]):
                work[-1] = (node, i + 1)
                nxt = successors[node][i]
                if nxt not in successors:
                    raise KeyError(nxt)
                if nxt not in index:
                    index[nxt] = low[nxt] = len(index)
                    stack.append(nxt)
                    on_stack.add(nxt)
                    work.append((nxt, 0))
                elif nxt in on_stack:
                    low[node] = min(low[node], index[nxt])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[node])
            if low[node] == index[node]:
                component: list[str] = []
                while True:
                    member = stack.pop()
                    on_stack.discard(member)
                    component.append(member)
                    if member == node:
                        break
                components.append(sorted(component, key=order.__getitem__))
    return components


@dataclass(frozen=True)
class FlowFinding:
    """One defect an analysis found, at the state id `state`.

    `message` quotes state ids and key names only. All of it may be model-authored
    text: the caller defangs it before it reaches a prompt.
    """

    analysis: str
    code: str
    state: str
    message: str


def _produced(
    state: State, handler_only: frozenset[str], results: frozenset[str]
) -> frozenset[str]:
    """The keys ``state`` can write: its kind's ``produced_keys`` hook.

    ``results`` are the result keys of the definition: classification may write a
    listed handler-only key, never one of them.
    """
    return kind_of(state).produced_keys(state, handler_only, results)


def _cleared(state: State) -> frozenset[str]:
    """The keys `state` drops on arrival (`State.clear`), before `set` writes."""
    return frozenset(state.clear or ())


def _on_entry(state: State, arrival_keys: frozenset[str]) -> frozenset[str]:
    """What is declared once `state` has applied its `clear` and `set` keys: the
    context its kind reads on arrival (a `call` state's inputs)."""
    return (arrival_keys - _cleared(state)) | frozenset(state.set or ())


def _set_findings(state: State, arrival_keys: frozenset[str]) -> list[tuple[str, str]]:
    """`(code, message)` for the undeclared and unresolvable reads of the `set` of `state`.

    A read is declared when the key is present on every path to arrival, after
    `clear`, or an earlier `set` of the same state wrote it (insertion order).
    Sorted by key.
    """
    have = set(arrival_keys - _cleared(state))
    missing: set[str] = set()
    unresolvable = False
    for key, expression in (state.set or {}).items():
        try:
            missing |= logic_referenced_keys(expression) - have - {CONTEXT_KEY_VISITS}
            unresolvable |= logic_has_unresolvable_reads(expression)
        except ValueError:
            unresolvable = True
        have.add(key)
    found = [
        (
            "undeclared-input",
            f"state '{state.id}' reads '{key}' in a set expression, which is not "
            "declared on every path to it",
        )
        for key in sorted(missing)
    ]
    if unresolvable:
        found.append(
            (
                "unresolvable-read",
                f"a set expression of state '{state.id}' reads a key by a computed "
                "or empty name",
            )
        )
    return found


def _result_findings(state: State, declared: frozenset[str]) -> list[tuple[str, str]]:
    """`(code, message)` for the keys the computed `result` of `state` reads and nothing
    declares. A key only some path writes is fine: a verdict asks which path ran."""
    overlays = {CONTEXT_KEY_VISITS, CONTEXT_KEY_LAST_REPLY}
    computed = getattr(state.result, "expressions", {})
    reads = set().union(*map(logic_referenced_keys, computed.values()))
    return [
        (
            "undeclared-read",
            f"the result of state '{state.id}' reads '{key}', which nothing declares",
        )
        for key in sorted(reads - declared - overlays)
    ]


def _proven(transition: Transition) -> set[str]:
    """Keys a taken edge proves present: every condition must pass, and a
    `requires_context_keys` entry passes only when the key is not missing."""
    return {
        k for c in transition.conditions or [] for k in c.requires_context_keys or []
    }


def _gate_reads(transition: Transition) -> tuple[set[str], bool]:
    """(key names the gates of `transition` read, whether one is read by a
    computed, empty or malformed name). The one read rule of G3 and G4."""
    reads: set[str] = set()
    unresolvable = False
    for condition in transition.conditions or []:
        reads.update(condition.requires_context_keys or [])
        try:
            reads |= logic_referenced_keys(condition.logic)
            unresolvable |= logic_has_unresolvable_reads(condition.logic)
        except ValueError:
            unresolvable = True
    # the visit counter is the engine's overlay, available on every path (see `_arrival`)
    reads.discard(CONTEXT_KEY_VISITS)
    return reads, unresolvable


def _forward_meet(
    definition: FSMDefinition,
    entry: frozenset[str],
    edge_out: Callable[[State, Transition, frozenset[str]], frozenset[str]],
) -> dict[str, frozenset[str]]:
    """Forward must-analysis: per reachable state, the keys present on arrival
    along EVERY path (intersection meet, greatest fixpoint, cycles allowed).

    `entry` holds at the initial state; `edge_out(state, edge, in_)` is what
    crossing `edge` out of `state` leaves. The transfer functions must stay
    gen-kill (distributive), so the worklist result equals the meet over all paths.
    Unreachable states and targets that are not states are skipped.
    """
    states = definition.states
    initial = definition.initial_state
    reach = (
        reachable_from(
            {
                sid: [t.target_state for t in s.transitions or []]
                for sid, s in states.items()
            },
            [initial],
        )
        & states.keys()
    )
    # None is the lattice top ("no path seen yet"); only the initial state starts finite.
    arrival: dict[str, frozenset[str] | None] = {
        sid: None for sid in states if sid in reach
    }
    arrival[initial] = entry
    work = [initial]
    while work:
        sid = work.pop()
        here = arrival[sid]
        if here is None:
            continue
        for transition in states[sid].transitions or []:
            target = transition.target_state
            if target not in arrival:
                continue
            out = edge_out(states[sid], transition, here)
            known = arrival[target]
            new = out if known is None else known & out
            if new != known:
                arrival[target] = new
                work.append(target)
    return {sid: keys for sid, keys in arrival.items() if keys is not None}


def _guaranteed(
    definition: FSMDefinition, given: frozenset[str]
) -> dict[str, frozenset[str]]:
    """Per reachable state, the keys proven present on arrival along EVERY path
    (`given` at the initial state, then each taken edge's `requires_context_keys`):
    the guaranteed tier of G3 and the "always passes" test of G4."""
    return _forward_meet(definition, given, lambda _s, t, here: here | _proven(t))


def declared_available(
    definition: FSMDefinition, inputs: Iterable[str] = ()
) -> dict[str, frozenset[str]]:
    """For each reachable state, the keys declared on EVERY path by the time
    its outgoing gates read the context (its own production included).

    `inputs` are the key names the driver provides at the initial state.
    Unreachable states are absent. Never raises.
    """
    return _with_own_production(definition, _arrival(definition, inputs))


def _arrival(
    definition: FSMDefinition, inputs: Iterable[str]
) -> dict[str, frozenset[str]]:
    """For each reachable state, the keys declared on EVERY path on ARRIVAL.

    The state's own production is not in it: the `read_keys` of its kind are
    judged against this set.
    """
    handler_only = handler_only_names(definition)
    results = result_key_names(definition)
    # A state drops its `clear` keys, then produces its own (a `clear` is a kill, so the
    # lattice stays a gen-kill meet). `visits` is not seeded here: it is the engine's overlay,
    # given on every path, and the two read rules (`_gate_reads`, `_set_findings`) skip it, so
    # `declared_available` keeps listing only what the definition declares.
    return _forward_meet(
        definition,
        frozenset(inputs),
        lambda state, _t, here: (
            (here - _cleared(state)) | _produced(state, handler_only, results)
        ),
    )


def _with_own_production(
    definition: FSMDefinition, arrival: Mapping[str, frozenset[str]]
) -> dict[str, frozenset[str]]:
    handler_only = handler_only_names(definition)
    results = result_key_names(definition)
    return {
        sid: (keys - _cleared(definition.states[sid]))
        | _produced(definition.states[sid], handler_only, results)
        for sid, keys in arrival.items()
    }


def analyze_data_flow(
    definition: FSMDefinition,
    *,
    inputs: Iterable[str] = (),
    return_keys: Iterable[str] = (),
    require_guaranteed_return_keys: bool = True,
) -> list[FlowFinding]:
    """G3: the data-flow defects of `definition`, in definition order.

    Codes, one finding per state and key:

    - `undeclared-read`: a gate reads a key not declared on every path to it, or a
      computed `result` reads one that no reachable state, input or handler declares.
    - `undeclared-input`: a key the state's kind reads on arrival (`read_keys`) or
      a `set` expression reads is not declared on every path to ARRIVAL (after
      `clear` and the earlier `set` keys). `visits` is always declared.
    - `unresolvable-read`: a gate or `set` reads a key by a computed or empty name.
    - `bulk-extraction`: extraction instructions with no declared extraction.
    - `return-key-undeclared`: no reachable state or input provides a return key.
    - `return-key-not-guaranteed` (with `require_guaranteed_return_keys`): a path
      reaches a terminal with no edge `requires_context_keys` proving the key.

    Value tests in `logic` count as satisfiable, so the analysis is coarse. Keys
    the runtime seeds or the host writes must be listed in `inputs`. A key only
    the additive bulk extraction pass could write is never counted as produced.
    Never raises on a loaded definition.
    """
    states = definition.states
    given = frozenset(inputs)
    handler_only = handler_only_names(definition)
    results = result_key_names(definition)
    arrival = _arrival(definition, given)
    available = _with_own_production(definition, arrival)
    ever = given.union(
        *(_produced(states[sid], handler_only, results) for sid in available)
    )
    findings: list[FlowFinding] = []

    def add(code: str, sid: str, message: str) -> None:
        findings.append(FlowFinding("data-flow", code, sid, message))

    for sid, keys in available.items():
        state = states[sid]
        form = state.conversation
        if (
            form is not None
            and form.extraction_instructions
            and not form.classification_extractions
            and not set(kind_of(state).minted_keys(state)) - handler_only
        ):
            add(
                "bulk-extraction",
                sid,
                f"state '{sid}' has extraction_instructions but no declared extraction",
            )
        for code, message in (
            *_set_findings(state, arrival[sid]),
            *_result_findings(state, ever | handler_only),
        ):
            add(code, sid, message)
        for key in sorted(
            set(kind_of(state).read_keys(state)) - _on_entry(state, arrival[sid])
        ):
            add(
                "undeclared-input",
                sid,
                f"state '{sid}' reads '{key}', which is not declared on every path to it",
            )
        reads: set[str] = set()
        unresolvable = False
        for transition in state.transitions or []:
            names, computed = _gate_reads(transition)
            reads |= names
            unresolvable |= computed
        if unresolvable:
            add(
                "unresolvable-read",
                sid,
                f"a gate of state '{sid}' reads a key by a computed or empty name",
            )
        for key in sorted(reads - keys):
            add(
                "undeclared-read",
                sid,
                f"a gate of state '{sid}' reads '{key}', which is not declared on every path to it",
            )

    wanted = tuple(dict.fromkeys(return_keys))
    terminals = [sid for sid in available if not states[sid].transitions]
    if wanted and terminals:
        proven = _guaranteed(definition, given)
        for sid in terminals:
            for key in wanted:
                if key not in ever:
                    add(
                        "return-key-undeclared",
                        sid,
                        f"return key '{key}' is produced by no state; terminal '{sid}' cannot return it",
                    )
                elif require_guaranteed_return_keys and key not in proven[sid]:
                    add(
                        "return-key-not-guaranteed",
                        sid,
                        f"return key '{key}' is not proven present on every path to terminal '{sid}'",
                    )
    return findings


def _is_unconditional(transition: Transition, guaranteed: frozenset[str]) -> bool:
    """True when the edge always passes: no condition carries a `logic`, and every
    key a condition requires is in `guaranteed` (present on arrival at its state
    on every path). A value test is satisfiable but never guaranteed."""
    return all(
        c.logic is None and set(c.requires_context_keys or ()) <= guaranteed
        for c in transition.conditions or []
    )


def analyze_liveness(
    definition: FSMDefinition, *, inputs: Iterable[str] = (), max_turns: int = 40
) -> list[FlowFinding]:
    """G4: the liveness defects of `definition`, one pass, no recursion.

    - `trap`: a looping component of reachable states that cannot reach a terminal.
    - `cycle-no-exit`: a looping component, no trap, whose every edge out is
      unsatisfiable or shadowed.
    - `shadowed-edge`: an unconditional edge of strictly lower priority number on
      the same state always wins over it.
    - `permanent-tie`: unconditional edges at the state's lowest priority to
      distinct targets (a classifier call every turn).
    - `path-exceeds-budget`: the longest route from the initial state needs more
      than `max_turns` turns. A LOWER BOUND: loops are unbounded.

    An edge is unconditional when no gate has a `logic` and every key its gates
    require is guaranteed on arrival on every path. It is satisfiable when it is
    unconditional or every key its gates read is declared on every path; a value
    test and a computed read count as satisfiable. The finding of a component
    sits at its first state. Never raises on a loaded definition.
    """
    states = definition.states
    order = {sid: i for i, sid in enumerate(states)}
    given = frozenset(inputs)
    available = declared_available(definition, given)
    guaranteed = _guaranteed(definition, given)
    findings: list[FlowFinding] = []

    def add(code: str, sid: str, message: str) -> None:
        findings.append(FlowFinding("liveness", code, sid, message))

    structural: dict[str, list[str]] = {}
    effective: dict[str, list[str]] = {}
    for sid, have in available.items():
        edges = [t for t in states[sid].transitions or [] if t.target_state in states]
        structural[sid] = [t.target_state for t in edges]
        effective[sid] = []
        flagged = [(t, _is_unconditional(t, guaranteed[sid])) for t in edges]
        unconditional = [t for t, sure in flagged if sure]
        floor = min((t.priority for t in unconditional), default=None)
        for t, sure in flagged:
            if floor is not None and t.priority > floor:
                add(
                    "shadowed-edge",
                    sid,
                    f"edge '{sid}' -> '{t.target_state}' never fires: an unconditional "
                    "edge with a lower priority number always wins",
                )
            elif sure or _gate_reads(t)[0] <= have:
                effective[sid].append(t.target_state)
        # The lowest priority among edges that CAN pass: an edge whose gate reads a
        # key declared nowhere on the way here never wins, so it must not hide the
        # tie of the unconditional edges ranked below it (a classifier call per turn).
        lowest = min(
            (t.priority for t, sure in flagged if sure or _gate_reads(t)[0] <= have),
            default=None,
        )
        tied = {t.target_state for t in unconditional if t.priority == lowest}
        if len(tied) > 1:
            add(
                "permanent-tie",
                sid,
                f"state '{sid}' has unconditional edges of equal priority to "
                "several targets: every turn asks the classifier",
            )

    def looping(component: list[str], graph: dict[str, list[str]]) -> bool:
        return len(component) > 1 or component[0] in graph[component[0]]

    # Traps: reachable states that cannot reach a terminal, grouped by component.
    reverse: dict[str, list[str]] = {sid: [] for sid in structural}
    for sid, targets in structural.items():
        for target in targets:
            reverse[target].append(sid)
    finishing = reachable_from(
        reverse, [s for s in structural if not states[s].transitions]
    )
    trapped = {sid for sid in structural if sid not in finishing}
    trap_graph = {
        s: [t for t in structural[s] if t in trapped]
        for s in structural
        if s in trapped
    }
    for component in sorted(
        strongly_connected_components(trap_graph, order), key=lambda c: order[c[0]]
    ):
        if looping(component, trap_graph):
            members = ", ".join(f"'{s}'" for s in component)
            add(
                "trap",
                component[0],
                f"states {members} loop and can never reach a terminal state",
            )

    # Over the satisfiable, unshadowed edges: dead loops and the longest route.
    components = strongly_connected_components(effective, order)
    home = {sid: i for i, component in enumerate(components) for sid in component}
    longest: list[int] = []  # components come after every component they reach
    for i, component in enumerate(components):
        onward = {home[t] for s in component for t in effective[s]} - {i}
        if not onward and looping(component, effective) and component[0] not in trapped:
            members = ", ".join(f"'{s}'" for s in component)
            add(
                "cycle-no-exit",
                component[0],
                f"states {members} loop and no edge out of them can fire",
            )
        longest.append(len(component) + max((longest[j] for j in onward), default=0))
    initial = definition.initial_state
    turns = longest[home[initial]] - 1
    if turns > max_turns:
        add(
            "path-exceeds-budget",
            initial,
            f"a route from '{initial}' needs at least {turns} turns, "
            f"over the budget of {max_turns}",
        )
    return findings
