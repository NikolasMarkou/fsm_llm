"""Static analysis over FSM graphs: shared components, data flow, liveness.

A pure core module (it imports no subpackage and nothing from the pipeline,
only `definitions` and the leaf `state_kinds`, the kind registry the result-key
rule is read from). The validator's trap detection and the data-flow and
liveness analyses of runtime FSM synthesis (plan 2cefeb61) share one graph
primitive here, so a graph rule lives once. The analyses take a typed
`FSMDefinition` and return plain findings; they never log and never raise on a
definition the loader accepted. `FSMValidator.validate()` calls none of them
(it must never be stricter than the loader).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from fsm_llm.constants import CONTEXT_KEY_VISITS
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
    """Return every strongly connected component of the graph `successors`.

    Contract:
        successors: node -> the nodes it points at. Its keys are the node set;
            a target that is not a key raises `KeyError`. Not mutated.
        order: node -> position, defined for every node. Members of a
            component are sorted by it, so the result never depends on dict
            iteration or discovery order.
    Returns: a list of components (each a list of nodes), every node in
        exactly one, singletons and self-loops included (the caller decides
        which components "loop": more than one member, or a node listed in
        its own successors). Components come in reverse topological order of
        the condensation: a component appears after every component it can
        reach.
    Raises: `KeyError` for a target that is not a node.
    """
    # Iterative on purpose, never recursive: a long chained FSM hits the Python
    # recursion limit (the rule is the D-017 anchor in
    # `FSMValidator._find_trap_components`; a 5,000-node chain is pinned in
    # tests/test_fsm_llm/test_flow_analysis.py).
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
    """One defect an analysis found: plain data, no logging.

    `analysis` names the analysis ("data-flow"), `code` the defect, `state` the
    state id it sits at, `message` a sentence quoting state ids and key names
    only. All of it may be model-authored text: the caller defangs it before it
    reaches a prompt.
    """

    analysis: str
    code: str
    state: str
    message: str


def _produced(
    state: State, handler_only: frozenset[str], results: frozenset[str]
) -> frozenset[str]:
    """Keys `state` can write on arrival or while the conversation sits in it
    (its kind's `produced_keys` hook, which also reads the one minting rule).
    `results` are the result keys of the definition: classification may write a
    listed handler-only key, never one of them (D-002 of plan 52ce5464)."""
    return kind_of(state).produced_keys(state, handler_only, results)


def _cleared(state: State) -> frozenset[str]:
    """The keys `state` drops on arrival (`State.clear`), before `set` writes."""
    return frozenset(state.clear or ())


def _on_entry(state: State, arrival_keys: frozenset[str]) -> frozenset[str]:
    """What is declared once `state` has applied its `clear` and its `set` keys: the
    context its kind reads on arrival (a `call` state's inputs) is this one."""
    return (arrival_keys - _cleared(state)) | frozenset(state.set or ())


def _set_findings(state: State, arrival_keys: frozenset[str]) -> list[tuple[str, str]]:
    """`(code, message)` for each key a `set` expression of `state` reads that is not declared
    on every path to its arrival (after `clear`, plus the keys an earlier `set` of the same
    state wrote: the expressions run in insertion order), and one `unresolvable-read` when an
    expression reads a key by a computed or empty name. Findings are sorted by key."""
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
    """Forward must-analysis: for each reachable state, the keys present on
    arrival along EVERY path (intersection meet, greatest fixpoint, cycles
    allowed). `entry` holds at the initial state; `edge_out(state, edge, in_)`
    is what crossing `edge` out of `state` leaves. Unreachable states are
    ignored (they would only poison the intersection). The transfer functions
    are gen-kill (a state's `clear` kills, its production gens), which is
    distributive, so the worklist result equals the meet over all paths. Targets that are not states are skipped."""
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

    Contract:
        definition: a loaded `FSMDefinition`. inputs: key names the driver
            provides at the initial state.
    Returns: state id -> frozenset of key names, in definition order; states
        unreachable from the initial state are absent. Never raises.
    """
    return _with_own_production(definition, _arrival(definition, inputs))


def _arrival(
    definition: FSMDefinition, inputs: Iterable[str]
) -> dict[str, frozenset[str]]:
    """For each reachable state, the keys declared on EVERY path on ARRIVAL: the state's
    own production is not in it (a kind that reads host keys, `read_keys`, is judged
    against this set)."""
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

    Codes (analysis "data-flow"): `undeclared-read` (a gate reads a key that is
    not declared on every path to it, or is handler-only and unproduced; one
    finding per state and key), `undeclared-input` (a key a state of a kind that
    takes host keys reads, its `read_keys`: a `call` state's inputs and choice key,
    a `synthesize` state's inputs, is not declared on every path to ARRIVAL at it,
    its own production not counted, and a `set` expression of any state reads a key that is not declared
    on every path to its arrival, after its `clear` and the `set` keys before it; one finding per state and
    key; `visits` is always declared), `unresolvable-read` (a gate or a `set` expression reads a key by a
    computed, empty or non-string name), `bulk-extraction` (extraction
    instructions with no declared extraction: the model could write any key),
    `return-key-undeclared` (a return key no reachable state produces and no
    input provides, per terminal), `return-key-not-guaranteed` (only when
    `require_guaranteed_return_keys`: some path reaches a terminal without an
    edge `requires_context_keys` proving the key present; `inputs` count as
    proven at the initial state). Value tests in `logic` are treated as
    satisfiable, so the analysis is coarse and may reject what a human would
    accept (the repair loop absorbs that). Keys the runtime seeds or a handler
    writes must be listed in `inputs`.

    Known blind spot: besides the per-field extractions it models, the pipeline
    runs an additive bulk extraction pass when a state has extraction
    instructions AND declared fields (src/pipeline.py, `_execute_data_extraction`),
    and that pass can write any key that is not handler-only or internal. Only
    the no-declaration shape is flagged (`bulk-extraction`). The with-fields
    shape is not: flagging it would reject nearly every valid compile. The
    analysis never counts a key only that pass could write as produced, so such
    a gate read is reported as `undeclared-read` (a conservative reject that the
    repair loop absorbs), never accepted.

    Contract: `definition` a loaded `FSMDefinition`; findings are plain data
    (messages quote state ids and key names only). Never raises.
    """
    states = definition.states
    given = frozenset(inputs)
    handler_only = handler_only_names(definition)
    results = result_key_names(definition)
    arrival = _arrival(definition, given)
    available = _with_own_production(definition, arrival)
    findings: list[FlowFinding] = []

    def add(code: str, sid: str, message: str) -> None:
        findings.append(FlowFinding("data-flow", code, sid, message))

    for sid, keys in available.items():
        state = states[sid]
        classified = bool(state.classification_extractions)
        if (
            # a kind that replaces Pass 1 declares no bulk extraction (the loader
            # refuses `extraction_instructions` beside it)
            "extraction_instructions" not in kind_of(state).forbidden_declarations
            and state.extraction_instructions
            and not classified
            and not set(kind_of(state).minted_keys(state)) - handler_only
        ):
            add(
                "bulk-extraction",
                sid,
                f"state '{sid}' has extraction_instructions but no declared extraction",
            )
        for code, message in _set_findings(state, arrival[sid]):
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
        ever = given.union(
            *(_produced(states[sid], handler_only, results) for sid in available)
        )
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

    Transition semantics (the evaluator's): among passing edges the lowest
    `priority` number wins, a tie at the lowest priority between distinct
    targets is AMBIGUOUS (a classifier call), none passing stays. Codes
    (analysis "liveness"):
    `trap` (a looping component of reachable states that cannot reach a
    terminal; the validator's trap rule), `cycle-no-exit` (a looping component
    that is not a trap but whose every edge out is unsatisfiable given
    `declared_available(definition, inputs)` or shadowed), `shadowed-edge` (an
    edge never chosen: an unconditional edge of strictly lower priority number
    exists on its state), `permanent-tie` (two or more unconditional edges at
    the state's lowest priority to distinct targets: a classifier call every
    turn), `path-exceeds-budget` (the longest route from the initial state in
    the component-condensed graph, a component weighing its state count,
    minus one, is more than `max_turns`: a LOWER BOUND, loops are unbounded).
    An edge is unconditional when no gate has a `logic` and every key its gates
    require is guaranteed on arrival at its state on every path (an input, or a
    key an earlier edge proved: the guaranteed tier of G3, so a loop gated only
    on such a key shadows lower-ranked exits like a gate-free one). An edge is
    satisfiable when it is unconditional or every key its gates read is declared
    on every path to its state (value tests count as satisfiable; a computed read
    is G3's finding, here it is satisfiable). Unreachable states are ignored.

    Contract: `definition` a loaded `FSMDefinition`, `inputs` key names the
    driver provides, `max_turns` the turn budget. Findings are plain data
    quoting state ids only; the one `trap` or `cycle-no-exit` or
    `path-exceeds-budget` finding of a component sits at its first state in
    definition order. Never raises.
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
