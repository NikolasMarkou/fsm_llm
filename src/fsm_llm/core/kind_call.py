"""The rules the result-key kinds share, and the home of the ``call``, ``parallel`` and ``wait`` kinds' hooks.

A leaf: standard library only, never logs. ``state_kinds`` imports it, so it
imports nothing back and takes what it needs as arguments. The sample records are
shaped as the engine writes each result key (``None`` is "no result yet"); their
``status`` and ``reason`` strings are wire values. The ``*_raw_*`` hooks and
``call_lint_raw`` read a RAW dict: they never raise and are never stricter than
the loader.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "CALL_SAMPLES",
    "DEFAULT_CALL_RESULT_KEY",
    "DEFAULT_PARALLEL_RESULT_KEY",
    "DEFAULT_WAIT_RESULT_KEY",
    "EdgeRule",
    "PARALLEL_SAMPLES",
    "call_edge_rule",
    "call_lint_raw",
    "call_raw_declared_targets",
    "call_raw_result_key",
    "call_read_keys",
    "check_result_edges",
    "parallel_check_definition",
    "parallel_edge_rule",
    "parallel_raw_declared_targets",
    "parallel_raw_result_key",
    "parallel_read_keys",
    "WAIT_SAMPLES",
    "wait_edge_rule",
    "wait_samples",
    "wait_raw_declared_targets",
    "wait_raw_result_key",
    "wait_read_keys",
]

_RUNNING = "running"

#: The result key of a state whose config names none, per kind: the one spelling.
#: ``fsm_llm.core.definitions.limits`` re-exports them and each ``KindSpec`` carries its own.
DEFAULT_CALL_RESULT_KEY = "call_result"
DEFAULT_PARALLEL_RESULT_KEY = "parallel_result"
DEFAULT_WAIT_RESULT_KEY = "wait_result"


def _raw_result_key_of(
    config_field: str, default: str
) -> Callable[[dict[str, Any], Any], str | None]:
    """The ``raw_result_key`` hook of a kind; *default* when the key is no string."""

    def raw_result_key(state: dict[str, Any], services: Any) -> str | None:
        key = state[config_field].get("result_key")
        return key if isinstance(key, str) and key else default

    return raw_result_key


@dataclass(frozen=True)
class EdgeRule:
    """What ``check_result_edges`` needs of one state whose producer writes its result key.

    ``samples`` are the ``(label, result)`` pairs the edges are run on. ``inputs`` and
    ``return_names`` are the host keys the state takes and merges. ``routed`` maps a
    sample label to the state its failure edge goes to instead of ``on_failure``.
    ``written`` are keys the engine writes that no ``returns`` or input names (a
    spawning call's ``handle_key``). ``kind``, ``producer`` and ``outcome`` are wire text.
    """

    kind: str
    producer: str
    outcome: str
    result_key: str
    on_failure: str
    samples: tuple[tuple[str, dict[str, Any] | None], ...]
    inputs: tuple[str, ...] = ()
    return_names: tuple[str, ...] = ()
    return_entry: str = "returns"
    routed: Mapping[str, str] = field(default_factory=dict)
    written: tuple[str, ...] = ()


# A result edge may read the result key or a handler-only key and is run on sample results; the loader calls this, never the validator.
def check_result_edges(
    rule: EdgeRule,
    transitions: Iterable[Any],
    handler_only: Iterable[str],
    evaluator: Any,
    logic_keys: Callable[[Any], set[str]],
    owned: Callable[[], Mapping[str, str]],
) -> str | None:
    """The loader's edge rule of a result-key state: a message with no state id, or ``None``.

    1. Every transition must read the ``result_key`` or a ``handler_only_keys``
       entry. This also catches an edge on an unrelated key, which the samples
       cannot see.
    2. The real evaluator (never a copy of its logic) runs the edges on
       ``rule.samples``. No edge may pass the absent or a ``running`` sample. On
       every other sample the failure edge (to ``on_failure``, or to the
       ``routed`` target of that label) must WIN: ``evaluator.winning_targets``
       is exactly that target.
    3. A return key may be neither a handler-only key nor a result key of the
       definition; an input or an engine-written key may not be a result key.

    *owned* returns ``{result key: label}`` of the whole definition and is called
    only when rules 1 and 2 passed.
    """
    handler_only = frozenset(handler_only)
    result_key = rule.result_key
    reads = {result_key, *handler_only}
    for transition in transitions:
        if not any(
            reads.intersection(condition.requires_context_keys or ())
            or reads.intersection(logic_keys(condition.logic))
            for condition in transition.conditions or ()
        ):
            return (
                f"the transition to {transition.target_state!r} must read the "
                f"{rule.kind} result key {result_key!r} (a condition that "
                "requires it or reads it in its logic), or it fires "
                f"before {rule.producer} has produced a result"
            )
    # other keys the edges require are present: an edge also gated on
    # one (an AND) must not escape the samples for lacking it
    others = {
        key: "x"
        for transition in transitions
        for condition in transition.conditions or ()
        for key in condition.requires_context_keys or ()
        if key != result_key and key not in handler_only
    }
    for label, result in rule.samples:
        goes_to = rule.routed.get(label, rule.on_failure)
        context: dict[str, Any] = dict(others)
        if result is not None:
            context[result_key] = result
        passing = [t for t in transitions if evaluator.transition_passes(t, context)]
        if result is None or result["status"] == _RUNNING:
            for transition in passing:
                return (
                    f"the transition to {transition.target_state!r} fires before "
                    f"{rule.producer} has produced a result (it passes when "
                    f"{result_key!r} is {label})"
                )
        elif not any(t.target_state == goes_to for t in passing):
            return (
                f"no transition to {goes_to!r} fires when "
                f"{rule.outcome} failed or aborted (it does not pass when "
                f"{result_key!r} is {label}, {result!r})"
            )
        else:
            # The failure edge must win outright through `winning_targets`, not just pass or tie: `on_failure` has no runtime reader.
            winners = evaluator.winning_targets(transitions, context)
            if winners != [goes_to]:
                other = next(target for target in winners if target != goes_to)
                if goes_to in winners:
                    return (
                        f"the transition to {goes_to!r} ties with the transition "
                        f"to {other!r} when {rule.outcome} failed or aborted (a tie "
                        "goes to the classifier model; the failure edge must win "
                        f"outright; they tie when {result_key!r} is {label}, "
                        f"{result!r})"
                    )
                return (
                    f"the transition to {other!r} wins over the failure edge to "
                    f"{goes_to!r} when {rule.outcome} failed or aborted (the lowest "
                    "priority number wins and the failure edge must win outright; "
                    f"it wins when {result_key!r} is {label}, {result!r})"
                )
    known = owned()
    for entry, names in (
        (rule.return_entry, rule.return_names),
        ("inputs", rule.inputs),
        # a key the engine writes that no merge or input names
        ("handle_key", rule.written),
    ):
        for name in names:
            if entry == rule.return_entry and name in handler_only:
                reason = "a handler_only_keys entry"
            elif name in known:
                reason = known[name]
            else:
                continue
            return f"{rule.kind} {entry} entry {name!r} collides with {reason}"
    return None


# Sample results of a call state, in the shape `call_result` takes.
CALL_SAMPLES: tuple[tuple[str, dict[str, Any] | None], ...] = (
    ("absent", None),
    (
        "running",
        {
            "status": "running",
            "target": "t",
            "template_identity": "x",
            "instance_identity": "y",
        },
    ),
    (
        "failed",
        {
            "status": "failed",
            "reason": "unknown_target",
            "target": None,
            "template_identity": None,
            "instance_identity": None,
        },
    ),
    (
        "aborted",
        {
            "status": "aborted",
            "reason": "budget_spent",
            "target": "t",
            "template_identity": "x",
            "instance_identity": "y",
        },
    ),
)


def call_edge_rule(state: Any) -> EdgeRule:
    """The result-edge rule of a call state, in the call wording."""
    config = state.call
    inputs = config.inputs
    if isinstance(inputs, str):
        inputs = (inputs,)
    elif isinstance(inputs, dict):
        inputs = ()
    return EdgeRule(
        kind="call",
        producer="the target",
        outcome="the call",
        result_key=config.result_key,
        on_failure=config.on_failure,
        samples=CALL_SAMPLES,
        # the list and the string form name parent keys the engine would never overwrite; the
        # mapping form names parameters of the target, which are no parent keys. A dotted
        # string reads INTO a value (as an expression does), so only the bare key collides
        inputs=inputs,
        return_names=tuple(config.returns),
        # a spawn's `handle_key` is written by the engine (it may be handler-only: a wait's
        # correlation key must be), so it only may not be the result key of another state
        written=(config.handle_key,) if config.handle_key else (),
    )


def call_read_keys(state: Any) -> tuple[str, ...]:
    """The keys a call state reads on arrival: its inputs, then its choice key."""
    config = state.call
    keys = [*config.input_reads]
    if config.choose is not None:
        keys.append(config.choose.key)
    if config.eval is not None:
        keys.extend(config.eval.reads)
    return tuple(dict.fromkeys(keys))


call_raw_result_key = _raw_result_key_of("call", DEFAULT_CALL_RESULT_KEY)


def _target_name(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def call_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    """The targets a RAW call state names, one entry each (``None``: no readable name).

    The ``target``, every ``choose.targets`` entry and the ``choose.fallback``. A
    value the loader refuses (a ``choose`` that is no object, a ``targets`` that is
    no list) is one ``None`` entry, so a caller that judges names fails closed.
    Called only for a state whose ``call`` value is a dict. Never raises.
    """
    config = state["call"]
    entries: list[str | None] = []
    # A call that evaluates a graph names no target that could be judged here: one unreadable
    # entry, so gate G5 refuses the state and V7 never takes it for an allow-listed call.
    if config.get("eval") is not None:
        entries.append(None)
    if config.get("target") is not None:
        entries.append(_target_name(config["target"]))
    choose = config.get("choose")
    if choose is None:
        return tuple(entries)
    if not isinstance(choose, dict):
        return (*entries, None)
    listed = choose.get("targets")
    if isinstance(listed, list):
        entries.extend(_target_name(name) for name in listed)
    elif listed is not None:
        entries.append(None)
    if choose.get("fallback") is not None:
        entries.append(_target_name(choose["fallback"]))
    return tuple(entries)


# The `parallel` kind shares the edge rule above and reads like a call state.
PARALLEL_SAMPLES: tuple[tuple[str, dict[str, Any] | None], ...] = (
    ("absent", None),
    ("running", {"status": "running"}),
    ("failed", {"status": "failed", "reason": "branch_failed"}),
    ("aborted", {"status": "aborted", "reason": "cancelled"}),
)


def parallel_edge_rule(state: Any) -> EdgeRule:
    """The result-edge rule of a parallel state, in the parallel wording."""
    config = state.parallel
    return EdgeRule(
        kind="parallel",
        producer="the branches",
        outcome="the fan-out",
        result_key=config.result_key,
        on_failure=config.on_failure,
        samples=PARALLEL_SAMPLES,
        inputs=config.reads,
        return_names=tuple(config.returns),
    )


def parallel_check_definition(definition: Any, state: Any) -> str | None:
    """The first branch of *state* whose inline graph does not load, as a message.

    An inline graph belongs to its document, so the document's own model validates it.
    """
    for index, branch in enumerate(state.parallel.branches or ()):
        graph = branch.graph
        if graph is None:
            continue
        try:
            type(definition).model_validate(graph.fsm)
        except (ValueError, RecursionError) as error:
            first = " ".join(str(error).split())[:400]
            return f"the graph of parallel branch {index} does not load: {first}"
    return None


def parallel_read_keys(state: Any) -> tuple[str, ...]:
    """The keys a parallel state reads when it decides: see ``ParallelStateConfig.reads``."""
    keys: tuple[str, ...] = state.parallel.reads
    return keys


parallel_raw_result_key = _raw_result_key_of("parallel", DEFAULT_PARALLEL_RESULT_KEY)


# A model never writes `parallel`: G5 reads this hook as "names a target", so it must never return an empty tuple, whatever the shape.
def parallel_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    """Every target a RAW parallel state names, ``None`` for an unreadable one."""
    config = state["parallel"]
    branches = config.get("branches")
    applications = branches if isinstance(branches, list) else [config.get("map")]
    names = [
        name
        for application in applications
        for name in (
            call_raw_declared_targets({"call": application})
            if isinstance(application, dict)
            else (None,)
        )
    ]
    return tuple(names) or (None,)


# The `wait` kind shares the edge rule above. The samples are shaped as the engine writes
# its record (`mode` "wait"; a failure the payload cannot fill, a cancel).
WAIT_SAMPLES: tuple[tuple[str, dict[str, Any] | None], ...] = (
    ("absent", None),
    ("running", {"status": "running", "mode": "wait"}),
    (
        "failed",
        {"status": "failed", "reason": "return_keys_missing", "mode": "wait"},
    ),
    ("aborted", {"status": "aborted", "reason": "cancelled", "mode": "wait"}),
)


# A several-notice wait also writes a `running` record that holds the arrivals so far (`value`):
# an edge that reads the list must not pass on it either.
_WAIT_ARRIVALS = [{"notice": "x", "payload": "x"}]
WAIT_PARTIAL_SAMPLE: tuple[str, dict[str, Any] | None] = (
    "partial",
    {"status": "running", "mode": "wait", "value": _WAIT_ARRIVALS},
)


# A wait with a timeout ends `failed/budget_spent` when its deadline passes, keeping the
# arrivals so far of a several-notice wait as `value`.
WAIT_TIMEOUT_LABEL = "timeout"


def wait_samples(state: Any) -> tuple[tuple[str, dict[str, Any] | None], ...]:
    """``WAIT_SAMPLES``, plus the partial record of a several-notice wait and the
    timeout record of a wait with a timeout."""
    config = state.wait
    samples = WAIT_SAMPLES
    if config.is_multi:
        samples = (*samples, WAIT_PARTIAL_SAMPLE)
    if config.timeout_seconds is None:
        return samples
    timed_out: dict[str, Any] = {
        "status": "failed",
        "reason": "budget_spent",
        "mode": "wait",
    }
    if config.is_multi:
        timed_out["value"] = _WAIT_ARRIVALS
    return (*samples, (WAIT_TIMEOUT_LABEL, timed_out))


def wait_edge_rule(state: Any) -> EdgeRule:
    """The result-edge rule of a wait state, in the wait wording.

    Its correlation key counts as taken, so it may not be a result key of the definition.
    """
    config = state.wait
    return EdgeRule(
        kind="wait",
        producer="the notice",
        outcome="the wait",
        result_key=config.result_key,
        on_failure=config.on_failure,
        samples=wait_samples(state),
        inputs=wait_read_keys(state),
        return_names=tuple(config.returns),
        routed=(
            {} if config.on_timeout is None else {WAIT_TIMEOUT_LABEL: config.on_timeout}
        ),
    )


def wait_read_keys(state: Any) -> tuple[str, ...]:
    """The keys a wait state reads: its correlation key, when it declares one."""
    key = state.wait.correlation_key
    return () if key is None else (key,)


wait_raw_result_key = _raw_result_key_of("wait", DEFAULT_WAIT_RESULT_KEY)


# A model never writes `wait`: this hook answers one unreadable entry, never `()` and never the notice name (a notice is no executable id).
def wait_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    """One unreadable target for every RAW wait state."""
    return (None,)


def _declared_names(state: Any) -> set[str]:
    """The key names a raw state declares for extraction (never raises)."""
    form = state.get("conversation") if isinstance(state, dict) else None
    if not isinstance(form, dict):
        return set()
    names: set[str] = set()
    required = form.get("required_context_keys")
    if isinstance(required, list):
        names.update(k for k in required if isinstance(k, str))
    for channel in ("field_extractions", "classification_extractions"):
        entries = form.get(channel)
        for entry in entries if isinstance(entries, list) else ():
            name = entry.get("field_name") if isinstance(entry, dict) else None
            if isinstance(name, str):
                names.add(name)
    return names


def call_lint_raw(
    state_id: str, state: dict[str, Any], fsm_data: dict[str, Any], services: Any
) -> list[str]:
    """Two WARNINGS, never an error, for one RAW call state.

    An earlier call state writes the same result key; or the ``choose`` key is extracted by
    no state and not listed in ``handler_only_keys`` (with no value the call takes its
    ``fallback`` or ends ``failed``, ``unknown_target``). The second rule does not see a
    ``set`` or a ``returns`` that writes the key. Quiet for a raw shape the loader refuses.
    """
    return [
        *_shared_key_lint(state_id, state, fsm_data, services),
        *_choose_lint(state_id, state, fsm_data),
    ]


def _shared_key_lint(
    state_id: str, state: dict[str, Any], fsm_data: dict[str, Any], services: Any
) -> list[str]:
    """A call state whose result key an EARLIER call state of the definition also writes."""
    states = fsm_data.get("states")
    if not isinstance(states, dict):
        return []
    key = call_raw_result_key(state, services)
    for other_id, other in states.items():
        if other_id == state_id:
            return []  # it is the first state with this key (or the order says so)
        call = other.get("call") if isinstance(other, dict) else None
        if isinstance(call, dict) and call_raw_result_key(other, services) == key:
            return [
                f"Call state '{state_id}' writes its result to '{key}', which call state "
                f"'{other_id}' also writes: each record is stamped with its state, so both "
                "run, but the later record replaces the earlier one, and an edge that reads "
                "the first result after the second call ran reads the second; give each call "
                "state its own result_key"
            ]
    return []


def _choose_lint(
    state_id: str, state: dict[str, Any], fsm_data: dict[str, Any]
) -> list[str]:
    choose = state["call"].get("choose")
    key = choose.get("key") if isinstance(choose, dict) else None
    if not isinstance(key, str) or not key:
        return []
    listed = fsm_data.get("handler_only_keys")
    if isinstance(listed, list) and key in listed:
        return []
    states = fsm_data.get("states")
    if isinstance(states, dict) and any(
        key in _declared_names(other) for other in states.values()
    ):
        return []
    return [
        f"Call state '{state_id}' chooses its target by '{key}', which no state "
        "extracts and handler_only_keys does not list: only the host could write "
        "it, and with no value the call takes its fallback or ends failed "
        "(unknown_target)"
    ]
