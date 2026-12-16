"""The rules the result-key kinds share, and the home of the ``call``, ``parallel`` and ``wait`` kinds' hooks.

A leaf core module like ``state_kinds`` (standard library only, never imports a
``fsm_llm`` module, never logs): ``state_kinds`` imports it, so it can import nothing back
(it takes what it needs from ``state_kinds`` as arguments).

Interface contract:

- ``check_result_edges(definition, state, evaluator, logic_keys, *, kind, producer, outcome,
  result_key, on_failure, inputs, return_names, return_entry, samples, owned, routed=None)``: the
  loader's cross-state edge rule of a kind whose driver writes ``context[result_key]``
  after the state was entered (``synthesize``, ``call``, ``parallel`` and ``wait``). Returns a message (without the
  ``State '<id>':`` prefix) or ``None``. *definition* and *state* are read by ``getattr``;
  *evaluator* is the real ``TransitionEvaluator`` (``transition_passes`` and
  ``winning_targets``) and *logic_keys* is ``definitions.logic_referenced_keys`` (handed
  in: this leaf cannot import them); *samples* is the tuple of ``(label, result)`` the edges
  are run on (``None`` is "no result yet", each result has a ``status``); *owned* is a
  zero-argument callable returning ``{result key: label}`` of the whole definition
  (``state_kinds.owned_result_keys``), called only when the edge rules passed; *routed* maps a
  sample label to the state its failure edge goes to instead of *on_failure*; *written* names the
  keys the engine writes that no ``returns`` or input names (a spawning call's ``handle_key``):
  each may not be the result key of another state. The wording
  parameters *kind*, *producer*, *outcome* and *return_entry* (the label of the
  *return_names* list) name the kind in the messages, which are wire text. Never raises on a
  loaded state.
- ``CALL_SAMPLES``: the sample results the loader runs a call state's edges on (``None`` is
  "no result yet"), shaped as the engine writes ``call_result``
  (``{status, reason, target, template_identity, instance_identity}``; the strings are the
  wire values of ``codes.Status`` and ``codes.Reason``, pinned by ``test_codes``).
- ``call_check_definition(definition, state, evaluator, logic_keys, owned)``:
  ``check_result_edges`` in the call wording over the state's ``call`` config (its
  ``choose`` key is a read, not a result key).
- ``call_read_keys(state)``: the keys its ``inputs`` read (``CallStateConfig.input_reads``:
  the list form names them, a mapping of expressions reads them, a string names the key of
  the argument object), then its ``choose`` key and the keys its ``eval.graph`` reads,
  duplicates dropped.
- ``call_raw_declared_targets(state)``: the executable ids a RAW call state names (its
  ``target``, every ``choose.targets`` entry, the ``choose.fallback``), one entry each,
  ``None`` for a value that is not a non-empty string and for a state that sets ``eval``.
  Never raises; a value the loader
  refuses (a ``choose`` that is no object, a ``targets`` that is no list) is one ``None``
  entry, so a caller that judges names fails closed. Read by V7 and gate G5.
- ``PARALLEL_SAMPLES``, ``parallel_check_definition(definition, state, evaluator, logic_keys,
  owned)``, ``parallel_read_keys(state)``, ``parallel_raw_result_key(state, services)`` and
  ``parallel_raw_declared_targets(state)``: the hooks of the ``parallel`` kind. The samples are
  shaped as the engine writes its result key (``status``, ``reason`` when set; the strings are
  wire values pinned by ``test_codes``); the edge rule is ``check_result_edges`` in the
  parallel wording; the read keys are ``ParallelStateConfig.reads``; the raw targets name every
  target a RAW parallel state names, one entry per name, ``None`` for an unreadable one, never
  empty and never raising (gate G5 reads "names a target" as "refuse the state").
- ``call_raw_result_key(state, services)`` and ``call_lint_raw(state_id, state, fsm_data,
  services)``: the raw twins the validator reads (the result key a call state writes, and
  its warnings). Never raise on a raw dict (a malformed value is the loader's refusal to
  report) and never stricter than the loader.
- ``WAIT_SAMPLES``, ``wait_samples(state)`` (``WAIT_SAMPLES`` plus the partial record of a
  several-notice wait and, with a timeout, the ``timeout`` record ``failed/budget_spent`` whose
  edge goes to ``on_timeout``), ``wait_check_definition(definition, state, evaluator, logic_keys, owned)``,
  ``wait_read_keys(state)``, ``wait_raw_result_key(state, services)`` and
  ``wait_raw_declared_targets(state)``: the hooks of the ``wait`` kind. The samples are shaped as
  the engine writes the record (``status``, ``reason`` when set, ``mode`` ``wait``; wire values
  pinned by ``test_codes``); the edge rule is ``check_result_edges`` in the wait wording, with
  the correlation key as the one key the state takes; the read keys are the correlation key
  alone; the raw targets are ONE ``None`` entry for every raw wait state (a wait names no
  executable, but gate G5 reads "names a target" as "refuse the state"), never raising.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import Any

__all__ = [
    "CALL_SAMPLES",
    "PARALLEL_SAMPLES",
    "call_check_definition",
    "call_lint_raw",
    "call_raw_declared_targets",
    "call_raw_result_key",
    "call_read_keys",
    "check_result_edges",
    "parallel_check_definition",
    "parallel_raw_declared_targets",
    "parallel_raw_result_key",
    "parallel_read_keys",
    "WAIT_SAMPLES",
    "wait_check_definition",
    "wait_samples",
    "wait_raw_declared_targets",
    "wait_raw_result_key",
    "wait_read_keys",
]

_RUNNING = "running"


# DECISION plan-2026-11-10T194139-2cefeb61/D-034 and
# plan-2026-11-10T194139-2cefeb61/D-035: an edge of a result-key state (or of a
# synthesize form) may read the result key OR a handler-only key (a host edge gated on a
# handler-written key), and is then RUN on four sample results by the real evaluator. Do NOT
# require the result key alone, do NOT move this check to validator.py (it may
# never be stricter than the loader; the loader calls it, see
# `FSMDefinition._check_kind_rules` and `synthesize_form`), and do NOT fall back to a
# structural "mentions the key" rule alone: review pass 2 reproduced both holes
# (`status == "failed"` strands the parent after an abort; a `!` edge on
# the result fires only when there is none).
def check_result_edges(
    definition: Any,
    state: Any,
    evaluator: Any,
    logic_keys: Callable[[Any], set[str]],
    *,
    kind: str,
    producer: str,
    outcome: str,
    result_key: str,
    on_failure: str,
    inputs: Iterable[str],
    return_names: Iterable[str],
    return_entry: str,
    samples: Iterable[tuple[str, dict[str, Any] | None]],
    owned: Callable[[], Mapping[str, str]],
    routed: Mapping[str, str] | None = None,
    written: Iterable[str] = (),
) -> str | None:
    """Cross-state rules for a state of a result-key kind (they need the whole FSM).

    1. Every transition must read the state's ``result_key`` (a condition that
       requires it or reads it in its logic) or a ``handler_only_keys`` entry
       (only a handler or the producer writes one). This is necessary, not enough (rule 2 runs the
       edges); it also catches an edge on an unrelated key, which the samples
       of rule 2 cannot see.
    2. The real evaluator (``TransitionEvaluator.transition_passes``, never a
       copy of its logic) runs the state's edges on the four sample results,
       shaped as the producer (an executor) writes them (``status`` of ``running``, ``failed``
       or ``aborted``, or no result at all). No edge may pass the absent or the
       ``running`` sample (it would fire before the producer has decided), and an
       edge to ``on_failure`` must pass the ``failed`` sample and an edge to it
       the ``aborted`` sample (or the parent is stranded after a failure), and
       it must WIN there: ``evaluator.winning_targets`` is exactly
       ``[on_failure]`` (a lower priority number that also passes, or a tie at
       the lowest number, is refused in its own wording). An edge on a
       handler-only key alone passes no sample: fine, but it cannot be the
       failure edge. ``routed`` maps the label of a sample to the state ITS failure edge goes to
       instead of ``on_failure`` (the ``timeout`` sample of a wait, to ``on_timeout``): the rule
       is the same, with that target.
    3. Host keys a state returns or takes may not be producer-owned: a
       return key merged by ``pop_fsm`` would write a value the child's model
       extracted over a handler-only key, a synthesize result or an llm
       result; an input named like a result would be overwritten by the producer.
       (An llm ``messages_key`` is internal-prefixed and so can never be a
       public return key.)
    """
    handler_only = frozenset(getattr(definition, "handler_only_keys", None) or ())
    reads = {result_key, *handler_only}
    for transition in state.transitions:
        if not any(
            reads.intersection(condition.requires_context_keys or ())
            or reads.intersection(logic_keys(condition.logic))
            for condition in transition.conditions or ()
        ):
            return (
                f"the transition to {transition.target_state!r} must read the "
                f"{kind} result key {result_key!r} (a condition that "
                "requires it or reads it in its logic), or it fires "
                f"before {producer} has produced a result"
            )
    # other keys the edges require are present: an edge also gated on
    # one (an AND) must not escape the samples for lacking it
    others = {
        key: "x"
        for transition in state.transitions
        for condition in transition.conditions or ()
        for key in condition.requires_context_keys or ()
        if key != result_key and key not in handler_only
    }
    for label, result in samples:
        goes_to = (routed or {}).get(label, on_failure)
        context: dict[str, Any] = dict(others)
        if result is not None:
            context[result_key] = result
        passing = [
            t for t in state.transitions if evaluator.transition_passes(t, context)
        ]
        if result is None or result["status"] == _RUNNING:
            for transition in passing:
                return (
                    f"the transition to {transition.target_state!r} fires before "
                    f"{producer} has produced a result (it passes when "
                    f"{result_key!r} is {label})"
                )
        elif not any(t.target_state == goes_to for t in passing):
            return (
                f"no transition to {goes_to!r} fires when "
                f"{outcome} failed or aborted (it does not pass when "
                f"{result_key!r} is {label}, {result!r})"
            )
        else:
            # DECISION plan-2026-11-28T050702-8525c797/D-004: the failure edge
            # must WIN outright (it is the unique winner of the real ranking),
            # not just pass. An earlier-priority edge that also passes
            # misroutes the parent, and a tie sends it to the classifier model
            # on the path that is meant to be deterministic; `on_failure` has
            # no runtime reader, so this rule is the whole contract. Do NOT
            # relax it to "passes" or to "wins or ties", and do NOT copy the
            # ranking here: ask `winning_targets`, the ranking the runtime
            # runs. The sampler stays the `"x"` fill (D-005): a failure edge
            # gated on another key is a known limit, put the gate on the retry
            # edge at a LOWER priority number.
            winners = evaluator.winning_targets(state.transitions, context)
            if winners != [goes_to]:
                other = next(target for target in winners if target != goes_to)
                if goes_to in winners:
                    return (
                        f"the transition to {goes_to!r} ties with the transition "
                        f"to {other!r} when {outcome} failed or aborted (a tie "
                        "goes to the classifier model; the failure edge must win "
                        f"outright; they tie when {result_key!r} is {label}, "
                        f"{result!r})"
                    )
                return (
                    f"the transition to {other!r} wins over the failure edge to "
                    f"{goes_to!r} when {outcome} failed or aborted (the lowest "
                    "priority number wins and the failure edge must win outright; "
                    f"it wins when {result_key!r} is {label}, {result!r})"
                )
    known = owned()
    for entry, names in (
        (return_entry, return_names),
        ("inputs", inputs),
        ("handle_key", written),  # a key the engine writes that no merge or input names
    ):
        for name in names:
            if entry == return_entry and name in handler_only:
                reason = "a handler_only_keys entry"
            elif name in known:
                reason = known[name]
            else:
                continue
            return f"{kind} {entry} entry {name!r} collides with {reason}"
    return None


# Sample results of a call state (the shape `call_result` takes: D-015). `None` is "no result yet".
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


def call_check_definition(
    definition: Any,
    state: Any,
    evaluator: Any,
    logic_keys: Callable[[Any], set[str]],
    owned: Callable[[], Mapping[str, str]],
) -> str | None:
    """Cross-state rules of a call state: ``check_result_edges`` in the call wording."""
    config = state.call
    return check_result_edges(
        definition,
        state,
        evaluator,
        logic_keys,
        kind="call",
        producer="the target",
        outcome="the call",
        result_key=config.result_key,
        on_failure=config.on_failure,
        # the list and the string form name parent keys the engine would never overwrite; the
        # mapping form names parameters of the target, which are no parent keys. A dotted
        # string reads INTO a value (as an expression does), so only the bare key collides
        inputs=(config.inputs,)
        if isinstance(config.inputs, str)
        else config.inputs
        if not isinstance(config.inputs, dict)
        else (),
        return_names=tuple(config.returns),
        return_entry="returns",
        samples=CALL_SAMPLES,
        owned=owned,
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


def call_raw_result_key(state: dict[str, Any], services: Any) -> str | None:
    """The result key of a RAW call state (the default when absent or not a string)."""
    key = state["call"].get("result_key")
    return key if isinstance(key, str) and key else services.default_call_result_key


def _target_name(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def call_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    """The targets a RAW call state names, one entry each (``None``: no readable name).

    The raw twin of what ``CallStateConfig`` holds, for the two judges of a model-written
    body (V7 and gate G5), which read the dict before any ``State`` exists. Called only for
    a state whose ``call`` value is a dict. Never raises.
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


# The `parallel` kind (plan e2f26d0e D-006) shares the edge rule above and reads like a call state.
PARALLEL_SAMPLES: tuple[tuple[str, dict[str, Any] | None], ...] = (
    ("absent", None),
    ("running", {"status": "running"}),
    ("failed", {"status": "failed", "reason": "branch_failed"}),
    ("aborted", {"status": "aborted", "reason": "cancelled"}),
)


def parallel_check_definition(
    definition: Any,
    state: Any,
    evaluator: Any,
    logic_keys: Callable[[Any], set[str]],
    owned: Callable[[], Mapping[str, str]],
) -> str | None:
    """Cross-state rules of a parallel state: its inline graphs load, then
    ``check_result_edges`` in the parallel wording."""
    config = state.parallel
    problem = _inline_graph_problem(definition, config)
    if problem is not None:
        return problem
    return check_result_edges(
        definition,
        state,
        evaluator,
        logic_keys,
        kind="parallel",
        producer="the branches",
        outcome="the fan-out",
        result_key=config.result_key,
        on_failure=config.on_failure,
        inputs=config.reads,
        return_names=tuple(config.returns),
        return_entry="returns",
        samples=PARALLEL_SAMPLES,
        owned=owned,
    )


def _inline_graph_problem(definition: Any, config: Any) -> str | None:
    """The first branch of *config* whose inline graph is no loadable definition, as a message.
    An inline graph belongs to its document, so it is validated by the document's own model."""
    for index, branch in enumerate(config.branches or ()):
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


def parallel_raw_result_key(state: dict[str, Any], services: Any) -> str | None:
    """The result key of a RAW parallel state (the default when absent or not a string)."""
    key = state["parallel"].get("result_key")
    return key if isinstance(key, str) and key else services.default_parallel_result_key


# DECISION plan-2026-12-08T223831-e2f26d0e/D-030
# A model never writes a `parallel` state (version 1). Gate G5 has no code of its own for it: it
# reads this hook as "the state names a target" and refuses the state (`call-state`), so the hook
# must NEVER return an empty tuple, whatever the shape (a malformed `parallel` is one `None`
# entry), and V7 refuses the key outright (`core/verify/executable_model.py`). Do NOT return `()` for a
# shape that names nothing, do NOT judge branch targets against an allow-list here (a fan-out has
# no allow-list answer yet), and do NOT add the field to `synthesis/policy.py` (it is within 50
# lines of the module cap). See decisions.md D-030.
def parallel_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    """The targets a RAW parallel state names (see the module contract)."""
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


# The `wait` kind (plan 9ee64bbc D-009, D-027) shares the edge rule above. The samples are shaped
# as the engine writes its record (`mode` "wait"; a failure the payload cannot fill, a cancel).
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
# an edge that reads the list must not pass on it either (plan b437dce8 step 6).
_WAIT_ARRIVALS = [{"notice": "x", "payload": "x"}]
WAIT_PARTIAL_SAMPLE: tuple[str, dict[str, Any] | None] = (
    "partial",
    {"status": "running", "mode": "wait", "value": _WAIT_ARRIVALS},
)


# A wait with a timeout ends `failed/budget_spent` when its deadline passes (the reason of a spent
# budget, plan b437dce8 D-013), keeping the arrivals so far of a several-notice wait as `value`.
WAIT_TIMEOUT_LABEL = "timeout"


def wait_samples(state: Any) -> tuple[tuple[str, dict[str, Any] | None], ...]:
    """The sample results of a wait state: ``WAIT_SAMPLES``, the partial record of the
    several-notice form and the timeout record of a wait with a timeout."""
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


def wait_check_definition(
    definition: Any,
    state: Any,
    evaluator: Any,
    logic_keys: Callable[[Any], set[str]],
    owned: Callable[[], Mapping[str, str]],
) -> str | None:
    """Cross-state rules of a wait state: ``check_result_edges`` in the wait wording (its
    correlation key is a key it takes, so it may not be a result key of the definition)."""
    config = state.wait
    return check_result_edges(
        definition,
        state,
        evaluator,
        logic_keys,
        kind="wait",
        producer="the notice",
        outcome="the wait",
        result_key=config.result_key,
        on_failure=config.on_failure,
        inputs=wait_read_keys(state),
        return_names=tuple(config.returns),
        return_entry="returns",
        samples=wait_samples(state),
        owned=owned,
        routed=(
            None
            if config.on_timeout is None
            else {WAIT_TIMEOUT_LABEL: config.on_timeout}
        ),
    )


def wait_read_keys(state: Any) -> tuple[str, ...]:
    """The keys a wait state reads: its correlation key, when it declares one."""
    key = state.wait.correlation_key
    return () if key is None else (key,)


def wait_raw_result_key(state: dict[str, Any], services: Any) -> str | None:
    """The result key of a RAW wait state (the default when absent or not a string)."""
    key = state["wait"].get("result_key")
    return key if isinstance(key, str) and key else services.default_wait_result_key


# DECISION plan-2026-12-11T071623-9ee64bbc/D-027
# A model never writes a `wait` state. A wait names no executable, but gate G5 refuses a state
# only through this hook ("names a target", `call-state`, as for `parallel`), so it answers ONE
# unreadable entry whatever the shape, and V7 refuses the key outright
# (`core/verify/executable_model.py`). Do NOT return `()` because a wait names no target (G5 would let
# the state through), do NOT return the notice name as a target (a notice is no executable id
# and would then be judged against the executables allow-list), and do NOT add a field to
# `synthesis/policy.py` (within 50 lines of the module cap).
def wait_raw_declared_targets(state: dict[str, Any]) -> tuple[str | None, ...]:
    """One unreadable target for every RAW wait state (see the module contract)."""
    return (None,)


def _declared_names(state: Any) -> set[str]:
    """The key names a raw state declares for extraction (never raises)."""
    if not isinstance(state, dict):
        return set()
    names: set[str] = set()
    required = state.get("required_context_keys")
    if isinstance(required, list):
        names.update(k for k in required if isinstance(k, str))
    for channel in ("field_extractions", "classification_extractions"):
        entries = state.get(channel)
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
        "extracts and handler_only_keys does not list: only a handler could write "
        "it, and with no value the call takes its fallback or ends failed "
        "(unknown_target)"
    ]
