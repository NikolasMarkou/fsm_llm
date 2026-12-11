"""The state kinds: which kinds of state exist and the rules each kind owns.

A state is one of six kinds: ``conversation`` (the default: field, bulk and classification
extraction, then a reply), ``llm`` (Pass 1 is one model completion over a consumer-owned
transcript), ``synthesize`` (an executor outside core obtains a compiled procedure and the
engine runs it as a child; an engine without that executor refuses the state), ``call``
(the engine runs one target and merges its outputs), ``parallel`` (the engine applies several
tools at once and joins them in one record) and ``wait`` (the run waits for a notice from
outside and records it; an engine without an executor of the kind refuses the state). The
rules of a kind live in its spec,
once: the loader, the analyses, the dry-run gate and the engine read the spec and never
test ``state.llm`` or ``state.synthesize`` themselves (an AST test bans it).

A leaf core module: it imports only the standard library and its sibling leaves
``kind_call`` (the ``call`` and ``parallel`` hooks and the edge rule the result-key kinds share),
``kind_llm`` and ``kind_hooks`` (the hook defaults), never logs and never raises on a loaded
state. A state is read through ``getattr`` (its kind config by field name), so there is no
``State`` import and ``definitions`` can import this module. ``fsm_llm/__init__.py`` does not
import it; the registry is internal.

Interface contract:

- ``KINDS``: the ordered tuple of specs, the default kind first. The order is the detection
  order: ``kind_of`` returns the first spec whose config field is set, else the default. The
  State validator refuses two configs, but ``model_construct`` and ``model_copy(update=)``
  bypass it, which is why the order is fixed.
- ``kind_of(state)``: the ``KindSpec`` of a state or any object with the same attributes.
  Never raises.
- ``get_kind(name)``: the spec with that name, ``KeyError`` for an unknown one.
- ``KindSpec`` fields (declarative rules and verifier hooks; what a kind does in Pass 1 is
  the engine's, in ``fsm_llm.engine.kinds``):

  - ``name``: the kind name, the value of ``State.kind``.
  - ``config_field``: the ``State`` field holding the kind's config model, ``None`` for the
    default kind.
  - ``result_key(state)``: the context key the kind writes its result to, or ``None``. Such
    a key is handler-only: no extraction may write it.
  - ``inherits_result_on_push``: ``False`` when ``API.push_fsm`` must drop the parent's value
    of the result key from the child's initial context.
  - ``forbidden_declarations``: the ``State`` fields the kind cannot also declare (they would
    be dead config); a field is declared when its value is truthy.
  - ``check_state(state)``: the kind's structural rule over one state, called after the
    forbidden declarations: a message without the ``State '<id>':`` prefix, or ``None``.
  - ``dryrun_judged``: ``False`` when gate G6a does not judge the edges leaving the state.
  - ``minted_keys(state)``: the ordered names the pipeline mints a plain extraction for: the
    auto-minted keys (``required_context_keys`` then each edge's ``requires_context_keys``,
    first occurrence order, minus the keys a ``classification_extractions`` entry owns and
    the names an explicit extraction overrides), then the explicit ``field_extractions``
    names in list order. Empty for the other kinds. This is the ONE minting rule: the
    pipeline and the flow analyses read the same tuple; never spell it elsewhere.
  - ``produced_keys(state, handler_only, result_names=None)``: a ``frozenset`` of the keys
    the state can write on arrival or while the conversation sits in it, the one arrival rule
    of G3 and G4: ``minted_keys`` minus ``handler_only``; the classification fields minus
    ``result_names`` (the result keys of the whole definition: classification may write a
    listed ``handler_only`` key, never a result key; ``None`` closes classification by
    ``handler_only`` too); the state's own ``result_key``; the keys of its ``set``
    (handler-only or not); and, for ``call``, ``parallel`` and ``wait``, the parent keys of its
    ``returns``.
  - ``read_keys(state)``: the keys the state READS on arrival, in order (``call``: those its
    ``inputs`` read, then its ``choose`` key; ``wait``: its ``correlation_key``). Gate G3 finds
    each declared on every path to the state (``undeclared-input``); a read is not a write.
    Empty for ``synthesize`` too: G3 does not judge its ``inputs`` (the executor checks them
    at run time).
  - ``sample_results(state)``: ``((label, result), ...)`` the loader runs the state's edges
    on, ``None`` for "no result yet", shaped as the kind writes its result key. Empty for a
    kind with none.
  - ``check_definition(definition, state, evaluator, logic_keys)``: the cross-state rule: a
    message or ``None``. The loader hands in the two services this leaf may not import, the
    real ``TransitionEvaluator`` and ``definitions.logic_referenced_keys``. The edge check
    stays in the loader, never in ``validator.py``, which may not be stricter than the
    loader.
  - ``mentioned_keys(state)``: the keys the state declares or requires, duplicates kept:
    ``required_context_keys``, the ``set`` keys, each field and classification extraction
    name and each condition's ``requires_context_keys``. Reading a key in a gate's logic is
    no mention, nor is a ``result_key``. Gate G6a narrows a key to a type only when no other
    state mentions it.
  - ``typed_keys(state)``: ``{key: (kind, intents)}`` for the keys the state's own
    extraction types: ``"intent"`` (a classification, with its intent names), ``"bool"`` or
    ``"number"`` (a typed field) or ``"any"`` (every other field type; a later entry of the
    same name wins). G6a drops the ``"any"`` entries.
  - ``lint_raw(state_id, state_dict, fsm_data, services)``: lint over the RAW dict of one
    state (``FSMValidator`` never builds a ``State``): a list of WARNING messages, never an
    error. Called only when the raw ``config_field`` value is a dict; ``services`` is a
    ``RawLintServices``.
  - ``raw_result_key(state_dict, services)``: the raw twin of ``result_key``; the validator
    warns on an extraction channel naming such a key.
  - ``declared_tools(state)``: the names of the tools the config declares (``llm.tools``,
    each entry's ``function.name``), unnamed entries skipped. Read through
    ``declared_tool_names``.
  - ``raw_declared_tools(state_dict)``: the raw twin for gate G5: one entry per declared
    tool, ``None`` for one with no readable name (G5 refuses it). Never raises.
  - ``raw_declared_targets(state_dict)``: the executable ids a RAW config names as targets
    (``call``: ``target``, every ``choose.targets`` entry, ``choose.fallback``), ``None`` for
    an unreadable one. V7 requires each on ``allow["executables"]`` and
    ``requires.executables``; gate G5 refuses a state of a kind that names any, so the
    ``parallel`` and ``wait`` hooks never answer an empty tuple (``wait`` answers one ``None``:
    it names no executable). Never raises.
  - ``supported_in_procedure``: ``False`` when a stored procedure may not hold the kind
    (refused with ``completion_unsupported``).
  - ``requires_executor``: ``True`` when the kind may not run as ``conversation``: an engine
    with no executor of the kind refuses the definition with ``MissingExecutorError``
    (``executor_for`` is the one rule). ``synthesize`` and ``wait``.
  - ``requires_targets``: ``True`` when the state names its target by id: an engine with no
    ``TargetResolver`` (``API(targets=)``) refuses the definition with
    ``MissingExecutorError``. Only ``call``.
  - ``role_fields``: the ``Role`` fields a state of the kind takes; empty means a role is
    refused at load (``definitions.role.role_problem``). ``conversation``: ``persona``,
    ``instructions``, ``model``, ``context_scope``. ``call``: ``persona``, ``instructions``,
    ``model``, ``tools``, ``approval``, ``max_seconds``. ``llm``, ``synthesize``, ``parallel``
    and ``wait``: none.

- ``RawLintServices``: the facts the raw lint needs and this leaf may not import: the reply
  kinds of a completion, the default result keys of the kinds that have one and the reader of
  the string literals of a JsonLogic node. ``validator`` builds it.
- ``raw_kinds(state_dict)``: the specs a raw state dict holds a config for, in registry
  order.
- ``state_problem(state)``: the one State-level refusal: for every kind whose config the
  state holds, in registry order, its first forbidden declaration (``a <kind> state cannot
  also declare [...]``), then ``check_state``. The State validator raises
  ``ValueError(f"State '<id>': {problem}")`` from it, so the loader and ``fsm-llm-validate``
  give one verdict. Every set config is judged, not only that of ``kind_of``.
- ``definition_problem(definition, state, evaluator, logic_keys)``: the first
  ``check_definition`` message over the same kinds, else ``None``; the loader prefixes it
  with the state id.
- ``owned_result_keys(states)``: ``{result key: "result_key of a <kind> state"}`` in
  registry order (a later kind wins a shared key): the labels of the loader's collision
  refusal.

``State.kind`` is a plain property over ``kind_of``, never a field, a computed field or a
private attribute: any of them would reach ``model_dump`` and move ``fsm_id`` and the
library digest.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

from fsm_llm.core.kind_call import (
    CALL_SAMPLES,
    PARALLEL_SAMPLES,
    WAIT_SAMPLES,
    call_check_definition,
    call_lint_raw,
    call_raw_declared_targets,
    call_raw_result_key,
    call_read_keys,
    check_result_edges,
    parallel_check_definition,
    parallel_raw_declared_targets,
    parallel_raw_result_key,
    parallel_read_keys,
    wait_check_definition,
    wait_raw_declared_targets,
    wait_raw_result_key,
    wait_read_keys,
)
from fsm_llm.core.kind_hooks import (
    _mentioned_keys,
    _no_declared_tools,
    _no_definition_problem,
    _no_lint,
    _no_minted_keys,
    _no_raw_declared_targets,
    _no_raw_declared_tools,
    _no_raw_result_key,
    _no_read_keys,
    _no_result_key,
    _no_samples,
    _no_state_problem,
    _on_failure_check,
    _result_key_of,
    _synthesize_raw_result_key,
    _typed_keys,
)
from fsm_llm.core.kind_llm import (
    _llm_check_state,
    _llm_declared_tools,
    _llm_lint_raw,
    _llm_raw_declared_tools,
    _llm_raw_result_key,
)

__all__ = [
    "CALL",
    "LLM",
    "CONVERSATION",
    "KINDS",
    "PARALLEL",
    "SYNTHESIZE",
    "SYNTHESIZE_SAMPLES",
    "WAIT",
    "StateKindName",
    "KindSpec",
    "RawLintServices",
    "declared_tool_names",
    "definition_problem",
    "get_kind",
    "kind_of",
    "owned_result_keys",
    "raw_kinds",
    "state_problem",
]

_E = TypeVar("_E", bound=Enum)


class StateKindName(str, Enum):
    """The names of the six built-in state kinds (the values of ``State.kind``).

    Named for the state kinds, not ``codes.CompletionKind`` (the ``kind`` of a
    model reply: calls, final, malformed). Use ``.value`` in messages.
    """

    CONVERSATION = "conversation"
    LLM = "llm"
    SYNTHESIZE = "synthesize"
    CALL = "call"
    PARALLEL = "parallel"
    WAIT = "wait"

    @classmethod
    def from_string(cls: type[_E], value: str) -> _E:
        """The member for *value*; ``ValueError`` for an unknown string."""
        for member in cls:
            if member.value == value:
                return member
        raise ValueError(
            f"unknown state kind {value!r}; expected one of {[m.value for m in cls]}"
        )


# DECISION plan-2026-11-10T194139-2cefeb61/D-017 (item 7)
# This is the ONE minting rule. It used to be spelled twice (the pipeline's
# `_build_field_configs_from_state` and a hand mirror `_minted_keys` in
# core/verify/flow.py, kept equal by a parity test); both now read it through
# `KindSpec.minted_keys`. Do NOT re-spell it in either place and do NOT change
# it without the corpus: the llm/synthesize exclusion (those kinds use
# `_no_minted_keys`), the classification-owned filter (anchored below, D-006 of
# plan 21cd7f8e) and explicit `field_extractions` winning over an auto-minted
# key.
def _conversation_minted_keys(state: Any) -> tuple[str, ...]:
    """The conversation kind's ``minted_keys`` (see the module contract)."""
    auto: list[str] = list(getattr(state, "required_context_keys", None) or [])
    for transition in getattr(state, "transitions", None) or []:
        for condition in getattr(transition, "conditions", None) or []:
            for key in getattr(condition, "requires_context_keys", None) or []:
                if key not in auto:
                    auto.append(key)
    # DECISION plan-2026-09-19T175721-21cd7f8e/D-006: a key owned by a
    # classification_extractions entry is NOT auto-minted as a plain
    # extraction. Minting it let the plain extractor fill a key the
    # classifier had just rejected below its confidence threshold (the
    # gated transition then fired anyway) and cost one wasted LLM call per
    # turn. Do NOT gate this in the transition evaluator (wrong layer).
    # Explicit ``field_extractions`` with the same name still win below.
    owned = {
        c.field_name for c in getattr(state, "classification_extractions", None) or []
    }
    explicit = [f.field_name for f in getattr(state, "field_extractions", None) or []]
    # An explicit extraction of the same name overrides the auto-minted one.
    return (*(k for k in auto if k not in owned and k not in explicit), *explicit)


def _produced_keys(
    state: Any,
    handler_only: frozenset[str],
    result_names: frozenset[str] | None = None,
) -> frozenset[str]:
    """The default ``produced_keys``: see the module contract.

    A classification field is closed only by a result key (``result_names``), as at run
    time; with no ``result_names`` it is closed by ``handler_only``.
    """
    spec = kind_of(state)
    closed = handler_only if result_names is None else result_names
    keys = set(spec.minted_keys(state)) - handler_only
    keys |= {
        c.field_name for c in getattr(state, "classification_extractions", None) or []
    } - closed
    # a `set` key is written on arrival by the engine, so it is produced even when the author
    # lists it handler-only (no extraction channel is involved)
    keys |= set(getattr(state, "set", None) or {})
    own = spec.result_key(state)
    return frozenset(keys | {own}) if own else frozenset(keys)


@dataclass(frozen=True)
class RawLintServices:
    """What a raw lint needs and this leaf may not import (see the module
    contract). Built once per validation by ``validator``."""

    result_kinds: tuple[str, ...]
    default_result_key: str
    string_literals: Callable[[Any], set[str]]
    default_synthesis_result_key: str = "synthesis_result"
    default_call_result_key: str = "call_result"
    default_parallel_result_key: str = "parallel_result"
    default_wait_result_key: str = "wait_result"


def _produced_with_returns(
    config_field: str,
) -> Callable[..., frozenset[str]]:
    """``produced_keys`` of a call or parallel state: the default (its result key) plus the
    parent keys its ``returns`` can write (a coarse "can write": the guaranteed tier of G3 still
    needs an edge that requires the key)."""

    def produced(
        state: Any,
        handler_only: frozenset[str],
        result_names: frozenset[str] | None = None,
    ) -> frozenset[str]:
        returns = getattr(state, config_field).returns
        return _produced_keys(state, handler_only, result_names) | frozenset(returns)

    return produced


# Sample results the loader runs a synthesize state's edges on (D-035). Shaped as
# the executor writes the result key (`status`, `procedure_id`, `version`, `reason`;
# producer: `fsm_llm.synthesis.procedures._result`, which core may not import). `None`
# is "no result yet". The strings are the wire values of `codes.Status` and
# `codes.Reason`: this leaf cannot import `codes`, so `test_codes` pins them
# against the enums (and `kind_call._RUNNING`). `definitions._SYNTHESIZE_SAMPLES` is
# this tuple under the name `test_codes` reads.
SYNTHESIZE_SAMPLES: tuple[tuple[str, dict[str, Any] | None], ...] = (
    ("absent", None),
    ("running", {"status": "running"}),
    ("failed", {"status": "failed", "reason": "compile_failed"}),
    ("aborted", {"status": "aborted", "reason": "budget_spent"}),
)


def _synthesize_samples(state: Any) -> tuple[tuple[str, dict[str, Any] | None], ...]:
    return SYNTHESIZE_SAMPLES


def owned_result_keys(states: Iterable[Any]) -> dict[str, str]:
    """``{result key: "result_key of a <kind> state"}`` over *states*.

    Kinds in registry order: when two kinds share a key the later label wins.
    """
    states = list(states)
    return {
        key: f"result_key of a {spec.name} state"
        for spec in KINDS
        for state in states
        if kind_of(state) is spec and (key := spec.result_key(state)) is not None
    }


def _synthesize_check_definition(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    """Cross-state rules of a synthesize state: ``kind_call.check_result_edges`` in the
    synthesize wording.
    """
    config = state.synthesize
    return check_result_edges(
        definition,
        state,
        evaluator,
        logic_keys,
        kind="synthesize",
        # the loader's refusal text, recorded in the kind-equality baseline: "the runner" now
        # names the kind's driver, the executor (plan baa37f40 D-041); do not reword it
        producer="the runner",
        outcome="the procedure",
        result_key=config.result_key,
        on_failure=config.on_failure,
        inputs=config.inputs,
        return_names=config.return_keys,
        return_entry="return_keys",
        samples=SYNTHESIZE.sample_results(state),
        owned=lambda: owned_result_keys(getattr(definition, "states", {}).values()),
    )


def _call_samples(state: Any) -> tuple[tuple[str, dict[str, Any] | None], ...]:
    return CALL_SAMPLES


def _call_check_definition(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    """Cross-state rules for a call state: ``kind_call.call_check_definition``."""
    return call_check_definition(
        definition,
        state,
        evaluator,
        logic_keys,
        lambda: owned_result_keys(getattr(definition, "states", {}).values()),
    )


def _parallel_samples(state: Any) -> tuple[tuple[str, dict[str, Any] | None], ...]:
    return PARALLEL_SAMPLES


def _parallel_check_definition(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    """Cross-state rules for a parallel state: ``kind_call.parallel_check_definition``."""
    return parallel_check_definition(
        definition,
        state,
        evaluator,
        logic_keys,
        lambda: owned_result_keys(getattr(definition, "states", {}).values()),
    )


def _wait_samples(state: Any) -> tuple[tuple[str, dict[str, Any] | None], ...]:
    return WAIT_SAMPLES


# DECISION plan-2026-12-11T071623-9ee64bbc/D-043
# The correlation key of a wait is HOST-OWNED: it must be listed in `handler_only_keys`, which every
# plain extraction skips (the bulk reply of `extraction_instructions`, a required key, a field), and
# no state may classify it (a classification still writes a listed key), or the user whose text the
# model extracts into it would receive another run's notice and payload. Do NOT enumerate the
# extraction channels instead (the bulk one was missed), and do NOT allow an unlisted key for
# "convenience". A `set` copy and the `returns` of a call or another wait stay the author's own flow.
def _wait_check_definition(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    """Cross-state rules for a wait state: ``kind_call.wait_check_definition``, then the
    correlation key is host-owned (above)."""
    problem = wait_check_definition(
        definition,
        state,
        evaluator,
        logic_keys,
        lambda: owned_result_keys(getattr(definition, "states", {}).values()),
    )
    key = state.wait.correlation_key
    if problem is not None or key is None:
        return problem
    listed = key in (getattr(definition, "handler_only_keys", None) or ())
    classifier = next(
        (
            other.id
            for other in getattr(definition, "states", {}).values()
            if key in {c.field_name for c in other.classification_extractions or ()}
        ),
        None,
    )
    if listed and classifier is None:
        return None
    why = f"is classified by {classifier!r}"
    if not listed:
        why = "is not in handler_only_keys"
    return (
        f"wait correlation_key {key!r} {why}: the correlation must be host-owned (seed it "
        "as an input or write it from a handler, list it in handler_only_keys and classify "
        "it in no state)"
    )


@dataclass(frozen=True)
class KindSpec:
    """One state kind: its name, config field and declarative rules.

    See the module docstring for the field contract. Frozen: a spec is shared
    by every state of its kind.
    """

    name: str
    config_field: str | None = None
    result_key: Callable[[Any], str | None] = _no_result_key
    inherits_result_on_push: bool = True
    forbidden_declarations: tuple[str, ...] = ()
    dryrun_judged: bool = True
    minted_keys: Callable[[Any], tuple[str, ...]] = _no_minted_keys
    produced_keys: Callable[..., frozenset[str]] = _produced_keys
    check_state: Callable[[Any], str | None] = _no_state_problem
    sample_results: Callable[[Any], tuple[tuple[str, dict[str, Any] | None], ...]] = (
        _no_samples
    )
    check_definition: Callable[
        [Any, Any, Any, Callable[[Any], set[str]]], str | None
    ] = _no_definition_problem
    mentioned_keys: Callable[[Any], tuple[str, ...]] = _mentioned_keys
    typed_keys: Callable[[Any], dict[str, tuple[str, tuple[str, ...]]]] = _typed_keys
    lint_raw: Callable[[str, dict[str, Any], dict[str, Any], Any], list[str]] = _no_lint
    raw_result_key: Callable[[dict[str, Any], Any], str | None] = _no_raw_result_key
    declared_tools: Callable[[Any], tuple[str, ...]] = _no_declared_tools
    raw_declared_tools: Callable[[dict[str, Any]], tuple[str | None, ...]] = (
        _no_raw_declared_tools
    )
    raw_declared_targets: Callable[[dict[str, Any]], tuple[str | None, ...]] = (
        _no_raw_declared_targets
    )
    supported_in_procedure: bool = True
    requires_executor: bool = False
    requires_targets: bool = False
    read_keys: Callable[[Any], tuple[str, ...]] = _no_read_keys
    role_fields: tuple[str, ...] = ()


# The extraction channels a kind that replaces Pass 1 cannot also declare: they
# would never run (the loader refuses them, in this order).
_EXTRACTION_DECLARATIONS = (
    "field_extractions",
    "classification_extractions",
    "required_context_keys",
    "extraction_instructions",
)

CONVERSATION = KindSpec(
    name=StateKindName.CONVERSATION.value,
    minted_keys=_conversation_minted_keys,
    role_fields=("persona", "instructions", "model", "context_scope"),
)

LLM = KindSpec(
    name=StateKindName.LLM.value,
    config_field="llm",
    result_key=_result_key_of("llm"),
    # An inherited llm result made the child's llm state skip its
    # call (skip-if-set) and answer with the parent's reply, so the key is
    # dropped on push (the rule stays anchored in `API.push_fsm`).
    inherits_result_on_push=False,
    forbidden_declarations=_EXTRACTION_DECLARATIONS,
    dryrun_judged=False,
    check_state=_llm_check_state,
    lint_raw=_llm_lint_raw,
    raw_result_key=_llm_raw_result_key,
    declared_tools=_llm_declared_tools,
    raw_declared_tools=_llm_raw_declared_tools,
    # A stored procedure may not hold an llm state (the reason code
    # `completion_unsupported`, kept unchanged).
    supported_in_procedure=False,
)

SYNTHESIZE = KindSpec(
    name=StateKindName.SYNTHESIZE.value,
    config_field="synthesize",
    result_key=_result_key_of("synthesize"),
    # DECISION plan-2026-11-12T073150-d454fd62/D-022: a child pushed with
    # `inherit_context=True` routed on the parent's stale `synthesis_result`
    # (its edges must read that key) before any run wrote one, so the key is
    # dropped on push like the llm one. The executor is not the reason: it
    # pushes its own children with `inherit_context=False` and never serves a
    # user-pushed child. The rule is anchored in `API._build_push_context`.
    inherits_result_on_push=False,
    forbidden_declarations=("llm", *_EXTRACTION_DECLARATIONS),
    dryrun_judged=False,
    check_state=_on_failure_check("synthesize"),
    sample_results=_synthesize_samples,
    check_definition=_synthesize_check_definition,
    raw_result_key=_synthesize_raw_result_key,
    # Plan baa37f40 D-041 (supersedes D-002 of plan 2cefeb61; anchored at `executor_for`): the
    # kind has no passive meaning. Do NOT clear this flag to let a bare engine run the state as
    # conversation (it BLOCKED forever and wrote nothing): the engine refuses it with
    # `MissingExecutorError`. The loader and `FSMValidator` stay pure and never stricter.
    requires_executor=True,
)

# Plan baa37f40 D-015 (roadmap E3.1): the `call` kind. The engine writes its result key
# (a record with a `status`); the edges are judged by the same rule as a synthesize
# state's, in the call wording. `requires_targets` is True (D-021): the target is resolved
# through the `TargetResolver` an API is given.
CALL = KindSpec(
    name=StateKindName.CALL.value,
    config_field="call",
    result_key=_result_key_of("call"),
    inherits_result_on_push=False,
    forbidden_declarations=("llm", "synthesize", *_EXTRACTION_DECLARATIONS),
    dryrun_judged=False,
    check_state=_on_failure_check("call"),
    sample_results=_call_samples,
    check_definition=_call_check_definition,
    produced_keys=_produced_with_returns("call"),
    lint_raw=call_lint_raw,
    raw_result_key=call_raw_result_key,
    read_keys=call_read_keys,
    raw_declared_targets=call_raw_declared_targets,
    supported_in_procedure=False,
    requires_targets=True,
    role_fields=(
        "persona",
        "instructions",
        "model",
        "tools",
        "approval",
        "max_seconds",
    ),
)

# Plan e2f26d0e D-006 (the `parallel` kind, version 1): the engine writes its result key (one
# record with an entry per branch); the edges are judged by the same rule as a call state's, in
# the parallel wording. It names tools, never a frame, so `requires_targets` stays False; no
# `role_fields` (a role on a parallel state is refused at load).
PARALLEL = KindSpec(
    name=StateKindName.PARALLEL.value,
    config_field="parallel",
    result_key=_result_key_of("parallel"),
    inherits_result_on_push=False,
    forbidden_declarations=("llm", "synthesize", "call", *_EXTRACTION_DECLARATIONS),
    dryrun_judged=False,
    check_state=_on_failure_check("parallel"),
    sample_results=_parallel_samples,
    check_definition=_parallel_check_definition,
    produced_keys=_produced_with_returns("parallel"),
    raw_result_key=parallel_raw_result_key,
    read_keys=parallel_read_keys,
    raw_declared_targets=parallel_raw_declared_targets,
    supported_in_procedure=False,
)

# DECISION plan-2026-12-11T071623-9ee64bbc/D-027
# The `wait` form (D-009): the engine writes its record (`running` on arrival, final when a notice
# is taken); the edges are judged by the call kind's rule in the wait wording. `requires_executor`
# is True: an engine with no executor of the kind refuses a definition holding a wait state
# (`MissingExecutorError`), and the engine's executor lives in the module table. Do NOT clear the
# flag (a wait state run as `conversation` stays BLOCKED forever and never writes a record), do
# NOT give it `role_fields` or `requires_targets` (it names no executable), and do NOT drop the
# `(None,)` answer of `raw_declared_targets` (anchored in `kind_call.py`).
WAIT = KindSpec(
    name=StateKindName.WAIT.value,
    config_field="wait",
    result_key=_result_key_of("wait"),
    inherits_result_on_push=False,
    forbidden_declarations=(
        "llm",
        "synthesize",
        "call",
        "parallel",
        *_EXTRACTION_DECLARATIONS,
    ),
    dryrun_judged=False,
    check_state=_on_failure_check("wait"),
    sample_results=_wait_samples,
    check_definition=_wait_check_definition,
    produced_keys=_produced_with_returns("wait"),
    raw_result_key=wait_raw_result_key,
    read_keys=wait_read_keys,
    raw_declared_targets=wait_raw_declared_targets,
    supported_in_procedure=False,
    requires_executor=True,
)

KINDS: tuple[KindSpec, ...] = (CONVERSATION, LLM, SYNTHESIZE, CALL, PARALLEL, WAIT)


def get_kind(name: str) -> KindSpec:
    """The spec named *name*; ``KeyError`` for an unknown kind."""
    for spec in KINDS:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown state kind {name!r}")


def kind_of(state: Any) -> KindSpec:
    """The kind of *state*: the first spec in ``KINDS`` whose config is set,
    else the default kind. Reads ``state`` by ``getattr`` only; never raises."""
    for spec in KINDS:
        if spec.config_field and getattr(state, spec.config_field, None) is not None:
            return spec
    return CONVERSATION


def raw_kinds(state: dict[str, Any]) -> tuple[KindSpec, ...]:
    """The specs a RAW state dict holds a config for, in ``KINDS`` order.

    The raw twin of ``kind_of`` (a spec per kind, not only the first): a kind is
    held when the dict's ``config_field`` value is a dict (a non-dict value is
    not a config; the loader refuses it). The default kind has no config field
    and is never returned. ``FSMValidator`` reads raw dicts through it.
    """
    return tuple(
        spec
        for spec in KINDS
        if spec.config_field and isinstance(state.get(spec.config_field), dict)
    )


def declared_tool_names(states: Iterable[Any]) -> frozenset[str]:
    """The tool names declared by *states*: the union of each state's
    ``kind_of(state).declared_tools(state)``. The one answer shared by the
    approval request, the library's ``tools_used`` and any later reader (callers
    sort it)."""
    return frozenset(
        name for state in states for name in kind_of(state).declared_tools(state)
    )


def state_problem(state: Any) -> str | None:
    """The first rule of a kind that *state* breaks, as a message, else ``None``.

    Applies to every kind whose config the state holds, in ``KINDS`` order
    (llm before synthesize): the forbidden declarations first, then the
    kind's ``check_state``. The message has no state id; the State validator
    prefixes it. Reads ``state`` by ``getattr`` only.
    """
    for spec in KINDS:
        if not spec.config_field or getattr(state, spec.config_field, None) is None:
            continue
        conflicts = [
            name for name in spec.forbidden_declarations if getattr(state, name, None)
        ]
        if conflicts:
            return f"a {spec.name} state cannot also declare {conflicts}"
        problem = spec.check_state(state)
        if problem is not None:
            return problem
    return None


def definition_problem(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    """The first cross-state rule of a kind that *state* breaks, else ``None``.

    Applies to every kind whose config the state holds, in ``KINDS`` order, as
    ``state_problem`` does. The message has no state id; the loader prefixes it.
    *evaluator* is the real ``TransitionEvaluator`` and *logic_keys* is
    ``definitions.logic_referenced_keys``, both passed in because this leaf
    cannot import them.
    """
    for spec in KINDS:
        if not spec.config_field or getattr(state, spec.config_field, None) is None:
            continue
        problem = spec.check_definition(definition, state, evaluator, logic_keys)
        if problem is not None:
            return problem
    return None
