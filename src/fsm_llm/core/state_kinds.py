"""The state kinds: which kinds of state exist and the rules each kind owns.

A state is one of five kinds: ``conversation`` (the default), ``llm``, ``call``,
``parallel`` and ``wait``; ``synthesize`` is a derived form, no kind. The rules of
a kind live once, in its ``KindSpec``: every consumer reads the spec and never
tests ``state.llm`` or ``state.call`` itself. What a kind does in Pass 1 is the
engine's.

A leaf module: standard library and sibling leaves only, never logs, never raises
on a loaded state. A state is read through ``getattr``, so ``definitions`` can
import this module. ``KINDS`` is in detection order (``kind_of`` returns the first
spec whose config field is set), so the order is fixed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

from fsm_llm.core.kind_call import (
    DEFAULT_CALL_RESULT_KEY,
    DEFAULT_PARALLEL_RESULT_KEY,
    DEFAULT_WAIT_RESULT_KEY,
    EdgeRule,
    call_edge_rule,
    call_lint_raw,
    call_raw_declared_targets,
    call_raw_result_key,
    call_read_keys,
    check_result_edges,
    parallel_check_definition,
    parallel_edge_rule,
    parallel_raw_declared_targets,
    parallel_raw_result_key,
    parallel_read_keys,
    wait_edge_rule,
    wait_raw_declared_targets,
    wait_raw_result_key,
    wait_read_keys,
)
from fsm_llm.core.kind_hooks import (
    _mentioned_keys,
    _no_declared_tools,
    _no_definition_problem,
    _no_edge_rule,
    _no_lint,
    _no_minted_keys,
    _no_raw_declared_targets,
    _no_raw_declared_tools,
    _no_raw_result_key,
    _no_read_keys,
    _no_result_key,
    _no_say_text,
    _no_state_problem,
    _on_failure_check,
    _result_key_of,
    _typed_keys,
)
from fsm_llm.core.kind_llm import (
    _llm_check_state,
    _llm_declared_tools,
    _llm_lint_raw,
    _llm_raw_declared_tools,
    _llm_raw_result_key,
    _llm_say_text,
)
from fsm_llm.core.state_kinds_forms import (
    RawLintServices,
)

__all__ = [
    "CALL",
    "LLM",
    "CONVERSATION",
    "KINDS",
    "PARALLEL",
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


# The ONE minting rule, read through `KindSpec.minted_keys`; never re-spell it in the pipeline or the flow analysis.
def _conversation_minted_keys(state: Any) -> tuple[str, ...]:
    """The names a conversation state gets a plain extraction for, in order.

    The auto-minted keys (``required_context_keys``, then each edge's
    ``requires_context_keys``, first occurrence order), then the explicit
    ``field_extractions`` names in list order.
    """
    auto: list[str] = list(getattr(state, "required_context_keys", None) or [])
    for transition in getattr(state, "transitions", None) or []:
        for condition in getattr(transition, "conditions", None) or []:
            for key in getattr(condition, "requires_context_keys", None) or []:
                if key not in auto:
                    auto.append(key)
    # A key owned by a classification entry is not auto-minted as a plain extraction. Do NOT gate this in the transition evaluator (wrong layer).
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
    """The keys *state* can write on arrival or while the conversation sits in it.

    ``minted_keys`` minus ``handler_only``, the classification fields, the ``set``
    keys and the state's own result key. A classification field is closed only by a
    result key of the definition (``result_names``), as at run time; with no
    ``result_names`` it is closed by ``handler_only``.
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


def _produced_with_returns(
    config_field: str,
) -> Callable[..., frozenset[str]]:
    """``produced_keys`` of a call, parallel or wait state.

    The default plus the parent keys its ``returns`` (and a spawn's ``handle_key``)
    can write. A coarse "can write": the guaranteed tier of G3 still needs an edge
    that requires the key.
    """

    def produced(
        state: Any,
        handler_only: frozenset[str],
        result_names: frozenset[str] | None = None,
    ) -> frozenset[str]:
        config = getattr(state, config_field)
        # a spawning call also writes the child's handle to its `handle_key`
        handle = getattr(config, "handle_key", None)
        return (
            _produced_keys(state, handler_only, result_names)
            | frozenset(config.returns)
            | ({handle} if handle else frozenset())
        )

    return produced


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


def _edge_problem(
    rule: EdgeRule,
    definition: Any,
    state: Any,
    evaluator: Any,
    logic_keys: Callable[[Any], set[str]],
) -> str | None:
    """``kind_call.check_result_edges`` of *state* within *definition*."""
    states = getattr(definition, "states", {})
    return check_result_edges(
        rule,
        state.transitions,
        getattr(definition, "handler_only_keys", None) or (),
        evaluator,
        logic_keys,
        lambda: owned_result_keys(states.values()),
    )


def _call_check_definition(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    return _edge_problem(
        call_edge_rule(state), definition, state, evaluator, logic_keys
    )


def _parallel_check_definition(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    return parallel_check_definition(definition, state) or _edge_problem(
        parallel_edge_rule(state), definition, state, evaluator, logic_keys
    )


# The correlation key of a wait is host-owned (in `handler_only_keys`, classified by no state), or a user could get another run's notice.
def _wait_check_definition(
    definition: Any, state: Any, evaluator: Any, logic_keys: Callable[[Any], set[str]]
) -> str | None:
    """The edge rule of a wait state, then the host-owned correlation key."""
    problem = _edge_problem(
        wait_edge_rule(state), definition, state, evaluator, logic_keys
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
    """One state kind: its name, config field, declarative rules and verifier hooks.

    Frozen: a spec is shared by every state of its kind. A hook takes a ``State``
    (or any object with the same attributes); a ``raw_*`` hook and ``lint_raw`` take
    the RAW state dict and never raise.
    """

    # The value of `State.kind`.
    name: str
    # The `State` field holding the kind's config model; None for the default kind.
    config_field: str | None = None
    # The context key the kind writes its result to, or None. Such a key is
    # handler-only: no extraction may write it.
    result_key: Callable[[Any], str | None] = _no_result_key
    # The result key of a state whose config names none. None for `llm` too: its
    # default is a kernel constant this leaf cannot import.
    default_result_key: str | None = None
    # Who writes the result key, in the validator's warning (wire text).
    writer_label: str = "an llm call"
    # True when a model-written state may be of the kind. False by default, so a
    # new kind is refused at model origin until its spec says otherwise.
    model_writable: bool = False
    # False when `API.push_fsm` must drop the parent's value of the result key
    # from the child's initial context.
    inherits_result_on_push: bool = True
    # The `State` fields the kind cannot also declare (they would be dead config);
    # a field is declared when its value is truthy.
    forbidden_declarations: tuple[str, ...] = ()
    # False when gate G6a does not judge the edges leaving the state.
    dryrun_judged: bool = True
    # The ordered names the pipeline mints a plain extraction for.
    minted_keys: Callable[[Any], tuple[str, ...]] = _no_minted_keys
    # `(state, handler_only, result_names=None)`: the keys the state can write on
    # arrival or while the conversation sits in it; the one arrival rule of G3 and G4.
    produced_keys: Callable[..., frozenset[str]] = _produced_keys
    # The kind's rule over one state, run after the forbidden declarations: a
    # message without the state id, or None.
    check_state: Callable[[Any], str | None] = _no_state_problem
    # The `kind_call.EdgeRule` the loader judges the state's edges by; None for a
    # kind whose edges it does not judge.
    edge_rule: Callable[[Any], EdgeRule | None] = _no_edge_rule
    # `(definition, state, evaluator, logic_keys)`: the cross-state rule, a message
    # or None. Run by the loader, never by `validator.py` (never stricter than it).
    check_definition: Callable[
        [Any, Any, Any, Callable[[Any], set[str]]], str | None
    ] = _no_definition_problem
    # The keys the state declares or requires, duplicates kept. A read in a gate's
    # logic is no mention, nor is a `result_key`. G6a narrows a key to a type only
    # when no other state mentions it.
    mentioned_keys: Callable[[Any], tuple[str, ...]] = _mentioned_keys
    # `{key: (kind, intents)}` for the keys the state's own extraction types:
    # "intent", "bool", "number" or "any" (G6a drops the "any" entries).
    typed_keys: Callable[[Any], dict[str, tuple[str, tuple[str, ...]]]] = _typed_keys
    # `(state_id, state_dict, fsm_data, services)`: WARNING messages, never an
    # error. Called only when the raw config value is a dict.
    lint_raw: Callable[[str, dict[str, Any], dict[str, Any], Any], list[str]] = _no_lint
    # The raw twin of `result_key`: `(state_dict, services)`.
    raw_result_key: Callable[[dict[str, Any], Any], str | None] = _no_raw_result_key
    # The tool names the config declares, unnamed entries skipped.
    declared_tools: Callable[[Any], tuple[str, ...]] = _no_declared_tools
    # The raw twin for gate G5: one entry per declared tool, None for one with no
    # readable name (G5 refuses it).
    raw_declared_tools: Callable[[dict[str, Any]], tuple[str | None, ...]] = (
        _no_raw_declared_tools
    )
    # The executable ids a raw config names as targets, None for an unreadable one.
    # G5 refuses a state that names any, so `parallel` and `wait` never answer ().
    raw_declared_targets: Callable[[dict[str, Any]], tuple[str | None, ...]] = (
        _no_raw_declared_targets
    )
    # False when a stored procedure may not hold the kind.
    supported_in_procedure: bool = True
    # True when the kind may not run as `conversation`: an engine with no executor
    # of the kind refuses the definition with `MissingExecutorError`.
    requires_executor: bool = False
    # True when the state names its target by id: an engine with no target resolver
    # refuses the definition with `MissingExecutorError`.
    requires_targets: bool = False
    # The keys the state READS on arrival, in order. G3 finds each declared on
    # every path to the state (`undeclared-input`); a read is not a write.
    read_keys: Callable[[Any], tuple[str, ...]] = _no_read_keys
    # The `Role` fields a state of the kind takes; empty refuses a role at load.
    role_fields: tuple[str, ...] = ()
    # `(state, data)`: the reply text the state speaks with NO model call, else
    # None. The turn asks this hook and never reads a kind's config field.
    say_text: Callable[[Any, Any], str | None] = _no_say_text

    def sample_results(
        self, state: Any
    ) -> tuple[tuple[str, dict[str, Any] | None], ...]:
        """The ``(label, result)`` samples of the state's ``edge_rule``, or ``()``."""
        rule = self.edge_rule(state)
        return () if rule is None else rule.samples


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
    model_writable=True,
    minted_keys=_conversation_minted_keys,
    role_fields=("persona", "instructions", "model", "context_scope"),
)

LLM = KindSpec(
    name=StateKindName.LLM.value,
    config_field="llm",
    result_key=_result_key_of("llm"),
    model_writable=True,
    # An inherited llm result would make the child's llm state skip its call
    # (skip-if-set) and answer with the parent's reply, so the key is dropped on push.
    inherits_result_on_push=False,
    forbidden_declarations=_EXTRACTION_DECLARATIONS,
    dryrun_judged=False,
    check_state=_llm_check_state,
    lint_raw=_llm_lint_raw,
    raw_result_key=_llm_raw_result_key,
    declared_tools=_llm_declared_tools,
    raw_declared_tools=_llm_raw_declared_tools,
    # A stored procedure may not hold an llm state (reason code
    # `completion_unsupported`, a wire string).
    supported_in_procedure=False,
    # The role's persona and instructions are a `<role>` section of the one call, its
    # model serves the call, its tools are intersected with `functions`.
    role_fields=("persona", "instructions", "model", "tools", "context_scope"),
    # The reply to the user is the state's own `final` text when `llm.say` is set.
    say_text=_llm_say_text,
)

# The engine writes the result key (a record with a `status`); the target is resolved
# through the `TargetResolver` an API is given.
CALL = KindSpec(
    name=StateKindName.CALL.value,
    config_field="call",
    result_key=_result_key_of("call"),
    default_result_key=DEFAULT_CALL_RESULT_KEY,
    writer_label="the call executor",
    model_writable=True,
    inherits_result_on_push=False,
    forbidden_declarations=("llm", *_EXTRACTION_DECLARATIONS),
    dryrun_judged=False,
    check_state=_on_failure_check("call"),
    edge_rule=call_edge_rule,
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

# The engine writes the result key (one record with an entry per branch); the edges are
# judged by the call rule. `requires_targets` stays False, and with no `role_fields` a
# role on a parallel state is refused at load.
PARALLEL = KindSpec(
    name=StateKindName.PARALLEL.value,
    config_field="parallel",
    result_key=_result_key_of("parallel"),
    default_result_key=DEFAULT_PARALLEL_RESULT_KEY,
    writer_label="the parallel executor",
    inherits_result_on_push=False,
    forbidden_declarations=("llm", "call", *_EXTRACTION_DECLARATIONS),
    dryrun_judged=False,
    check_state=_on_failure_check("parallel"),
    edge_rule=parallel_edge_rule,
    check_definition=_parallel_check_definition,
    produced_keys=_produced_with_returns("parallel"),
    raw_result_key=parallel_raw_result_key,
    read_keys=parallel_read_keys,
    raw_declared_targets=parallel_raw_declared_targets,
    supported_in_procedure=False,
)

# `wait` keeps `requires_executor` True (run as `conversation` it would block forever) and takes no `role_fields` or `requires_targets`.
WAIT = KindSpec(
    name=StateKindName.WAIT.value,
    config_field="wait",
    result_key=_result_key_of("wait"),
    default_result_key=DEFAULT_WAIT_RESULT_KEY,
    writer_label="the wait executor",
    inherits_result_on_push=False,
    forbidden_declarations=(
        "llm",
        "call",
        "parallel",
        *_EXTRACTION_DECLARATIONS,
    ),
    dryrun_judged=False,
    check_state=_on_failure_check("wait", "on_failure", "on_timeout"),
    edge_rule=wait_edge_rule,
    check_definition=_wait_check_definition,
    produced_keys=_produced_with_returns("wait"),
    raw_result_key=wait_raw_result_key,
    read_keys=wait_read_keys,
    raw_declared_targets=wait_raw_declared_targets,
    supported_in_procedure=False,
    requires_executor=True,
)

KINDS: tuple[KindSpec, ...] = (CONVERSATION, LLM, CALL, PARALLEL, WAIT)


def get_kind(name: str) -> KindSpec:
    """The spec named *name*; ``KeyError`` for an unknown kind."""
    for spec in KINDS:
        if spec.name == name:
            return spec
    raise KeyError(f"unknown state kind {name!r}")


def kind_of(state: Any) -> KindSpec:
    """The first spec in ``KINDS`` whose config *state* sets, else the default kind.

    Reads ``state`` by ``getattr`` only; never raises.
    """
    for spec in KINDS:
        if spec.config_field and getattr(state, spec.config_field, None) is not None:
            return spec
    return CONVERSATION


def raw_kinds(state: dict[str, Any]) -> tuple[KindSpec, ...]:
    """The specs a RAW state dict holds a config for, in ``KINDS`` order.

    A kind is held when the dict's ``config_field`` value is a dict (the loader
    refuses any other value). The default kind is never returned.
    """
    return tuple(
        spec
        for spec in KINDS
        if spec.config_field and isinstance(state.get(spec.config_field), dict)
    )


def declared_tool_names(states: Iterable[Any]) -> frozenset[str]:
    """The union of the tool names each state's kind declares (callers sort it)."""
    return frozenset(
        name for state in states for name in kind_of(state).declared_tools(state)
    )


def state_problem(state: Any) -> str | None:
    """The first rule of a kind that *state* breaks, as a message, else ``None``.

    Judges every kind whose config the state holds, in ``KINDS`` order: the
    forbidden declarations first, then the kind's ``check_state``. The message has
    no state id; the State validator prefixes it.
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

    Judges the same kinds as ``state_problem``; the loader prefixes the state id.
    *evaluator* is the real ``TransitionEvaluator`` and *logic_keys* is
    ``definitions.logic_referenced_keys``, passed in because this leaf cannot
    import them.
    """
    for spec in KINDS:
        if not spec.config_field or getattr(state, spec.config_field, None) is None:
            continue
        problem = spec.check_definition(definition, state, evaluator, logic_keys)
        if problem is not None:
            return problem
    return None
