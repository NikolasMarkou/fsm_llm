"""
Synthesis policy: the limits and the G5 policy gate.

A compile is model-written JSON, so it is untrusted. This module holds the
closed rules every compile must meet (``check_policy``, gate G5) and the one
decision about when a human must approve it (``needs_approval``). Pure
functions over plain dicts: no LLM, no I/O, no logging. Nothing here raises on
a hostile compile.

The text rules are one generic walk over the whole document on purpose: a
per-field list would miss the next field.

# DECISION plan-2026-11-10T194139-2cefeb61/D-032
# G5 judges the RAW compile, so it must not accept what a lax load coerces and
# it must not name a setting it forgot. A classification entry is judged by an
# ALLOW-LIST of keys (`model` and `prompt_config` are refused: a private
# interface would send the child's calls to any provider the environment has
# credentials for). A priority must be a real int (a lax load turns 0.0, "0",
# False into 0). `validation_rules.pattern` is refused (a
# model-written regex runs on user text: ReDoS). Do NOT turn the allow-list into
# a deny-list, do NOT accept a "safe subset" of patterns, and do NOT read only
# the name positions the first review found: `_key_names` is the one table.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from fsm_llm.core.definitions import (
    FSMDefinition,
    State,
    checked_key_names,
    logic_referenced_keys,
)
from fsm_llm.core.definitions.kinds import RESERVED_KEY_NAMES
from fsm_llm.core.verify.executable_model import (
    MODEL_SETTING_KEYS,
    arrival_names,
    declared_names,
    document_refusals,
    form_written_keys,
    items_of,
    refused_key_kinds,
    setting_refusals,
    state_claim_refusals,
    strings_of,
)
from fsm_llm.okf import capped_line, has_lone_surrogate, strip_unsafe_text
from fsm_llm.tools import require_int_limit

from .constants import RESULT_CONTEXT_KEY
from .exceptions import SynthesisError

#: Integer limits and their minimum. ``max_repair_rounds`` may be 0 (no repair).
_INT_LIMITS = {
    "max_states": 1,
    "max_transitions_per_state": 1,
    "max_fields_per_state": 1,
    "max_text_chars": 1,
    "max_repair_rounds": 0,
    "max_turns": 1,
    "max_compile_tokens": 1,
    "max_synthesis_seconds": 1,
    "max_sim_turns": 1,
    "sim_trials": 1,
    "max_simulation_seconds": 1,
    "max_simulation_calls": 1,
    "max_simulation_rounds": 1,
}

#: Names a compile may never declare or read: the framework keys and ours.
_RESERVED_NAMES = RESERVED_KEY_NAMES | {RESULT_CONTEXT_KEY}

#: The keys of a ``classification_extractions`` entry a compile may use.
_CLASSIFICATION_KEYS = frozenset(
    {
        "field_name",
        "intents",
        "fallback_intent",
        "confidence_threshold",
        "required",
        "context_keys",
    }
)
# ``MODEL_SETTING_KEYS`` (core) are the entry keys that pick a model or tune its calls: always
# refused. Together with ``_CLASSIFICATION_KEYS`` they are every field of the core model (a test).
_INTENT_KEYS = frozenset({"name", "description"})


def _rate(name: str, value: Any, *, open_low: bool = False) -> float:
    """A policy fraction as a float: an ``int`` or ``float`` (not a ``bool``) from
    0, or above 0 when ``open_low``, up to 1. ``SynthesisError`` otherwise (NaN,
    infinity and out-of-range included); never clamped."""
    number = isinstance(value, (int, float)) and not isinstance(value, bool)
    # the comparisons are False for NaN; an int is compared exactly
    if not (number and (0 < value if open_low else 0 <= value) and value <= 1):
        shown = capped_line(repr(value), 60)
        low = "above 0" if open_low else "from 0"
        raise SynthesisError(f"policy.{name} must be a number {low} to 1, got {shown}")
    return float(value)


@dataclass(frozen=True)
class SynthesisPolicy:
    """The closed rules of one synthesis registry.

    Interface contract (callers: the compile tools, G5, the graph tools):
        Every integer limit must be an ``int`` (not a ``bool``, ``float`` or
        ``str``) from its minimum (1; ``max_repair_rounds`` 0) to ``2**63 - 1``.
        ``max_fields_per_state`` caps the distinct key names one state
        extracts (each is a cheap-model call per child step).
        ``reuse_min_score`` is an ``int`` or ``float`` from 0 to 1.
        ``max_sim_turns``, ``sim_trials``, ``max_simulation_seconds`` and
        ``max_simulation_calls`` bound the G6b simulation (turns per scenario,
        trials per scenario, wall seconds and model calls for one run);
        ``max_simulation_rounds`` is how many runs one compile may spend;
        ``require_simulation`` (a ``bool``) makes a compile without a
        simulator an error and skips a stored record that lacks ``G6b``;
        ``min_pass_rate`` is its bar, an ``int`` or ``float`` above 0 up to 1
        (0 would pass every simulation).
        ``trust_after_successes`` is ``None`` or an ``int`` from 1.
        ``allowed_tools`` is a collection of non-blank names (a bare string is
        refused); it is stored as a ``frozenset``. ``require_approval`` is a
        ``bool``. ``allow_classification`` (a ``bool``, default False) puts the
        classification paragraph in the compile prompt (``prompts.system_prompt``
        reads it, G5 does not): set it only when the interface that runs the
        procedures implements ``complete``. A bad value raises ``SynthesisError``
        at construction and is never clamped; ``dataclasses.replace`` validates
        again.
    """

    max_states: int = 12
    max_transitions_per_state: int = 6
    max_fields_per_state: int = 10
    max_text_chars: int = 600
    max_repair_rounds: int = 3
    max_turns: int = 40
    max_compile_tokens: int = 8192
    max_synthesis_seconds: int = 300
    max_sim_turns: int = 12
    sim_trials: int = 2
    max_simulation_seconds: int = 300
    max_simulation_calls: int = 400
    max_simulation_rounds: int = 2
    min_pass_rate: float = 0.5
    reuse_min_score: float = 0.8
    trust_after_successes: int | None = None
    allowed_tools: frozenset[str] = frozenset()
    require_approval: bool = False
    require_simulation: bool = False
    allow_classification: bool = False

    def __post_init__(self) -> None:
        def put(name: str, value: Any) -> None:
            object.__setattr__(self, name, value)

        def refuse(name: str, expect: str) -> SynthesisError:
            shown = capped_line(repr(getattr(self, name)), 60)
            return SynthesisError(f"policy.{name} must be {expect}, got {shown}")

        for name, minimum in _INT_LIMITS.items():
            put(
                name,
                require_int_limit(
                    f"policy.{name}",
                    getattr(self, name),
                    minimum=minimum,
                    error=SynthesisError,
                ),
            )
        put("reuse_min_score", _rate("reuse_min_score", self.reuse_min_score))
        put("min_pass_rate", _rate("min_pass_rate", self.min_pass_rate, open_low=True))
        if self.trust_after_successes is not None:
            put(
                "trust_after_successes",
                require_int_limit(
                    "policy.trust_after_successes",
                    self.trust_after_successes,
                    minimum=1,
                    error=SynthesisError,
                ),
            )
        try:
            tools = frozenset(
                checked_key_names(self.allowed_tools, argument="allowed_tools")
            )
        except ValueError:
            raise refuse("allowed_tools", "a collection of tool names") from None
        if not all(name.strip() for name in tools):
            raise refuse("allowed_tools", "a collection of non-blank names")
        put("allowed_tools", tools)
        for flag in ("require_approval", "require_simulation", "allow_classification"):
            if not isinstance(getattr(self, flag), bool):
                raise refuse(flag, "a bool")


@dataclass(frozen=True)
class PolicyFinding:
    """One G5 defect: plain data, no logging.

    ``code`` is one of the fixed codes of ``check_policy``; ``state`` is the
    state id it sits at (``""`` for the document); ``message`` quotes ids and
    key names, each capped. All of it may be model-authored: a caller defangs
    it before it reaches a prompt.
    """

    code: str
    state: str
    message: str
    gate: str = field(default="G5")


def _q(value: object) -> str:
    """A hostile name or id, control-stripped and capped, for a message."""
    return f"'{capped_line(str(value), 60)}'"


def _states(data: object) -> Iterator[tuple[str, dict[str, Any]]]:
    states = data.get("states") if isinstance(data, dict) else None
    for sid, state in (states if isinstance(states, dict) else {}).items():
        if isinstance(state, dict):
            yield str(sid), state


def _edges(state: dict[str, Any]) -> Iterator[dict[str, Any]]:
    return (t for t in items_of(state.get("transitions")) if isinstance(t, dict))


def _key_names(state: dict[str, Any]) -> Iterator[str]:
    """Every context-key name a state declares or reads, at every position."""
    for extraction in items_of(state.get("field_extractions")):
        if isinstance(extraction, dict):
            yield from strings_of([extraction.get("field_name")])
            yield from strings_of(extraction.get("context_keys"))
    for extraction in items_of(state.get("classification_extractions")):
        if isinstance(extraction, dict):
            yield from strings_of([extraction.get("field_name")])
            yield from strings_of(extraction.get("context_keys"))
    yield from strings_of(state.get("required_context_keys"))
    scope = state.get("context_scope")
    if isinstance(scope, dict):
        yield from strings_of(scope.get("read_keys"))
        yield from strings_of(scope.get("write_keys"))
    llm = state.get("llm")
    if isinstance(llm, dict):
        yield from strings_of([llm.get("result_key")])
    # the `set` keys, the keys its expressions read and the `clear` keys (schema 5.0): a model
    # may write only a public name, and may not read an internal one either
    yield from arrival_names(state)
    call = state.get("call")
    inputs = call.get("inputs") if isinstance(call, dict) else None
    if isinstance(inputs, str):  # the key of the argument object is a read too
        yield inputs.split(".", 1)[0]
    # a model may not write a secret parameter name (791517ca D-004)
    yield from (
        (n for n in inputs if isinstance(n, str)) if isinstance(inputs, dict) else ()
    )
    nested = state.get("synthesize")
    if isinstance(nested, dict):  # read at any depth; an absent result_key is fine
        yield from strings_of(nested.get("inputs"))
        yield from strings_of(nested.get("return_keys"))
        yield from strings_of([nested.get("result_key")])
    for edge in _edges(state):
        for cond in items_of(edge.get("conditions")):
            if not isinstance(cond, dict):
                continue
            yield from strings_of(cond.get("requires_context_keys"))
            try:
                yield from logic_referenced_keys(cond.get("logic"))
            except (ValueError, TypeError, RecursionError):
                pass  # malformed logic is gate G1's finding, not G5's


def _extracted_names(state: dict[str, Any]) -> set[str]:
    """The distinct names a state's extractions cover, read from the raw dict.

    A superset of the keys the pipeline mints an extraction for
    (``KindSpec.minted_keys`` in ``core/state_kinds.py``): the explicit
    ``field_extractions``, the ``classification_extractions`` fields,
    ``required_context_keys`` and the keys the state's own edges require.
    """
    names: set[str] = set()
    for extraction in items_of(state.get("field_extractions")) + items_of(
        state.get("classification_extractions")
    ):
        if isinstance(extraction, dict):
            names.update(strings_of([extraction.get("field_name")]))
    names.update(strings_of(state.get("required_context_keys")))
    for edge in _edges(state):
        for cond in items_of(edge.get("conditions")):
            if isinstance(cond, dict):
                names.update(strings_of(cond.get("requires_context_keys")))
    return names


def _setting_problems(state: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """``(code, text)`` for each model setting, unlisted classification key or
    regular expression a state carries (``text`` names keys, never values)."""
    for code, key in setting_refusals(state):
        yield (
            code,
            f"a classification entry sets {key}"
            if code == "model-setting"
            else f"an llm state sets {key} (a compile may not tune a call)"
            if code == "llm-setting"
            else "a validation rule has a pattern (a compile may not write a regex)",
        )
    for entry in items_of(state.get("classification_extractions")):
        if not isinstance(entry, dict):
            continue
        intents = [i for i in items_of(entry.get("intents")) if isinstance(i, dict)]
        unknown = {
            str(k) for k in entry if k not in _CLASSIFICATION_KEYS | MODEL_SETTING_KEYS
        }
        unknown |= {str(k) for i in intents for k in i if k not in _INTENT_KEYS}
        if unknown:
            yield (
                "unknown-key",
                f"unknown classification keys {_q(', '.join(sorted(unknown)))}",
            )


def _text_problems(value: object, limit: int) -> set[str]:
    """Codes for any string under ``value``: over ``limit`` characters, or
    holding a control or format character (a line break and a tab are fine) or
    a lone surrogate. Iterative: a 20,000-deep document must not recurse. Each
    container is read once (``seen``, by identity): a hand-built cyclic object
    (JSON cannot make one) ends the walk instead of looping for good."""
    found: set[str] = set()
    todo = [value]
    seen: set[int] = set()
    while todo:
        node = todo.pop()
        if isinstance(node, (dict, list, tuple)):
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, dict):
                todo.extend(node.keys())
                todo.extend(node.values())
            else:
                todo.extend(node)
        elif isinstance(node, str):
            if len(node) > limit:
                found.add("text-too-long")
            if (
                has_lone_surrogate(node)
                or strip_unsafe_text(node, multiline=True) != node
            ):
                found.add("control-text")
    return found


def needs_approval(data: object, policy: SynthesisPolicy) -> bool:
    """Whether a human must approve this compile before it runs: the policy
    demands it, or an ``llm`` state lists tools. Never raises."""
    return policy.require_approval or any(
        declared_names(state, "raw_declared_tools") for _, state in _states(data)
    )


#: What G5 says for a code of ``document_refusals`` and ``state_claim_refusals`` (V7 words its
#: own line for the same code).
_DOCUMENT_MESSAGES = {
    "persona-set": "a compile may not set a persona",
    "template-set": "a compile may not write a template",
    "roles-set": "a compile may not write a roles table",
}
_STATE_MESSAGES = {
    "role-set": "names a role: a compile may not set one",
    "origin-set": "sets an origin: only a macro expander may",
}


def check_policy(data: object, policy: SynthesisPolicy) -> list[PolicyFinding]:
    """Gate G5: judge a raw compile against ``policy``.

    Interface contract (callers: the gate runner, the compiler's repair loop):
        data: the compile exactly as parsed, BEFORE any typed load (an earlier
        gate owns typed errors), so any shape is tolerated. Returns the
        findings, in document order, each ``gate="G5"`` with a code from
        ``too-many-states``, ``too-many-transitions``, ``too-many-fields`` (more distinct extracted
        names in a state than ``max_fields_per_state``), ``text-too-long``,
        ``unknown-key``, ``persona-set``, ``roles-set`` (a non-empty ``roles`` table of
        the definition: the whole table is refused, not its entries), ``role-set`` (a
        state ``role``), ``reserved-key``,
        ``internal-key``, ``secret-key``, ``control-text``,
        ``priority-reserved``, ``priority-type``, ``model-setting`` (a
        classification entry's ``model`` or ``prompt_config``), ``regex-pattern``,
        ``completion-tool-not-allowed``, ``nested-synthesize``, ``origin-set`` (a state ``origin``), ``template-set`` (a top-level ``template`` key or any key of the expander's syntax: ``$``, ``$each``, ``$key``, ``$value``), ``handler-only-key`` (a ``set`` or
        ``clear`` key the document lists in ``handler_only_keys``), ``call-state`` (a state
        that names a ``call`` target: the policy has no executables allow-list) or ``bad-shape``
        (a part that is not the object or list it must be); ``[]`` means the
        compile passes. Raw versus loaded: a lax load coerces only the
        priority, so only that is type-checked; every other rule reads a
        ``str``, list or dict, which a load never converts. Never raises,
        never mutates ``data``.
    """
    out: list[PolicyFinding] = []
    seen: set[tuple[str, str, str]] = set()

    def add(code: str, state: str, message: str, name: str = "") -> None:
        if (code, state, name) not in seen:
            seen.add((code, state, name))
            out.append(PolicyFinding(code, state, message))

    def judge_names(sid: str, names: Iterator[str], internal_ok: bool = False) -> None:
        for name in names:
            for code, words in refused_key_kinds(
                name, reserved=_RESERVED_NAMES, internal_ok=internal_ok
            ):
                add(code, sid, f"key {_q(name)} {words}", name)

    if not isinstance(data, dict):
        return [PolicyFinding("bad-shape", "", "the compile is not a JSON object")]
    states = data.get("states")
    if not isinstance(states, dict):
        add("bad-shape", "", "states is not an object")
        states = {}
    top = {k: v for k, v in data.items() if k != "states"}
    for code in sorted(_text_problems(top, policy.max_text_chars)):
        add(code, "", f"a document field breaks {code}")
    unknown = sorted(str(k) for k in data if k not in FSMDefinition.model_fields)
    if unknown:
        add("unknown-key", "", f"unknown top-level keys: {_q(', '.join(unknown))}")
    for code in document_refusals(data):
        add(code, "", _DOCUMENT_MESSAGES[code])
    if len(states) > policy.max_states:
        add(
            "too-many-states",
            "",
            f"{len(states)} states, at most {policy.max_states}",
        )
    judge_names("", strings_of(data.get("handler_only_keys")))
    listed_handler_only = set(strings_of(data.get("handler_only_keys")))

    for sid, state in states.items():
        sid = str(sid)
        if not isinstance(state, dict):
            add("bad-shape", sid, f"state {_q(sid)} is not an object")
            continue
        # `synthesize` is no field of a loaded state (a derived form) and has its own code below
        unknown = sorted(
            str(k) for k in state if k not in State.model_fields and k != "synthesize"
        )
        if unknown:
            add("unknown-key", sid, f"unknown state keys: {_q(', '.join(unknown))}")
        for code in sorted(_text_problems(state, policy.max_text_chars)):
            add(code, sid, f"state {_q(sid)} breaks {code}")
        for code in state_claim_refusals(state):
            add(code, sid, f"state {_q(sid)} {_STATE_MESSAGES[code]}")
        for field_name, expected in (("set", dict), ("clear", list)):
            if state.get(field_name) is not None and not isinstance(
                state[field_name], expected
            ):
                add(
                    "bad-shape",
                    sid,
                    f"{field_name} of {_q(sid)} is not the right shape",
                )
        if "synthesize" in state:
            add("nested-synthesize", sid, "a compile may not write a synthesize state")
        # DECISION plan-2026-11-28T050702-8525c797/D-003: a compile may not write a `call` state
        # (or any state of a kind that names a target). The policy has no allow-list of
        # executables, so there is nothing to judge a target against, and the host's resolver
        # serves any registered id. Do NOT pass a call state "because its target looks harmless"
        # and do NOT add the check to the resolver (no origin there); a new policy field is the
        # larger decision D-003 declined. V7 judges the targets of a model-origin envelope.
        if declared_names(state, "raw_declared_targets"):
            add(
                "call-state",
                sid,
                f"state {_q(sid)} names an executable to call: a compile may not write one",
            )
        if "transitions" in state and not isinstance(state["transitions"], list):
            add("bad-shape", sid, f"transitions of {_q(sid)} is not a list")
        if len(items_of(state.get("transitions"))) > policy.max_transitions_per_state:
            add(
                "too-many-transitions",
                sid,
                f"state {_q(sid)} has more than "
                f"{policy.max_transitions_per_state} transitions",
            )
        if len(_extracted_names(state)) > policy.max_fields_per_state:
            add(
                "too-many-fields",
                sid,
                f"state {_q(sid)} extracts more than "
                f"{policy.max_fields_per_state} distinct fields",
            )
        for edge in _edges(state):
            if "priority" in edge:  # a real int: a lax load coerces 0.0, "0", False
                priority = edge["priority"]
                if type(priority) is not int:
                    add(
                        "priority-type",
                        sid,
                        f"an edge of {_q(sid)} has a non-int priority",
                    )
                elif priority < 1:
                    add(
                        "priority-reserved",
                        sid,
                        f"an edge of {_q(sid)} has priority {priority}; "
                        "a priority is 1 or more",
                    )
        for code, text in _setting_problems(state):
            add(code, sid, f"state {_q(sid)}: {text}", text)
        nested = state.get("synthesize")
        if "synthesize" in state and not isinstance(nested, dict):
            add("bad-shape", sid, f"synthesize of {_q(sid)} is not an object")
        elif isinstance(nested, dict):
            on_failure = nested.get("on_failure")
            if not isinstance(on_failure, str):
                add(
                    "bad-shape",
                    sid,
                    f"synthesize on_failure of {_q(sid)} is not a state id",
                )
        llm = state.get("llm")
        if "llm" in state and not isinstance(llm, dict):
            add("bad-shape", sid, f"llm of {_q(sid)} is not an object")
        elif isinstance(llm, dict):
            judge_names(  # internal by design: only reserved or secret names count
                sid,
                strings_of(
                    [
                        llm.get("messages_key"),
                        llm.get("response_format_key"),
                    ]
                ),
                internal_ok=True,
            )
        for tool in declared_names(state, "raw_declared_tools"):
            if tool is None or tool not in policy.allowed_tools:
                add(
                    "completion-tool-not-allowed",
                    sid,
                    f"tool {_q(tool)} is not allowed",
                    str(tool),
                )
        judge_names(sid, _key_names(state))
        # a key the document lists handler-only is closed to a model, whichever way the state
        # would write it: only a handler or the host writes it
        arrival = set(arrival_names(state, reads=False))
        for name in sorted(
            (arrival | set(form_written_keys(state))) & listed_handler_only
        ):
            how = "set or clear it" if name in arrival else "write it"
            add(
                "handler-only-key",
                sid,
                f"key {_q(name)} is handler-only: a compile may not {how}",
                name,
            )
    return out
