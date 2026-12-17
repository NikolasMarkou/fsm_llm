"""V7 of ``load_executable``: what a model-origin document may not claim, require, declare or set.

``_model_problems(envelope, allow, bodies)`` returns the refusal lines of a document that
a model wrote: claims it may not make (``requires``, lifecycle), tools and call targets
off the allow-list, and the settings of a body it may not carry (persona, roles, model
settings, regex patterns, synthesize, parallel and wait states, ``origin``, reserved,
internal, secret-looking or handler-only ``set``, ``clear`` and ``call.returns`` keys, and a
``call`` that evaluates a graph).
``_declared_entries`` reads the tool names or call targets the RAW states declare, and
``_shown`` renders one model-authored name for a message (capped, control-stripped,
quoted). Every function is pure: it reads the dicts it is given, calls no model and
executes nothing from the document.

The policy gate of a graph that is a VALUE (``call.eval``) is ``eval_gate.py``, built on the
predicates below.

It is also the ONE home of the predicates V7 shares with synthesis gate G5
(``synthesis/policy.py`` imports them): ``refused_key_kinds``, ``document_refusals``,
``state_claim_refusals``, ``setting_refusals``, ``arrival_names``, ``declared_names``,
``form_written_keys``, ``MODEL_SETTING_KEYS``. A predicate answers with G5's refusal codes; V7 words its own line for
a code and G5 its own message, and each keeps its positions (V7 the allow-lists, G5 the limits,
shapes and name tables).

Imports no engine module and no ``synthesis``; lazy like ``core.verify.executable``,
which imports it.
"""

from __future__ import annotations

from collections.abc import Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

from fsm_llm.constants import (
    DEFAULT_COMPLETION_RESULT_KEY,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions.expand import template_syntax_found
from fsm_llm.core.definitions.kinds import RESERVED_KEY_NAMES
from fsm_llm.core.definitions.legacy import read_older_definition
from fsm_llm.core.definitions.limits import DEFAULT_CALL_RESULT_KEY
from fsm_llm.core.definitions.transition import (
    logic_has_unresolvable_reads,
    logic_model_reads,
)
from fsm_llm.core.state_kinds import raw_kinds
from fsm_llm.text import capped_line

if TYPE_CHECKING:
    from fsm_llm.core.definitions.executable import ExecutableEnvelope

_NAME_CHARS = 60  # one model-authored name inside a message


def _shown(value: object) -> str:
    """A model-authored name as it may appear in a message: capped, control-stripped, quoted."""
    return repr(capped_line(value, _NAME_CHARS))


def declared_names(
    state: dict[str, Any],
    reader: Literal["raw_declared_tools", "raw_declared_targets"],
) -> list[str | None]:
    """What the kinds of a RAW state declare through the ``KindSpec`` hook *reader*: one entry
    per name, ``None`` for a name that cannot be read (a model's dict, never a typed state)."""
    return [name for spec in raw_kinds(state) for name in getattr(spec, reader)(state)]


def _declared_entries(
    fsm: Mapping[str, Any],
    reader: Literal["raw_declared_tools", "raw_declared_targets"],
) -> list[str | None]:
    """``declared_names`` over every RAW state of the body *fsm*."""
    # The states as the loader will read them: a body that declares 4.x and holds the old
    # state field `completion` loads as `llm` (`legacy.read_older_definition`), so its tools are
    # judged here too, never skipped.
    try:
        fsm = read_older_definition(dict(fsm))
    except ValueError:
        pass
    states = fsm.get("states")
    return [
        name
        for state in (states.values() if isinstance(states, dict) else ())
        if isinstance(state, dict)
        for name in declared_names(state, reader)
    ]


def items_of(value: object) -> list[Any]:
    """A list or tuple (a dumped definition holds tuples) as a list, else ``[]``."""
    return list(value) if isinstance(value, (list, tuple)) else []


def strings_of(value: object) -> Iterator[str]:
    """The string items of a list or tuple."""
    return (item for item in items_of(value) if isinstance(item, str))


#: The keys of a classification entry that pick a model or tune its calls: always refused.
MODEL_SETTING_KEYS = frozenset({"model", "prompt_config"})

#: The keys of an `llm` state that tune its call or label it (plan b437dce8 step 23): a plain
#: turn, a token limit and a purpose label are the operator's, refused by presence at model origin.
# DECISION plan-2026-12-16T004830-b437dce8/D-030
# These three exist for the compile document, which an operator writes. Do NOT let a model write
# one (a token limit and a log label are settings) and do NOT refuse them in G5 alone: V7 reads
# this same tuple through `setting_refusals`. See decisions.md D-030.
LLM_SETTING_KEYS = ("plain", "max_tokens", "purpose")


def refused_key_kinds(
    name: str,
    *,
    reserved: frozenset[str] = RESERVED_KEY_NAMES,
    internal_ok: bool = False,
) -> list[tuple[str, str]]:
    """Why a model may not use the key *name*: ``(G5 code, words)`` pairs, ``[]`` when it may:
    ``reserved-key`` (a name of *reserved*) or else ``internal-key`` (internal prefix, unless
    *internal_ok*), then ``secret-key`` on its own. G5 emits every pair, V7 the first."""
    kinds: list[tuple[str, str]] = []
    if name in reserved:
        kinds.append(("reserved-key", "is reserved"))
    elif has_internal_prefix(name) and not internal_ok:
        kinds.append(("internal-key", "is internal"))
    if is_forbidden_context_entry(name, ""):
        kinds.append(("secret-key", "looks like a secret"))
    return kinds


def document_refusals(doc: Mapping[str, Any]) -> list[str]:
    """The G5 codes of what a model may not set at the top of a body, by presence: ``persona-set``,
    ``template-set`` (a model never writes a template) and ``roles-set``, in that order."""
    codes = []
    if doc.get("persona") is not None:
        codes.append("persona-set")
    # The expander runs on an operator-written document only (plan 984b4c50 D-007): the header
    # or any key of its syntax is refused whatever its values. Do NOT let `unknown-key` stand in
    # (it names the header only) and do NOT expand a document to judge it.
    if template_syntax_found(doc):
        codes.append("template-set")
    # DECISION plan-2026-12-04T145454-32019baf/D-007
    # A compile or a model-origin body never writes a role: G5 and V7 refuse the whole `roles`
    # table and every `State.role` by presence (`roles-set`, `role-set`); the builders are
    # operator-origin (D-018) and never pass here. Do NOT let the unknown-key rule stand in for
    # these codes (the fields are known, so it accepts them), do NOT judge the entries one by
    # one (only an absent, null or empty table passes) and do NOT accept a persona-only role
    # as harmless.
    if doc.get("roles") not in (None, {}):
        codes.append("roles-set")
    return codes


def state_claim_refusals(state: Mapping[str, Any]) -> list[str]:
    """The G5 codes of the claims a model may not make on a state, by presence: ``role-set`` and
    ``origin-set`` (only a macro expander stamps ``origin``; it is no harmless label)."""
    return [
        code
        for code, field in (("role-set", "role"), ("origin-set", "origin"))
        if state.get(field) is not None
    ]


def setting_refusals(state: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """``(model-setting, key)`` for each ``MODEL_SETTING_KEYS`` key of a classification entry,
    ``(llm-setting, key)`` for each ``LLM_SETTING_KEYS`` key of the ``llm`` object and
    ``(regex-pattern, "")`` for each validation rule with a pattern (ReDoS) of a RAW state."""
    llm = state.get("llm")
    if isinstance(llm, dict):
        for key in LLM_SETTING_KEYS:
            if key in llm:
                yield "llm-setting", key
    for entry in items_of(state.get("classification_extractions")):
        if isinstance(entry, dict):
            for key in sorted(str(k) for k in entry if k in MODEL_SETTING_KEYS):
                yield "model-setting", key
    for extraction in items_of(state.get("field_extractions")):
        rules = (
            extraction.get("validation_rules") if isinstance(extraction, dict) else None
        )
        if isinstance(rules, dict) and "pattern" in rules:
            yield "regex-pattern", ""


def expression_reads(expression: object) -> tuple[list[str], bool]:
    """``(the sorted names a model-written expression is judged by, whether it reads a key by a
    computed or empty name)``; ``([], False)`` for malformed logic (V3's and G1's finding)."""
    try:
        return (
            sorted(logic_model_reads(expression)),
            logic_has_unresolvable_reads(expression),
        )
    except (ValueError, TypeError, RecursionError):
        return [], False


def arrival_names(state: Mapping[str, Any], *, reads: bool = True) -> Iterator[str]:
    """The keys a RAW state's `clear` and `set` write and, unless *reads* is false, the names
    its `set` and `call` input expressions read (a part of the wrong shape reads as empty)."""
    yield from strings_of(state.get("clear"))
    assignments = state.get("set")
    for key, expression in assignments.items() if isinstance(assignments, dict) else ():
        yield str(key)
        if reads:
            yield from expression_reads(expression)[0]
    call = state.get("call")
    inputs = call.get("inputs") if isinstance(call, dict) else None
    for expression in inputs.values() if isinstance(inputs, dict) and reads else ():
        yield from expression_reads(expression)[0]


#: The forms of a RAW state that write a result record, with the key each writes when the
#: document names none. ``completion`` is the 4.x spelling of ``llm``.
_RESULT_KEY_FORMS = (
    ("call", DEFAULT_CALL_RESULT_KEY),
    ("llm", DEFAULT_COMPLETION_RESULT_KEY),
    ("completion", DEFAULT_COMPLETION_RESULT_KEY),
)


def form_written_keys(state: Mapping[str, Any]) -> Iterator[str]:
    """The context keys a RAW state writes through its form or a classification: the effective
    ``result_key`` of a ``call`` or ``llm`` state and every classification ``field_name``.

    With ``set``, ``clear`` and ``call.returns`` these are the ways a state puts a value into a
    key. A result record replaces whatever the key held and a classification writes a listed key
    by design, so V7, G5 and the eval gate all refuse one that is handler-only."""
    for form, default in _RESULT_KEY_FORMS:
        config = state.get(form)
        if isinstance(config, dict):
            yield from strings_of([config.get("result_key", default)])
    for entry in items_of(state.get("classification_extractions")):
        if isinstance(entry, dict):
            yield from strings_of([entry.get("field_name")])


def _arrival_key_problems(
    where: str, state: Mapping[str, Any], handler_only: frozenset[str]
) -> list[str]:
    """V7: the `set`, `clear` and `call.returns` keys of a RAW state, the names its expressions
    and returned output paths read, and the secret-looking `call` parameters a model may not
    use; also the two reads that show no name: a `set` of a computed or empty name and the
    string form of `call.inputs`. A message names the key (capped) and never a value."""
    assignments = state.get("set")
    call = state.get("call")
    inputs = call.get("inputs") if isinstance(call, dict) else None
    returns = call.get("returns") if isinstance(call, dict) else None
    problems = [
        f"{where}: set {_shown(key)} reads a key by a computed or empty name: "
        "a model may not"
        for key, expression in (
            assignments.items() if isinstance(assignments, dict) else ()
        )
        if expression_reads(expression)[1]
    ]
    # DECISION plan-2026-12-08T081741-86494fb1/D-014
    # A model may not write the string form: the parameter names are those of the object, known
    # only at run time, so a secret in host context reaches the tool. Do NOT judge it by the
    # name of its key.
    if isinstance(inputs, str):
        problems.append(
            f"{where}: call inputs is a string (the whole argument object): "
            "a model may not use it"
        )
    names = list(arrival_names(state))
    # the loader admits an internal return key (an llm transcript); a model may not write one
    names += [str(n) for n in returns] if isinstance(returns, dict) else []
    # `value.<field>` of a tool result is a path too: no secret-looking field
    for output in returns.values() if isinstance(returns, dict) else ():
        names += [
            part
            for part in str(output).split(".")
            if is_forbidden_context_entry(part, "")
        ]
    for name in dict.fromkeys(names):
        if kinds := refused_key_kinds(name):
            problems.append(
                f"{where}: key {_shown(name)} {kinds[0][1]}: a model may not use it"
            )
        elif name in handler_only:
            problems.append(
                f"{where}: key {_shown(name)} is handler-only: a model may not use it"
            )
    # the loader accepts a secret-looking PARAMETER name (an operator's tool schema); a model
    # may not write one
    problems += [
        f"{where}: call parameter {_shown(name)} looks like a secret: a model may not use it"
        for name in (inputs if isinstance(inputs, dict) else ())
        if is_forbidden_context_entry(name, "")
    ]
    return problems


# What V7 says for a G5 code of ``document_refusals`` and ``state_claim_refusals``.
_BODY_LINES = {
    "persona-set": "body.fsm sets a persona: a model may not",
    "template-set": "body.fsm carries template syntax: a model may not write one",
    "roles-set": "body.fsm sets a roles table: a model may not",
}
_STATE_LINES = {
    "role-set": "names a role: a model may not set one",
    "origin-set": "sets an origin: a model may not",
}


def _body_setting_problems(fsm: Mapping[str, Any]) -> list[str]:
    """V7: the persona, roles, model settings, regex patterns, synthesize, parallel and wait
    states, `origin` and the `set` and `clear` keys of a body."""
    problems = [_BODY_LINES[code] for code in document_refusals(fsm)]
    states = fsm.get("states")
    handler_only = frozenset(strings_of(fsm.get("handler_only_keys")))
    for sid, state in states.items() if isinstance(states, dict) else ():
        if not isinstance(state, dict):
            continue
        where = f"state {_shown(sid)}"
        problems += [f"{where} {_STATE_LINES[c]}" for c in state_claim_refusals(state)]
        problems += _arrival_key_problems(where, state, handler_only)
        problems += [
            f"{where}: key {_shown(name)} is handler-only: a model may not use it"
            for name in dict.fromkeys(form_written_keys(state))
            if name in handler_only
        ]
        if "synthesize" in state:
            problems.append(f"{where} is a synthesize state: a model may not write one")
        # DECISION plan-2026-12-08T223831-e2f26d0e/D-030
        # a model never writes `parallel` (G5: `kind_call.parallel_raw_declared_targets`). Do NOT
        # let it through for allow-listed targets as a `call` state is: a fan-out is not judged.
        if "parallel" in state:
            problems.append(f"{where} is a parallel state: a model may not write one")
        # DECISION plan-2026-12-11T071623-9ee64bbc/D-027
        # a model never writes `wait` (G5: `kind_call.wait_raw_declared_targets`); refused by
        # presence, whatever it holds. Do NOT judge its notice or keys instead: no rule says which
        # notices a model may wait for or what a notice may write.
        if "wait" in state:
            problems.append(f"{where} is a wait state: a model may not write one")
        # plan b437dce8 step 9: a call target of a model document is judged by the allow-list, but
        # the caller's history is a setting nothing judges: refused by presence
        call = state.get("call")
        if isinstance(call, dict) and "eval" in call:
            problems.append(
                f"{where}: call sets eval: a model may not evaluate a graph"
            )
        if isinstance(call, dict) and "preserve_history" in call:
            problems.append(
                f"{where}: call sets preserve_history: a model may not hand over history"
            )
        # plan b437dce8 step 11: a spawn starts a run that outlives the turn, and its inbox, roster
        # name and handle key are settings of that run: none is a model's to write
        for spawn_field in ("spawn", "inbox", "as", "handle_key"):
            if isinstance(call, dict) and spawn_field in call:
                problems.append(
                    f"{where}: call sets {spawn_field}: a model may not start a "
                    "run of its own"
                )
        for code, key in setting_refusals(state):
            problems.append(
                f"{where}: a classification entry sets {key}: a model may not"
                if code == "model-setting"
                else f"{where}: an llm state sets {key}: a model may not"
                if code == "llm-setting"
                else f"{where}: a validation rule has a pattern: a model may not write a regex"
            )
    return problems


def _model_problems(
    envelope: ExecutableEnvelope,
    allow: Mapping[str, Collection[str]] | None,
    bodies: Sequence[Mapping[str, Any]],
) -> list[str]:
    """V7: what a model-origin document may not claim, require, declare or set.

    *bodies* are the FSM body as written and, when variables were filled, the filled one: the
    tools and settings of the body are judged whatever ``requires`` says.
    """
    requires = envelope.requires
    problems = []
    listed = {}
    for category in ("tools", "callables", "executables"):
        names = (allow or {}).get(category, ())
        listed[category] = {names} if isinstance(names, str) else set(names)
    declared = [
        entry
        for body in bodies
        for entry in _declared_entries(body, "raw_declared_tools")
    ]
    if requires.tools == "some":
        problems.append("requires.tools 'some' cannot be checked; name the tools")
    elif requires.tools == "none" and declared:
        problems.append(
            "requires.tools 'none' disagrees with the body, which declares llm tools"
        )
    reported: set[str | None] = set()
    for category in ("tools", "callables", "executables"):
        names = getattr(requires, category)
        for n in names if isinstance(names, list) else ():
            if n not in listed[category]:
                problems.append(f"{category} name {_shown(n)} is not on the allow-list")
                if category == "tools":
                    reported.add(n)
    for n in dict.fromkeys(declared):
        if n in reported:
            continue
        if n is None:
            problems.append("an llm tool of the body has no readable name")
        elif n not in listed["tools"]:
            problems.append(f"body tool {_shown(n)} is not on the allow-list")
    # DECISION plan-2026-11-28T050702-8525c797/D-003: a call target of the body is judged
    # like a tool: against the allow-list AND against `requires.executables`, whatever the
    # claim says (an empty claim beside a body that calls an executable is a disagreement).
    # Do NOT leave it to the runtime resolver: `ExecutableRegistry.resolve_target` serves any
    # registered id and has no origin, so a model-written `call` state would reach all of
    # them. Gate G5 refuses a compiled `call` state outright (`synthesis/policy.py`).
    claimed = {n for n in requires.executables if isinstance(n, str)}
    for n in dict.fromkeys(
        t for body in bodies for t in _declared_entries(body, "raw_declared_targets")
    ):
        if n is None:
            problems.append("a call target of the body has no readable name")
        elif n not in listed["executables"]:
            if n not in claimed:  # a claimed name was reported above
                problems.append(
                    f"body call target {_shown(n)} is not on the allow-list"
                )
        elif n not in claimed:
            problems.append(
                f"body call target {_shown(n)} is not in requires.executables"
            )
    for body in bodies:
        problems += _body_setting_problems(body)
    base = getattr(envelope.body, "extends", None)
    if base is not None and base not in listed["executables"]:
        problems.append(f"extends names {_shown(base)}: not on the allow-list")
    if (
        base is not None
        and "tools" in requires.model_fields_set
        and requires.tools == "none"
    ):
        # a preset replaces its base's tool claim: a model may name allow-listed tools, but
        # may not rewrite the claim to "no tools" over a base that runs them
        problems.append(
            "requires.tools 'none' on a preset: it would replace its base's tool claim"
        )
    if envelope.lifecycle is not Lifecycle.DRAFT:
        problems.append(
            f"lifecycle {_shown(envelope.lifecycle.value)} is a claim a model "
            "may not make; only 'draft'"
        )
    return list(dict.fromkeys(problems))
