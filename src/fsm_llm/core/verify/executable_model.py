"""V7 of ``load_executable``: what a model-origin document may not claim, require, declare or set.

``_model_problems(envelope, allow, bodies)`` returns the refusal lines of a document that
a model wrote: claims it may not make (``requires``, lifecycle), tools and call targets
off the allow-list, and the settings of a body it may not carry (persona, roles, model
settings, regex patterns, synthesize, parallel and wait states, ``origin``, reserved,
internal, secret-looking or handler-only ``set``, ``clear`` and ``call.returns`` keys).
``_declared_entries`` reads the tool names or call targets the RAW states declare, and
``_shown`` renders one model-authored name for a message (capped, control-stripped,
quoted). Every function is pure: it reads the dicts it is given, calls no model and
executes nothing from the document.

Imports no engine module and no ``synthesis``; lazy like ``core.verify.executable``,
which imports it.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, Literal

from fsm_llm.constants import (
    CONTEXT_KEY_AGENT_TRACE,
    RESERVED_CONTEXT_KEYS,
    RESERVED_PUBLIC_CONTEXT_KEYS,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.expand import template_syntax_found
from fsm_llm.core.definitions.legacy import read_older_definition
from fsm_llm.core.definitions.transition import (
    logic_has_unresolvable_reads,
    logic_model_reads,
)
from fsm_llm.core.state_kinds import raw_kinds
from fsm_llm.text import capped_line

_NAME_CHARS = 60  # one model-authored name inside a message


def _shown(value: object) -> str:
    """A model-authored name as it may appear in a message: capped, control-stripped, quoted."""
    return repr(capped_line(value, _NAME_CHARS))


def _declared_entries(
    fsm: Mapping[str, Any],
    reader: Literal["raw_declared_tools", "raw_declared_targets"],
) -> list[str | None]:
    """What the RAW states declare through the ``KindSpec`` reader named *reader*
    (``raw_declared_tools`` or ``raw_declared_targets``): one entry per name, ``None`` for a name
    that cannot be read."""
    # The states as the loader will read them: a body that declares 4.x and holds the old
    # state field `completion` loads as `llm` (`legacy.read_older_definition`), so its tools are
    # judged here too, never skipped.
    try:
        fsm = read_older_definition(dict(fsm))
    except ValueError:
        pass
    states = fsm.get("states")
    entries: list[str | None] = []
    if isinstance(states, dict):
        for state in states.values():
            if isinstance(state, dict):
                for spec in raw_kinds(state):
                    entries.extend(getattr(spec, reader)(state))
    return entries


def _items(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


# The settings a model-written body may not carry. A COPY of what synthesis gate G5 refuses
# (``synthesis/policy.py``: ``persona-set``, ``roles-set``, ``role-set``, ``model-setting`` with
# ``_MODEL_SETTING_KEYS``, ``regex-pattern``, ``nested-synthesize``, ``origin-set`` and ``template-set``): ``core.verify`` may not
# import ``synthesis``. Key presence decides, as in G5; a message names the key and never its
# value.
_MODEL_SETTING_KEYS = ("model", "prompt_config")

# The names a model-written `set` or `clear` may not use, a COPY of what G5 judges for every key
# position (`reserved-key`, `internal-key`, `secret-key`, plus `handler-only-key` for a name of
# the document's own `handler_only_keys`): the framework keys, an internal-prefixed name, a
# secret-looking one. One predicate each, as in G5 (`has_internal_prefix`,
# `is_forbidden_context_entry`); never re-inline a prefix test.
_RESERVED_KEY_NAMES = (
    frozenset(RESERVED_CONTEXT_KEYS)
    | RESERVED_PUBLIC_CONTEXT_KEYS
    | {CONTEXT_KEY_AGENT_TRACE}
)


def _arrival_key_problems(
    where: str, state: Mapping[str, Any], handler_only: frozenset[str]
) -> list[str]:
    """V7: the `set`, `clear` and `call.returns` keys of a RAW state (and the names a `set`
    expression, a `call` input expression or a returned output path reads, `logic_model_reads`)
    that a model may not use: reserved, internal-prefixed, secret-looking or handler-only
    names. Also the two reads whose names a document does not show: a `set` of a computed or
    empty name (the whole context) and the string form of `call.inputs`. A message names the
    key (capped) and never a value."""
    names: list[str] = [n for n in _items(state.get("clear")) if isinstance(n, str)]
    unseen: list[str] = []
    assignments = state.get("set")
    for key, expression in assignments.items() if isinstance(assignments, dict) else ():
        names.append(str(key))
        try:
            names.extend(sorted(logic_model_reads(expression)))
            if logic_has_unresolvable_reads(expression):
                unseen.append(
                    f"{where}: set {_shown(key)} reads a key by a computed or empty name: "
                    "a model may not"
                )
        except (ValueError, TypeError, RecursionError):
            pass  # malformed logic is V3's finding (the body does not load)
    call = state.get("call")
    inputs = call.get("inputs") if isinstance(call, dict) else None
    returns = call.get("returns") if isinstance(call, dict) else None
    # the loader admits an internal return key (an llm transcript); a model may not write one
    names += [str(n) for n in returns] if isinstance(returns, dict) else []
    # DECISION plan-2026-12-08T081741-86494fb1/D-014
    # A model may not write the string form: the parameter names are those of the object, known
    # only at run time, so a secret in host context reaches the tool. Do NOT judge it by the
    # name of its key.
    if isinstance(inputs, str):
        unseen.append(
            f"{where}: call inputs is a string (the whole argument object): "
            "a model may not use it"
        )
    for expression in inputs.values() if isinstance(inputs, dict) else ():
        try:  # the names a call input expression reads, as a `set` expression's
            names.extend(sorted(logic_model_reads(expression)))
        except (ValueError, TypeError, RecursionError):
            pass  # malformed logic is V3's finding (the body does not load)
    # `value.<field>` of a tool result is a path too: no secret-looking field
    for output in returns.values() if isinstance(returns, dict) else ():
        names += [
            part
            for part in str(output).split(".")
            if is_forbidden_context_entry(part, "")
        ]
    problems: list[str] = unseen
    for name in dict.fromkeys(names):
        if name in _RESERVED_KEY_NAMES:
            problems.append(
                f"{where}: key {_shown(name)} is reserved: a model may not use it"
            )
        elif has_internal_prefix(name):
            problems.append(
                f"{where}: key {_shown(name)} is internal: a model may not use it"
            )
        elif is_forbidden_context_entry(name, ""):
            problems.append(
                f"{where}: key {_shown(name)} looks like a secret: a model may not use it"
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


def _body_setting_problems(fsm: Mapping[str, Any]) -> list[str]:
    """V7: the persona, roles, model settings, regex patterns, synthesize, parallel and wait
    states, `origin` and the `set` and `clear` keys of a body."""
    problems: list[str] = []
    if fsm.get("persona") is not None:
        problems.append("body.fsm sets a persona: a model may not")
    # as G5 `template-set`: a model never writes a template; `$hole` of a
    # pattern body is another mechanism and is not judged here
    if template_syntax_found(fsm):
        problems.append("body.fsm carries template syntax: a model may not write one")
    # DECISION plan-2026-12-04T145454-32019baf/D-007
    # V7 refuses a `roles` table and a state `role` at origin "model", as G5
    # `roles-set` and `role-set` do for a compile. Builder documents are operator-origin and never
    # reach it (D-018). Do NOT relax it for them and do NOT judge a role by its fields: a
    # persona-only role is refused too.
    # the whole table, as G5 `roles-set`: only an absent, null or empty one passes
    if fsm.get("roles") not in (None, {}):
        problems.append("body.fsm sets a roles table: a model may not")
    states = fsm.get("states")
    handler_only = frozenset(
        n for n in _items(fsm.get("handler_only_keys")) if isinstance(n, str)
    )
    for sid, state in states.items() if isinstance(states, dict) else ():
        if not isinstance(state, dict):
            continue
        where = f"state {_shown(sid)}"
        if state.get("role") is not None:  # as G5 `role-set`
            problems.append(f"{where} names a role: a model may not set one")
        if (
            state.get("origin") is not None
        ):  # as G5 `origin-set`: only an expander stamps it
            problems.append(f"{where} sets an origin: a model may not")
        problems += _arrival_key_problems(where, state, handler_only)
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
        for entry in (
            e
            for e in _items(state.get("classification_extractions"))
            if isinstance(e, dict)
        ):
            problems += [
                f"{where}: a classification entry sets {key}: a model may not"
                for key in _MODEL_SETTING_KEYS
                if key in entry
            ]
        for extraction in _items(state.get("field_extractions")):
            rules = (
                extraction.get("validation_rules")
                if isinstance(extraction, dict)
                else None
            )
            if isinstance(rules, dict) and "pattern" in rules:
                problems.append(
                    f"{where}: a validation rule has a pattern: a model may not write a regex"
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
    if requires.handlers:
        problems.append(
            f"requires.handlers names {_shown(requires.handlers[0])}: a handler "
            "binding comes from a template, never from a model"
        )
    if envelope.lifecycle is not Lifecycle.DRAFT:
        problems.append(
            f"lifecycle {_shown(envelope.lifecycle.value)} is a claim a model "
            "may not make; only 'draft'"
        )
    return list(dict.fromkeys(problems))
