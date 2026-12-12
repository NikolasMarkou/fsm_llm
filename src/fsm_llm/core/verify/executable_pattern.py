"""The rules ``load_executable`` adds for a ``pattern`` executable.

``core.verify.executable`` runs the load sequence; the pattern rules live here as pure
functions that return problem lines:

- V2 ``build_instances``: the FSM a pattern would run with every default (the DEFAULT
  instance) and with EVERY variant applied once in declaration order; the caller validates
  both as FSM bodies. An option with no default, a refused variant patch or a template that
  does not expand is one line (``InstantiationError`` text, which never holds a value).
- V3 ``hitl_problems``: the rule that the ``hitl`` capability and a ``call`` state that sets
  ``approval_required`` come together.
- V4 ``hole_text_problems``: a free-text option may not stand where instruction text is
  read, through an expression of a template body (``{"$": ...}``, the ``over`` and ``$key`` of
  a ``$each``); only a declared ``{{variable}}`` is the text channel of a template.
  ``template_problems``: a template header that is not ``{id}``, an expression that reads an
  option the schema does not declare (found statically) and a ``$`` key that is no syntax of
  the body (a body with no header has none).
- V7 ``model_problems``: what a document written by a model may not carry (variants, declared options and the run fields that name code or the driver channel).

Interface contract: ``build_instances(envelope, variables) -> PatternInstances`` (never
raises; ``problems`` are ``[body]`` error lines); ``hitl_problems(envelope, bodies)``, ``hole_text_problems(body)``,
``template_problems(body)`` and ``model_problems(envelope)`` -> ``list[str]``. A name that
came from a document reaches a line only through ``capped_line``. Imports no engine module;
lazy like ``core.verify.executable``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from fsm_llm.core.definitions.executable import (
    Capability,
    ExecutableEnvelope,
    InstantiationError,
    PatternEnvelope,
)
from fsm_llm.core.definitions.executable_instance import instantiate_body
from fsm_llm.core.definitions.executable_pattern import PatternBody
from fsm_llm.core.definitions.expand import (
    TEMPLATE_KEY,
    TEMPLATE_SYNTAX_KEYS,
    option_reads,
)
from fsm_llm.text import capped_line

__all__ = [
    "TEXT_KEYS",
    "PatternInstances",
    "build_instances",
    "hitl_problems",
    "hole_text_problems",
    "model_problems",
    "template_problems",
]

#: The keys under which a string is instruction or persona text that a model reads. An
#: expression may not put a free-text option under one of them (V4). Closed on purpose: a field that is
#: added to the definition models and read by a prompt joins this tuple.
#: ``persona`` and ``instructions`` are also the text keys of a ``roles`` entry
#: (``Role.persona``, ``Role.instructions``, plan 32019baf step 8), so an option under a role is
#: refused by the same scan; ``test_role_catalog_rules.py`` pins it.
TEXT_KEYS = (
    "description",
    "purpose",
    "persona",
    "instructions",
    "extraction_instructions",
    "response_instructions",
)

_NAME_CHARS = 60


def _shown(value: object) -> str:
    return repr(capped_line(value, _NAME_CHARS))


@dataclass(frozen=True)
class PatternInstances:
    """The FSM dicts a pattern is checked on (V2) and the lines that building them produced."""

    default: dict[str, Any] | None = None
    every_variant: dict[str, Any] | None = None
    problems: list[str] = field(default_factory=list)

    def bodies(self) -> list[dict[str, Any]]:
        """Every instance that could be built, default first."""
        return [b for b in (self.default, self.every_variant) if b is not None]


def _why(error: Exception) -> str:
    # an InstantiationError message never holds a value; any other error shows its type only
    if isinstance(error, InstantiationError):
        return capped_line(str(error), 300)
    return f"({type(error).__name__})"


def build_instances(
    envelope: PatternEnvelope, variables: Mapping[str, str] | None
) -> PatternInstances:
    """V2: the default instance and the every-variant instance of *envelope* (never raises).

    *variables* ``None`` leaves each declared ``{{name}}`` as its own text (the body is checked
    as written); a mapping fills them (the caller has already refused a bad one).
    """
    body = envelope.body
    values = (
        dict(variables)
        if variables is not None
        else {name: "{{" + name + "}}" for name in envelope.variables}
    )
    try:
        default = instantiate_body(envelope, variables=values)
    except (ValueError, TypeError, RecursionError) as error:
        return PatternInstances(
            problems=[f"the default instance cannot be built: {_why(error)}"]
        )
    if not body.variants:
        return PatternInstances(default=default)
    try:
        everything = instantiate_body(
            envelope, variants=tuple(body.variants), variables=values
        )
    except (ValueError, TypeError, RecursionError) as error:
        return PatternInstances(
            default=default,
            problems=[
                f"the instance with every variant applied cannot be built: {_why(error)}"
            ],
        )
    return PatternInstances(default=default, every_variant=everything)


def _has_gate_call(fsm: Mapping[str, Any] | None) -> bool:
    """True when some state of *fsm* is a ``call`` state whose ``set`` writes ``approval_required``
    as a truthy constant (the flag the engine reads from the definition, never from the context)."""
    states = fsm.get("states") if isinstance(fsm, Mapping) else None
    if not isinstance(states, Mapping):
        return False
    for state in states.values():
        if isinstance(state, Mapping) and state.get("call") is not None:
            arrival = state.get("set")
            if (
                isinstance(arrival, Mapping)
                and arrival.get("approval_required") is True
            ):
                return True
    return False


def hitl_problems(
    envelope: PatternEnvelope, bodies: Sequence[Mapping[str, Any] | None]
) -> list[str]:
    """V3: the ``hitl`` capability and a gate ``call`` state agree.

    *bodies* are the template, the default instance and the every-variant instance (``None``
    entries are skipped): the state counts when ANY of them has it, so a body with no gate
    state can claim no ``hitl``. Each broken side is one line.
    """
    # DECISION plan-2026-11-24T043150-a555dcfe/D-012: judged on the BODIES and never on a claim
    # alone. Do NOT trust `capabilities` (a claim; LESSONS, the V7 bug of ace7a8c8), do NOT read
    # the claim as the gate, and do NOT let an option decide whether the gate exists (approval is
    # chosen by the run, never by data).
    # DECISION plan-2026-12-08T081741-86494fb1/D-011
    # The one gate of a pattern is the `approval_required` flag of a `call` state, asked by the
    # engine after the turn (`API(approver=)`). Do NOT drop this rule with the handler gate it
    # replaced (a document that claims hitl and flags no call would be listed and launched as
    # gated), and do NOT apply it to template bodies only: it holds for every pattern body. The
    # boundary itself is the engine's (`engine/api/primitive_approval.py`), which reads no claim.
    # See decisions.md D-011.
    claimed = Capability.HITL in envelope.capabilities
    gated = any(_has_gate_call(b) for b in bodies)
    if claimed and not gated:
        return [
            "capabilities claims hitl but no instance of the pattern has a call state "
            "that sets approval_required"
        ]
    if gated and not claimed:
        return [
            "a call state sets approval_required but capabilities does not claim hitl"
        ]
    return []


def _expressions_with_parent_key(
    node: Any, parent_key: str | None
) -> Iterator[tuple[Any, str | None]]:
    """``(expression, key it sits under)`` of every expression of a template in *node*.

    An expression is the value of a well-formed ``{"$": expr}`` node, the ``over`` of a
    ``$each`` spec and the ``$key`` of an object ``$each``; the first is judged under the key of
    its parent, the other two under no key (they are not text). The ``do`` of a spec and a
    ``$value`` are walked on. Iterative, document order; a malformed node is skipped (the
    expander refuses it with a code).
    """
    stack: list[tuple[Any, str | None]] = [(node, parent_key)]
    while stack:
        current, key = stack.pop()
        if isinstance(current, Mapping):
            if "$" in current:
                if len(current) == 1:
                    yield current["$"], key
                continue
            pending: list[tuple[Any, str | None]] = []
            for name, child in current.items():
                if name == "$each":
                    for spec in child if isinstance(child, list) else [child]:
                        if isinstance(spec, Mapping):
                            yield spec.get("over"), None
                            pending.append((spec.get("do"), key))
                elif name == "$key":
                    yield child, None
                elif name == "$value":
                    pending.append((child, None))
                else:
                    pending.append((child, str(name)))
            stack.extend(reversed(pending))
        elif isinstance(current, list):
            stack.extend((child, key) for child in reversed(current))


def _option_reads_of(expression: Any) -> list[str]:
    try:
        return option_reads(expression)
    except ValueError:  # a malformed tree: the expander refuses it with its own code
        return []


def hole_text_problems(body: PatternBody) -> list[str]:
    """V4: one line per expression of a free-text option that sits under a text key.

    An expression reading a string option with no ``enum`` would put text the caller chose
    into instruction or persona text; only a declared ``{{variable}}`` may. An ``enum`` string
    is a vocabulary the author listed and may sit anywhere. The ops of the variants are judged
    with the last segment of the op ``path`` as the key of an op ``value``.
    """
    properties = body.options_schema.properties
    nodes: list[tuple[Any, str | None, str]] = [(body.fsm, None, "fsm")]
    for variant, ops in body.variants.items():
        for op in ops:
            path = op.get("path")
            leaf = path.rsplit("/", 1)[-1] if isinstance(path, str) else None
            nodes.append((op.get("value"), leaf, f"variant {_shown(variant)}"))
    problems = []
    for node, leaf, where in nodes:
        for expression, key in _expressions_with_parent_key(node, leaf):
            for name in _option_reads_of(expression):
                spec = properties.get(name)
                if (
                    spec is not None
                    and spec.type == "string"
                    and spec.enum is None
                    and key in TEXT_KEYS
                ):
                    problems.append(
                        f"the expression of option {_shown(name)} sits under {key!r} in "
                        f"{where}: only a declared {{{{variable}}}} may put text into "
                        "instruction text"
                    )
    return list(dict.fromkeys(problems))


#: The ``$`` keys that are data in a body with no template header: JSON Schema keywords of a
#: tool schema written literally.
_SCHEMA_KEYWORDS = frozenset({"$ref", "$defs", "$schema", "$id", "$anchor", "$comment"})


def _dollar_problems(fsm: Any, variants: Any) -> list[str]:
    """One line per ``$`` key of a pattern body that is no template syntax of it.

    A body with a ``template`` header has the syntax of the expander and nothing else; a body
    with none has no syntax at all, only the JSON Schema keywords as data. A variant is read
    through the value of its ops and the segments of their paths. Takes the two raw members of
    a body (``convert_envelope`` has no model) and never raises on a JSON value. A line names
    the option a one-key node holds. Iterative, document order.
    """
    if not isinstance(fsm, Mapping):
        return []
    # DECISION plan-2026-12-12T001207-8c77cf9e/D-101
    # Judge a body with NO header too, and every `$` key, not one retired spelling. Do NOT leave
    # this to the expander or the FSM loader: a state ignores an unknown key and a free-form slot
    # takes any mapping, so a stray `$` node would load and reach the model as data. See D-101.
    allowed = TEMPLATE_SYNTAX_KEYS if TEMPLATE_KEY in fsm else _SCHEMA_KEYWORDS
    nodes: list[tuple[Any, str]] = [(fsm, "fsm")]
    for variant, ops in variants.items() if isinstance(variants, Mapping) else ():
        for op in ops if isinstance(ops, list) else ():
            if not isinstance(op, Mapping):
                continue
            planted = {part: None for part in str(op.get("path", "")).split("/")}
            nodes += [
                (planted, f"variant {_shown(variant)}"),
                (op.get("value"), f"variant {_shown(variant)}"),
            ]
    problems = []
    for node, where in nodes:
        stack = [node]
        while stack:
            current = stack.pop()
            if isinstance(current, Mapping):
                for key, value in current.items():
                    if not str(key).startswith("$") or key in allowed:
                        continue
                    named = len(current) == 1 and isinstance(value, str)
                    named = named and value.isidentifier()
                    option = capped_line(value, 64) if named else "NAME"
                    problems.append(
                        f"the key {_shown(key)} in {where} is no template syntax here: an "
                        f'option value is written {{"$": {{"var": "options.{option}"}}}} '
                        'in a body with a "template": {"id": ...} header'
                    )
                stack.extend(reversed(list(current.values())))
            elif isinstance(current, list):
                stack.extend(reversed(current))
    return list(dict.fromkeys(problems))


def template_problems(body: PatternBody) -> list[str]:
    """V1/V4 of the template syntax of a body: stray ``$`` keys, the header and the options its
    expressions read.

    A body with no ``template`` header has only the lines of ``_dollar_problems``. A header that is not exactly ``{id}`` (the
    options of a pattern are its ``options_schema``, never a second declaration) and every
    expression of the document or of a variant op that reads an option the schema does not
    declare, one line each (names only). Static, so it holds when an option has no default and
    the default instance cannot be built.
    """
    fsm = body.fsm
    problems = _dollar_problems(body.fsm, body.variants)
    if not isinstance(fsm, Mapping) or TEMPLATE_KEY not in fsm:
        return problems
    header = fsm[TEMPLATE_KEY]
    if not isinstance(header, Mapping) or set(header) != {"id"}:
        problems.append(
            "the template header is {id}: the options of a pattern are its options_schema"
        )
    declared = set(body.options_schema.properties)
    nodes = [(fsm, "fsm")] + [
        (op.get("value"), f"variant {_shown(variant)}")
        for variant, ops in body.variants.items()
        for op in ops
    ]
    for node, where in nodes:
        for expression, _key in _expressions_with_parent_key(node, None):
            problems += [
                f"an expression of the template in {where} reads the option "
                f"{_shown(name)}, which options_schema does not declare"
                for name in _option_reads_of(expression)
                if name not in declared
            ]
    return list(dict.fromkeys(problems))


def model_problems(envelope: ExecutableEnvelope) -> list[str]:
    """V7: what a pattern document written by a model may not carry (empty for another kind)."""
    # DECISION plan-2026-11-24T043150-a555dcfe/D-012: the content is judged and no claim is read
    # here: `requires`, `capabilities`, `lifecycle` and `contract` never lift a refusal and there
    # is NO early return (the ace7a8c8 bug skipped the body check when `requires.tools` said
    # "none"). Do NOT refuse the kind as a whole (each field below is its own proof) and do NOT
    # drop a field because another one was refused. A variant selection
    # and an options schema come from a template a person wrote; `agent_type` names a
    # class, `run_output_keys` and `context_seed` reach the driver.
    if not isinstance(envelope, PatternEnvelope):
        return []
    body = envelope.body
    run = body.run
    problems: list[str] = []
    if body.variants:
        problems.append(
            "body.variants is set: a variant is selected by the code that runs a "
            "template, never by a model's document"
        )
    if body.options_schema.properties:
        problems.append(
            "body.options_schema declares options: an option is a template feature, "
            "never a model's"
        )
    if run.agent_type is not None:
        problems.append(
            f"body.run.agent_type names {_shown(run.agent_type)}: it selects a class, "
            "never a model's choice"
        )
    if run.run_output_keys:
        problems.append("body.run.run_output_keys is set: it names driver-owned keys")
    if run.context_seed:
        problems.append("body.run.context_seed is set: a seed reaches the driver")
    return problems
