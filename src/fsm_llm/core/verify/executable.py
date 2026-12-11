"""``load_executable``: the load sequence V1 to V5 and V7 of an executable document.

One call reports EVERY failure it can find, each line tagged by its step: ``[schema]`` (V1,
``parse_executable``; a failure ends the call), ``[body]`` (V2, ``FSMValidator`` over the
FSM body, errors, warnings and info copied), ``[variables]`` and ``[inputs]`` (V4: no caller
input renders into instruction or persona text), ``[contract]`` (V5, the data-flow and
liveness analyses against the declared contract; WARNINGS only for an FSM body, so a
built-in is never refused by such a finding), ``[names]`` (V3: the llm tool names and the
``roles`` tool names against a listed ``requires.tools``, and every required name through
the injected resolver) and ``[model]`` (V7, only for ``origin="model"``). V6 (strict mode)
is not built.

A ``workflow`` document has rules of its own, read from the BODY
(``core.verify.executable_workflow``; there V5 is an error); its V2 runs in the workflows
adapter.

A ``pattern`` document takes the sequence over INSTANCES
(``core.verify.executable_pattern``): V2 checks the default instance and, when it has
variants, the one with every variant applied; V4 also refuses a ``{{name}}`` that is not a
declared variable and a free-text option in instruction text; V3 also resolves its handler
and hook names and holds the ``hitl`` capability and a ``call`` state that sets
``approval_required`` equal; V7 also refuses what binds code.

Interface contract:

``load_executable(data, *, variables=None, resolver=None, origin="operator", allow=None,
bases=None, base_unavailable=False) -> (envelope | None, FSMValidationResult)``.

- ``data``: anything; a non-document, a document nested too deep or one the models refuse is
  an invalid result, never an exception. The envelope is returned only when the result is
  valid.
- ``variables``: ``None`` checks the template as written (declared variables are noted, not
  required); a mapping, possibly empty, fills them first: a missing, undeclared or non-text
  value is a ``[variables]`` error, and V2 then checks the FILLED body.
- ``resolver``: ``Callable[[str, str], bool]`` called with ``(category, name)``, the
  category one of ``tools``, ``handlers``, ``callables``, ``executables`` (the run hooks of
  a pattern go under ``handlers``). ``None`` skips resolution and says so once, except that
  a pattern using a handler or hook name is then refused (fail closed). This module reads
  no registry.
- ``bases`` (``id -> PatternEnvelope | None``): where a PRESET (a pattern whose body
  ``extends`` another) finds its base. What is returned is the FLAT envelope
  (``core.definitions.executable_preset``), checked like any pattern. A preset with no
  ``bases``, an unknown base, a cycle or a chain over ``MAX_EXTENDS_DEPTH`` is one
  ``[schema]`` error.
- ``base_unavailable``: see ``load_executable``.
- ``origin``: ``"operator"`` (a file a person wrote: V7 never applies) or ``"model"``
  (model-written text: V7 applies).
- ``allow``: category to the names a model may require or use; ``None`` is empty, so every
  name is refused (fail closed).

V7, judged on the content, never on a claim of the document:

- Every ``requires`` tool, callable and executable is on ``allow``. Every llm tool and
  ``call`` target the BODY declares (as written and as filled) is on ``allow`` whatever
  ``requires`` says, and a call target is also in ``requires.executables``.
- ``requires.tools`` may not be ``"some"``, nor ``"none"`` beside declared tools;
  ``requires.handlers`` is empty (a handler binding comes from a template, never from a
  model); ``lifecycle`` is ``draft``.
- The body carries no persona, template syntax, non-empty ``roles`` table, state ``role``,
  state ``origin``, ``synthesize`` state, ``model`` or ``prompt_config`` on a
  classification entry or validation-rule ``pattern`` (a copy of what synthesis gate G5
  refuses, which this layer may not import).
- Its ``set``, ``clear`` and ``call`` keys name nothing reserved, internal-prefixed,
  secret-looking or handler-only, no ``set`` reads a computed or empty name and
  ``call.inputs`` is not the string form.
- A preset is judged AS WRITTEN: its base must be on ``allow["executables"]`` and it may not
  write ``requires.tools`` ``"none"`` (that would replace its base's claim).
- A pattern may carry no run ``hooks``, ``variants``, declared options,
  ``run.agent_type``, ``run.run_output_keys`` or ``run.context_seed``.

V7 is not gate G5: text length, unknown keys, priorities and the abort edge stay G5's.
Lifecycle, capabilities and contract are CLAIMS of the document, never authorization.

Model-authored text (names, keys, state ids) is capped and control-stripped before it
reaches a line (``fsm_llm.text.capped_line``): a line may be shown to a model by a repair
loop.

Imports no engine module, calls no model and executes nothing from the document. Lazy:
nothing imports it at module top (callers import it inside the function), so
``import fsm_llm`` and ``fsm-llm-validate`` on an FSM file never load it.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any, Literal

from fsm_llm.constants import (
    CONTEXT_KEY_AGENT_TRACE,
    RESERVED_CONTEXT_KEYS,
    RESERVED_PUBLIC_CONTEXT_KEYS,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions.executable import (
    PROBLEM_LINE_CHARS,
    ExecutableDocumentError,
    ExecutableEnvelope,
    PatternEnvelope,
    WorkflowEnvelope,
    parse_executable,
    scan_placeholders,
)
from fsm_llm.core.definitions.executable_instance import (
    substitute_variables,
    variable_problems,
)
from fsm_llm.core.definitions.executable_pattern import PatternBodyError
from fsm_llm.core.definitions.executable_preset import BaseLookup, resolve_extends
from fsm_llm.core.definitions.expand import template_syntax_found
from fsm_llm.core.definitions.legacy import read_older_definition
from fsm_llm.core.definitions.transition import (
    logic_has_unresolvable_reads,
    logic_model_reads,
)
from fsm_llm.core.state_kinds import raw_kinds
from fsm_llm.text import capped_line

from .executable_pattern import (
    build_instances,
    handler_names,
    hitl_problems,
    hole_text_problems,
    template_problems,
)
from .executable_pattern import model_problems as pattern_model_problems
from .executable_workflow import model_problems as workflow_model_problems
from .executable_workflow import workflow_findings
from .flow import analyze_data_flow, analyze_liveness
from .result import FSMValidationResult
from .validator import FSMValidator

__all__ = ["load_executable"]

#: ``(category, name) -> resolves?`` with the category ``tools``, ``handlers``, ``callables`` or
#: ``executables``.
Resolver = Callable[[str, str], bool]

_TAGS = ("schema", "body", "variables", "inputs", "contract", "names", "model")
_CATEGORIES = ("tools", "handlers", "callables", "executables")
_NAME_CHARS = 60  # one model-authored name inside a message


def _placeholder(name: str) -> str:
    return "{{" + name + "}}"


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


def _tool_names(fsm: Mapping[str, Any]) -> set[str]:
    """The tool names the RAW states declare (so a body that does not load is still read)."""
    return {
        n for n in _declared_entries(fsm, "raw_declared_tools") if isinstance(n, str)
    }


def _role_tool_names(fsm: Mapping[str, Any]) -> set[str]:
    """The tool names the RAW ``roles`` table lists (``Role.tools``), read from the dict so a
    body that does not load is still judged: a role that holds a tool needs it in
    ``requires.tools`` as an llm state does.
    """
    roles = fsm.get("roles")
    names: set[str] = set()
    for role in roles.values() if isinstance(roles, dict) else ():
        tools = role.get("tools") if isinstance(role, dict) else None
        if isinstance(tools, list):
            names.update(n for n in tools if isinstance(n, str))
    return names


def _items(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


# The settings a model-written body may not carry. A COPY of what synthesis gate G5 refuses
# (``synthesis/policy.py``: ``persona-set``, ``roles-set``, ``role-set``, ``model-setting`` with
# ``_MODEL_SETTING_KEYS``, ``regex-pattern``, ``nested-synthesize``, ``origin-set`` and ``template-set``): ``core.verify`` may not
# import ``synthesis``. Key presence decides, as in G5; a message names the key and never its
# value (D-053).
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
    # may not write one (plan 791517ca D-004)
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
    # as G5 `template-set` (plan 984b4c50 D-007): a model never writes a template; `$hole` of a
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
        # a preset replaces its base's tool claim (D-033): a model may name allow-listed tools, but
        # may not rewrite the claim to "no tools" over a base that runs them (D-035)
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


def load_executable(
    data: object,
    *,
    variables: Mapping[str, str] | None = None,
    resolver: Resolver | None = None,
    origin: str = "operator",
    allow: Mapping[str, Collection[str]] | None = None,
    bases: BaseLookup | None = None,
    base_unavailable: bool = False,
) -> tuple[ExecutableEnvelope | None, FSMValidationResult]:
    """Load *data* as an executable and report every failure at once (see the module text).

    *base_unavailable* (operator origin only) says the caller has no registry to load a
    preset's base from (``fsm-llm-validate``): the preset gets one INFO line and is checked no
    further, where without ``bases=`` it is an error.
    """
    if origin not in ("operator", "model"):
        raise ValueError(f"origin must be 'operator' or 'model', not {origin!r}")
    if base_unavailable and origin != "operator":
        raise ValueError("base_unavailable is for the operator origin only")
    doc_id = data.get("id") if isinstance(data, Mapping) else None
    result = FSMValidationResult(capped_line(doc_id, 80) or "Unnamed executable")
    notes: dict[str, list[tuple[str, str]]] = {tag: [] for tag in _TAGS}

    def note(tag: str, severity: str, text: str) -> None:
        notes[tag].append(
            (severity, f"[{tag}] {capped_line(text, PROBLEM_LINE_CHARS)}")
        )

    def finish(
        envelope: ExecutableEnvelope | None,
    ) -> tuple[ExecutableEnvelope | None, FSMValidationResult]:
        for tag in _TAGS:
            for severity, text in notes[tag]:
                getattr(result, f"add_{severity}")(text)
        return (envelope if result.is_valid else None), result

    # V1
    try:
        envelope = parse_executable(data)
    except ExecutableDocumentError as error:
        for line in error.problems:
            note("schema", "error", line)
        return finish(None)
    if isinstance(envelope, WorkflowEnvelope):
        # a workflow has no `body.fsm`: its own rules, read from the steps (D-006)
        for tag, severity, text in workflow_findings(envelope, resolver):
            note(tag, severity, text)
        for line in (
            workflow_model_problems(envelope, allow) if origin == "model" else ()
        ):
            note("model", "error", line)
        return finish(envelope)

    written = envelope
    if isinstance(envelope, PatternEnvelope) and envelope.body.extends is not None:
        try:  # a preset (D-033): everything below sees the flat envelope
            if bases is None and base_unavailable:
                note(
                    "schema",
                    "info",
                    f"the base {envelope.body.extends!r} of this preset is not loaded here: "
                    "checked, the envelope (schema, contract, input templates, requires); "
                    "NOT checked, the body, placeholders, names and data flow, which come "
                    "from the base; fsm-llm-run --list --library DIR loads the base and "
                    "judges the whole",
                )
                return finish(written)
            if bases is None:
                raise PatternBodyError(
                    "a preset needs bases=: its base cannot be found"
                )
            envelope = parse_executable(resolve_extends(envelope, bases))
        except (PatternBodyError, ExecutableDocumentError) as error:
            for line in getattr(error, "problems", None) or (str(error),):
                note("schema", "error", line)
            return finish(None)
    pattern = envelope if isinstance(envelope, PatternEnvelope) else None

    # V4, the values: fill the declared variables before the body is checked
    declared = set(envelope.variables)
    template: dict[str, Any] | None = envelope.body.fsm
    fsm = template
    buildable = True
    if variables is None:
        if declared:
            note(
                "variables",
                "info",
                f"variables {sorted(declared)} are not filled: the body is checked as written",
            )
    else:
        problems = variable_problems(envelope, variables)
        for line in problems:
            note("variables", "error", line)
        buildable = not problems
        if buildable and pattern is None:
            fsm = substitute_variables(template, variables)

    # V2: an FSM body as written or filled; for a pattern its DEFAULT instance and its instance
    # with every variant applied once (D-012)
    instances: list[dict[str, Any]] = [fsm] if pattern is None and fsm else []
    if pattern is not None and buildable:
        built = build_instances(pattern, variables)
        for line in built.problems:
            note("body", "error", line)
        instances = built.bodies()
    definition = None
    default_errors: set[str] = set()
    for index, instance in enumerate(instances):
        validator = FSMValidator(instance)
        try:
            body = validator.validate()
        except (
            Exception
        ) as error:  # a validator never raises on a mapping; a belt, not a path
            note(
                "body",
                "error",
                f"the body could not be validated ({type(error).__name__})",
            )
            continue
        if index == 0:
            default_errors = set(body.errors)
            for severity, items in (
                ("error", body.errors),
                ("warning", body.warnings),
                ("info", body.info),
            ):
                for text in items:
                    note("body", severity, text)
            definition = validator._definition
        else:  # the every-variant instance says only what the default instance did not
            for text in dict.fromkeys(body.errors):
                if text not in default_errors:
                    note("body", "error", f"with every variant applied: {text}")
    read = [template, *instances] if pattern is not None else [fsm]

    # V4, the text: no caller input renders into instruction or persona text
    leaves, keys = scan_placeholders(
        template if pattern is None else [template, pattern.body.variants]
    )
    contract = envelope.contract
    arguments = (
        set(contract.inputs)
        | scan_placeholders(list(contract.input_templates.values()))[0]
    )
    for name in sorted(leaves & arguments):
        note(
            "inputs",
            "error",
            f"the body uses {_placeholder(name)}, a caller input: no caller input "
            "renders into instruction or persona text",
        )
    for name in sorted(leaves - declared - arguments):
        if pattern is None:
            note(
                "variables",
                "warning",
                f"{_placeholder(name)} is not a declared variable",
            )
        else:  # the declared variables are the one text channel of a template (D-012)
            note(
                "variables",
                "error",
                f"{_placeholder(name)} is not a declared variable: only a declared "
                "variable may put text into a template",
            )
    for name in sorted(keys & declared):
        note(
            "variables",
            "warning",
            f"{_placeholder(name)} sits in a key and is left alone (text values only)",
        )
    if pattern is not None:
        for line in hole_text_problems(pattern.body):
            note("inputs", "error", line)
        for line in template_problems(pattern.body):
            note("body", "error", line)

    # V5: warnings only
    if definition is not None:
        findings = (
            *analyze_data_flow(
                definition, inputs=contract.inputs, return_keys=contract.outputs
            ),
            *analyze_liveness(definition, inputs=contract.inputs),
        )
        for f in findings:
            note(
                "contract",
                "warning",
                f"{f.analysis} {f.code} at state {f.state!r}: {f.message}",
            )

    # V3
    tools = envelope.requires.tools
    declared_tools = {name for body_ in read if body_ for name in _tool_names(body_)}
    if isinstance(tools, list) and (absent := sorted(declared_tools - set(tools))):
        shown = ", ".join(_shown(n) for n in absent)
        note("names", "error", f"llm tools {shown} are not in requires.tools")
    # a role lists the tools a run under it may use: every origin, as an llm tool
    role_tools = {name for body_ in read if body_ for name in _role_tool_names(body_)}
    if isinstance(tools, list) and (absent := sorted(role_tools - set(tools))):
        shown = ", ".join(_shown(n) for n in absent)
        note("names", "error", f"role tools {shown} are not in requires.tools")
    names: dict[str, Any] = {c: getattr(envelope.requires, c) for c in _CATEGORIES}
    if pattern is not None:
        names["handlers"] = handler_names(pattern)
        for line in hitl_problems(pattern, read):
            note("names", "error", line)
    if resolver is None:
        note("names", "info", "names are not resolved: no resolver was given")
        unresolved = names["handlers"] if pattern is not None else []
        if unresolved:
            # fail closed (D-012): until a namespace is given no name of a template resolves,
            # so a pattern that binds one does not load
            more = f" and {len(unresolved) - 1} more" if len(unresolved) > 1 else ""
            note(
                "names",
                "error",
                f"the pattern uses {_shown(unresolved[0])}{more} and no resolver was "
                "given: a name that cannot be resolved is refused",
            )
    else:
        for category in _CATEGORIES:
            for name in names[category] if isinstance(names[category], list) else ():
                if not resolver(category, name):
                    note(
                        "names",
                        "error",
                        f"{category} name {_shown(name)} does not resolve",
                    )

    # V7
    if origin == "model":
        bodies = [b for b in ([template, fsm] if pattern is None else read) if b]
        if (
            written is not envelope
        ):  # a preset: judged as written, its base is allow-listed
            bodies = []
        for line in dict.fromkeys(
            [
                *_model_problems(written, allow, bodies),
                *pattern_model_problems(written),
            ]
        ):
            note("model", "error", line)
    return finish(envelope)
