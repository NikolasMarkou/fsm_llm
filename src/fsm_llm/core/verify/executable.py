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

from collections.abc import Callable, Collection, Mapping
from typing import Any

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
from fsm_llm.text import capped_line

from .executable_model import _declared_entries, _model_problems, _shown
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


def _placeholder(name: str) -> str:
    return "{{" + name + "}}"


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
