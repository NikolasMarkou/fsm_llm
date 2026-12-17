"""``load_executable``: the load sequence V1 to V5 and V7 of an executable document.

One call reports EVERY failure it can find, each line tagged by its step: ``[schema]`` (V1,
``parse_executable``; a failure ends the call; a 1.x document is one line naming the command
that converts it), ``[body]`` (V2, ``FSMValidator`` over the FSM body, errors, warnings and
info copied), ``[variables]`` and ``[inputs]`` (V4: no caller
input renders into instruction or persona text), ``[contract]`` (V5, the data-flow and
liveness analyses against the declared contract; WARNINGS for an FSM body, so a
built-in is never refused by such a finding, except ``undeclared-input`` of an FSM document
(no pattern) of origin ``model``, an error), ``[names]`` (V3: the llm tool names and the
``roles`` tool names against a listed ``requires.tools``, and every required name through
the injected resolver) and ``[model]`` (V7, only for ``origin="model"``). V6 (strict mode)
is not built.

A ``pattern`` document takes the sequence over INSTANCES
(``core.verify.executable_pattern``): V2 checks the default instance and, when it has
variants, the one with every variant applied; V4 also refuses a ``{{name}}`` that is not a
declared variable and a free-text option in instruction text; V3 also holds the ``hitl``
capability and a ``call`` state that sets ``approval_required`` equal; V7 also refuses what
binds code. Which documents are patterns is ``executable.adapter_label``.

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
  category one of ``tools``, ``callables``, ``executables``. ``None`` skips resolution. This
  module reads no registry.
- ``bases`` (``id -> ExecutableEnvelope | None``): where a PRESET (a pattern whose body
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
  ``lifecycle`` is ``draft``.
- The body carries no persona, template syntax, non-empty ``roles`` table, state ``role``,
  state ``origin``, ``synthesize`` state, ``model`` or ``prompt_config`` on a
  classification entry or validation-rule ``pattern`` (the predicates are shared with
  synthesis gate G5, ``executable_model``).
- Its ``set``, ``clear`` and ``call`` keys name nothing reserved, internal-prefixed,
  secret-looking or handler-only, no ``set`` reads a computed or empty name and
  ``call.inputs`` is not the string form.
- A preset is judged AS WRITTEN: its base must be on ``allow["executables"]`` and it may not
  write ``requires.tools`` ``"none"`` (that would replace its base's claim).
- A graph body may carry no ``variants``, declared options or ``agent.context_seed``.

V7 is not gate G5: text length, unknown keys and priorities stay G5's.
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

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.executable import (
    ENVELOPE_1X_REFUSAL,
    PROBLEM_LINE_CHARS,
    ExecutableDocumentError,
    ExecutableEnvelope,
    adapter_label,
    is_envelope_1x,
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
from fsm_llm.text import shown as _shown

from .executable_model import _declared_entries, _model_problems
from .executable_pattern import (
    build_instances,
    hitl_problems,
    hole_text_problems,
    template_problems,
)
from .executable_pattern import model_problems as pattern_model_problems
from .flow import analyze_data_flow, analyze_liveness
from .result import FSMValidationResult
from .validator import FSMValidator

__all__ = ["load_executable"]

#: ``(category, name) -> resolves?`` with the category ``tools``, ``callables`` or ``executables``.
Resolver = Callable[[str, str], bool]

_TAGS = ("schema", "body", "variables", "inputs", "contract", "names", "model")
_CATEGORIES = ("tools", "callables", "executables")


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


class _Verdict:
    """The lines of one load. A step files a line under its tag as it finds it and ``finish``
    writes them in tag order, so the order of the steps is not the order of the report."""

    def __init__(self, name: str) -> None:
        self.result = FSMValidationResult(name)
        self._notes: dict[str, list[tuple[str, str]]] = {tag: [] for tag in _TAGS}

    def note(self, tag: str, severity: str, text: str) -> None:
        self._notes[tag].append((severity, capped_line(text, PROBLEM_LINE_CHARS)))

    def finish(
        self, envelope: ExecutableEnvelope | None
    ) -> tuple[ExecutableEnvelope | None, FSMValidationResult]:
        for tag in _TAGS:
            for severity, text in self._notes[tag]:
                line = f"[{tag}] {text}"
                if severity == "info":
                    self.result.add_info(line)
                else:
                    self.result._add(severity, line, code=tag, message=text)  # type: ignore[arg-type]
        return (envelope if self.result.is_valid else None), self.result


def _read_document(
    verdict: _Verdict, data: object, bases: BaseLookup | None, base_unavailable: bool
) -> tuple[ExecutableEnvelope | None, ExecutableEnvelope | None]:
    """V1: ``(the envelope as written, the flat envelope the other steps judge)``.

    A flat envelope of ``None`` ends the load: with the written one for a preset whose base
    cannot be loaded here, with ``(None, None)`` for a document that was refused.
    """
    # DECISION plan-2026-12-12T001207-8c77cf9e/D-015
    # A 1.x document is refused here, in one line that names the command. Do NOT convert it
    # here or anywhere a document is run (no second reader of 1.x): the converter rewrites a
    # file the user asked to have rewritten, behind `fsm-llm-validate --upgrade` only.
    if is_envelope_1x(data):
        verdict.note("schema", "error", ENVELOPE_1X_REFUSAL)
        return None, None
    try:
        written = parse_executable(data)
    except ExecutableDocumentError as error:
        for line in error.problems:
            verdict.note("schema", "error", line)
        return None, None
    base = written.body.extends
    if base is None:
        return written, written
    try:  # a preset (D-033): every later step sees the flat envelope
        if bases is None and base_unavailable:
            verdict.note(
                "schema",
                "info",
                f"the base {base!r} of this preset is not loaded here: "
                "checked, the envelope (schema, contract, input templates, requires); "
                "NOT checked, the body, placeholders, names and data flow, which come "
                "from the base; fsm-llm-run --list --library DIR loads the base and "
                "judges the whole",
            )
            return written, None
        if bases is None:
            raise PatternBodyError("a preset needs bases=: its base cannot be found")
        return written, parse_executable(resolve_extends(written, bases))
    except (PatternBodyError, ExecutableDocumentError) as error:
        for line in getattr(error, "problems", None) or (str(error),):
            verdict.note("schema", "error", line)
        return None, None


def _fill_variables(
    verdict: _Verdict,
    envelope: ExecutableEnvelope,
    pattern: ExecutableEnvelope | None,
    variables: Mapping[str, str] | None,
) -> tuple[dict[str, Any] | None, bool]:
    """V4, the values: ``(the FSM body, filled for a plain document, whether it can be built)``."""
    template = envelope.body.fsm
    if variables is None:
        if envelope.variables:
            verdict.note(
                "variables",
                "info",
                f"variables {sorted(set(envelope.variables))} are not filled: "
                "the body is checked as written",
            )
        return template, True
    problems = variable_problems(envelope, variables)
    for line in problems:
        verdict.note("variables", "error", line)
    if not problems and pattern is None:
        return substitute_variables(template, variables), True
    return template, not problems


def _check_bodies(
    verdict: _Verdict, instances: list[dict[str, Any]]
) -> FSMDefinition | None:
    """V2: ``FSMValidator`` over each instance of the body. Returns the definition the first
    one loaded as, ``None`` when there is none."""
    definition = None
    default_errors: set[str] = set()
    for index, instance in enumerate(instances):
        validator = FSMValidator(instance)
        try:
            body = validator.validate()
        except (
            Exception
        ) as error:  # a validator never raises on a mapping; a belt, not a path
            verdict.note(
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
                    verdict.note("body", severity, text)
            definition = validator._definition
        else:  # the every-variant instance says only what the default instance did not
            for text in dict.fromkeys(body.errors):
                if text not in default_errors:
                    verdict.note("body", "error", f"with every variant applied: {text}")
    return definition


def _check_text(
    verdict: _Verdict, envelope: ExecutableEnvelope, pattern: ExecutableEnvelope | None
) -> None:
    """V4, the text: no caller input renders into instruction or persona text."""
    template = envelope.body.fsm
    declared = set(envelope.variables)
    leaves, keys = scan_placeholders(
        template if pattern is None else [template, pattern.body.variants]
    )
    contract = envelope.contract
    arguments = (
        set(contract.inputs)
        | scan_placeholders(list(contract.input_templates.values()))[0]
    )
    for name in sorted(leaves & arguments):
        verdict.note(
            "inputs",
            "error",
            f"the body uses {_placeholder(name)}, a caller input: no caller input "
            "renders into instruction or persona text",
        )
    for name in sorted(leaves - declared - arguments):
        if pattern is None:
            verdict.note(
                "variables",
                "warning",
                f"{_placeholder(name)} is not a declared variable",
            )
        else:  # the declared variables are the one text channel of a template (D-012)
            verdict.note(
                "variables",
                "error",
                f"{_placeholder(name)} is not a declared variable: only a declared "
                "variable may put text into a template",
            )
    for name in sorted(keys & declared):
        verdict.note(
            "variables",
            "warning",
            f"{_placeholder(name)} sits in a key and is left alone (text values only)",
        )
    if pattern is not None:
        for line in hole_text_problems(pattern.body):
            verdict.note("inputs", "error", line)
        for line in template_problems(pattern.body):
            verdict.note("body", "error", line)


def _check_contract(
    verdict: _Verdict,
    envelope: ExecutableEnvelope,
    definition: FSMDefinition,
    model_document: bool,
) -> None:
    """V5: the data-flow and liveness findings against the declared contract.

    Warnings, except a read of a key nothing writes in a plain FSM document a model wrote
    (*model_document*; a pattern template reads keys its host supplies): that call fails every
    run, so the document is refused (the rule the workflow V5 had).
    """
    contract = envelope.contract
    findings = (
        *analyze_data_flow(
            definition, inputs=contract.inputs, return_keys=contract.outputs
        ),
        *analyze_liveness(definition, inputs=contract.inputs),
    )
    # a state that declares a failed or aborted result returns nothing to the caller
    unsuccessful = {
        sid
        for sid, state in definition.states.items()
        if state.result is not None and state.result.status is not Status.OK
    }
    for f in findings:
        if f.code.startswith("return-key-") and f.state in unsuccessful:
            continue
        refused = model_document and f.code == "undeclared-input"
        verdict.note(
            "contract",
            "error" if refused else "warning",
            f"{f.analysis} {f.code} at state {f.state!r}: {f.message}",
        )


def _check_names(
    verdict: _Verdict,
    envelope: ExecutableEnvelope,
    pattern: ExecutableEnvelope | None,
    read: list[dict[str, Any] | None],
    resolver: Resolver | None,
) -> None:
    """V3: the declared tool names against ``requires.tools``, the ``hitl`` claim of a pattern
    and every required name through *resolver*."""
    tools = envelope.requires.tools
    # a role lists the tools a run under it may use: every origin, as an llm tool
    for label, names_of in (("llm", _tool_names), ("role", _role_tool_names)):
        declared = {name for body in read if body for name in names_of(body)}
        if isinstance(tools, list) and (absent := sorted(declared - set(tools))):
            shown = ", ".join(_shown(n) for n in absent)
            verdict.note(
                "names", "error", f"{label} tools {shown} are not in requires.tools"
            )
    if pattern is not None:
        for line in hitl_problems(pattern, read):
            verdict.note("names", "error", line)
    if resolver is None:
        return
    for category in _CATEGORIES:
        names = getattr(envelope.requires, category)
        for name in names if isinstance(names, list) else ():
            if not resolver(category, name):
                verdict.note(
                    "names", "error", f"{category} name {_shown(name)} does not resolve"
                )


def _check_model(
    verdict: _Verdict,
    written: ExecutableEnvelope,
    allow: Mapping[str, Collection[str]] | None,
    bodies: list[dict[str, Any] | None],
) -> None:
    """V7: what a model-origin document may not claim, require, declare or set."""
    for line in dict.fromkeys(
        [
            *_model_problems(written, allow, [b for b in bodies if b]),
            *pattern_model_problems(written),
        ]
    ):
        verdict.note("model", "error", line)


def _load_executable(
    data: object,
    *,
    variables: Mapping[str, str] | None = None,
    resolver: Resolver | None = None,
    origin: str = "operator",
    allow: Mapping[str, Collection[str]] | None = None,
    bases: BaseLookup | None = None,
    base_unavailable: bool = False,
) -> tuple[ExecutableEnvelope | None, FSMValidationResult, FSMDefinition | None]:
    """``load_executable`` plus the definition V2 loaded from ``envelope.body.fsm``, for a
    caller that judges the body further: ``None`` when V2 loaded something else (a pattern
    instance, a filled or expanded body) or nothing."""
    if origin not in ("operator", "model"):
        raise ValueError(f"origin must be 'operator' or 'model', not {origin!r}")
    if base_unavailable and origin != "operator":
        raise ValueError("base_unavailable is for the operator origin only")
    doc_id = data.get("id") if isinstance(data, Mapping) else None
    verdict = _Verdict(capped_line(doc_id, 80) or "Unnamed executable")
    written, envelope = _read_document(verdict, data, bases, base_unavailable)
    if written is None or envelope is None:
        return (*verdict.finish(written), None)
    pattern = envelope if adapter_label(envelope) == "pattern" else None
    template = envelope.body.fsm
    fsm, buildable = _fill_variables(verdict, envelope, pattern, variables)

    # an FSM body as written or filled; for a pattern its DEFAULT instance and its instance
    # with every variant applied once (D-012)
    instances: list[dict[str, Any]] = [fsm] if pattern is None and fsm else []
    if pattern is not None and buildable:
        built = build_instances(pattern, variables)
        for line in built.problems:
            verdict.note("body", "error", line)
        instances = built.bodies()
    definition = _check_bodies(verdict, instances)
    read = [template, *instances] if pattern is not None else [fsm]

    _check_text(verdict, envelope, pattern)
    if definition is not None:
        _check_contract(
            verdict, envelope, definition, origin == "model" and pattern is None
        )
    _check_names(verdict, envelope, pattern, read, resolver)
    if origin == "model":
        bodies = [template, fsm] if pattern is None else read
        # a preset is judged as written, and its base is allow-listed
        _check_model(verdict, written, allow, [] if written is not envelope else bodies)
    as_written = pattern is None and fsm is template and "template" not in (fsm or {})
    return (*verdict.finish(envelope), definition if as_written else None)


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
    envelope, result, _definition = _load_executable(
        data,
        variables=variables,
        resolver=resolver,
        origin=origin,
        allow=allow,
        bases=bases,
        base_unavailable=base_unavailable,
    )
    return envelope, result
