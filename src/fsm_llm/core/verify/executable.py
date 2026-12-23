"""``load_executable``: the load sequence V1 to V5 and V7 of an executable document.

One call reports EVERY failure it can find, each line tagged by its step:
``[schema]`` (V1; a failure ends the call), ``[body]`` (V2, ``FSMValidator`` over
the FSM body), ``[names]`` (V3, tool names against ``requires.tools`` and the
resolver), ``[variables]`` and ``[inputs]`` (V4, no caller input renders into
instruction text), ``[contract]`` (V5, the flow analyses, as warnings) and
``[model]`` (V7, only for ``origin="model"``; the rules are in
``executable_model``). A ``pattern`` takes the sequence over INSTANCES.

Lifecycle, capabilities and contract are CLAIMS, never authorization. A line may
be shown to a model, so model-authored text is capped and control-stripped first.
The module reads no registry, calls no model and is imported lazily.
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
    """The tool names the RAW ``roles`` table lists (a body that does not load is still read)."""
    roles = fsm.get("roles")
    names: set[str] = set()
    for role in roles.values() if isinstance(roles, dict) else ():
        tools = role.get("tools") if isinstance(role, dict) else None
        if isinstance(tools, list):
            names.update(n for n in tools if isinstance(n, str))
    return names


class _Verdict:
    """The lines of one load: a step files a line under its tag and ``finish`` writes
    them in tag order, so the order of the steps is not the order of the report."""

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
    # A 1.x document is refused here in one line naming the command; never convert it where a document is run (no second reader of 1.x).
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
    try:  # a preset: every later step sees the flat envelope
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
    """V2: ``FSMValidator`` over each instance of the body.

    Returns the definition the first one loaded as, or ``None``.
    """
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
        else:  # the declared variables are the one text channel of a template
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

    Warnings, so a built-in is never refused by one. The exception is
    ``undeclared-input`` in a plain FSM document a model wrote (*model_document*; a
    pattern template reads keys its host supplies): that read fails every run, so
    the document is refused.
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
    """``load_executable`` plus the definition V2 loaded from ``envelope.body.fsm``.

    The definition is ``None`` when V2 loaded something else (a pattern instance, a
    filled or expanded body) or nothing.
    """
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
    # with every variant applied once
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
    """Load *data* as an executable document and report every failure at once.

    Returns ``(envelope, result)``; the envelope only when the result is valid. Any
    *data* is accepted: a bad document is an invalid result, never an exception.
    A bad ``origin`` is a ``ValueError``.

    - ``variables``: ``None`` checks the template as written; a mapping fills the
      declared variables first and V2 then checks the FILLED body.
    - ``resolver``: called with ``(category, name)``, the category one of
      ``tools``, ``callables``, ``executables``; ``None`` skips resolution.
    - ``origin``: ``"operator"`` (V7 never applies) or ``"model"`` (V7 applies).
    - ``allow``: category to the names a model may require or use; ``None`` is
      empty, so every name is refused.
    - ``bases``: where a preset finds its base, by id; the FLAT envelope is
      returned. A preset with no usable base is one ``[schema]`` error.
    - ``base_unavailable`` (operator origin only): the caller has no registry, so
      a preset gets one INFO line and is checked no further.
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
