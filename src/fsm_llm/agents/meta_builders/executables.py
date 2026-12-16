"""The workflow and agent profiles of the meta-builder: executable documents.

A model writes a COMPACT spec and code compiles the document: a workflow is a graph of ``call``
states that each run one executable of an allow-list and read the input or an earlier step
(``core.definitions.call_chain``); an agent is a preset over
an allowed base pattern with a task template and option defaults. The id, the lifecycle, the
keys, the closing step and every requirement are code's, never the model's. The verdict is
``core.verify.check.check_executable`` (V1 to V7 and the data-flow rule) at origin ``model``.

Interface contract:

- ``Target(id, takes, description)``: one executable a build may name. ``takes`` is the one input
  name of a workflow target and the options (``name=default``) of an agent base that a caller may
  set.
- ``workflow_targets(registry, only=())`` and ``agent_bases(registry, only=())`` return tuples of
  ``Target`` from an ``ExecutableRegistry``: executables that need no callables, take one text
  input (a base: ``task``, and every variable its file declares is one a standalone
  ``Agent`` fills, ``DERIVED_VARIABLES``) and are neither conversational nor on the deny
  list; a workflow target is also one a ``call`` state can push (``resolve_target``) with no
  tool of its own and an answer to return. A non-empty ``only`` keeps those ids and raises ``ValueError`` for one that does not
  qualify.
- ``bases_lookup(registry)``: the ``bases=`` argument of ``load_executable`` (file patterns).
- ``compile_workflow(name, description, steps, takes)`` and ``compile_agent(name, description,
  extends, task_template, options)`` return the document dict and never raise for any strings. A
  step is ``{id, run, reads}``, ``reads`` listing ``input`` and/or earlier step ids: one source
  is read as it stands, two or more are joined into one text of labelled parts. The answer of
  step ``s`` is the context key ``answer_key(s)`` and the last one is the document's output. An
  agent's task template is the model's text followed by ``AGENT_CLOSING``.
- ``check_document(doc, ids, lookup=None)``: a ``CheckReport`` with ``ids`` as the allowed
  executables.
- ``Draft(document, errors, progress, summary, review)``: one assembled build, the record the
  judge, the review text and ``meta_design.decompile`` read for EVERY artifact type (the FSM
  assembly fills the same record from ``FSMArtifactBuilder``). ``errors`` are what keeps the
  document from loading (empty: it loads), ``progress`` the ``BuildProgress`` (missing fields
  and warnings), ``summary`` the monitor's text and ``review`` the text shown on review (one
  text for a workflow and an agent).
- ``assemble_workflow(name, description, steps, targets)`` and ``assemble_agent(name,
  description, extends, task_template, options, bases, lookup)``: the typed reply of the model
  to ``(errors, Draft)``: ``errors`` name each item refused (a step or option, each named,
  none dropped silently); the rest of the reply still assembles. They never raise for any
  strings.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from fsm_llm.agents.definitions import BuildProgress
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.agents.pattern_inputs import DERIVED_OPTIONS, DERIVED_VARIABLES
from fsm_llm.core.definitions.call_chain import DONE, FAILED, ChainStep, call_chain
from fsm_llm.core.definitions.schema import SCHEMA_VERSION_DEFAULT
from fsm_llm.core.fsm_library import LibraryError, safe_name
from fsm_llm.core.verify.check import CheckReport, check_executable
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.text import safe_text

# The workflow's own input (the one contract input of every built workflow) and the placeholder of
# an agent's task template.
INPUT_KEY = "text"
REQUEST_LABEL = "Original request"
REQUEST_PLACEHOLDER = "request"
# The sentence code puts after the model's task text (D-042). The Plan-and-Execute pattern ends in a
# reply that "integrates the results of the steps", so on a 9b a plan came back as a report that the
# steps were carried out in 4 of 5 runs; with this sentence 0 of 5. The input template cap of the
# schema (``Contract.input_templates``) is 2000 characters: a text that would overflow is left alone.
AGENT_CLOSING = "Reply with the finished result itself, not with a report that steps were carried out."
MAX_TEMPLATE_CHARS = 2000
# A model never gets these as a step target or a base: each needs host code (a worker factory, a
# builder's own conversation).
_DENIED = frozenset({"orchestrator", "meta_builder"})
# A workflow step may run these, an agent preset may not extend them: `adapt` runs its subtasks,
# `self_consistency` its samples and its vote and `parallel_react` the record of its batch through
# private tools bound by code (and `parallel_react` takes the agent's own tools), and a model-built
# preset must not rest on that (the parents of all three were code-backed and no base either; plan
# e2f26d0e D-021, D-041, D-042).
_NOT_BASES = frozenset({"adapt", "self_consistency", "parallel_react"})
DESCRIPTION_CHARS = 120


class Target(NamedTuple):
    """One executable a build may name (see the module contract)."""

    id: str
    takes: str
    description: str


def default_registry() -> ExecutableRegistry:
    """A registry of the built-in patterns, presets and strategies (the sources of the packages)."""
    registry = ExecutableRegistry()
    registry.load_sources()
    return registry


def _qualifies(executable: Any, takes: str) -> bool:
    return (
        executable.id not in _DENIED
        and list(executable.contract.inputs) == [takes]
        and not executable.requires.callables
        and not any(c.value == "conversational" for c in executable.capabilities)
    )


def _describe(executable: Any) -> str:
    text = getattr(getattr(executable, "envelope", None), "description", "") or ""
    return safe_text(text, DESCRIPTION_CHARS)


def _only(found: list[Target], only: Iterable[str], noun: str) -> tuple[Target, ...]:
    wanted = list(dict.fromkeys(only))
    if not wanted:
        return tuple(found)
    known = {t.id: t for t in found}
    if missing := [i for i in wanted if i not in known]:
        raise ValueError(
            f"{', '.join(map(repr, missing))} is not {noun} (one that needs no callables "
            f"and takes one text input); available: {', '.join(sorted(known)) or 'none'}"
        )
    return tuple(known[i] for i in wanted)


def workflow_targets(
    registry: ExecutableRegistry, only: Iterable[str] = ()
) -> tuple[Target, ...]:
    """The executables a workflow step may run, with their one input name; see the module contract."""
    found = []
    for e in registry.list():
        if len(e.contract.inputs) != 1 or not _qualifies(e, e.contract.inputs[0]):
            continue
        # a `call` from a built graph binds no tool: a target that needs its own never ends ok
        if e.requires.tools not in ("none", []):
            continue
        resolved = registry.resolve_target(e.id)
        # a `call` state returns the target's `answer`: a frame with no answer to give never ends ok
        if resolved is not None and (resolved.program or resolved.answer_key):
            found.append(Target(e.id, e.contract.inputs[0], _describe(e)))
    return _only(found, only, "an executable a workflow step may run")


def agent_bases(
    registry: ExecutableRegistry, only: Iterable[str] = ()
) -> tuple[Target, ...]:
    """The pattern files an agent preset may extend, with their option defaults; see the contract."""
    found = []
    for e in registry.list(kind="pattern"):
        envelope = getattr(e, "envelope", None)
        # DECISION plan-2026-11-28T175224-276ef57a/D-040
        # A preset runs as a standalone `Agent`, which fills only DERIVED_VARIABLES: a base
        # that declares any other variable (`debate`: six texts only a `debate` agent fills) built
        # valid, saved, loaded and then raised `InstantiationError` on every run (9b, 3 of 3).
        # Do NOT offer a base on the strength of V1 to V7 alone (they cannot see it) and do NOT
        # fill the variables here (the agents engine is not this plan's to change).
        if (
            envelope is not None
            and e.id not in _NOT_BASES
            and set(envelope.variables) <= DERIVED_VARIABLES
            and _qualifies(e, "task")
        ):
            options = getattr(envelope.body, "options", None) or {}
            found.append(
                Target(
                    e.id,
                    # the options the AGENT fills (`tools`, `context_keys`, ...) are no caller's to set (D7 of plan 791517ca)
                    ", ".join(
                        f"{k}={v}"
                        for k, v in sorted(options.items())
                        if k not in DERIVED_OPTIONS
                    ),
                    _describe(e),
                )
            )
    return _only(found, only, "a pattern an agent may extend")


def bases_lookup(registry: ExecutableRegistry) -> Callable[[str], Any]:
    """``bases=`` of ``load_executable``: a pattern id to its envelope, ``None`` for any other id."""
    return {
        e.id: getattr(e, "envelope", None) for e in registry.list(kind="pattern")
    }.get


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:64] or "executable"


def _header(name: str, description: str) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": _slug(name),
        "name": name[:128] or "Unnamed",
        "description": description,
    }


def answer_key(step_id: str) -> str:
    """The context key that holds the answer of the step ``step_id``."""
    return f"executable_{step_id}_answer"


def _source(reads: Sequence[str]) -> str | list[tuple[str, str]]:
    """What the one input of a step reads: a key, or the ``(label, key)`` parts joined into one
    text, one per source in ``reads`` (``input`` or an earlier step id), in the order listed."""
    parts = [
        (REQUEST_LABEL, INPUT_KEY)
        if source == "input"
        else (f"Result of step {safe_text(source, 40)}", answer_key(source))
        for source in reads
    ]
    return parts[0][1] if len(parts) == 1 else parts


def compile_workflow(
    name: str,
    description: str,
    steps: Sequence[Mapping[str, Any]],
    takes: Mapping[str, str],
) -> dict[str, Any]:
    """The workflow document of ``steps`` (``{id, run, reads}``, in order); see the module contract.

    ``reads`` lists the sources of a step, ``input`` and/or ids of earlier steps (a string is one
    source); the keys they name are the ones code writes (``answer_key``), so no step reads a key
    nobody writes.
    """
    # DECISION plan-2026-11-28T175224-276ef57a/D-039
    # Code, not the model, writes every key, id and requirement of the document: a 9b named the
    # key after the TARGET in 3 of 3 whole-document builds (valid, loaded, failed at run time).
    # Do NOT let the model write `inputs`, `contract` or `requires` (the compact spec is the
    # whole point), do NOT take the document id from the model (the library name is the id),
    # and do NOT drop a step the model wrote: a bad one is a finding the repair loop reads.
    # DECISION plan-2026-11-28T175224-276ef57a/D-071
    # A step read ONE earlier answer and so lost the request (a 27b draft step read the one-word
    # urgency and replied "Thank you for your message"; the new-user chain answered "Friday"; a 9b
    # verdict read one view). The model now lists every source a step needs and CODE joins them
    # into the one input of the allowed target, with labels that are code's words. Do NOT write
    # instruction text into a label, do NOT take a label from the model, do NOT add a template or a
    # callable to join (V4 and V7 refuse both), and do NOT turn a single source into parts: a step
    # that reads one key reads it as it stands.
    chain = []
    for step in steps:
        reads = step["reads"]
        chain.append(
            ChainStep(
                step["id"],
                step["run"],
                {
                    takes.get(step["run"], INPUT_KEY): _source(
                        [reads] if isinstance(reads, str) else reads
                    )
                },
                {answer_key(step["id"]): "answer"},
            )
        )
    last = answer_key(steps[-1]["id"]) if steps else ""
    header = _header(name, description)
    return {
        **header,
        "contract": {"inputs": [INPUT_KEY], "outputs": [last] if last else []},
        "requires": {
            "tools": "none",
            "executables": sorted({s["run"] for s in steps}),
        },
        "body": {
            "fsm": {
                "name": header["name"],
                "description": description,
                "version": SCHEMA_VERSION_DEFAULT,
                **call_chain(chain),
            }
        },
    }


def compile_agent(
    name: str,
    description: str,
    extends: str,
    task_template: str,
    options: Mapping[str, Any],
) -> dict[str, Any]:
    """The pattern preset over ``extends``; see the module contract.

    ``requires`` is omitted (a preset inherits its base's claim: ``tools: "none"`` on a preset is
    refused) and the one input is ``task``, rendered from ``task_template`` followed by
    ``AGENT_CLOSING`` (once, and only when it fits ``MAX_TEMPLATE_CHARS``).
    """
    # DECISION plan-2026-11-28T175224-276ef57a/D-042
    # The closing sentence is code's, appended after the model's text: a built planner answered "the
    # plan is complete, the steps were executed" in 4 of 5 9b runs (the pattern's reply reports
    # results), and with the sentence 0 of 5 (notes and pros-and-cons unchanged). Do NOT ask the
    # model to write it (it never did), do NOT put it before the model's text, do NOT append it twice
    # (a compile of an already closed template again) and do NOT let it push a valid text over
    # the 2000-character cap of the schema.
    text = task_template.rstrip()
    if (
        text
        and not text.endswith(AGENT_CLOSING)
        and len(text) + 1 + len(AGENT_CLOSING) <= MAX_TEMPLATE_CHARS
    ):
        text = f"{text} {AGENT_CLOSING}"
    return {
        **_header(name, description),
        "contract": {"inputs": ["task"], "input_templates": {"task": text}},
        "body": {"extends": extends, **({"options": dict(options)} if options else {})},
    }


def check_document(
    doc: Any, ids: Iterable[str], lookup: Callable[[str], Any] | None = None
) -> CheckReport:
    """``check_executable`` at origin ``model`` with the executables named ``ids`` allowed."""
    return check_executable(
        doc,
        allow={"executables": list(ids), "callables": [], "tools": []},
        bases=lookup,
    )


class Draft(NamedTuple):
    """One assembled build (see the module contract)."""

    document: dict[str, Any]
    errors: list[str]
    progress: BuildProgress
    summary: str
    review: str


def _is_state_id(text: str) -> bool:
    try:
        return safe_name(text) == text and text.isidentifier()
    except LibraryError:
        return False


def _step_name(text: str) -> str:
    """``text`` as a step id (``safe_name`` with ``_`` for ``-``), or the stripped text when it has
    no such form."""
    text = text.strip()
    try:
        return safe_name(text).replace("-", "_")
    except LibraryError:
        return text


def _step(
    step_id: str, run: str, reads: str | Sequence[str], earlier: Sequence[str]
) -> dict[str, Any]:
    """The step ``{id, run, reads}`` of a reply, given the ids of the steps before it.

    ``reads`` is a list (a string is split at commas); each source becomes one labelled part of
    the step's one input, in the order given, repeats dropped, none meaning ``input``. A step id
    is a state id: the ``safe_name`` grammar (letters, digits, ``-`` and ``_``, 1 to 64,
    lower-cased, spaces become ``-``) with ``_`` for ``-``, starting with a letter, the same for
    a source. The ids ``input`` (the workflow request), ``done`` and ``failed`` (the closing
    states) are reserved. Raises ``BuilderError`` for an empty, repeated, reserved or
    ungrammatical id, an empty ``run`` or a source that is neither ``input`` nor an earlier step.
    """
    # DECISION plan-2026-11-28T175224-276ef57a/D-077
    # A step id reaches the label `Result of step <id>` of a LATER step's input (D-071), so it
    # is a validated identifier, never model text: the `safe_name` grammar, here and nowhere
    # else (a bracket, an angle or a sentence in an id was only defanged and capped before).
    # Do NOT accept free text as an id, do NOT normalize some ids and not others (a source is
    # read through the same rule), and do NOT label a step with the model's words.
    raw, run = step_id.strip(), run.strip()
    sources = reads.split(",") if isinstance(reads, str) else reads
    reads = list(dict.fromkeys(_step_name(r) for r in sources if r.strip())) or [
        "input"
    ]
    if not raw:
        raise BuilderError("Step id cannot be empty", action="add_step")
    step_id = _step_name(raw)
    if not _is_state_id(step_id):
        raise BuilderError(
            f"Step id '{safe_text(raw, 40)}' is not an identifier: use 1 to 64 letters, "
            "digits or '_', starting with a letter",
            action="add_step",
        )
    if step_id in earlier or step_id in (DONE, FAILED, "input"):
        raise BuilderError(
            f"Step id '{step_id}' is "
            + (
                "reserved for a closing state"
                if step_id in (DONE, FAILED)
                else "reserved for the workflow request"
                if step_id == "input"
                else "used twice"
            )
            + "; give each step its own id",
            action="add_step",
        )
    if not run:
        raise BuilderError(
            f"Step '{step_id}' names no executable in 'run'", action="add_step"
        )
    for source in reads:
        if source != "input" and source not in earlier:
            raise BuilderError(
                f"Step '{step_id}' reads '{source}', which is not 'input' or an earlier "
                f"step id ({', '.join(earlier) or 'no step yet'})",
                action="add_step",
            )
    return {"id": step_id, "run": run, "reads": reads}


def _draft(
    title: str,
    document: dict[str, Any],
    head: Sequence[str],
    required: int,
    missing: list[str],
    warnings: list[str],
    errors: list[str],
) -> Draft:
    """The record of a workflow or an agent: ``head`` lines of its text under the title, then
    the fields still ``missing`` (each one short of ``required``)."""
    text = "\n".join(
        [
            f"=== {title} Builder Status ===",
            *head,
            *(["\nStill missing:", *(f"  - {m}" for m in missing)] if missing else []),
        ]
    )
    progress = BuildProgress(
        total_required=required,
        completed=required - min(len(missing), required),
        missing=missing,
        warnings=warnings,
    )
    return Draft(document, errors, progress, text, text)


def assemble_workflow(
    name: str,
    description: str,
    steps: Iterable[tuple[str, str, str | Sequence[str]]],
    targets: Iterable[Target],
) -> tuple[list[str], Draft]:
    """The workflow of a reply: ``steps`` are ``(id, run, reads)`` in reply order; see the
    module contract. A step the rules refuse is named in the errors and left out."""
    allowed = list(targets)
    errors: list[str] = []
    kept: list[dict[str, Any]] = []
    for i, (step_id, run, reads) in enumerate(steps):
        try:
            kept.append(_step(step_id, run, reads, [s["id"] for s in kept]))
        except BuilderError as e:
            errors.append(f"Step #{i} '{step_id}': {e}")
    name, description = name.strip(), description.strip()
    document = compile_workflow(
        name or "Unnamed Workflow",
        description,
        kept,
        {t.id: t.takes for t in allowed},
    )
    required = [
        *(["Workflow name is required"] if not name else []),
        *(["At least one step is required"] if not kept else []),
    ]
    report = check_document(document, [t.id for t in allowed]) if kept else None
    warnings = [
        *(["Workflow name not set"] if not name else []),
        *(report.warnings if report else ["No steps defined yet"]),
    ]
    return errors, _draft(
        "Workflow",
        document,
        [
            f"Name: {name or '(not set)'}",
            f"Description: {description or '(not set)'}",
            f"Steps ({len(kept)}, run in this order):",
            *(
                f"  - {s['id']}: runs {s['run']}, reads {', '.join(s['reads'])}"
                for s in kept
            ),
        ],
        2,  # a name, a step
        [
            *(["Workflow name"] if not name else []),
            *(["At least one step"] if not kept else []),
        ],
        warnings,
        required or (report.errors if report else []),
    )


def assemble_agent(
    name: str,
    description: str,
    extends: str,
    task_template: str,
    options: Mapping[str, Any],
    bases: Iterable[Target],
    lookup: Callable[[str], Any] | None,
) -> tuple[list[str], Draft]:
    """The agent preset of a reply; see the module contract. A base outside the allowed ones
    and an option with no name are named in the errors and left out."""
    allowed = [t.id for t in bases]
    errors: list[str] = []
    name, description = (name or "Unnamed Agent").strip(), description.strip()
    base = extends.strip()
    if base and allowed and base not in allowed:
        errors.append(f"Unknown pattern '{base}'. Valid: {', '.join(sorted(allowed))}")
        base = ""
    task = task_template.strip()
    kept: dict[str, Any] = {}
    for key, value in options.items():
        if key.strip():
            kept[key.strip()] = value
        else:
            errors.append(f"Option '{key}': Option name cannot be empty")
    document = compile_agent(name or "Unnamed Agent", description, base, task, kept)
    required = [
        *(["Agent name is required"] if not name else []),
        *(["The pattern to extend is required"] if not base else []),
        *(
            ["The task text is required"]
            if not task
            else []
            if f"{{{{{REQUEST_PLACEHOLDER}}}}}" in task
            else [
                f"The task text must contain {{{{{REQUEST_PLACEHOLDER}}}}} where the user's "
                "text goes"
            ]
        ),
    ]
    return errors, _draft(
        "Agent",
        document,
        [
            f"Name: {name or '(not set)'}",
            f"Description: {description or '(not set)'}",
            f"Pattern: {base or '(not set)'}",
            f"Options: {kept or 'none'}",
            f"Task text: {task or '(not set)'}",
        ],
        3,  # a name, a pattern, a task text
        [
            *(["Agent name"] if not name else []),
            *(["Pattern"] if not base else []),
            *(["Task text"] if not task else []),
        ],
        [] if base else ["Pattern not set"],
        required or check_document(document, allowed, lookup).errors,
    )
