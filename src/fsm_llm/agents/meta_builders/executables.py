"""Workflow and agent builds as executable documents.

A model writes a COMPACT spec and code compiles the document: a workflow is steps that each run
one executable of an allow-list and read the input or an earlier step; an agent is a preset over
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
  ``PatternAgent`` fills, ``DERIVED_VARIABLES``) and are neither conversational nor on the deny
  list. A non-empty ``only`` keeps those ids and raises ``ValueError`` for one that does not
  qualify.
- ``bases_lookup(registry)``: the ``bases=`` argument of ``load_executable`` (file patterns).
- ``compile_workflow(name, description, steps, takes)`` and ``compile_agent(name, description,
  extends, task_template, options)`` return the document dict and never raise for any strings. A
  step is ``{id, run, reads}``, ``reads`` listing ``input`` and/or earlier step ids: one source
  is a plain ``inputs`` entry, two or more are one ``input_parts`` input. An agent's task
  template is the model's text followed by ``AGENT_CLOSING``.
- ``check_document(doc, ids, lookup=None)``: a ``CheckReport`` with ``ids`` as the allowed
  executables.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

from fsm_llm.agents.pattern_inputs import DERIVED_OPTIONS, DERIVED_VARIABLES
from fsm_llm.core.definitions.executable_workflow import executable_result_prefixes
from fsm_llm.core.verify.check import CheckReport, check_executable
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.text import safe_text

# The workflow's own input (the one contract input of every built workflow), the placeholder of an
# agent's task template, and the id of the closing step the code adds (a model step may not take it).
INPUT_KEY = "text"
REQUEST_LABEL = "Original request"
REQUEST_PLACEHOLDER = "request"
CLOSING_STEP = "done"
# The sentence code puts after the model's task text (D-042). The Plan-and-Execute pattern ends in a
# reply that "integrates the results of the steps", so on a 9b a plan came back as a report that the
# steps were carried out in 4 of 5 runs; with this sentence 0 of 5. The input template cap of the
# schema (``Contract.input_templates``) is 2000 characters: a text that would overflow is left alone.
AGENT_CLOSING = "Reply with the finished result itself, not with a report that steps were carried out."
MAX_TEMPLATE_CHARS = 2000
# A model never gets these as a step target or a base: each needs host code (a worker factory, a
# builder's own conversation).
_DENIED = frozenset({"orchestrator", "meta_builder", "swarm"})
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
        if e.kind in ("fsm", "strategy", "pattern", "procedure") and (
            len(e.contract.inputs) == 1 and _qualifies(e, e.contract.inputs[0])
        ):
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
        # A preset runs as a standalone `PatternAgent`, which fills only DERIVED_VARIABLES: a base
        # that declares any other variable (`debate`: six texts only `DebateAgent` fills) built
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


def _header(kind: str, name: str, description: str) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "kind": kind,
        "id": _slug(name),
        "name": name[:128] or "Unnamed",
        "description": description,
    }


def _read_parts(reads: Sequence[str]) -> list[dict[str, str]]:
    """The ``{label, key}`` parts of the one input of a step, one per source in ``reads`` (``input``
    or an earlier step id), in the order the model listed them."""
    return [
        {"label": REQUEST_LABEL, "key": INPUT_KEY}
        if source == "input"
        else {
            "label": f"Result of step {safe_text(source, 40)}",
            "key": f"{executable_result_prefixes(source)[1]}_answer",
        }
        for source in reads
    ]


def compile_workflow(
    name: str,
    description: str,
    steps: Sequence[Mapping[str, Any]],
    takes: Mapping[str, str],
) -> dict[str, Any]:
    """The workflow document of ``steps`` (``{id, run, reads}``, in order); see the module contract.

    ``reads`` lists the sources of a step, ``input`` and/or ids of earlier steps (a string is one
    source); the keys they name are the engine's own (``executable_result_prefixes``), so no step
    reads a key nobody writes. One source is a plain ``inputs`` entry; two or more become ONE input
    of labelled parts (``ExecutableStep.input_parts``), in the order listed.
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
    # that reads one key keeps the plain `inputs` entry, so a saved document stays equal.
    order = [s["id"] for s in steps]
    body: dict[str, Any] = {}
    for i, step in enumerate(steps):
        input_name = takes.get(step["run"], INPUT_KEY)
        reads = step["reads"]
        parts = _read_parts([reads] if isinstance(reads, str) else reads)
        body[step["id"]] = {
            "type": "ExecutableStep",
            "step_id": step["id"],
            "name": step["id"],
            "target": step["run"],
            **(
                {"inputs": {input_name: parts[0]["key"]}}
                if len(parts) == 1
                else {"inputs": {}, "input_parts": {input_name: parts}}
            ),
            "returns": {},
            "success_step_id": order[i + 1] if i + 1 < len(order) else CLOSING_STEP,
            "error_step_id": None,
        }
    body[CLOSING_STEP] = {
        "type": "AutoStep",
        "step_id": CLOSING_STEP,
        "name": "Done",
        "next_step_id": "",
    }
    last = f"{executable_result_prefixes(order[-1])[1]}_answer" if order else ""
    return {
        **_header("workflow", name, description),
        "contract": {"inputs": [INPUT_KEY], "outputs": [last] if last else []},
        "requires": {
            "tools": "none",
            "executables": sorted({s["run"] for s in steps}),
        },
        "body": {"initial_step_id": order[0] if order else CLOSING_STEP, "steps": body},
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
    # (a refine compiles an already closed template again) and do NOT let it push a valid text over
    # the 2000-character cap of the schema.
    text = task_template.rstrip()
    if (
        text
        and not text.endswith(AGENT_CLOSING)
        and len(text) + 1 + len(AGENT_CLOSING) <= MAX_TEMPLATE_CHARS
    ):
        text = f"{text} {AGENT_CLOSING}"
    return {
        **_header("pattern", name, description),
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
        resolver=namespace_resolver(),
    )
