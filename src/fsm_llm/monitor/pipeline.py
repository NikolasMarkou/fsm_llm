"""Steps pipelines of the monitor Builder: the agent list, the tool presets and the per-run targets.

A pipeline is an ordinary library FSM of silent ``call`` states (``core.definitions.call_chain``).
A step whose agent takes no tool targets an executable that already exists. A step whose agent
takes tools (``react``, or ``orchestrator``, "decompose and reason") targets one code-written
preset ``<pipeline>-<step>`` that names its base and its tools. The monitor never runs such a
preset from the shared registry, where it is no frame: only a Run builds, for ONE pipeline, a
registry of configured agents (``pipeline_targets``) over the operator's tools.

Interface contract:

- ``TOOL_AGENTS``: the two base ids a tool preset may extend, each with its group and label.
- ``load_tools(path) -> (ToolRegistry, errors)``: the tools of the Python files of a directory
  (``PythonToolLoader.load_directory``; the files are EXECUTED, trusted folders only); ``errors``
  holds one ``(file, message)`` per file that did not load. ``FileNotFoundError`` for a path that
  is not a directory, ``ValueError`` for a tool name two files define.
- ``catalog(registry, tools) -> dict``: ``{agents: [{id, label, group, takes_tools,
  description}], tools: [{name, description, flagged}], tools_available}``; the tool-free ids are
  ``workflow_targets(registry)``. Never raises for an empty source.
- ``tool_preset(pipeline, step, base, tool_names) -> dict``: the preset document (the tool names
  sorted, no duplicate); ``ValueError`` for a base that is not in ``TOOL_AGENTS`` or no tool.
- ``preset_policy(registry, tools) -> {allow, bases}``: the two bases and the unflagged tool names
  of the operator source, as the keywords of ``save_executable`` and ``check_executable``.
- ``check_preset(doc, registry, tools) -> CheckReport``: ``check_executable`` at origin ``model``
  with ``preset_policy``. Never raises for a bad document.
- ``pipeline_targets(fsm_data, registry, tools, llm_interface, *, seconds, max_iterations) ->
  ExecutableRegistry``: a NEW registry that holds, for each target the FSM calls, a configured
  ``Agent`` (``timeout_seconds=seconds``, the one *llm_interface*) or the graph executable
  itself, plus the targets such a graph calls. ``ValueError`` naming the step and the target
  or tool for a target that does not resolve, a pattern that needs tools or host code, a tool
  that is not offered or needs approval, or a tool step on a monitor with no tool source; nothing
  is built before the refusal and no model is called.
- ``unresolved_targets(fsm_data, resolver) -> [(state_id, target)]``: the ``call`` targets that
  *resolver* (an object with ``resolve_target``) does not answer, in state order.
- ``compile_pipeline(name, description, cards, registry) -> (fsm, presets)``: a card is ``{id,
  agent, task, tools}`` (``tools`` optional, only for an agent in ``TOOL_AGENTS``). ``fsm`` is
  the FSM dict of ``call_chain`` (one silent ``call`` state per card, each reading its task text,
  the run's request ``request`` and every earlier answer, each under a label) and ``presets`` the
  tool presets by id (``<name>-<step>``), in card order. ``ValueError`` (``LibraryError`` for a
  bad name) for no card, a step id that is not a lower-case identifier or is ``done``, ``failed``
  or ``request``, a duplicate id, a task over ``PIPELINE_MAX_TASK_CHARS``, an agent that is not
  offered, a tool step with no tool or a tool-free step with one. Pure: no file, no model.
- ``check_tool_steps(cards, tools)``: ``ValueError`` naming the step and the tool for a tool that
  is not offered or needs approval, or a tool step on a monitor with no tool source.
- ``is_tool_preset(doc, name, step) -> bool``: *doc* is exactly what ``tool_preset`` writes for
  that step (the one test of "a preset of ours" used by Open and by the overwrite rule).
- ``read_pipeline(name, fsm_data, load_preset, registry) -> {name, description, cards}``: the
  cards of a saved FSM, or ``ValueError("not a Steps pipeline: ...")``. It decompiles the FSM
  (``load_preset(id)`` reads a preset, any failure is a refusal), COMPILES the cards again and
  accepts only when the FSM and every preset equal what was read: whole dicts, so a hand edit
  or an FSM another tool wrote is never accepted.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from fsm_llm.agents import Agent, PythonToolLoader, ToolRegistry
from fsm_llm.core.definitions.call_chain import DONE, FAILED, ChainStep, call_chain
from fsm_llm.core.definitions.errors import AgentError, FSMError
from fsm_llm.core.definitions.executable import ENVELOPE_SCHEMA_VERSION_DEFAULT
from fsm_llm.core.fsm_library import safe_name
from fsm_llm.core.kind_call import call_raw_declared_targets
from fsm_llm.core.results import RunResult
from fsm_llm.core.verify.check import CheckReport, check_executable
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.executables.protocol import ExecutableNotFoundError
from fsm_llm.meta.builders.executables import (
    answer_key,
    bases_lookup,
    workflow_targets,
)
from fsm_llm.text import safe_text

from .constants import PIPELINE_MAX_DESCRIPTION_CHARS, PIPELINE_MAX_TASK_CHARS

__all__ = [
    "TOOL_AGENTS",
    "catalog",
    "check_preset",
    "check_tool_steps",
    "compile_pipeline",
    "is_tool_preset",
    "load_tools",
    "pipeline_targets",
    "preset_policy",
    "read_pipeline",
    "tool_preset",
    "unresolved_targets",
]

#: The bases a tool preset may extend, each with its group and label in the agent list.
TOOL_AGENTS: dict[str, tuple[str, str]] = {
    "react": ("With tools", "Agent with tools (react)"),
    "orchestrator": ("Decompose and reason", "Decompose and reason"),
}
_DESCRIPTION_CHARS = 120
_REASONING_GROUP = "Reasoning"
_OTHER_GROUP = "Other"
_WORKER = "reasoning_react"
_RESERVED_STEPS = (DONE, FAILED, "request")
_TOOL_INPUT = "task"  # the one input of `react` and `orchestrator`
_REQUEST_KEY = "request"  # the context key a run starts with
_CARD_KEYS = frozenset({"id", "agent", "task", "tools"})


def _q(value: object) -> str:
    """A name from a document or a tool file, quoted and cut for an error text."""
    return repr(str(value)[:80])


def load_tools(path: str) -> tuple[ToolRegistry, tuple[tuple[str, str], ...]]:
    """The tools of the files in the directory *path* (see the module contract)."""
    if not os.path.isdir(path):
        raise FileNotFoundError(f"--tools {path}: not a directory")
    report = PythonToolLoader.load_directory(path)
    try:
        return PythonToolLoader.to_tool_registry(list(report.tools)), report.errors
    except FSMError as e:
        raise ValueError(f"--tools {path}: {e}") from e


def catalog(registry: ExecutableRegistry, tools: ToolRegistry | None) -> dict[str, Any]:
    """The agents a step may pick and the operator's tools (see the module contract)."""
    agents = [
        {
            "id": base,
            "label": label,
            "group": group,
            "takes_tools": True,
            "description": "",
        }
        for base, (group, label) in TOOL_AGENTS.items()
    ]
    for target in workflow_targets(registry):
        reasoning = target.id.startswith("reasoning.")
        agents.append(
            {
                "id": target.id,
                "label": target.id,
                "group": _REASONING_GROUP if reasoning else _OTHER_GROUP,
                "takes_tools": False,
                "description": target.description,
            }
        )
    held = tools.list_tools() if tools is not None else []
    return {
        "agents": agents,
        "tools": [
            {
                "name": t.name,
                "description": safe_text(t.description, _DESCRIPTION_CHARS),
                "flagged": t.requires_approval,
            }
            for t in held
        ],
        "tools_available": tools is not None,
    }


def tool_preset(
    pipeline: str, step: str, base: str, tool_names: Sequence[str]
) -> dict[str, Any]:
    """The preset document of one tool step (see the module contract)."""
    if base not in TOOL_AGENTS:
        raise ValueError(
            f"a tool step extends one of {sorted(TOOL_AGENTS)}, not {base!r}"
        )
    names = sorted(dict.fromkeys(tool_names))
    if not names:
        raise ValueError(f"step {step!r} takes tools: pick at least one")
    preset_id = f"{pipeline}-{step}"
    return {
        "schema": "fsm-llm/executable",
        "schema_version": ENVELOPE_SCHEMA_VERSION_DEFAULT,
        "id": preset_id,
        "name": preset_id,
        "description": f"Step {step} of the pipeline {pipeline}: {base} with its tools",
        "body": {"extends": base},
        "requires": {"tools": names},
    }


def preset_policy(
    registry: ExecutableRegistry, tools: ToolRegistry | None
) -> dict[str, Any]:
    """The ``allow`` and ``bases`` keywords of a tool preset: the two bases and the unflagged
    operator tool names (``save_executable`` and ``check_executable`` take them as they are)."""
    held = tools.list_tools() if tools is not None else []
    return {
        "allow": {
            "executables": list(TOOL_AGENTS),
            "callables": [],
            "tools": [t.name for t in held if not t.requires_approval],
        },
        "bases": bases_lookup(registry),
    }


# DECISION plan-2026-12-17T131134-6790f902/D-003
# The allow-list of a tool preset is built by `preset_policy` from the operator's own source, by
# code and for the Steps save route only. Do NOT build it from a request field or a document, do
# NOT hand it to `POST /api/library` or to any model-origin path (they keep an empty tool
# allow-list: a model must never name an operator tool), and do NOT widen it to a tool that needs
# approval (the monitor builds no approver).
def check_preset(
    doc: Any, registry: ExecutableRegistry, tools: ToolRegistry | None
) -> CheckReport:
    """V1 to V7 of a tool preset at origin ``model`` (see the module contract)."""
    return check_executable(doc, origin="model", **preset_policy(registry, tools))


def _call_targets(fsm_data: Any) -> list[tuple[str, str | None]]:
    """``(state_id, target)`` of each target the raw ``call`` states of *fsm_data* name."""
    states = fsm_data.get("states") if isinstance(fsm_data, dict) else None
    found: list[tuple[str, str | None]] = []
    for state_id, state in (states if isinstance(states, dict) else {}).items():
        if isinstance(state, dict) and isinstance(state.get("call"), dict):
            found += [(state_id, t) for t in call_raw_declared_targets(state)]
    return found


def unresolved_targets(fsm_data: Any, resolver: Any) -> list[tuple[str, str]]:
    """The ``call`` targets *resolver* does not answer (see the module contract)."""
    return [
        (state_id, target)
        for state_id, target in _call_targets(fsm_data)
        if target is not None and resolver.resolve_target(target) is None
    ]


def _tool_subset(where: str, names: list[str], tools: ToolRegistry | None) -> Any:
    """The operator tools *names*, or ``ValueError`` naming the first one not usable."""
    if tools is None:
        raise ValueError(
            f"{where} needs tools, but the monitor was started without --tools"
        )
    held = {t.name: t for t in tools.list_tools()}
    for name in names:
        if name not in held:
            raise ValueError(
                f"{where}: the tool {_q(name)} is not offered by the operator (--tools)"
            )
        if held[name].requires_approval:
            raise ValueError(
                f"{where}: the tool {_q(name)} needs approval, which the monitor cannot give"
            )
    return tools.subset(names)


def _nested_targets(definition: Any) -> list[str]:
    """The targets the ``call`` states of a resolved definition name."""
    found: list[str] = []
    for state in definition.states.values():
        call = state.call
        if call is None:
            continue
        if call.target is not None:
            found.append(call.target)
        if call.choose is not None:
            found.extend(call.choose.targets)
    return found


# DECISION plan-2026-12-17T131134-6790f902/D-003
# Operator tools reach a model only here: a configured `Agent` built for ONE Run, for a `call` state
# of a pipeline the caller has already read back (step 3), holding exactly the tools its preset
# lists, each in the operator source and not flagged. The registry is a NEW one per run and the
# preset is wrapped HERE, never in the shared registry: there a tool preset resolves to no frame,
# so `workflow_targets`, the chat launch, `/try` and the agent launch can never run it. Do NOT
# register a tool-bearing agent in the shared registry, do NOT build one from a request field, and
# do NOT skip the flagged-tool refusal (a flagged tool needs an approver and the monitor has none).
# The orchestrator's workers are `reasoning_react` agents on the same interface (D-002): its own
# `worker_factory` must never be the placeholder, which fails every subtask (D-058 of plan 51fde95b).
def pipeline_targets(
    fsm_data: Any,
    registry: ExecutableRegistry,
    tools: ToolRegistry | None,
    llm_interface: Any,
    *,
    seconds: float,
    max_iterations: int,
) -> ExecutableRegistry:
    """The registry of the targets of one run (see the module contract)."""
    per_run = ExecutableRegistry()
    settings = {
        "llm_interface": llm_interface,
        "timeout_seconds": seconds,
        "max_iterations": max_iterations,
    }
    added: set[str] = set()

    def add(step: str, target: str, caller: str | None = None) -> None:
        if target in added:
            return
        where = f"step {_q(step)}: target {_q(target)}" + (
            f" (called by {_q(caller)})" if caller else ""
        )
        executable: Any
        try:
            executable = registry.get(target)
        except ExecutableNotFoundError:
            raise ValueError(f"{where} does not resolve to an executable") from None
        added.add(target)
        if executable.kind != "pattern":  # a graph runs as it is, with what it calls
            resolved = registry.resolve_target(target)
            if resolved is None:
                raise ValueError(f"{where} cannot run as a step")
            per_run.register(executable)
            for nested in _nested_targets(resolved.definition):
                add(step, nested, target)
            return
        envelope, names = executable.envelope, executable.requires.tools
        # a preset's `extends` joins `requires.executables` (core.definitions.executable_preset):
        # one entry that is a tool base, with the tools it names, is a tool preset
        bases = [b for b in executable.requires.executables if b in TOOL_AGENTS]
        base = bases[0] if len(executable.requires.executables) == 1 and bases else None
        try:
            if isinstance(names, list) and names and base is not None:
                subset = _tool_subset(where, names, tools)
                if base == "orchestrator":

                    def worker(subtask: str) -> RunResult:
                        return Agent(_WORKER, subset, **settings).run(subtask)

                    agent = Agent(base, worker_factory=worker, **settings)
                else:
                    agent = Agent(base, subset, **settings)
            elif names in ("none", []) and not executable.requires.callables:
                agent = Agent(envelope, **settings)
            else:
                raise ValueError(
                    f"{where} needs tools or host code: pick an agent with tools "
                    "and choose its tools"
                )
            per_run.register(agent.as_executable(target))
        except AgentError as e:
            raise ValueError(f"{where}: {e}") from e

    for step, target in _call_targets(fsm_data):
        if target is None:
            raise ValueError(f"step {_q(step)} names no readable target")
        add(step, target)
    return per_run


def _step_id(step: Any, taken: set[str]) -> str:
    """*step* if it is a usable, unused step id, else ``ValueError``."""
    if not (
        isinstance(step, str)
        and safe_name(step) == step
        and step.isidentifier()
        and step not in _RESERVED_STEPS
    ):
        raise ValueError(
            f"step id {_q(step)} is not usable: lower-case letters, digits and '_', "
            f"starting with a letter, and not one of {', '.join(_RESERVED_STEPS)}"
        )
    if step in taken:
        raise ValueError(f"step id {_q(step)} is used twice")
    taken.add(step)
    return step


def _task_input(task: str, earlier: Sequence[str]) -> dict[str, Any]:
    """The JsonLogic text a step reads: its task, the request and each earlier answer, labelled."""
    text: list[Any] = [task, "\n\nRequest:\n", {"var": _REQUEST_KEY}]
    for step in earlier:
        text += [f"\n\nResult of step {step}:\n", {"var": answer_key(step)}]
    return {"cat": text}


def compile_pipeline(
    name: str,
    description: str,
    cards: Sequence[Mapping[str, Any]],
    registry: ExecutableRegistry,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """The FSM and the tool presets of *cards* (see the module contract)."""
    name = safe_name(name)
    if (
        not isinstance(description, str)
        or len(description) > PIPELINE_MAX_DESCRIPTION_CHARS
    ):
        raise ValueError(
            f"the description is text of at most {PIPELINE_MAX_DESCRIPTION_CHARS} characters"
        )
    if not cards:
        raise ValueError("a pipeline needs at least one step")
    takes = {t.id: t.takes for t in workflow_targets(registry)}
    taken: set[str] = set()
    chain: list[ChainStep] = []
    presets: dict[str, dict[str, Any]] = {}
    for card in cards:
        if not isinstance(card, Mapping) or not set(card) <= _CARD_KEYS:
            raise ValueError(f"a step holds only {sorted(_CARD_KEYS)}")
        step = _step_id(card.get("id"), taken)
        where, agent = f"step {_q(step)}", card.get("agent")
        task, names = card.get("task", ""), card.get("tools") or []
        if not isinstance(task, str) or len(task) > PIPELINE_MAX_TASK_CHARS:
            raise ValueError(
                f"{where}: the task is text of at most {PIPELINE_MAX_TASK_CHARS} characters"
            )
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError(f"{where}: tools is a list of tool names")
        preset_id = f"{name}-{step}"
        if isinstance(agent, str) and agent in TOOL_AGENTS:
            safe_name(
                preset_id
            )  # LibraryError (bad_name) when it does not fit a file name
            presets[preset_id] = tool_preset(name, step, agent, names)
            target, parameter = preset_id, _TOOL_INPUT
        elif isinstance(agent, str) and agent in takes and agent != preset_id:
            if names:
                raise ValueError(f"{where}: the agent {_q(agent)} takes no tools")
            target, parameter = agent, takes[agent]
        else:
            raise ValueError(f"{where}: the agent {_q(agent)} is not offered")
        chain.append(
            ChainStep(
                step,
                target,
                {parameter: _task_input(task, [c.id for c in chain])},
                {answer_key(step): "answer"},
            )
        )
    fsm = {
        "name": name,
        "description": description,
        "version": "5.0",
        **call_chain(chain),
    }
    return fsm, presets


def check_tool_steps(
    cards: Sequence[Mapping[str, Any]], tools: ToolRegistry | None
) -> None:
    """Refuse a tool step the operator source cannot serve (see the module contract)."""
    for card in cards:
        if card.get("agent") in TOOL_AGENTS:
            _tool_subset(
                f"step {_q(card.get('id'))}", list(card.get("tools") or []), tools
            )


def is_tool_preset(doc: Any, name: str, step: str) -> bool:
    """True when *doc* is exactly the tool preset of the step (see the module contract)."""
    try:
        base = doc["body"]["extends"]
        return bool(doc == tool_preset(name, step, base, doc["requires"]["tools"]))
    except (KeyError, TypeError, ValueError):
        return False


def _not_a_pipeline(why: str) -> ValueError:
    return ValueError(f"not a Steps pipeline: {why}")


def _card_of(
    name: str, step: str, state: Any, load_preset: Callable[[str], Any]
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """The card a ``call`` state reads back to, and the preset it targets (``None`` when none)."""
    call = state.get("call") if isinstance(state, dict) else None
    inputs = call.get("inputs") if isinstance(call, dict) else None
    target = call.get("target") if isinstance(call, dict) else None
    expression = (
        next(iter(inputs.values())) if isinstance(inputs, dict) and inputs else None
    )
    parts = expression.get("cat") if isinstance(expression, dict) else None
    if not (isinstance(target, str) and isinstance(parts, list) and parts):
        raise _not_a_pipeline(f"step {_q(step)} is not a step the compiler writes")
    card: dict[str, Any] = {"id": step, "agent": target, "task": parts[0], "tools": []}
    if target != f"{name}-{step}":
        return card, None
    try:
        preset = load_preset(target)
        card["agent"] = preset["body"]["extends"]
        card["tools"] = list(preset["requires"]["tools"])
    except (KeyError, TypeError, ValueError, OSError):
        raise _not_a_pipeline(
            f"the preset of step {_q(step)} is not readable"
        ) from None
    return card, preset


def read_pipeline(
    name: str,
    fsm_data: Any,
    load_preset: Callable[[str], Any],
    registry: ExecutableRegistry,
) -> dict[str, Any]:
    """The cards of a saved pipeline, or ``ValueError`` (see the module contract)."""
    states = fsm_data.get("states") if isinstance(fsm_data, dict) else None
    if not isinstance(states, dict):
        raise _not_a_pipeline("the FSM has no states")
    cards: list[dict[str, Any]] = []
    found: dict[str, Any] = {}
    for step, state in states.items():
        if step in (DONE, FAILED):
            continue
        card, preset = _card_of(name, step, state, load_preset)
        cards.append(card)
        if preset is not None:
            found[f"{name}-{step}"] = preset
    description = fsm_data.get("description", "")
    try:
        fsm, presets = compile_pipeline(name, description, cards, registry)
    except ValueError as e:
        raise _not_a_pipeline(str(e)) from None
    if fsm != fsm_data:
        raise _not_a_pipeline(
            "the FSM is not what the Steps compiler writes for its steps"
        )
    if presets != found:
        raise _not_a_pipeline("a tool preset is not what the Steps compiler writes")
    return {"name": name, "description": description, "cards": cards}
