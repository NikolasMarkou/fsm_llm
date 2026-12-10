"""Scripted runs of the built-in agent patterns (plan a555dcfe, step 8).

One harness serves two goldens that guard the conversion of the pattern builders to files
(E4.2, steps 9 to 18): the handlers each pattern registers, read through the run's
``HandlerSystem`` (``handler_order()``), and the bytes of every request each pattern sends to a
scripted model (``request_bytes()``). Both come from the same runs, so one fixture drift shows in
both. Held by ``tests/test_fsm_llm_agents/test_pattern_handler_order.py`` and
``test_pattern_request_bytes.py``; the fixtures are written by ``python -m tests.executables_corpus
--write`` (never to make a failure go away: a difference is a pattern that now registers or sends
something else).

Interface contract:

- ``CASES``: ``{case name: Case}``, built lazily; ``Case(build, task, native)`` where ``build()``
  returns a fresh agent wired to a fresh ``ScriptedModel`` (the second item of the pair), so no
  state is shared between cases or runs.
- ``run_case(name)``: ``{"handlers": [...], "requests": [...], "outcome": {...}}`` for one run.
  ``handlers`` are tuples of the registered handlers in execution order (name, timings, states,
  target states, watched keys, priority); ``requests`` one ``{"call", "label", "sha256"}`` per
  request the model got, hashed over its JSON with the clock frozen and timestamps and uuids
  normalised; ``outcome`` is the agent result's answer, status and tool trace. Failure mode: a
  pattern that raises is recorded as ``{"raised": <type name>}``, never propagated.
- ``handler_order()`` and ``request_bytes()``: the two fixtures as plain dicts.
- ``graph_agent(pattern, *, tools, approver, model, ...)`` and ``run_graph_case(pattern, *, tools,
  approver, script, ...)`` (plan 31d45e86 steps 1 and 10): the seam of the graph conversion. ``pattern`` is
  the name of a shipped pattern file, the ``Path`` of a pattern document, or the ``Path`` of a graph
  template (kind ``pattern``, ``body.fsm`` carries a ``template`` header, no handler:
  the shipped ``agents/patterns/react.json`` and ``reflexion.json``, ``graph_doc(name)``, the ``approval``
  variant for ``*_approval``,
  ``graph_variants(name)``); ``tools`` a ``ToolRegistry``; ``approver`` a ``HumanInTheLoop`` or ``None``.
  A pattern runs through ``PatternAgent``. A graph template runs through
  ``GraphAgent``: its options derived from the tools (``agents.pattern_tools.tool_options``) and the
  config, its text variables the ones the pattern path computes (``think_instructions``,
  ``context_names``, ``tool_names``), an ``FsmBodyExecutable`` machinery built with ``approver=``, run on
  ``RunContext(llm_interface=, tools=)``. Both return the
  same shape, so one row compares both paths. ``run_graph_case`` returns ``{"requests", "outcome"}`` of
  ``run_case``. Failure mode: a run that raises is recorded as ``{"raised": <type name>}``; a pattern
  name that is not shipped is a ``KeyError``.
- ``GraphAgent.run(task)`` returns a ``RunResult`` whose ``detail`` holds what ``_outcome`` reads. Three outcome
  fields are DERIVED from the graph run (``detail["stop_reason"]`` and the tool calls of ``detail["trace"]``): ``stop_reason`` (from the terminal ``result``
  of the graph: ``ok`` is ``answered``, ``aborted/budget_spent`` is ``max_iterations``, ``failed`` with no
  reason is ``stalled``, the lossy inverse of ``core.codes.status_of_stop_reason``), ``tools`` (the tool
  name and the KEY names of its input parsed back from the ``observations`` output, the one place a graph
  keeps them: D-001 of plan b6b24aef, a graph never records a tool input value) and
  ``answer`` (the last spoken reply, ``RunResult.answer``).
- The negative-path rows (``_negative_cases``: denied approval, stall, forced stop, unknown tool, empty
  input recovery, timed-out tool, for ``react`` and ``reflexion``) are cases whose agent is built by
  ``graph_agent``; their golden is the CURRENT handler path's, written before the conversion.
- ``scripted_model`` is NOT thread safe by design; the patterns that fan out (orchestrator) run
  their workers on a stub that never reaches the model.

The ``native_fc`` case drives the litellm stub of ``test_native_fc_golden.py`` (its request bytes
are pinned there, not here, so ``request_bytes()`` leaves them out).
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from fsm_llm import agents as A
from fsm_llm.agents import Agent
from fsm_llm.agents.definitions import ChainStep, EvaluationResult
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FieldExtractionResponse,
    LLMResponseError,
    ResponseGenerationResponse,
)
from fsm_llm.core.results import RunResult
from fsm_llm.llm import LLMInterface
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import hash_embed
from fsm_llm.tools import ToolRegistry
from tests.agent_reads import spied, tool_calls
from tests.test_fsm_llm.kind_corpus import _frozen_today

_TS = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_BULK_NAME = re.compile(r'- "(\w+)"')
_TASK = "Find the alpha thing, then report it"


def normalise(text: str) -> str:
    """Timestamps and uuids of a rendered request replaced by fixed marks."""
    return _UUID.sub("<uuid>", _TS.sub("<ts>", text))


class ScriptedModel(LLMInterface):
    """A deterministic double: counts per field name, answers by name and counter.

    ``tool_name`` is the first registered tool, ``should_terminate`` is False once and True
    from the second ask, ``evaluation_passed`` is True from the second ask, every other
    field answers by its declared type. ``log`` holds ``(call, request json)`` per request.

    The keyword-only options move one answer and keep every other (the defaults are the
    answers of the first corpus): ``terminate_at`` and ``pass_at`` are the ask from which
    ``should_terminate`` and the ``*_passed`` fields are True (``None``: never), ``tool_input``
    is the value of the ``tool_input`` field.
    """

    def __init__(
        self,
        tool: str = "search",
        *,
        terminate_at: int | None = 2,
        pass_at: int | None = 2,
        tool_input: Mapping[str, Any] | None = None,
    ) -> None:
        self.model = "mock-model"
        self.tool = tool
        self.terminate_at = terminate_at
        self.pass_at = pass_at
        self.tool_input = {"x": "1"} if tool_input is None else dict(tool_input)
        self.log: list[tuple[str, dict[str, Any]]] = []
        self.counts: dict[str, int] = {}

    def _note(self, call: str, request: Any) -> None:
        self.log.append((call, json.loads(request.model_dump_json())))

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        self._note("extract_field", request)
        name = request.field_name
        self.counts[name] = n = self.counts.get(name, 0) + 1
        kind = str(getattr(request, "field_type", "any"))
        if name == "tool_name":
            value: Any = self.tool
        elif name == "tool_input":
            value = dict(self.tool_input)
        elif name == "plan_blueprint":
            value = [
                {
                    "plan_id": "#E1",
                    "tool_name": self.tool,
                    "tool_input": {"x": "1"},
                    "description": "look it up",
                }
            ]
        elif name == "tool_calls":
            value = [{"tool_name": self.tool, "tool_input": {"x": "1"}}]
        elif name == "should_terminate":
            value = self.terminate_at is not None and n >= self.terminate_at
        elif name.endswith("_passed") or name == "approved":
            value = self.pass_at is not None and n >= self.pass_at
        elif "float" in kind or name.endswith("score"):
            value = 0.9
        elif "bool" in kind:
            value = n % 2 == 0
        elif "list" in kind:
            value = ["step one", "step two"]
        else:
            value = "text"
        return FieldExtractionResponse(
            field_name=name, value=value, confidence=0.9, reasoning="m", is_valid=True
        )

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        self._note("extract_bulk_data", request)
        names = _BULK_NAME.findall(request.system_prompt)
        return DataExtractionResponse(extracted_data={n: "text" for n in names})

    def generate_response(self, request: Any) -> ResponseGenerationResponse:
        self._note("generate_response", request)
        return ResponseGenerationResponse(
            message="Answer: ok", message_type="response", reasoning="m"
        )

    def complete(self, request: Any) -> Any:
        # No classifier reply is scripted: a classification fails soft, as on an outage.
        raise LLMResponseError("ScriptedModel scripts no completion replies")


@dataclass(frozen=True)
class Case:
    """One scripted run: ``build(model)`` makes the agent, ``task`` is what it runs.

    ``extra(agent)`` adds fields to the outcome after the run (what a memory backend stored).
    """

    build: Callable[[ScriptedModel], Any]
    task: str = _TASK
    tool: str = "search"
    native: bool = False
    extra: Callable[[Any], dict[str, Any]] | None = None
    #: keyword options of ``ScriptedModel`` (``terminate_at``, ``pass_at``, ``tool_input``)
    script: Mapping[str, Any] = field(default_factory=dict)


def _tools(*, flagged: bool = False, many: bool = False) -> ToolRegistry:
    registry = ToolRegistry()
    names = ("search", "calc") if many else ("search",)
    for name in names:
        registry.register_function(
            lambda params: "result",
            name=name,
            description=f"Tool {name} {{x}} \u00e9",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=flagged and name == "search",
        )
    return registry


def _semantic() -> ToolRegistry:
    from fsm_llm.agents.semantic_tools import SemanticToolRegistry

    registry = SemanticToolRegistry(embed_fn=hash_embed(8))
    words = ("alpha", "beta", "gamma", "delta")
    for i in range(12):
        registry.register_function(
            lambda params: "result",
            name=f"t{i}",
            description=f"{words[i % 4]} helper {i}",
        )
    return registry


def _hitl() -> HumanInTheLoop:
    return HumanInTheLoop(
        approval_policy=lambda call, ctx: True, approval_callback=lambda request: True
    )


def _denying() -> HumanInTheLoop:
    """An approver whose policy gates every call and whose human always says no."""
    return HumanInTheLoop(
        approval_policy=lambda call, ctx: True, approval_callback=lambda request: False
    )


def _slow_tools() -> ToolRegistry:
    """One tool that outlives its timeout (50 ms against a 1 s body): the call ends ``unknown``."""
    registry = ToolRegistry()
    registry.register_function(
        lambda params: time.sleep(1.0) or "late",
        name="search",
        description="Tool search {x}",
        parameter_schema={"properties": {"x": {"type": "string"}}},
        timeout_seconds=0.05,
    )
    return registry


def _config(model: str = "mock-model", max_iterations: int = 5) -> dict[str, Any]:
    """The settings of a scripted run, as the keywords of ``Agent``."""
    return {"max_iterations": max_iterations, "model": model}


def _chain(gated: bool = True) -> list[ChainStep]:
    return [
        ChainStep(
            step_id="a",
            name="a",
            extraction_instructions="extract a",
            response_instructions="respond a",
            validation_fn=(lambda ctx: True) if gated else None,
        ),
        ChainStep(
            step_id="b",
            name="b",
            extraction_instructions="extract b",
            response_instructions="respond b",
        ),
    ]


def _passing(output: str, context: dict[str, Any]) -> EvaluationResult:
    return EvaluationResult(passed=True, score=1.0, feedback="fine")


def _kw(model: ScriptedModel) -> dict[str, Any]:
    return {**_config(), "llm_interface": model}


def _rejecting(accept_from: int) -> Callable[[str, dict[str, Any]], bool]:
    """A verifier that rejects the first ``accept_from - 1`` answers (a fresh counter per build)."""
    seen: list[str] = []

    def verify(answer: str, context: dict[str, Any]) -> bool:
        seen.append(answer)
        return len(seen) >= accept_from

    return verify


def _memory_store() -> Any:
    from fsm_llm.agents import SemanticMemoryStore

    store = SemanticMemoryStore(embed_fn=hash_embed(8))
    store.add("The alpha thing is kept on the second shelf.")
    store.add("Beta is unrelated to the report.")
    return store


def _stored(agent: Any) -> dict[str, Any]:
    """What the auto-memory store holds after the run (the remember text)."""
    store = agent._callables["memory"]  # the store the memory hooks read
    return {
        "memory": sorted(text for text, _score, _meta in store.search("alpha", k=50))
    }


def _cases() -> dict[str, Case]:
    return _base_cases()


def _document(pattern: str | Path) -> Any:
    """The loaded envelope of a shipped pattern name, or of the pattern document at a path."""
    from fsm_llm.agents.pattern_files import load_envelope

    if isinstance(pattern, str):
        return load_envelope(pattern)
    from fsm_llm.agents.pattern_files import _as_written
    from fsm_llm.core.verify.executable import load_executable
    from fsm_llm.engine.executables.namespaces import (
        namespace_resolver,
    )

    envelope, report = load_executable(
        json.loads(pattern.read_text(encoding="utf-8")),
        resolver=namespace_resolver(),
        bases=_as_written,
    )
    assert report.is_valid, report.errors
    return envelope


TEMPLATES = Path(A.__file__).resolve().parent / "patterns"


def graph_doc(name: str) -> Path:
    """The path of the SHIPPED graph document of *name* (``react``, ``react_approval``, ``reflexion``, ...).

    ``react_approval`` is the document ``react.json`` run with the ``approval`` variant
    (``graph_variants``): the approval pair of the static twins is one document and a variant.
    """
    return TEMPLATES / f"{name.removesuffix('_approval')}.json"


def template_states(fsm: dict[str, Any]) -> dict[str, Any]:
    """The states of a SHIPPED graph template as written. ``react`` and ``reflexion`` produce the
    key ``states`` through the one-item ``$each`` that binds their shared loop edges."""
    return fsm["$each"]["do"]["$value"]  # type: ignore[no-any-return]


def graph_variants(name: str) -> tuple[str, ...]:
    """The variants a row document name selects (``("approval",)`` for ``*_approval``)."""
    return ("approval",) if name.endswith("_approval") else ()


#: ``(status, reason)`` of a graph terminal state to the ``StopReason`` the agent classes report: the
#: lossy inverse of ``core.codes.status_of_stop_reason`` for the three endings of the react family.
_STOP_REASON_OF = {
    ("ok", None): "answered",
    ("aborted", "budget_spent"): "max_iterations",
    ("failed", None): "stalled",
}
_OBSERVATION_LINE = re.compile(
    r"\[Step \d+\] Tool: (.+?) \| Input: your earlier tool_input "
    r"\(keys (.*?), values not repeated here\) \| Result: ",
    re.S,
)


def _graph_tool_calls(observations: Any) -> list[Any]:
    """The tool calls a graph run made, parsed from its ``observations`` lines (name and parameters)."""
    calls = []
    for line in observations if isinstance(observations, list) else []:
        found = _OBSERVATION_LINE.match(str(line))
        if found is not None:
            keys = ast.literal_eval(found.group(2))
            calls.append(
                SimpleNamespace(
                    tool_name=found.group(1),
                    # the observation line names the KEYS of the input: a mapping whose keys are the names
                    parameters=dict.fromkeys(keys) if isinstance(keys, list) else keys,
                )
            )
    return calls


class GraphAgent:
    """A graph template run through ``FsmBodyExecutable`` machinery (the graph twin of ``PatternAgent``).

    Interface contract: ``GraphAgent(path, *, tools, approver, model, config, variants=())``; ``run(task)``
    returns a ``RunResult`` (its ``detail`` holds the derived ``stop_reason`` and ``trace``) and never keeps state between runs (a fresh instance per run). The document is
    a kind ``pattern`` envelope whose ``body.fsm`` is a template (handlers empty); each run derives its
    options from the tools (``agents.pattern_tools.tool_options``, ``max_iterations`` of the config and
    ``max_reflections`` of the defaults, only the ones the document declares), its text variables the way
    ``pattern_fsm`` builds them, instantiates with the *variants* and runs the definition under
    ``RunContext(llm_interface=, tools=)`` with ``approver=``. ``run_stream`` is not supported (a graph has
    no stream path yet): ``NotImplementedError``. Failure mode: an envelope the loader refuses is an
    ``AssertionError`` naming the errors; a run error propagates.
    """

    def __init__(
        self,
        path: Path,
        *,
        tools: ToolRegistry | None,
        approver: HumanInTheLoop | None,
        model: LLMInterface,
        config: Mapping[str, Any],
        variants: tuple[str, ...] = (),
    ) -> None:
        from fsm_llm.core.verify.executable import load_executable
        from fsm_llm.engine.executables.namespaces import namespace_resolver

        document = json.loads(path.read_text(encoding="utf-8"))
        # This harness runs the template as a plain FSM body (``FsmBodyExecutable``), where the graph's
        # keys are CALLER inputs and its record is a declared output. The shipped file declares the
        # caller's contract (``task`` alone: ``PatternAgent`` seeds ``agent_trace`` itself and the answer
        # is the run result), so the harness widens the contract of its own copy.
        document["contract"] = {
            "inputs": ["task", "agent_trace"],
            "outputs": ["observations"],
        }
        envelope, report = load_executable(document, resolver=namespace_resolver())
        assert report.is_valid, report.errors
        self.envelope = envelope
        self.tools = tools
        self.approver = approver
        self.model = model
        self.config = config
        self.variants = variants

    def options(self) -> dict[str, Any]:
        """The options of the run: only the ones the document declares."""
        from fsm_llm.agents.constants import Defaults
        from fsm_llm.agents.pattern_tools import tool_options

        values = {
            "tools": tool_options(self.tools),
            "max_iterations": self.config["max_iterations"],
            "max_reflections": Defaults.MAX_REFLECTIONS,
        }
        declared = self.envelope.body.options_schema.properties
        return {name: value for name, value in values.items() if name in declared}

    def variables(self, task: str) -> dict[str, str]:
        """The text variables of the document, built the way ``pattern_fsm`` builds them for the pattern.

        Only the variables the document declares are given. ``context_names`` lists the keys the
        ``think`` fields of the document read (``loop_field_context_keys`` of the pattern, so reflexion
        adds ``episodic_memory``).
        """
        from fsm_llm.agents.constants import Defaults
        from fsm_llm.agents.fsm_definitions._loop import loop_field_context_keys
        from fsm_llm.agents.prompts import build_think_extraction_instructions

        read = self.envelope.body.options["context_keys"]
        keys = loop_field_context_keys(
            [k for k in read if k not in ("task", "observations")]
        )
        values = {
            "think_instructions": build_think_extraction_instructions(
                self.tools, task_description=task[: Defaults.MAX_TASK_PREVIEW_LENGTH]
            ),
            "context_names": ", ".join(repr(key) for key in keys),
            "tool_names": ", ".join(tool.name for tool in self.tools.list_tools()),
        }
        declared = set(self.envelope.variables)
        return {name: text for name, text in values.items() if name in declared}

    def definition(self, task: str) -> Any:
        """The instantiated definition and its record (options, variables, variants) for *task*."""
        from fsm_llm.core.definitions.executable_instance import instantiate_envelope

        return instantiate_envelope(
            self.envelope,
            options=self.options(),
            variables=self.variables(task),
            variants=self.variants,
        )

    def run(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> RunResult:
        from fsm_llm.core.definitions.executable_instance import definition_digest
        from fsm_llm.engine.context import RunContext
        from fsm_llm.engine.executables.adapters import FsmBodyExecutable, FsmInstance

        definition, record = self.definition(task)
        executable = FsmBodyExecutable(self.envelope, approver=self.approver)
        instance = FsmInstance(
            executable, definition, record, definition_digest(definition)
        )
        result = instance.run(
            {"task": task, "agent_trace": []},
            context=RunContext(llm_interface=self.model, tools=self.tools),
        )
        status = result.status.value
        reason = result.reason.value if result.reason is not None else None
        calls = _graph_tool_calls(result.outputs.get("observations"))
        return RunResult(
            status=result.status,
            reason=result.reason,
            answer=result.answer or "",
            detail={
                "stop_reason": _STOP_REASON_OF.get(
                    (status, reason), f"{status}/{reason}"
                ),
                "trace": {
                    "tool_calls": [
                        {"tool_name": c.tool_name, "parameters": c.parameters}
                        for c in calls
                    ]
                },
            },
        )


def _is_graph_document(pattern: str | Path) -> bool:
    """True for the ``Path`` of a pattern document whose ``body.fsm`` is a template (a graph pattern)."""
    if isinstance(pattern, str):
        return False
    body = json.loads(pattern.read_text(encoding="utf-8")).get("body", {})
    return isinstance(body.get("fsm"), dict) and "template" in body["fsm"]


def graph_agent(
    pattern: str | Path,
    *,
    tools: ToolRegistry | None,
    approver: HumanInTheLoop | None,
    model: LLMInterface,
    config: Mapping[str, Any] | None = None,
    options: Mapping[str, Any] | None = None,
    callables: Mapping[str, Any] | None = None,
    variants: tuple[str, ...] = (),
) -> Any:
    """The agent that runs *pattern* with *tools* and *approver* (``run``).

    The seam of the graph conversion (plan 31d45e86): the ``react`` and ``reflexion`` files run on ``Agent``
    (plan f2de25c6 steps 1.2 and 3.1); another graph template (a pattern document whose ``body.fsm`` carries a
    ``template`` header, plan b6b24aef) runs on the ``GraphAgent`` prototype with the *variants* given; any
    other file or document runs on ``Agent``. *config* is the dict of ``Agent`` settings (``_config()``); a
    host callable of *callables* is the keyword of ``Agent`` that carries it.
    """
    settings = dict(config or _config())
    if not isinstance(pattern, str) and pattern.stem in _ON_AGENT:
        return Agent(
            pattern.stem,
            tools,
            hitl=approver,
            llm_interface=model,
            options=dict(options or {}) or None,
            **settings,
        )
    if not isinstance(pattern, str) and _is_graph_document(pattern):
        return GraphAgent(
            pattern,
            tools=tools,
            approver=approver,
            model=model,
            config=settings,
            variants=variants,
        )
    return Agent(
        _document(pattern),
        tools,
        hitl=approver,
        options=dict(options or {}) or None,
        llm_interface=model,
        **settings,
        **dict(callables or {}),
    )


#: The pattern stems ``graph_agent`` runs on ``Agent`` (react: step 1.2, reflexion: step 3.1).
_ON_AGENT = frozenset({"react", "reflexion"})

#: The patterns whose graph trace records the KEY names of a tool input, never the values (D-001 of plan b6b24aef).
_KEYS_ONLY = frozenset({"react", "reflexion"})


def graph_pattern_agent(
    path: Path,
    *,
    tools: ToolRegistry | None,
    approver: HumanInTheLoop | None,
    model: LLMInterface,
    config: Mapping[str, Any] | None = None,
    options: Mapping[str, Any] | None = None,
    **api_kwargs: Any,
) -> Any:
    """An ``Agent`` over the graph template at *path* (plan b6b24aef step 3: graph mode).

    The production seam of graph mode, built on a test fixture until step 5 ships the documents: the
    agent registers no handler, runs the template on the standard run with ``API(tools=, approver=)``
    and the ``approval`` variant under its own HITL predicate (``variants`` is not an argument).
    """
    return Agent(
        _document(path),
        tools,
        hitl=approver,
        options=dict(options or {}) or None,
        llm_interface=model,
        **dict(config or _config()),
        **api_kwargs,
    )


def run_pattern_graph_case(
    name: str,
    *,
    task: str | None = None,
    initial_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the graph row *name* of ``GRAPH_ROWS`` through ``Agent`` (graph mode).

    The same row as ``run_graph_row`` (same task, scripted model, tools and approver) on the production
    run path instead of ``GraphAgent``. Returns ``{"requests", "outcome", "texts", "result", "model"}``;
    ``result`` is the ``RunResult`` (``None`` for a run that raised) and ``model`` the
    ``ScriptedModel``.
    """
    document, tools, approver, max_iterations = GRAPH_ROWS[name]
    case = graph_script(name)
    model = ScriptedModel(case.tool, **case.script)
    holder: dict[str, Any] = {}
    with _frozen_today():
        agent = graph_pattern_agent(
            graph_doc(document),
            tools=tools(),
            approver=approver(),
            model=model,
            config=_config(max_iterations=max_iterations),
        )
        holder["agent"] = agent
        run_task = case.task if task is None else task
        result = None
        try:
            result = agent.run(run_task, dict(initial_context or {}) or None)
            outcome: Any = _outcome(result, keys_only=True)
        except Exception as exc:  # recorded, never propagated
            outcome = {"raised": type(exc).__name__, "error": exc}
    return {
        "requests": [_request_row(call, req) for call, req in model.log],
        "texts": [_request_text(call, req) for call, req in model.log],
        "outcome": outcome,
        "result": result,
        "model": model,
        "agent": agent,
    }


def _react(
    pattern: str | Path,
    *,
    tools: Callable[[], ToolRegistry] = _tools,
    approver: Callable[[], HumanInTheLoop | None] = lambda: None,
    max_iterations: int = 5,
    options: Mapping[str, Any] | None = None,
    variants: tuple[str, ...] = (),
) -> Callable[[ScriptedModel], Any]:
    """A ``Case.build`` for a react-family file through ``graph_agent`` (fresh tools per build)."""
    return lambda m: graph_agent(
        pattern,
        tools=tools(),
        approver=approver(),
        model=m,
        config=_config(max_iterations=max_iterations),
        options=options,
        variants=variants,
    )


#: The names of the preset rows: they sit in the graph golden next to ``GRAPH_ROWS``.
PRESET_ROWS: tuple[str, ...] = (
    "auto_memory",
    "auto_memory_floor",
    "auto_memory_stream",
    "verified_react_approval",
    "verified_react_rejected",
    "verified_react_retry",
    "verified_react_stream",
)


#: The names of the converted rows: they sit in the graph golden next to ``GRAPH_ROWS``.
CONVERTED_ROWS: tuple[str, ...] = (
    "maker_checker",
    "maker_checker_stream",
    "evaluator_optimizer",
    "evaluator_optimizer_stream",
    "prompt_chain",
    "prompt_chain_stream",
    "prompt_chain_ungated",
    "debate",
    "debate_personas",
    "debate_stream",
    "rewoo",
    "rewoo_semantic",
    "plan_execute",
    "plan_execute_empty",
    "plan_execute_semantic",
    "orchestrator",
    "adapt",
    "adapt_one_level",
    "self_consistency",
)


def agent_cases() -> dict[str, Case]:
    """The converted rows of the patterns ``Agent`` serves, built on ``Agent`` (plan f2de25c6 steps 3.1 to 3.4).

    The names are the rows of ``CONVERTED_ROWS`` (same task, scripted model and arguments), so each
    row compares with the same golden entry as the class run. The stream rows have no entry:
    ``Agent`` has no ``run_stream`` (D-007).
    """
    return {
        "maker_checker": Case(
            lambda m: Agent(
                "maker_checker",
                maker_instructions="make it",
                checker_instructions="check it",
                **_kw(m),
            )
        ),
        "evaluator_optimizer": Case(
            lambda m: Agent("evaluator_optimizer", evaluation_fn=_passing, **_kw(m))
        ),
        "prompt_chain": Case(lambda m: Agent("prompt_chain", chain=_chain(), **_kw(m))),
        "prompt_chain_ungated": Case(
            lambda m: Agent("prompt_chain", chain=_chain(gated=False), **_kw(m))
        ),
        "plan_execute": Case(
            lambda m: Agent("plan_execute", _tools(many=True), **_kw(m))
        ),
        "plan_execute_empty": Case(lambda m: Agent("plan_execute", None, **_kw(m))),
        "plan_execute_semantic": Case(
            lambda m: Agent("plan_execute", _semantic(), **_kw(m)), tool="t0"
        ),
        "orchestrator": Case(
            lambda m: Agent(
                "orchestrator",
                worker_factory=_worker_that_raises,
                **_kw(m),
            )
        ),
        "adapt": Case(lambda m: Agent("adapt", **_kw(m))),
        "adapt_one_level": Case(lambda m: Agent("adapt", max_depth=1, **_kw(m))),
        "self_consistency": Case(
            lambda m: Agent("self_consistency", num_samples=3, **_kw(m))
        ),
        "rewoo": Case(lambda m: Agent("rewoo", _tools(many=True), **_kw(m))),
        "rewoo_semantic": Case(
            lambda m: Agent("rewoo", _semantic(), **_kw(m)), tool="t0"
        ),
        "debate": Case(lambda m: Agent("debate", **_kw(m))),
        "debate_personas": Case(
            lambda m: Agent(
                "debate",
                max_rounds=2,
                proposer_persona="A cautious systems engineer",
                critic_persona="A bold product designer",
                judge_persona="A neutral technical editor",
                **_kw(m),
            )
        ),
    }


def _worker_that_raises(subtask: str) -> RunResult:
    """The ``worker_factory`` of the ``orchestrator`` row. On the parent it built ``AgentResult(answer="done")``
    with no status, which raised this ``ValueError`` for every subtask, so each worker ended as a ``Worker
    error`` entry and the golden (``pattern_request_bytes.json``) holds that text in its requests. The row
    keeps the failing worker byte for byte: the golden is the parent's and is never regenerated."""
    raise ValueError("AgentResult needs a status or a stop_reason: give one of them")


def _verified_on_agent(m: ScriptedModel, *, accept_from: int) -> Agent:
    return Agent(
        "verified_react",
        _tools(),
        max_iterations=5,
        model="mock-model",
        verification_fn=_rejecting(accept_from),
        llm_interface=m,
        max_verify_retries=1,
    )


def _memory_on_agent(m: ScriptedModel, floor: float = 0.0) -> Agent:
    return Agent(
        "auto_memory",
        _tools(),
        memory=_memory_store(),
        recall_min_score=floor,
        **_kw(m),
    )


def preset_agent_cases() -> dict[str, Case]:
    """The preset rows of ``PRESET_ROWS`` that have no stream, built on ``Agent`` (plan f2de25c6 step 4.1).

    Same task, scripted model and arguments as ``_preset_cases``, so each row compares with the same golden
    entry (``pattern_graph_request_bytes.json``) as the class run: the very requests and outcome through the
    hook seam of ``run_hooks.drive`` (verify and retry, recall and remember)."""
    return {
        "verified_react_retry": Case(lambda m: _verified_on_agent(m, accept_from=2)),
        "verified_react_rejected": Case(
            lambda m: _verified_on_agent(m, accept_from=99)
        ),
        "auto_memory": Case(_memory_on_agent, extra=_stored),
        "verified_react_approval": Case(
            lambda m: Agent(
                "verified_react", _tools(flagged=True), hitl=_hitl(), **_kw(m)
            )
        ),
        "auto_memory_floor": Case(lambda m: _memory_on_agent(m, 0.82), extra=_stored),
    }


def run_case(name: str) -> dict[str, Any]:
    """Run the row *name* of ``agent_cases``, ``_base_cases`` or ``preset_agent_cases`` once: ``{"handlers",
    "requests", "outcome", "texts"}`` (every row runs on ``Agent``; a stream row has none, D-007)."""
    return _run({**_cases(), **agent_cases(), **preset_agent_cases()}[name])


def _base_cases() -> dict[str, Case]:
    """The rows of the handler golden (``pattern_request_bytes.json``, ``pattern_handler_order.json``): the
    parallel ``react`` and ``native_fc``, run on ``Agent`` (plan f2de25c6 steps 3.4, 4.2 and 7.1)."""
    return {
        "parallel_react": Case(
            lambda m: Agent("parallel_react", _tools(many=True), **_kw(m))
        ),
        "native_fc": Case(lambda m: _native_agent(), native=True),
    }


def _native_agent() -> Any:
    from tests.test_fsm_llm_agents import test_native_fc_golden as golden

    return Agent("native_fc", golden._registry(), model="gpt-4o-mini", max_iterations=5)


CASES = _cases


def handler_tuple(handler: Any) -> list[Any]:
    """The comparable shape of one registered handler (JSON friendly, sorted sets)."""
    return [
        handler.name,
        sorted(t.value for t in (handler.timings or ())),
        sorted(handler.states),
        sorted(handler.target_states),
        sorted(handler.updated_keys),
        handler.priority,
    ]


def _label(call: str, request: dict[str, Any]) -> str:
    """A short readable name of one request, for a diff of the fixture."""
    if call == "extract_field":
        return f"field:{request.get('field_name')}"
    if call == "extract_bulk_data":
        return "bulk"
    return "reply"


def _request_row(call: str, request: dict[str, Any]) -> dict[str, str]:
    text = normalise(json.dumps(request, sort_keys=True, ensure_ascii=True))
    return {
        "call": call,
        "label": _label(call, request),
        "sha256": hashlib.sha256(text.encode()).hexdigest(),
    }


def _request_text(call: str, request: dict[str, Any]) -> dict[str, Any]:
    """The normalised request itself (the text ``_request_row`` hashes), for a structural diff."""
    text = normalise(json.dumps(request, sort_keys=True, ensure_ascii=True))
    return {"call": call, "label": _label(call, request), "request": json.loads(text)}


def _outcome(result: RunResult, *, keys_only: bool = False) -> dict[str, Any]:
    """The record of a run the goldens pin: answer, status, stop reason (``"None"`` for a value stop that
    carries none) and the tool calls (the KEY names of an input when *keys_only*, a graph trace's rule)."""
    return {
        "answer": normalise(str(result.answer or "")),
        "status": str(result.status.value),
        "stop_reason": str(result.detail.get("stop_reason")),
        "tools": [
            [c.tool_name, list(c.parameters) if keys_only else c.parameters]
            for c in tool_calls(result)
        ],
    }


def make_model(case: Case) -> ScriptedModel:
    """The scripted model of *case* (its tool name and its ``script`` options)."""
    return ScriptedModel(case.tool, **case.script)


def _run(case: Case) -> dict[str, Any]:
    """Run *case* once: handlers, request hashes and outcome (the body of ``run_case``).

    The handlers are the ones the run registered on its ``API`` (one list per ``API`` built, read through
    ``spied(on_api=)``)."""
    model = make_model(case)
    seen: list[list[Any]] = []
    with _frozen_today():
        if case.native:
            result_or_error, agent = _run_native(case, seen)
            requests: list[dict[str, str]] = []
            texts: list[dict[str, Any]] = []
        else:
            agent = case.build(model)
            try:
                with spied(
                    on_api=lambda api: seen.append(
                        [handler_tuple(h) for h in api.handler_system.handlers]
                    )
                ):
                    result_or_error = agent.run(case.task)
            except Exception as exc:  # recorded, never propagated
                result_or_error = {"raised": type(exc).__name__}
            requests = [_request_row(call, req) for call, req in model.log]
            texts = [_request_text(call, req) for call, req in model.log]
    outcome = (
        result_or_error
        if isinstance(result_or_error, dict)
        else _outcome(result_or_error, keys_only=_keys_only(agent))
    )
    if case.extra is not None and not case.native:
        outcome = {**outcome, **case.extra(agent)}
    return {
        "handlers": seen[0] if len(seen) == 1 else seen,
        "requests": requests,
        "outcome": outcome,
        "texts": texts,
    }


def _keys_only(agent: Any) -> bool:
    """True for an agent of a pattern whose graph trace holds the key names of a tool input only."""
    envelope = getattr(agent, "envelope", None)
    return (
        getattr(envelope, "id", None) in _KEYS_ONLY
        or getattr(agent, "_agent_type", None) == "reasoning_react"
    )


def run_graph_case(
    pattern: str | Path,
    *,
    tools: Callable[[], ToolRegistry] = _tools,
    approver: Callable[[], HumanInTheLoop | None] = lambda: None,
    task: str = _TASK,
    tool: str = "search",
    script: Mapping[str, Any] | None = None,
    max_iterations: int = 5,
    options: Mapping[str, Any] | None = None,
    variants: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Run the pattern file *pattern* once on a scripted model: ``{"requests", "outcome"}``.

    ``tools`` and ``approver`` are factories (a fresh registry and approver per run, as ``Case``
    builds are); ``tool`` and ``script`` configure the ``ScriptedModel``. The result has the shape of
    ``run_case`` without the handlers (a graph has none), so the same golden row compares both paths.
    """
    case = Case(
        _react(
            pattern,
            tools=tools,
            approver=approver,
            max_iterations=max_iterations,
            options=options,
            variants=variants,
        ),
        task=task,
        tool=tool,
        script=script or {},
    )
    run = _run(case)
    return {
        "requests": run["requests"],
        "outcome": run["outcome"],
        "texts": run["texts"],
    }


#: The graph rows: ``row -> (graph document, tools factory, approver factory, max_iterations)``. The model of a
#: row is ``graph_script(row)``. A row has the name of the handler row it was compared with before step 5
#: (frozen in ``graph_mode_expected.json``): the same task, scripted model, tools and approver. The graph
#: golden (``graph_request_bytes``) holds one entry per row.
GRAPH_ROWS: dict[
    str, tuple[str, Callable[[], ToolRegistry], Callable[[], Any], int]
] = {
    "react": ("react", lambda: _tools(many=True), lambda: None, 5),
    "react_approval": ("react_approval", lambda: _tools(flagged=True), _hitl, 5),
    "react_denied": ("react_approval", lambda: _tools(flagged=True), _denying, 5),
    "react_stall": ("react", _tools, lambda: None, 5),
    "react_forced_stop": ("react", _tools, lambda: None, 3),
    "react_unknown_tool": ("react", _tools, lambda: None, 5),
    "react_empty_input": ("react", _tools, lambda: None, 5),
    "react_timed_out_tool": ("react", _slow_tools, lambda: None, 5),
    "reflexion": ("reflexion", lambda: _tools(many=True), lambda: None, 5),
    "reflexion_approval": (
        "reflexion_approval",
        lambda: _tools(flagged=True),
        _hitl,
        5,
    ),
    "reflexion_denied": (
        "reflexion_approval",
        lambda: _tools(flagged=True),
        _denying,
        5,
    ),
    "reflexion_stall": ("reflexion", _tools, lambda: None, 5),
    "reflexion_forced_stop": ("reflexion", _tools, lambda: None, 3),
    "reflexion_unknown_tool": ("reflexion", _tools, lambda: None, 5),
    "reflexion_empty_input": ("reflexion", _tools, lambda: None, 5),
    "reflexion_timed_out_tool": ("reflexion", _slow_tools, lambda: None, 5),
}


@dataclass(frozen=True)
class RowScript:
    """What a graph row asks of its scripted model: the task, the tool name it answers and its options."""

    task: str = _TASK
    tool: str = "search"
    script: Mapping[str, Any] = field(default_factory=dict)


_NEVER_ENDS = {"terminate_at": None, "pass_at": None}
#: The scripted model of each row beyond the default (a tool named ``search``, the first answers): the
#: stall (a model that names no tool and never ends), a forced stop (never ends), an unknown tool name, an
#: empty tool input (recovered from the task), the rest default. The names are the rows of ``GRAPH_ROWS``;
#: the handler-path rows they were written for are frozen in ``graph_mode_expected.json``.
_ROW_SCRIPTS: dict[str, RowScript] = {
    **{
        f"{p}_stall": RowScript(tool="none", script=_NEVER_ENDS)
        for p in ("react", "reflexion")
    },
    **{
        f"{p}_forced_stop": RowScript(script=_NEVER_ENDS)
        for p in ("react", "reflexion")
    },
    **{f"{p}_unknown_tool": RowScript(tool="ghost") for p in ("react", "reflexion")},
    **{
        f"{p}_empty_input": RowScript(script={"tool_input": {}})
        for p in ("react", "reflexion")
    },
}


def graph_script(name: str) -> RowScript:
    """The task, tool name and scripted-model options of the row *name* of ``GRAPH_ROWS``."""
    if name not in GRAPH_ROWS:
        raise KeyError(name)
    return _ROW_SCRIPTS.get(name, RowScript())


def run_graph_row(name: str) -> dict[str, Any]:
    """Run the graph row *name* of ``GRAPH_ROWS``: ``{"requests", "outcome", "texts"}``.

    The task, tool name and script are those of ``graph_script(name)`` (the ones the handler row of the
    same name was recorded with). A name that is no row is a ``KeyError``.
    """
    document, tools, approver, max_iterations = GRAPH_ROWS[name]
    case = graph_script(name)
    return run_graph_case(
        graph_doc(document),
        tools=tools,
        approver=approver,
        task=case.task,
        tool=case.tool,
        script=case.script,
        max_iterations=max_iterations,
        variants=graph_variants(document),
    )


def graph_request_bytes() -> dict[str, Any]:
    """``row -> {requests, outcome}`` of one scripted graph run: the graph request-byte golden.

    Written by ``python -m tests.executables_corpus --write`` (``tests/fixtures/executables/
    pattern_graph_request_bytes.json``); never edited by hand. The graph form's OWN golden: the rows
    that differ from the handler path differ by the named differences of ``tests/graph_differences.py``.
    """
    out = {}
    for name in GRAPH_ROWS:
        run = run_graph_row(name)
        out[name] = {"requests": run["requests"], "outcome": run["outcome"]}
    # the hook presets and the converted patterns, run on ``Agent`` (a stream row has no run: D-007)
    for name in (*PRESET_ROWS, *CONVERTED_ROWS):
        if name.endswith("_stream"):
            continue
        run = run_case(name)
        out[name] = {"requests": run["requests"], "outcome": run["outcome"]}
    return out


def _run_native(case: Case, seen: list[list[Any]]) -> tuple[Any, Any]:
    from tests.test_fsm_llm_agents import test_native_fc_golden as golden

    recorder = golden._Recorder(
        [golden._calls(golden._PARIS), golden._final("It is sunny in Paris.")]
    )
    agent = case.build(ScriptedModel())
    with (
        mock.patch(golden._BINDINGS[0], recorder),
        mock.patch(golden._BINDINGS[1], recorder),
        spied(
            on_api=lambda api: seen.append(
                [handler_tuple(h) for h in api.handler_system.handlers]
            )
        ),
    ):
        result = agent.run("What is the weather in Paris?")
    return result, agent


def handler_order() -> dict[str, Any]:
    """``case -> the handlers of one run in execution order``: the handler-order fixture."""
    return {name: run_case(name)["handlers"] for name in _cases()}


def request_bytes() -> dict[str, Any]:
    """``case -> {requests, outcome}`` of one scripted run: the request-byte fixture.

    ``native_fc`` is left out: ``test_native_fc_golden.py`` pins its bytes.
    """
    out = {}
    for name, case in _cases().items():
        if not case.native:
            run = run_case(name)
            out[name] = {"requests": run["requests"], "outcome": run["outcome"]}
    return out
