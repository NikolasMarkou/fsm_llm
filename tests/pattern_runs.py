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
- ``GraphAgent.run(task)`` returns a ``GraphResult`` with the fields ``_outcome`` reads. Three outcome
  fields are DERIVED because a ``RunResult`` cannot hold them: ``stop_reason`` (from the terminal ``result``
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
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from fsm_llm import agents as A
from fsm_llm.agents.base.agent import BaseAgent
from fsm_llm.agents.constants import Defaults as _Defaults
from fsm_llm.agents.definitions import AgentConfig, ChainStep, EvaluationResult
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

    ``stream`` runs ``run_stream`` instead of ``run`` (the outcome is then the normalised chunks);
    ``extra(agent)`` adds fields to the outcome after the run (what a memory backend stored).
    """

    build: Callable[[ScriptedModel], Any]
    task: str = _TASK
    tool: str = "search"
    native: bool = False
    stream: bool = False
    extra: Callable[[BaseAgent], dict[str, Any]] | None = None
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


def _config(model: str = "mock-model", max_iterations: int = 5) -> AgentConfig:
    return AgentConfig(max_iterations=max_iterations, model=model)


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
    return {"config": _config(), "llm_interface": model}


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


def _stored(agent: BaseAgent) -> dict[str, Any]:
    """What the auto-memory store holds after the run (the remember text)."""
    store = agent.memory  # type: ignore[attr-defined]
    return {
        "memory": sorted(text for text, _score, _meta in store.search("alpha", k=50))
    }


def _verified(m: ScriptedModel, *, accept_from: int, **kw: Any) -> BaseAgent:
    config = AgentConfig(
        max_iterations=5, model="mock-model", verification_fn=_rejecting(accept_from)
    )
    return A.VerifiedReactAgent(
        _tools(), config=config, llm_interface=m, max_verify_retries=1, **kw
    )


def _memory_agent(m: ScriptedModel, floor: float = 0.0) -> BaseAgent:
    return A.AutoMemoryReactAgent(
        _tools(), memory=_memory_store(), recall_min_score=floor, **_kw(m)
    )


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


@dataclass(frozen=True)
class GraphResult:
    """What ``GraphAgent.run`` returns: the fields ``_outcome`` reads (see the module docstring)."""

    answer: str
    status: str
    stop_reason: str
    trace: Any


def _graph_tool_calls(observations: Any) -> list[Any]:
    """The tool calls a graph run made, parsed from its ``observations`` lines (name and parameters)."""
    calls = []
    for line in observations if isinstance(observations, list) else []:
        found = _OBSERVATION_LINE.match(str(line))
        if found is not None:
            calls.append(
                SimpleNamespace(
                    tool_name=found.group(1),
                    parameters=ast.literal_eval(found.group(2)),
                )
            )
    return calls


class GraphAgent:
    """A graph template run through ``FsmBodyExecutable`` machinery (the graph twin of ``PatternAgent``).

    Interface contract: ``GraphAgent(path, *, tools, approver, model, config, variants=())``; ``run(task)``
    returns a ``GraphResult`` and never keeps state between runs (a fresh instance per run). The document is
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
        config: AgentConfig,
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
            "max_iterations": self.config.max_iterations,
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
    ) -> GraphResult:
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
        return GraphResult(
            answer=result.answer or "",
            status=status,
            stop_reason=_STOP_REASON_OF.get((status, reason), f"{status}/{reason}"),
            trace=SimpleNamespace(
                tool_calls=_graph_tool_calls(result.outputs.get("observations"))
            ),
        )

    def run_stream(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> Any:
        raise NotImplementedError("a graph run has no stream path yet")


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
    config: AgentConfig | None = None,
    options: Mapping[str, Any] | None = None,
    callables: Mapping[str, Any] | None = None,
    variants: tuple[str, ...] = (),
) -> Any:
    """The agent that runs *pattern* with *tools* and *approver* (``run`` and ``run_stream``).

    The seam of the graph conversion (plan 31d45e86): a pattern name or pattern document runs on
    ``PatternAgent`` and the handler library; a graph template (a pattern document whose ``body.fsm``
    carries a ``template`` header, plan b6b24aef) runs on ``GraphAgent`` with the *variants* given. The
    signature is the same, so a row built on it compares the two paths unchanged.
    """
    if not isinstance(pattern, str) and pattern.stem in _ON_AGENT:
        # the react and reflexion rows run on the one engine body (plan f2de25c6 steps 1.2 and 3.1) and
        # read the ``AgentResult`` surface; the other graph templates stay on the prototype
        return _ON_AGENT[pattern.stem](
            tools,
            config or _config(),
            hitl=approver,
            llm_interface=model,
            options=dict(options or {}),
        )
    if not isinstance(pattern, str) and _is_graph_document(pattern):
        return GraphAgent(
            pattern,
            tools=tools,
            approver=approver,
            model=model,
            config=config or _config(),
            variants=variants,
        )
    from fsm_llm.agents.pattern_agent import PatternAgent

    return PatternAgent(
        _document(pattern),
        tools=tools,
        config=config or _config(),
        hitl=approver,
        options=dict(options or {}),
        callables=dict(callables or {}),
        llm_interface=model,
    )


class _ViaAgent(A.AgentResult):
    """An ``AgentResult`` built from the ``RunResult`` of an ``Agent`` run."""


class _ViaGraphAgent(_ViaAgent):
    """A ``_ViaAgent`` of the react family: its trace holds the key names of a tool input, never the values
    (``input_values_dropped``, plan b6b24aef D-001), so a row reads them as a list of names."""


class PatternOnAgent:
    """The constructor and the result surface of a pattern class over ``Agent`` (plan f2de25c6 steps 1.2, 3).

    A proof tool of the strangler: the HITL, trust and byte rows that build a pattern class and read an
    ``AgentResult`` run unchanged on the engine body through a subclass (``ReactOnAgent``,
    ``ReflexionOnAgent``, ``RewooOnAgent``, ``DebateOnAgent``, ``MakerCheckerOnAgent``,
    ``EvaluatorOptimizerOnAgent``): each takes the constructor of the class it stands for and builds
    ``Agent(<pattern>, ...)`` (the config fields the caller set become keywords; an API keyword ``Agent``
    has no home for, such as ``handler_timeout``, is the ``TypeError`` of ``Agent`` itself, so a row that
    needs one fails visibly). ``run(task, initial_context=None)`` returns an ``AgentResult`` built from the
    ``RunResult`` (``final_context`` is ``outputs``); an engine stop that has no stop reason (a spent budget
    or a cancel, the VALUES of D-004) keeps its ``status`` and ``reason``. Other attributes are the agent's.
    ``run_stream`` is not built (D-007): a stream row stays on the class.
    """

    #: True for the react family, whose graph trace holds the key names of a tool input only
    keys_only_parameters = False

    def _build(
        self,
        pattern: str,
        tools: ToolRegistry | None,
        config: AgentConfig | None,
        *,
        hitl: HumanInTheLoop | None = None,
        options: Mapping[str, Any] | None = None,
        **keywords: Any,
    ) -> None:
        from fsm_llm.agents.agent import Agent

        # `Agent` has no `handler_error_mode` (D-023: a graph registers no handler of its own), so the one
        # value it always has is accepted here and any other reaches `Agent` as the `TypeError` it is
        if (
            str(
                getattr(
                    keywords.get("handler_error_mode"),
                    "value",
                    keywords.get("handler_error_mode"),
                )
            )
            == "continue"
        ):
            keywords.pop("handler_error_mode")
        settings: dict[str, Any] = {}
        if config is not None:
            for name in config.model_fields_set:
                if name in _AGENT_SETTINGS:
                    settings[name] = getattr(config, name)
        self.agent = Agent(
            pattern,
            tools,
            hitl=hitl,
            options=dict(options or {}) or None,
            **settings,
            **keywords,
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["agent"], name)

    def _on_loop_iteration(
        self, api: Any, conversation_id: str, iteration: int
    ) -> None:
        """What a row replaces to see every step (the hook of ``PatternAgent``): called before each step."""

    def _create_api(self, fsm_def: dict[str, Any]) -> Any:
        """What a row replaces to see the FSM of the run (the API factory of ``PatternAgent``): called with the
        definition as a dict before the run starts; its result is not used."""

    def run(
        self, task: str, initial_context: dict[str, Any] | None = None
    ) -> A.AgentResult:
        from fsm_llm.engine.executables.adapters import FsmInstance

        adapter = self

        class Spy(FsmInstance):
            async def arun(self, inputs: Any, *, setup: Any = None, **kw: Any) -> Any:
                adapter._create_api(
                    self.definition.model_dump(mode="json", exclude_none=True)
                )

                def wrapped(api: Any) -> Any:
                    hook = setup(api) if setup is not None else None

                    def before(conversation_id: str, step: int) -> None:
                        if hook is not None:
                            hook(conversation_id, step)
                        adapter._on_loop_iteration(api, conversation_id, step)

                    return before

                return await super().arun(inputs, setup=wrapped, **kw)

        with mock.patch("fsm_llm.agents.agent.FsmInstance", Spy):
            result = self.agent.run(task, initial_context)
        return self.as_agent_result(result)

    def as_agent_result(self, result: RunResult) -> A.AgentResult:
        """The ``AgentResult`` view of *result* (the fields ``ReactAgent`` rows read)."""
        from fsm_llm.agents.constants import StopReason
        from fsm_llm.agents.definitions import AgentTrace

        detail = result.detail
        stop = detail.get("stop_reason")
        fields: dict[str, Any] = {
            "answer": result.answer or "",
            "final_context": dict(result.outputs),
            "structured_output": self.agent.parsed(result),
            "trace": AgentTrace(**detail["trace"])
            if "trace" in detail
            else AgentTrace(),
        }
        via = _ViaGraphAgent if self.keys_only_parameters else _ViaAgent
        if stop is not None:
            return via(stop_reason=StopReason.from_string(stop), **fields)
        return via(status=result.status, reason=result.reason, **fields)


class ReactOnAgent(PatternOnAgent):
    """``ReactAgent(tools, config=None, hitl=None, use_classification=False, **api_kwargs)`` over ``Agent``."""

    keys_only_parameters = True

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        hitl: HumanInTheLoop | None = None,
        use_classification: bool = False,
        options: Mapping[str, Any] | None = None,
        **api_kwargs: Any,
    ) -> None:
        self._build(
            "react",
            tools,
            config,
            hitl=hitl,
            options={
                **(options or {}),
                **({"classification": True} if use_classification else {}),
            },
            **api_kwargs,
        )


class ReflexionOnAgent(PatternOnAgent):
    """``ReflexionAgent(tools, config=None, max_reflections=3, hitl=None, **api_kwargs)`` over ``Agent``."""

    keys_only_parameters = True

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        max_reflections: int | None = None,
        hitl: HumanInTheLoop | None = None,
        options: Mapping[str, Any] | None = None,
        **api_kwargs: Any,
    ) -> None:
        if max_reflections is not None:
            api_kwargs["max_reflections"] = max_reflections
        self._build(
            "reflexion", tools, config, hitl=hitl, options=options, **api_kwargs
        )


class VerifiedReactOnAgent(PatternOnAgent):
    """``VerifiedReactAgent(tools, config=None, hitl=None, use_classification=False, max_verify_retries=1,
    **api_kwargs)`` over ``Agent`` (the verifier and the reflection cadence are ``config`` fields, handed on as
    the ``verification_fn`` and ``reflect_every_n`` keywords)."""

    keys_only_parameters = (
        False  # the preset golden holds the placeholder dict of each input
    )

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        hitl: HumanInTheLoop | None = None,
        use_classification: bool = False,
        options: Mapping[str, Any] | None = None,
        max_verify_retries: int = 1,
        **api_kwargs: Any,
    ) -> None:
        self._build(
            "verified_react",
            tools,
            config,
            hitl=hitl,
            options={
                **(options or {}),
                **({"classification": True} if use_classification else {}),
            },
            max_verify_retries=max_verify_retries,
            **api_kwargs,
        )


class AutoMemoryOnAgent(PatternOnAgent):
    """``AutoMemoryReactAgent(tools, config=None, hitl=None, memory=None, recall_k=3, recall_min_score=0.25,
    auto_remember=True, remember_only_on_success=False, enable_respond=True, **api_kwargs)`` over ``Agent``
    (the class default store is a new ``SemanticMemoryStore``; ``Agent`` has the same default)."""

    keys_only_parameters = (
        False  # the preset golden holds the placeholder dict of each input
    )

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        hitl: HumanInTheLoop | None = None,
        memory: Any = None,
        recall_k: int = 3,
        recall_min_score: float = 0.25,
        auto_remember: bool = True,
        remember_only_on_success: bool = False,
        enable_respond: bool = True,
        options: Mapping[str, Any] | None = None,
        **api_kwargs: Any,
    ) -> None:
        from fsm_llm.agents import SemanticMemoryStore

        self.memory = memory if memory is not None else SemanticMemoryStore()
        self._build(
            "auto_memory",
            tools,
            config,
            hitl=hitl,
            options=options,
            memory=self.memory,
            recall_k=recall_k,
            recall_min_score=recall_min_score,
            auto_remember=auto_remember,
            remember_only_on_success=remember_only_on_success,
            enable_respond=enable_respond,
            **api_kwargs,
        )


class NativeFcOnAgent(PatternOnAgent):
    """``NativeFunctionCallingReactAgent(tools, config=None, system_policy=None, *, seed=None, **api_kwargs)``
    over ``Agent`` (``force_final_tool`` and ``output_schema`` are ``config`` fields, handed on as keywords;
    ``system_policy`` and ``seed`` are keywords of ``Agent``)."""

    def __init__(
        self,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        system_policy: str | None = None,
        *,
        seed: int | None = None,
        **api_kwargs: Any,
    ) -> None:
        if system_policy is not None:
            api_kwargs["system_policy"] = system_policy
        if seed is not None:
            api_kwargs["seed"] = seed
        self._build("native_fc", tools, config, **api_kwargs)


class ReasoningReactOnAgent(PatternOnAgent):
    """``ReasoningReactAgent(tools, config=None, hitl=None, reasoning_model=None, registry=None, **api_kwargs)``
    over ``Agent("reasoning_react")`` (the registry that serves the solve is ``reasoning_registry``: ``registry``
    of ``Agent`` is not a keyword, the one name does not serve two jobs)."""

    keys_only_parameters = True

    def __init__(
        self,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        hitl: HumanInTheLoop | None = None,
        reasoning_model: str | None = None,
        registry: Any = None,
        **api_kwargs: Any,
    ) -> None:
        if reasoning_model is not None:
            api_kwargs["reasoning_model"] = reasoning_model
        if registry is not None:
            api_kwargs["reasoning_registry"] = registry
        self._build("reasoning_react", tools, config, hitl=hitl, **api_kwargs)


class RewooOnAgent(PatternOnAgent):
    """``REWOOAgent(tools, config=None, **api_kwargs)`` over ``Agent``."""

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        **api_kwargs: Any,
    ) -> None:
        self._build("rewoo", tools, config, **api_kwargs)


class DebateOnAgent(PatternOnAgent):
    """``DebateAgent(config=None, num_rounds=3, proposer_persona="", critic_persona="", judge_persona="",
    **api_kwargs)`` over ``Agent`` (``num_rounds`` is ``max_rounds``, the one rename of the pattern)."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        num_rounds: int | None = None,
        proposer_persona: str = "",
        critic_persona: str = "",
        judge_persona: str = "",
        **api_kwargs: Any,
    ) -> None:
        if num_rounds is not None:
            api_kwargs["max_rounds"] = num_rounds
        self._build(
            "debate",
            None,
            config,
            proposer_persona=proposer_persona,
            critic_persona=critic_persona,
            judge_persona=judge_persona,
            **api_kwargs,
        )


class MakerCheckerOnAgent(PatternOnAgent):
    """``MakerCheckerAgent(maker_instructions, checker_instructions, config=None, max_revisions=3,
    quality_threshold=0.7, **api_kwargs)`` over ``Agent``."""

    def __init__(
        self,
        maker_instructions: str,
        checker_instructions: str,
        config: AgentConfig | None = None,
        max_revisions: int | None = None,
        quality_threshold: float | None = None,
        **api_kwargs: Any,
    ) -> None:
        if max_revisions is not None:
            api_kwargs["max_revisions"] = max_revisions
        if quality_threshold is not None:
            api_kwargs["quality_threshold"] = quality_threshold
        self._build(
            "maker_checker",
            None,
            config,
            maker_instructions=maker_instructions,
            checker_instructions=checker_instructions,
            **api_kwargs,
        )


class EvaluatorOptimizerOnAgent(PatternOnAgent):
    """``EvaluatorOptimizerAgent(evaluation_fn, config=None, max_refinements=3, evaluation_context_keys=(),
    **api_kwargs)`` over ``Agent``."""

    def __init__(
        self,
        evaluation_fn: Callable[[str, dict[str, Any]], Any],
        config: AgentConfig | None = None,
        max_refinements: int | None = None,
        evaluation_context_keys: Sequence[str] | None = None,
        **api_kwargs: Any,
    ) -> None:
        if max_refinements is not None:
            api_kwargs["max_refinements"] = max_refinements
        if evaluation_context_keys is not None:
            api_kwargs["evaluation_context_keys"] = list(evaluation_context_keys)
        self._build(
            "evaluator_optimizer",
            None,
            config,
            evaluation_fn=evaluation_fn,
            **api_kwargs,
        )


class PlanExecuteOnAgent(PatternOnAgent):
    """``PlanExecuteAgent(tools=None, config=None, max_replans=2, **api_kwargs)`` over ``Agent``."""

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        max_replans: int | None = None,
        **api_kwargs: Any,
    ) -> None:
        if max_replans is not None:
            api_kwargs["max_replans"] = max_replans
        self._build("plan_execute", tools, config, **api_kwargs)


class PromptChainOnAgent(PatternOnAgent):
    """``PromptChainAgent(chain, config=None, validation_context_keys=(), **api_kwargs)`` over ``Agent``."""

    def __init__(
        self,
        chain: list[ChainStep],
        config: AgentConfig | None = None,
        validation_context_keys: Sequence[str] | None = None,
        **api_kwargs: Any,
    ) -> None:
        if validation_context_keys is not None:
            api_kwargs["validation_context_keys"] = list(validation_context_keys)
        self._build("prompt_chain", None, config, chain=chain, **api_kwargs)


class OrchestratorOnAgent(PatternOnAgent):
    """``OrchestratorAgent(worker_factory=None, tools=None, config=None, max_workers=5, **api_kwargs)`` over
    ``Agent``."""

    def __init__(
        self,
        worker_factory: Callable[[str], Any] | None = None,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        max_workers: int | None = None,
        **api_kwargs: Any,
    ) -> None:
        if max_workers is not None:
            api_kwargs["max_workers"] = max_workers
        if worker_factory is not None:
            api_kwargs["worker_factory"] = worker_factory
        self._build("orchestrator", tools, config, **api_kwargs)


class AdaptOnAgent(PatternOnAgent):
    """``ADaPTAgent(tools=None, config=None, max_depth=3, **api_kwargs)`` over ``Agent``."""

    def __init__(
        self,
        tools: ToolRegistry | None = None,
        config: AgentConfig | None = None,
        max_depth: int | None = None,
        **api_kwargs: Any,
    ) -> None:
        if max_depth is not None:
            api_kwargs["max_depth"] = max_depth
        self._build("adapt", tools, config, **api_kwargs)


class SelfConsistencyOnAgent(PatternOnAgent):
    """``SelfConsistencyAgent(config=None, num_samples=5, aggregation_fn=None, max_workers=1, **api_kwargs)``
    over ``Agent``."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        num_samples: int = _Defaults.NUM_SAMPLES,
        aggregation_fn: Callable[[list[str]], str] | None = None,
        max_workers: int = 1,
        **api_kwargs: Any,
    ) -> None:
        if aggregation_fn is not None:
            api_kwargs["aggregation_fn"] = aggregation_fn
        self._build(
            "self_consistency",
            None,
            config,
            num_samples=num_samples,
            max_workers=max_workers,
            **api_kwargs,
        )


class ParallelReactOnAgent(PatternOnAgent):
    """``ParallelReactAgent(tools, config=None, max_parallel=4, **api_kwargs)`` over ``Agent``."""

    def __init__(
        self,
        tools: ToolRegistry,
        config: AgentConfig | None = None,
        max_parallel: int | None = None,
        **api_kwargs: Any,
    ) -> None:
        if max_parallel is not None:
            api_kwargs["max_parallel"] = max_parallel
        self._build("parallel_react", tools, config, **api_kwargs)


#: The pattern stems ``graph_agent`` runs on ``Agent`` (react: step 1.2, reflexion: step 3.1).
_ON_AGENT: dict[str, Callable[..., PatternOnAgent]] = {
    "react": ReactOnAgent,
    "reflexion": ReflexionOnAgent,
}

#: The ``AgentConfig`` fields ``PatternOnAgent`` hands to ``Agent`` when the caller set them.
_AGENT_SETTINGS = frozenset(
    {
        "model",
        "max_iterations",
        "timeout_seconds",
        "temperature",
        "max_tokens",
        "max_history_size",
        "enable_prompt_cache",
        "output_schema",
        "transition_config",
        "instructions",
        "auto_summarize_after",
        "verification_fn",
        "reflect_every_n",
        "force_final_tool",
    }
)


def graph_pattern_agent(
    path: Path,
    *,
    tools: ToolRegistry | None,
    approver: HumanInTheLoop | None,
    model: LLMInterface,
    config: AgentConfig | None = None,
    options: Mapping[str, Any] | None = None,
    **api_kwargs: Any,
) -> Any:
    """A ``PatternAgent`` over the graph template at *path* (plan b6b24aef step 3: graph mode).

    The production seam of graph mode, built on a test fixture until step 5 ships the documents: the
    agent registers no handler, runs the template on the standard run with ``API(tools=, approver=)``
    and the ``approval`` variant under its own HITL predicate (``variants`` is not an argument).
    """
    from fsm_llm.agents.pattern_agent import PatternAgent

    return PatternAgent(
        _document(path),
        tools=tools,
        config=config or _config(),
        hitl=approver,
        options=dict(options or {}),
        llm_interface=model,
        **api_kwargs,
    )


def run_pattern_graph_case(
    name: str,
    *,
    task: str | None = None,
    stream: bool = False,
    initial_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the graph row *name* of ``GRAPH_ROWS`` through ``PatternAgent`` graph mode.

    The same row as ``run_graph_row`` (same task, scripted model, tools and approver) on the production
    run path instead of ``GraphAgent``. Returns ``{"requests", "outcome", "texts", "result", "model"}``;
    ``result`` is the ``AgentResult`` (``None`` for a stream or a run that raised) and ``model`` the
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
            if stream:
                outcome: Any = {
                    "chunks": [normalise(c) for c in agent.run_stream(run_task)]
                }
            else:
                result = agent.run(run_task, dict(initial_context or {}) or None)
                outcome = _outcome(result)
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
) -> Callable[[ScriptedModel], BaseAgent]:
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


def _preset_cases() -> dict[str, Case]:
    """The hook presets as GRAPH runs (plan 791517ca, step 3): ``VerifiedReactAgent`` and
    ``AutoMemoryReactAgent`` extend the graph ``react`` and keep their run hooks as driver seams.

    These seven rows were handler rows of ``pattern_request_bytes.json`` and ``pattern_handler_order.json``
    until step 3; the handler run of each is frozen in ``tests/fixtures/executables/preset_handler_rows.json``
    (a ``git archive`` of the parent, ``tests/preset_handler_rows.py``) and the graph run is their own golden,
    ``pattern_graph_request_bytes.json`` (``graph_request_bytes``)."""
    return {
        "verified_react_retry": Case(lambda m: _verified(m, accept_from=2)),
        "verified_react_rejected": Case(lambda m: _verified(m, accept_from=99)),
        "auto_memory": Case(_memory_agent, extra=_stored),
        "verified_react_stream": Case(
            lambda m: _verified(m, accept_from=2), stream=True
        ),
        # a flagged tool and an approver that says yes: the engine asks once, the tool runs
        "verified_react_approval": Case(
            lambda m: A.VerifiedReactAgent(_tools(flagged=True), hitl=_hitl(), **_kw(m))
        ),
        # a floor between the two stored scores (0.834 and 0.816 for the task): one memory recalled
        "auto_memory_floor": Case(lambda m: _memory_agent(m, 0.82), extra=_stored),
        "auto_memory_stream": Case(_memory_agent, stream=True, extra=_stored),
    }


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


def _converted_cases() -> dict[str, Case]:
    """The patterns that ship as handler-free graph templates (maker_checker, evaluator_optimizer,
    prompt_chain, debate, rewoo, plan_execute, orchestrator, adapt, self_consistency), run by their own classes. Their rows left the handler goldens (``pattern_request_bytes.json``,
    ``pattern_handler_order.json``) for ``pattern_graph_request_bytes.json``; the request hashes of
    each row are the ones the handler golden held, with one named exception: in a chain, the reply of
    the state entered after a gate no longer carries an ``<extracted_data>`` block (the extraction was
    an earlier turn; the value is in ``<current_context>``), pinned by
    ``test_pattern_prompt_chain.py``. ``prompt_chain_ungated`` has no gate and no difference. In the
    three ``plan_execute`` rows the one reply differs too: its context holds ``call_result`` and the
    turn count (plan 86494fb1 D-006). The two ``adapt`` rows have no handler golden (the class was a handler
    pattern with no row here); their bytes against the parent's are the enumerated differences of
    decision D-021 of plan e2f26d0e, held by ``test_adapt.py``. The ``self_consistency`` row was checked against
    the parent's classes by hand (three samples, every request field equal; decision D-041 of plan e2f26d0e)."""
    return {
        "maker_checker": Case(
            lambda m: A.MakerCheckerAgent("make it", "check it", **_kw(m))
        ),
        "maker_checker_stream": Case(
            lambda m: A.MakerCheckerAgent("make it", "check it", **_kw(m)), stream=True
        ),
        "evaluator_optimizer": Case(
            lambda m: A.EvaluatorOptimizerAgent(_passing, **_kw(m))
        ),
        "evaluator_optimizer_stream": Case(
            lambda m: A.EvaluatorOptimizerAgent(_passing, **_kw(m)), stream=True
        ),
        "prompt_chain": Case(lambda m: A.PromptChainAgent(_chain(), **_kw(m))),
        "prompt_chain_stream": Case(
            lambda m: A.PromptChainAgent(_chain(), **_kw(m)), stream=True
        ),
        "prompt_chain_ungated": Case(
            lambda m: A.PromptChainAgent(_chain(gated=False), **_kw(m))
        ),
        "rewoo": Case(lambda m: A.REWOOAgent(_tools(many=True), **_kw(m))),
        "rewoo_semantic": Case(
            lambda m: A.REWOOAgent(_semantic(), **_kw(m)), tool="t0"
        ),
        "plan_execute": Case(lambda m: A.PlanExecuteAgent(_tools(many=True), **_kw(m))),
        "plan_execute_empty": Case(lambda m: A.PlanExecuteAgent(None, **_kw(m))),
        "plan_execute_semantic": Case(
            lambda m: A.PlanExecuteAgent(_semantic(), **_kw(m)), tool="t0"
        ),
        "orchestrator": Case(
            lambda m: A.OrchestratorAgent(
                worker_factory=lambda sub: A.AgentResult(answer="done"), **_kw(m)
            )
        ),
        # the scripted model fails the first attempt and passes the second, so the root decomposes into
        # two subtasks (the first passes its attempt, the second fails it and decomposes again, to the
        # depth bound); `adapt_one_level` stops that at depth 1 (plan e2f26d0e step 7)
        "adapt": Case(lambda m: A.ADaPTAgent(**_kw(m))),
        "adapt_one_level": Case(lambda m: A.ADaPTAgent(max_depth=1, **_kw(m))),
        # three samples, one at a time (the scripted model is not thread safe); plan e2f26d0e step 10.1
        "self_consistency": Case(
            lambda m: A.SelfConsistencyAgent(num_samples=3, **_kw(m))
        ),
        "debate": Case(lambda m: A.DebateAgent(**_kw(m))),
        "debate_stream": Case(lambda m: A.DebateAgent(**_kw(m)), stream=True),
        "debate_personas": Case(
            lambda m: A.DebateAgent(
                num_rounds=2,
                proposer_persona="A cautious systems engineer",
                critic_persona="A bold product designer",
                judge_persona="A neutral technical editor",
                **_kw(m),
            )
        ),
    }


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
            lambda m: MakerCheckerOnAgent("make it", "check it", **_kw(m))
        ),
        "evaluator_optimizer": Case(
            lambda m: EvaluatorOptimizerOnAgent(_passing, **_kw(m))
        ),
        "prompt_chain": Case(lambda m: PromptChainOnAgent(_chain(), **_kw(m))),
        "prompt_chain_ungated": Case(
            lambda m: PromptChainOnAgent(_chain(gated=False), **_kw(m))
        ),
        "plan_execute": Case(lambda m: PlanExecuteOnAgent(_tools(many=True), **_kw(m))),
        "plan_execute_empty": Case(lambda m: PlanExecuteOnAgent(None, **_kw(m))),
        "plan_execute_semantic": Case(
            lambda m: PlanExecuteOnAgent(_semantic(), **_kw(m)), tool="t0"
        ),
        "orchestrator": Case(
            lambda m: OrchestratorOnAgent(
                worker_factory=lambda sub: A.AgentResult(answer="done"), **_kw(m)
            )
        ),
        "adapt": Case(lambda m: AdaptOnAgent(**_kw(m))),
        "adapt_one_level": Case(lambda m: AdaptOnAgent(max_depth=1, **_kw(m))),
        "self_consistency": Case(
            lambda m: SelfConsistencyOnAgent(num_samples=3, **_kw(m))
        ),
        "rewoo": Case(lambda m: RewooOnAgent(_tools(many=True), **_kw(m))),
        "rewoo_semantic": Case(
            lambda m: RewooOnAgent(_semantic(), **_kw(m)), tool="t0"
        ),
        "debate": Case(lambda m: DebateOnAgent(**_kw(m))),
        "debate_personas": Case(
            lambda m: DebateOnAgent(
                num_rounds=2,
                proposer_persona="A cautious systems engineer",
                critic_persona="A bold product designer",
                judge_persona="A neutral technical editor",
                **_kw(m),
            )
        ),
    }


def _verified_on_agent(m: ScriptedModel, *, accept_from: int) -> VerifiedReactOnAgent:
    config = AgentConfig(
        max_iterations=5, model="mock-model", verification_fn=_rejecting(accept_from)
    )
    return VerifiedReactOnAgent(
        _tools(), config=config, llm_interface=m, max_verify_retries=1
    )


def _memory_on_agent(m: ScriptedModel, floor: float = 0.0) -> AutoMemoryOnAgent:
    return AutoMemoryOnAgent(
        _tools(), memory=_memory_store(), recall_min_score=floor, **_kw(m)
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
            lambda m: VerifiedReactOnAgent(_tools(flagged=True), hitl=_hitl(), **_kw(m))
        ),
        "auto_memory_floor": Case(lambda m: _memory_on_agent(m, 0.82), extra=_stored),
    }


def agent_base_cases() -> dict[str, Case]:
    """The rows of the handler golden (``pattern_request_bytes.json``) that ``Agent`` serves (step 3.4)."""
    return {
        "parallel_react": Case(
            lambda m: ParallelReactOnAgent(_tools(many=True), **_kw(m))
        ),
    }


def run_agent_case(name: str) -> dict[str, Any]:
    """Run the row *name* of ``agent_cases``, ``agent_base_cases`` or ``preset_agent_cases`` once: ``{"requests", "outcome", "texts"}``
    (the shape of ``run_case``)."""
    return _run({**agent_cases(), **agent_base_cases(), **preset_agent_cases()}[name])


def _new_stream_cases() -> dict[str, Case]:
    """Streams of the patterns whose OLD classes had no ``run_stream`` (``AttributeError`` before the
    conversion, a stream now): there is no parent golden, so the rule is that a stream sends the very
    requests the same pattern's ``run`` sends (``test_pattern_request_bytes``)."""
    return {
        "plan_execute_stream": Case(
            lambda m: A.PlanExecuteAgent(_tools(many=True), **_kw(m)), stream=True
        ),
        "adapt_stream": Case(lambda m: A.ADaPTAgent(**_kw(m)), stream=True),
        "orchestrator_stream": Case(
            lambda m: A.OrchestratorAgent(
                worker_factory=lambda sub: A.AgentResult(answer="done"), **_kw(m)
            ),
            stream=True,
        ),
    }


def _base_cases() -> dict[str, Case]:
    return {
        "parallel_react": Case(
            lambda m: A.ParallelReactAgent(_tools(many=True), **_kw(m))
        ),
        "native_fc": Case(lambda m: _native_agent(), native=True),
    }


def _native_agent() -> BaseAgent:
    from tests.test_fsm_llm_agents import test_native_fc_golden as golden

    return A.NativeFunctionCallingReactAgent(
        golden._registry(), config=AgentConfig(model="gpt-4o-mini", max_iterations=5)
    )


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


def _outcome(result: Any) -> dict[str, Any]:
    trace = result.trace
    return {
        "answer": normalise(str(result.answer)),
        "status": str(getattr(result.status, "value", result.status)),
        "stop_reason": str(getattr(result.stop_reason, "value", result.stop_reason)),
        "tools": [
            [
                c.tool_name,
                list(c.parameters)
                if isinstance(result, _ViaGraphAgent)
                else c.parameters,
            ]
            for c in trace.tool_calls
        ],
    }


def make_model(case: Case) -> ScriptedModel:
    """The scripted model of *case* (its tool name and its ``script`` options)."""
    return ScriptedModel(case.tool, **case.script)


def _run(case: Case) -> dict[str, Any]:
    """Run *case* once: handlers, request hashes and outcome (the body of ``run_case``)."""
    seen: list[list[Any]] = []
    original = BaseAgent._prepare_run_api

    def _spy(self: Any, fsm_def: Any, agent_type: Any) -> Any:
        api = original(self, fsm_def, agent_type)
        seen.append([handler_tuple(h) for h in api.handler_system.handlers])
        return api

    model = make_model(case)
    with _frozen_today(), mock.patch.object(BaseAgent, "_prepare_run_api", _spy):
        if case.native:
            result_or_error, requests = _run_native(case)
            texts: list[dict[str, Any]] = []
        else:
            agent = case.build(model)
            try:
                if case.stream:
                    chunks = [normalise(c) for c in agent.run_stream(case.task)]
                    result_or_error = {"chunks": chunks}
                else:
                    result_or_error = agent.run(case.task)
            except Exception as exc:  # recorded, never propagated
                result_or_error = {"raised": type(exc).__name__}
            requests = [_request_row(call, req) for call, req in model.log]
            texts = [_request_text(call, req) for call, req in model.log]
    outcome = (
        result_or_error
        if isinstance(result_or_error, dict)
        else _outcome(result_or_error)
    )
    if case.extra is not None and not case.native:
        outcome = {**outcome, **case.extra(agent)}
    return {
        "handlers": seen[0] if len(seen) == 1 else seen,
        "requests": requests,
        "outcome": outcome,
        "texts": texts,
    }


def run_case(name: str) -> dict[str, Any]:
    """Run case *name* once and return its handlers, request hashes and outcome."""
    return _run(
        {**_cases(), **_preset_cases(), **_converted_cases(), **_new_stream_cases()}[
            name
        ]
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
    # the hook presets and the converted patterns, run by their own agent classes (plan 791517ca)
    for name in (*PRESET_ROWS, *CONVERTED_ROWS):
        run = run_case(name)
        out[name] = {"requests": run["requests"], "outcome": run["outcome"]}
    return out


def _run_native(case: Case) -> tuple[Any, list[Any]]:
    from tests.test_fsm_llm_agents import test_native_fc_golden as golden

    recorder = golden._Recorder(
        [golden._calls(golden._PARIS), golden._final("It is sunny in Paris.")]
    )
    with (
        mock.patch(golden._BINDINGS[0], recorder),
        mock.patch(golden._BINDINGS[1], recorder),
    ):
        result = case.build(ScriptedModel()).run("What is the weather in Paris?")
    return result, []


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
