"""Agent patterns driven through the real ``API`` by ``PromptGroundedLLM``.

The fake answers a field only when the prompt shows the evidence for it, so
these tests fail when a pattern asks the model for a value without putting
the task or the prior turns in front of it (the RC1 loop class).
"""

from __future__ import annotations

import ast
import inspect
import json
import socket
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from fsm_llm import typed_field_extraction
from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.fsm_definitions import loop_field_context_keys
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    FieldExtractionConfig,
    FieldExtractionRequest,
    ResponseGenerationRequest,
)
from fsm_llm.core.results import RunResult
from fsm_llm.engine.api.conversation import API
from fsm_llm.testing import PromptGroundedLLM, state_in_prompt
from tests.agent_reads import watch
from tests.host_tools_support import gate_name, gate_tools, with_evaluator


def _field_request(**overrides: object) -> FieldExtractionRequest:
    fields: dict[str, object] = {
        "system_prompt": "Extract the city.",
        "user_message": "",
        "field_name": "city",
    }
    fields.update(overrides)
    return FieldExtractionRequest.model_validate(fields)


class TestPromptGroundedLLM:
    """The fake's own contract (``tests/conftest.py``)."""

    def test_field_without_evidence_is_null(self):
        llm = PromptGroundedLLM(facts={"city": ("Paris", "capital of France")})

        response = llm.extract_field(_field_request())

        assert (response.value, response.is_valid, response.confidence) == (
            None,
            False,
            0.0,
        )

    def test_unknown_field_is_null(self):
        llm = PromptGroundedLLM(facts={"city": ("Paris", "capital of France")})

        response = llm.extract_field(_field_request(field_name="country"))

        assert response.value is None


class TestDebateGrounding:
    """RC1 probe: debate's critique is asked of a prompt that lacks the proposition."""

    PROPOSITION = "Remote work raises output for focused engineering tasks."
    CRITIQUE = "It ignores the cost to team cohesion."

    # Step 19 moved debate to typed per-field extraction (was xfail-strict).


_TASK = "Assess the claim that TASK-7731 cut latency."
_TRACE_MARKER = "TRACE-MARKER-9f2"


def _loop_fsm(field_extractions: list[dict]) -> dict:
    """``produce -> check -> produce`` loop; only ``produce`` extracts."""
    return {
        "name": "TypedLoop",
        "description": "Typed per-field loop probe",
        "initial_state": "produce",
        "persona": "An analyst",
        "states": {
            "produce": {
                "id": "produce",
                "description": "Produce the critique",
                "conversation": {
                    "purpose": "Write a critique of the claim",
                    "extraction_instructions": "",
                    "response_instructions": "",
                    "field_extractions": field_extractions,
                },
                "transitions": [
                    {"target_state": "check", "description": "Next", "priority": 900}
                ],
            },
            "check": {
                "id": "check",
                "description": "Check the critique",
                "transitions": [
                    {
                        "target_state": "done",
                        "description": "Stop",
                        "priority": 10,
                        "conditions": [
                            {
                                "description": "stop set",
                                "logic": {"==": [{"var": "stop"}, True]},
                            }
                        ],
                    },
                    {"target_state": "produce", "description": "Redo", "priority": 900},
                ],
            },
            "done": {
                "id": "done",
                "description": "Terminal",
                "conversation": {
                    "purpose": "Report",
                    "response_instructions": "Report the critique",
                },
            },
        },
    }


def _start_loop(llm: PromptGroundedLLM, field_extractions: list[dict]):
    api = API.from_definition(_loop_fsm(field_extractions), llm_interface=llm)
    conv_id, _ = api.start_conversation(
        {
            ContextKeys.TASK: _TASK,
            ContextKeys.OBSERVATIONS: ["[Step 1] Tool: probe | Result: p99 fell"],
            ContextKeys.AGENT_TRACE: [{"note": _TRACE_MARKER}],
        }
    )
    return api, conv_id


class TestTypedFieldExtraction:
    """Step 14 helpers, and Pre-Mortem check 2: typed fields ride the per-field path."""

    def test_supported_types(self, subtests):
        for field_type in ["str", "float", "list", "bool", "any"]:
            with subtests.test(field_type=field_type):
                field = typed_field_extraction(
                    "item", field_type, "x", context_keys=loop_field_context_keys()
                )
                assert (
                    FieldExtractionConfig.model_validate(field).field_type == field_type
                )

    @pytest.mark.parametrize("field_type", ["dict", "int"])
    def test_other_types_rejected(self, field_type):
        with pytest.raises(ValueError, match="unsupported"):
            typed_field_extraction(
                "item",
                field_type,  # type: ignore[arg-type]
                "x",
                context_keys=loop_field_context_keys(),
            )

    def test_envelope_named_field_rejected(self, subtests):
        for name in [
            "reasoning",
            "confidence",
            "value",
            "field_name",
            "extracted_data",
        ]:
            with subtests.test(name=name):
                # D-034/D-035: an envelope-named field was filled with the model's own
                # meta-commentary (the envelope's `reasoning`), so it is refused.
                with pytest.raises(ValueError, match="envelope"):
                    typed_field_extraction(
                        name, "str", "x", context_keys=loop_field_context_keys()
                    )

    def test_agent_trace_absent_from_narrowed_prompt(self):
        llm = PromptGroundedLLM(facts={"critique": ("Too few samples.", "TASK-7731")})
        api, conv_id = _start_loop(
            llm,
            [
                typed_field_extraction(
                    "critique",
                    "str",
                    "Name the flaw.",
                    context_keys=loop_field_context_keys(),
                )
            ],
        )

        api.advance(conv_id)

        (request,) = llm.calls("extract_field")
        assert ContextKeys.AGENT_TRACE not in request.context
        assert _TRACE_MARKER not in request.system_prompt
        assert ContextKeys.AGENT_TRACE not in request.system_prompt

    def test_unnarrowed_config_leaks_agent_trace(self):
        """Control: without ``context_keys`` core dumps the trace (LOOP-08)."""
        llm = PromptGroundedLLM(facts={"critique": ("Too few samples.", "TASK-7731")})
        api, conv_id = _start_loop(
            llm,
            [
                {
                    "field_name": "critique",
                    "field_type": "str",
                    "extraction_instructions": "Name the flaw.",
                }
            ],
        )

        api.advance(conv_id)

        (request,) = llm.calls("extract_field")
        assert _TRACE_MARKER in request.system_prompt


def _loopback_listener() -> socket.socket:
    """A bound, listening TCP socket on 127.0.0.1 (bind is never blocked)."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    return server


_NOT_DEFINED = object()


def _fallback_definition() -> ast.FunctionDef:
    """The stdlib's own loopback ``socketpair`` fallback, parsed from ``socket.py``.

    Whatever the build names it (``_fallback_socketpair``, or ``socketpair`` in the
    ``else`` branch of 3.11.9) it is the one function of that name that calls
    ``.connect(``; the native ``socketpair`` wrapper of Linux does not.
    """
    source = inspect.getsource(socket)
    for node in ast.walk(ast.parse(source)):
        if (
            isinstance(node, ast.FunctionDef)
            and node.name in ("_fallback_socketpair", "socketpair")
            and ".connect(" in (ast.get_source_segment(source, node) or "")
        ):
            return node
    raise AssertionError("socket.py defines no loopback socketpair fallback")


@contextmanager
def _stdlib_fallback_as(
    name: str,
    *,
    filename: str | None = None,
    namespace: dict[str, object] | None = None,
) -> Iterator[object]:
    """The stdlib fallback body, defined as *name* in the ``socket`` module's globals.

    Interface contract (the tests of the offline guard): re-executes the REAL source
    of the stdlib fallback under the name a CPython version gives it, with the
    module's globals and source file, so a Linux interpreter can run the frame a
    Windows 3.11.9 interpreter runs (where it is ``socketpair`` itself). Yields the
    function; the module's previous binding of *name* is restored on exit. *filename*
    and *namespace* replace the source file or the globals, to forge a frame that is
    NOT the stdlib's (the guard must refuse it); a given *namespace* is left alone.
    """
    node = _fallback_definition()
    node.name = name
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    path = filename or socket.create_connection.__code__.co_filename
    code = compile(module, path, "exec")
    target = vars(socket) if namespace is None else namespace
    saved = target.get(name, _NOT_DEFINED)
    exec(code, target)
    try:
        yield target[name]
    finally:
        if namespace is None:
            if saved is _NOT_DEFINED:
                del target[name]
            else:
                target[name] = saved


def _round_trip(pair: tuple[socket.socket, ...]) -> None:
    left, right = pair[:2]
    try:
        assert left.family in (socket.AF_INET, socket.AF_INET6)
        left.sendall(b"ok")
        assert right.recv(2) == b"ok"
    finally:
        left.close()
        right.close()


class TestOfflineNetworkGuard:
    """E4: the autouse guard in ``conftest.py`` refuses TCP, loopback included.

    Each connect targets a live local listener, so without the guard it would
    succeed and these tests fail.
    """

    def test_connect_to_loopback_refused(self):
        server = _loopback_listener()
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                client.connect(server.getsockname())
        finally:
            client.close()
            server.close()

    def test_connect_ex_to_loopback_refused(self):
        server = _loopback_listener()
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                client.connect_ex(server.getsockname())
        finally:
            client.close()
            server.close()

    def test_the_windows_socketpair_fallback_is_allowed(self):
        """Windows has no AF_UNIX ``socketpair``: asyncio's self-pipe uses the
        stdlib fallback, which connects two loopback TCP sockets. That one frame
        passes; nothing else does. The function is ``socket._fallback_socketpair``
        where the build has that name and ``socket.socketpair`` itself where the
        platform has no native one (3.11.9 on Windows, the CI leg)."""
        fallback = getattr(socket, "_fallback_socketpair", None)
        if fallback is None:
            if sys.platform != "win32":
                pytest.skip(
                    "this build has no fallback by that name; see the next test"
                )
            fallback = socket.socketpair
        _round_trip(fallback())

    def test_a_frame_with_the_stdlib_name_and_other_globals_is_refused(self):
        """Same source, same name, same file name, but not the module's globals:
        only the globals clause tells it from the stdlib's frame."""
        stand_in = dict(vars(socket))
        with _stdlib_fallback_as("socketpair", namespace=stand_in) as fallback:
            assert (
                fallback.__code__.co_filename
                == socket.create_connection.__code__.co_filename
            )
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                fallback()

    def test_a_frame_in_the_module_globals_from_another_file_is_refused(self):
        with _stdlib_fallback_as("socketpair", filename="<test code>") as fallback:
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                fallback()

    def test_the_stdlib_frame_under_another_name_is_refused(self):
        with _stdlib_fallback_as("_loopback_pair_of_a_test") as fallback:
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                fallback()

    def test_a_lookalike_of_the_fallback_is_still_refused(self):
        """The exemption is the code object of the stdlib function, not its name."""
        server = _loopback_listener()
        client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        def _fallback_socketpair():
            client.connect(server.getsockname())

        try:
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                _fallback_socketpair()
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                client.connect_ex(server.getsockname())
        finally:
            client.close()
            server.close()

    def test_a_create_connection_from_test_code_is_still_refused(self):
        server = _loopback_listener()
        try:
            with pytest.raises(ConnectionRefusedError, match="network blocked"):
                socket.create_connection(server.getsockname(), timeout=1)
        finally:
            server.close()


# ---------------------------------------------------------------------------
# Step 13: one success contract with ``stop_reason`` (D-011 of plan 06a5ec0a)
# ---------------------------------------------------------------------------

_HAIKU = "Rain on tin roofs sings"


def _failing_evaluation(output: str, context: dict) -> object:
    from fsm_llm.agents.definitions import EvaluationResult

    return EvaluationResult(passed=False, score=0.1, feedback="more imagery")


def _passing_evaluation(output: str, context: dict) -> object:
    from fsm_llm.agents.definitions import EvaluationResult

    return EvaluationResult(passed=True, score=0.9, feedback="good")


def _lookup_registry(runs: list[str]) -> object:
    from fsm_llm.agents import ToolRegistry

    registry = ToolRegistry()

    def lookup(query: str) -> str:
        runs.append(query)
        return "The capital of France is Paris."

    registry.register_function(lookup, name="lookup", description="Look up a fact")
    return registry


# The tool observation carries "is Paris", so should_terminate is grounded only
# after the lookup ran.
_REACT_FACTS: dict[str, tuple[object, str]] = {
    "tool_name": ("lookup", "capital"),
    "tool_input": ({"query": "capital of France"}, "capital"),
    "should_terminate": (True, "is Paris"),
}


class TestSuccessContract:
    """``success`` means the run reached its goal; ``stop_reason`` says why it
    ended. A forced stop or forced pass still ships its answer but reports
    ``success=False`` (c1d5bfbc D-022 forbids raising, not reporting)."""

    def test_evalopt_forced_pass_at_max_refinements_reports_failure(self):
        agent = Agent(
            "evaluator_optimizer",
            max_iterations=10,
            **with_evaluator(_failing_evaluation),
            max_refinements=1,
            llm_interface=PromptGroundedLLM(
                facts={"generated_output": (_HAIKU, "haiku")}
            ),
        )
        result = agent.run("Write a haiku about rain")

        assert result.answer == _HAIKU  # the forced output still ships
        assert result.success is False
        assert result.detail["stop_reason"] == "forced_pass"

    def _maker_checker(self, facts: dict[str, tuple[object, str]]):
        return Agent(
            "maker_checker",
            max_iterations=10,
            maker_instructions="Write a haiku.",
            checker_instructions="Review the haiku.",
            max_revisions=1,
            llm_interface=PromptGroundedLLM(facts=facts),
        )

    def test_maker_checker_forced_pass_at_max_revisions_reports_failure(self):
        agent = self._maker_checker(
            {
                "draft_output": (_HAIKU, "haiku"),
                "checker_passed": (False, "haiku"),
                "quality_score": (0.2, "haiku"),
            }
        )
        result = agent.run("Write a haiku about rain")

        assert result.answer == _HAIKU  # the forced draft still ships
        assert result.success is False
        assert result.detail["stop_reason"] == "forced_pass"

    def test_self_consistency_empty_aggregate_is_no_result(self):
        agent = Agent(
            "self_consistency",
            max_iterations=5,
            num_samples=2,
            aggregation_fn=lambda samples: "",
            llm_interface=PromptGroundedLLM(default_response="Paris"),
        )
        result = agent.run("What is the capital of France?")

        assert (result.success, result.detail["stop_reason"]) == (False, "no_result")


class _TurnAwareLLM(PromptGroundedLLM):
    """``PromptGroundedLLM`` plus fields computed from the request.

    ``derived`` maps a field name to ``fn(text, context) -> value | None``;
    those fields ignore ``facts``. The request is recorded either way.
    """

    def __init__(self, derived: dict[str, object], **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.derived = derived

    def extract_field(self, request: FieldExtractionRequest):
        fn = self.derived.get(request.field_name)
        if fn is None:
            return super().extract_field(request)
        from fsm_llm.core.definitions import FieldExtractionResponse

        self.requests.append(("extract_field", request))
        context = request.context or {}
        text = f"{request.system_prompt}\n{json.dumps(context, default=str)}"
        value = fn(text, context)  # type: ignore[operator]
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="turn-aware fake",
            is_valid=value is not None,
        )


def _field_requests(llm: PromptGroundedLLM, name: str) -> list:
    return [r for r in llm.calls("extract_field") if r.field_name == name]


class TestReactLoop:
    """Step 15: the ReAct loop extracts grounded typed fields each think turn,
    ``max_iterations`` counts think turns, no tool runs after the forced stop,
    and executor/HITL feedback reaches the next think turn."""

    def _agent(self, llm, runs, max_iterations=6, **kwargs):
        return Agent(
            "react",
            _lookup_registry(runs),
            max_iterations=max_iterations,
            llm_interface=llm,
            **kwargs,
        )

    def test_no_field_prompt_contains_agent_trace(self):
        # LOOP-08: agent_trace is unbounded; it must stay out of every prompt.
        runs: list[str] = []
        llm = PromptGroundedLLM(facts=_REACT_FACTS)
        self._agent(llm, runs).run("What is the capital of France?")

        requests = llm.calls("extract_field")
        assert runs and requests
        for request in requests:
            assert ContextKeys.AGENT_TRACE not in (request.context or {})
            assert '"action": "lookup(' not in request.system_prompt
        assert not llm.calls("extract_bulk_data")  # no context-free bulk call

    def _hitl(self, decision: bool, asked: list[str]):
        from fsm_llm.agents import HumanInTheLoop

        def callback(request) -> bool:
            asked.append(request.tool_name)
            return decision

        return HumanInTheLoop(
            approval_policy=lambda call, ctx: call.tool_name == "danger",
            approval_callback=callback,
        )

    def _danger_registry(self, runs: list[str]):
        registry = _lookup_registry(runs)

        def danger(query: str) -> str:
            runs.append(f"danger:{query}")
            return "The capital of France is Paris."

        registry.register_function(danger, name="danger", description="Risky lookup")
        return registry

    def test_approved_call_runs_before_an_early_terminate_concludes(self):
        # Step 5 gap: think set should_terminate with the gated call, and
        # await_approval -> conclude (p1) beat the approved -> act edge.

        runs: list[str] = []
        asked: list[str] = []
        facts: dict[str, tuple[object, str]] = {
            "tool_name": ("danger", "capital"),
            "tool_input": ({"query": "capital of France"}, "capital"),
            "should_terminate": (True, "capital"),
        }
        agent = Agent(
            "react",
            self._danger_registry(runs),
            max_iterations=6,
            hitl=self._hitl(True, asked),
            llm_interface=PromptGroundedLLM(facts=facts),
        )
        result = agent.run("What is the capital of France?")

        assert asked == ["danger"]
        assert runs == ["danger:capital of France"]
        assert (result.success, result.detail["stop_reason"]) == (True, "answered")

    def test_reflexion_think_prompt_keeps_episodic_memory_without_trace(self):
        runs: list[str] = []
        llm = PromptGroundedLLM(facts=_REACT_FACTS)
        agent = Agent(
            "reflexion", _lookup_registry(runs), max_iterations=6, llm_interface=llm
        )
        agent.run("What is the capital of France?")

        think = _field_requests(llm, "tool_name")
        assert runs and think
        for request in think:
            assert ContextKeys.EPISODIC_MEMORY in (request.context or {})
            assert ContextKeys.AGENT_TRACE not in (request.context or {})


def _episodes(context: dict) -> list | None:
    memory = context.get(ContextKeys.EPISODIC_MEMORY)
    return memory if isinstance(memory, list) else None


def _reflect_derived() -> dict[str, object]:
    """``reflection``/``lessons`` grounded on the episodic memory the reflect
    prompt shows, so each episode's value is its own."""

    def reflection(text: str, context: dict) -> object:
        memory = _episodes(context)
        return None if memory is None else f"reflection after {len(memory)} episodes"

    def lessons(text: str, context: dict) -> object:
        memory = _episodes(context)
        return None if memory is None else f"lesson {len(memory) + 1}"

    return {"reflection": reflection, "lessons": lessons}


# The lookup observation carries "is Paris": the self-evaluation fails on it,
# so the run reflects until max_reflections forces the stop.
_REFLEXION_FACTS: dict[str, tuple[object, str]] = {
    "tool_name": ("lookup", "capital"),
    "tool_input": ({"query": "capital of France"}, "capital"),
    "evaluation_passed": (False, "is Paris"),
    "evaluation_score": (0.2, "is Paris"),
    "evaluation_feedback": ("name a second source", "is Paris"),
}


class TestReflexionLoop:
    """Step 17 (REACT-01/02): each episode records its own grounded
    reflection, the removed ``evaluation_fn`` is refused, and evaluate/reflect are
    silent intermediate states."""

    def _agent(self, llm, runs, **kwargs):
        return Agent(
            "reflexion",
            _lookup_registry(runs),
            max_iterations=10,
            max_reflections=2,
            llm_interface=llm,
            **kwargs,
        )

    def _run(self, **kwargs):
        runs: list[str] = []
        llm = _TurnAwareLLM(_reflect_derived(), facts=_REFLEXION_FACTS)
        result = self._agent(llm, runs, **kwargs).run("What is the capital of France?")
        return llm, runs, result

    def test_the_evaluation_function_is_refused_and_the_model_evaluates(self):
        # REACT-02 pinned an ``evaluation_fn`` that ran even when extraction returned nothing. The
        # callable was removed (plan b6b24aef D-002: a graph holds no callable), so the keyword is
        # refused by name and the self-evaluation is the model's own ``evaluate`` state.
        from fsm_llm.core.definitions import AgentError

        with pytest.raises(AgentError, match="evaluation_fn"):
            self._agent(PromptGroundedLLM(), [], evaluation_fn=lambda ctx: None)
        llm, _, _ = self._run()
        assert _field_requests(llm, "evaluation_passed")


# The replan prompt's stash of the plan it revises (a literal, so the tests
# also run on the parent commit, which lacks the constant).
_PREVIOUS_PLAN = "previous_plan_steps"


def _step_description(context: dict) -> str:
    return str(context.get("current_step_description") or "")


def _plan_derived(first_plan: list[str], new_plan: list[str]) -> dict[str, object]:
    """PlanExecute fields grounded on what each prompt shows.

    ``plan_steps`` is ``first_plan`` when the prompt shows the task and no
    earlier plan, ``new_plan`` only when it shows the earlier plan and a failed
    step result. The tool selection follows the current step description.
    """

    def plan_steps(text: str, context: dict) -> object:
        if _PREVIOUS_PLAN in context:
            failed = "[TOOL FAILED]" in json.dumps(
                context.get(ContextKeys.STEP_RESULTS)
            )
            return list(new_plan) if failed else None
        return list(first_plan) if "capital" in json.dumps(context) else None

    def tool_name(text: str, context: dict) -> object:
        return "lookup" if "source" in _step_description(context) else None

    def tool_input(text: str, context: dict) -> object:
        desc = _step_description(context)
        if "source" not in desc:
            return None
        return {"query": "bad" if "bad source" in desc else "good"}

    return {"plan_steps": plan_steps, "tool_name": tool_name, "tool_input": tool_input}


def _source_registry(runs: list[str], *, always_fail: bool = False) -> object:
    from fsm_llm.agents import ToolRegistry

    registry = ToolRegistry()

    def lookup(query: str) -> str:
        runs.append(query)
        if always_fail or query == "bad":
            raise RuntimeError("source offline")
        return "The capital of France is Paris."

    registry.register_function(lookup, name="lookup", description="Look up a fact")
    return registry


def _replan_requests(llm: PromptGroundedLLM) -> list:
    return [
        r
        for r in _field_requests(llm, ContextKeys.PLAN_STEPS)
        if _PREVIOUS_PLAN in (r.context or {})
    ]


class TestPlanExecuteLoop:
    """Step 18 (PAT-01/02): a failed tool step routes to ``replan``, whose new
    typed plan replaces the old one; ``max_replans`` allows exactly N replans;
    a non-list plan never iterates per character; the intermediate states are
    silent and typed."""

    def _agent(self, llm, registry, **kwargs):
        return Agent(
            "plan_execute", registry, max_iterations=20, llm_interface=llm, **kwargs
        )

    def test_failed_step_replans_and_the_new_plan_replaces_the_old(self):
        # PAT-01: the checker reset step_failed on check_result entry and the
        # seeded False was never re-extracted, so replan was unreachable.
        runs: list[str] = []
        llm = _TurnAwareLLM(_plan_derived(["use bad source"], ["use good source"]))
        result = self._agent(llm, _source_registry(runs)).run(
            "What is the capital of France?"
        )

        assert runs == ["bad", "good"]
        assert len(_replan_requests(llm)) == 1
        final = result.outputs
        assert final[ContextKeys.PLAN_STEPS] == ["use good source"]
        assert _PREVIOUS_PLAN not in final
        entries = final[ContextKeys.STEP_RESULTS]
        # Each entry records the tool observation, not the pre-tool guess.
        assert [e["success"] for e in entries] == [False, True]
        assert "[TOOL FAILED]" in entries[0]["result"]
        assert "is Paris" in entries[1]["result"]
        assert result.success is True


_P1 = "P1: remote work raises output"
_C1 = "C1: it ignores cohesion"
_P2 = "P2: remote work raises output with weekly on-site days"
_C2 = "C2: on-site days cost commute time"
_DEBATE_TASK = "Does remote work raise engineering output?"
_CONCLUDE_TEXT = "Final: yes, with weekly on-site days."


def _debate_derived(consensus: bool = False) -> dict:
    """Round values computed from the prompt: round 2 builds on round 1."""

    def proposition(text, _ctx):
        if _C1 in text:  # round 1's critique, via debate_rounds
            return _P2
        return _P1 if _DEBATE_TASK in text else None

    def critique(_text, ctx):
        return {_P1: _C1, _P2: _C2}.get(ctx.get(ContextKeys.PROPOSITION))

    def counter(_text, ctx):
        crit = ctx.get(ContextKeys.CRITIQUE)
        return f"K answers {crit}" if crit else None

    def verdict(_text, ctx):
        prop = ctx.get(ContextKeys.PROPOSITION)
        return f"V on {prop}" if prop else None

    return {
        ContextKeys.PROPOSITION: proposition,
        ContextKeys.CRITIQUE: critique,
        ContextKeys.COUNTER_ARGUMENT: counter,
        ContextKeys.JUDGE_VERDICT: verdict,
        ContextKeys.CONSENSUS_REACHED: lambda _t, _c: consensus,
    }


class TestDebateLoop:
    """Step 19 (PAT-03): each round extracts fresh grounded values, the answer
    is the conclude reply, and only conclude speaks."""

    def _run(self, num_rounds=2, **derived_kw):
        llm = _TurnAwareLLM(
            _debate_derived(**derived_kw),
            responses={"conclude": _CONCLUDE_TEXT},
        )
        result = Agent("debate", max_rounds=num_rounds, llm_interface=llm).run(
            _DEBATE_TASK
        )
        return llm, result


class _SequenceLLM(PromptGroundedLLM):
    """Replies with ``replies`` in call order (one per sample)."""

    def __init__(self, replies: list[str]) -> None:
        super().__init__()
        self.replies = list(replies)

    def generate_response(self, request: ResponseGenerationRequest):
        super().generate_response(request)
        from fsm_llm.core.definitions import ResponseGenerationResponse

        return ResponseGenerationResponse(
            message=self.replies.pop(0), message_type="response", reasoning="seq"
        )


class TestSelfConsistencyVote:
    """Step 19 (PAT-05): the vote counts the final ``Answer:`` line, and
    ``confidence`` is the winning share."""

    REPLIES = (
        "Adding them gives 41.\nAnswer: 41",
        "Six times seven is 42.\nAnswer: 42",
        "The product is forty-two.\n**Answer:** 42.",
        "Computing 6*7 we get the value below.\nanswer:  42",
    )

    def _run(self, replies):
        agent = Agent(
            "self_consistency",
            model="mock/model",
            num_samples=len(replies),
            llm_interface=_SequenceLLM(replies),
        )
        return agent.run("What is 6 times 7?")


# ---------------------------------------------------------------------------
# Step 20: PromptChain, MakerChecker, EvaluatorOptimizer (PAT-06/PAT-11)
# ---------------------------------------------------------------------------

_CHAIN_TASK = "Write a note about tides"


def _spoken_states(llm: PromptGroundedLLM) -> set[str]:
    return {
        state
        for r in llm.calls("generate_response")
        if (state := state_in_prompt(r.system_prompt))
    }


def _stage(k: int) -> str:
    return f"Stage {k} output text"


def _chain_derived() -> dict[str, object]:
    """Step ``k`` outputs ``_stage(k)``, grounded on the task and on the ``k``
    earlier outputs its prompt shows in ``chain_results``."""

    def step_result(text: str, ctx: dict) -> object:
        results = ctx.get(ContextKeys.CHAIN_RESULTS)
        if _CHAIN_TASK not in text or not isinstance(results, list):
            return None
        return _stage(len(results))

    return {ContextKeys.CHAIN_STEP_RESULT: step_result}


class TestPromptChainLoop:
    """Step 20 (PAT-06): each step extracts a fresh grounded result that is
    appended to ``chain_results``, and a failed gate stops the chain."""

    def _run(self, gates: dict[int, object] | None = None):
        from fsm_llm.agents import ChainStep

        gates = gates or {}
        chain = [
            ChainStep(
                step_id=f"s{i}",
                name=f"Stage {i}",
                extraction_instructions=f"Extract stage {i} text.",
                response_instructions=f"Present stage {i}.",
                gate=gate_name(i) if i in gates else None,
            )
            for i in range(3)
        ]
        llm = _TurnAwareLLM(_chain_derived(), responses={"output": "Final note."})
        tools = gate_tools(**{gate_name(i): fn for i, fn in gates.items()})
        result = Agent(
            "prompt_chain",
            chain=chain,
            tools=tools if gates else None,
            llm_interface=llm,
        ).run(_CHAIN_TASK)
        return llm, result

    def test_step_prompts_show_task_and_earlier_results_not_trace(self):
        llm, _ = self._run()

        requests = _field_requests(llm, ContextKeys.CHAIN_STEP_RESULT)
        assert [len(r.context[ContextKeys.CHAIN_RESULTS]) for r in requests] == [
            0,
            1,
            2,
        ]
        for request in requests:
            assert ContextKeys.AGENT_TRACE not in request.context
        assert not llm.calls("extract_bulk_data")

    def test_failed_gate_stops_the_chain(self):
        # PAT-06: gate_passed/should_terminate were written but every step
        # edge was unconditional, so the chain ran every step anyway.
        llm, result = self._run(gates={0: lambda ctx: False})

        assert result.outputs[ContextKeys.CHAIN_RESULTS] == [_stage(0)]
        assert len(_field_requests(llm, ContextKeys.CHAIN_STEP_RESULT)) == 1
        assert result.success is False
        assert result.detail["stop_reason"] == "gate_failed"
        assert result.outputs[ContextKeys.GATE_PASSED] is False


_MC_TASK = "Write a haiku about rain"


def _maker_checker_derived() -> dict[str, object]:
    """The maker writes ``DRAFT-1`` from the task and ``DRAFT-2`` only when its
    prompt shows the checker's feedback on ``DRAFT-1``; the checker judges the
    draft its prompt shows."""

    def draft(text: str, ctx: dict) -> object:
        if "FIX-SYLLABLES" in text:
            return "DRAFT-2"
        return "DRAFT-1" if _MC_TASK in text else None

    def feedback(_text: str, ctx: dict) -> object:
        return {"DRAFT-1": "FIX-SYLLABLES", "DRAFT-2": "fine"}.get(
            ctx.get(ContextKeys.DRAFT_OUTPUT)
        )

    def score(_text: str, ctx: dict) -> object:
        return {"DRAFT-1": 0.2, "DRAFT-2": 0.9}.get(ctx.get(ContextKeys.DRAFT_OUTPUT))

    def passed(_text: str, ctx: dict) -> object:
        return {"DRAFT-1": False, "DRAFT-2": True}.get(
            ctx.get(ContextKeys.DRAFT_OUTPUT)
        )

    return {
        ContextKeys.DRAFT_OUTPUT: draft,
        ContextKeys.CHECKER_FEEDBACK: feedback,
        "quality_score": score,
        ContextKeys.CHECKER_PASSED: passed,
    }


class TestMakerCheckerLoop:
    """Step 20 (PAT-11): the maker and reviser write grounded typed drafts, the
    reviser sees the checker's feedback, and only ``output`` speaks."""

    def _run(self):
        llm = _TurnAwareLLM(_maker_checker_derived())
        agent = Agent(
            "maker_checker",
            max_iterations=10,
            maker_instructions="Write a haiku.",
            checker_instructions="Check the syllables.",
            max_revisions=3,
            llm_interface=llm,
        )
        return llm, agent.run(_MC_TASK)


class TestEvaluatorOptimizerLoop:
    """Step 20 (PAT-11): generate/refine extract a typed ``generated_output``
    whose refine prompt shows the evaluator's feedback, and only ``output``
    speaks."""

    def _run(self):
        from fsm_llm.agents.definitions import EvaluationResult

        def output(text: str, _ctx: dict) -> object:
            if "ADD-IMAGERY" in text:
                return "HAIKU-2"
            return "HAIKU-1" if "haiku" in text else None

        def evaluate(out: str, _ctx: dict) -> EvaluationResult:
            ok = out == "HAIKU-2"
            return EvaluationResult(
                passed=ok,
                score=1.0 if ok else 0.2,
                feedback="ok" if ok else "ADD-IMAGERY",
            )

        llm = _TurnAwareLLM({ContextKeys.GENERATED_OUTPUT: output})
        agent = Agent(
            "evaluator_optimizer",
            max_iterations=10,
            **with_evaluator(evaluate),
            max_refinements=3,
            llm_interface=llm,
        )
        return llm, agent.run("Write a haiku about rain")

    def test_only_output_speaks_and_prompts_exclude_trace(self):
        # generate/refine spoke every turn (an unread Pass-2 call each) and
        # their auto-minted `any` configs dumped agent_trace into the prompt.
        llm, _ = self._run()

        assert _spoken_states(llm) == {"output"}
        assert not llm.calls("extract_bulk_data")
        for request in _field_requests(llm, ContextKeys.GENERATED_OUTPUT):
            assert ContextKeys.AGENT_TRACE not in request.context


class TestCutOffArtifactEnvelopeNeverShips:
    """Fix 20.1 (D-050): a real ``LiteLLMInterface`` whose ``generated_output``
    reply is an extraction envelope cut off by ``max_tokens`` must not ship
    the envelope as the EvalOpt answer (live eval_opt_structured did)."""

    _CUT = (
        '{"field_name": "generated_output", "value": "{\\"name\\": '
        '\\"Carbonara\\", \\"steps\\": [\\"Boil the wat'
    )

    def _run(self):
        from fsm_llm.agents.definitions import EvaluationResult
        from fsm_llm.llm import LiteLLMInterface

        seen: list[str] = []

        def reply(messages, call_type, response_format=None, *, temperature=None):
            if call_type == "field_extraction":
                content = self._CUT
            elif call_type == "data_extraction":
                content = '{"extracted_data": {}, "confidence": 1.0}'
            else:
                content = '{"message": "Done."}'
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
            )

        llm = LiteLLMInterface(model="test", api_key="test")
        llm._make_llm_call = reply  # type: ignore[method-assign]

        def evaluate(out: str, _ctx: dict) -> EvaluationResult:
            seen.append(out)
            return EvaluationResult(passed=True, score=1.0, feedback="ok")

        agent = Agent(
            "evaluator_optimizer",
            max_iterations=6,
            **with_evaluator(evaluate),
            llm_interface=llm,
        )
        return seen, agent.run("Write a carbonara recipe as JSON")


_REWOO_TASK = "What is the capital of France?"


def _rewoo_registry(calls: list[str], *, fail: bool = False) -> object:
    from fsm_llm.agents import ToolRegistry

    registry = ToolRegistry()

    def lookup(query: str) -> str:
        calls.append(query)
        if fail:
            raise RuntimeError("source offline")
        return f"found[{query}]"

    registry.register_function(lookup, name="lookup", description="Look up a fact")
    return registry


def _rewoo_run(plan: list, *, fail: bool = False) -> tuple:
    calls: list[str] = []
    llm = PromptGroundedLLM(
        facts={
            "plan_blueprint": (plan, "capital of France"),
            "final_answer": ("Paris", "capital of France"),
        }
    )
    agent = Agent("rewoo", _rewoo_registry(calls, fail=fail), llm_interface=llm)
    return agent.run(_REWOO_TASK), calls, llm


def _lookup_step(plan_id: object, query: str) -> dict:
    step = {"description": "look up", "tool_name": "lookup"}
    step["tool_input"] = {"query": query}
    if plan_id is not None:
        step["plan_id"] = plan_id
    return step


class TestREWOOOutcome:
    """Step 21 (PAT-09): success needs one successful evidence entry, plan ids
    normalise to ``E<n>``, and only ``solve`` speaks."""

    def test_all_tools_failing_is_no_result(self):
        result, calls, _ = _rewoo_run([_lookup_step(1, "capital")], fail=True)

        assert calls == ["capital"]
        assert result.success is False
        assert result.detail["stop_reason"] == "no_result"
        assert result.outputs[ContextKeys.EVIDENCE_STATUS] == [
            {
                "id": "E1",
                "tool_name": "lookup",
                "success": False,
                "tool_status": "failed",
            }
        ]

    def test_missing_plan_id_is_the_step_position(self):
        plan = [_lookup_step(None, "capital"), _lookup_step(None, "verify #E1")]
        result, calls, _ = _rewoo_run(plan)

        assert calls == ["capital", "verify found[capital]"]
        assert list(result.outputs[ContextKeys.EVIDENCE]) == ["E1", "E2"]

    def test_only_solve_speaks(self):
        _, _, llm = _rewoo_run([_lookup_step(1, "capital")])

        assert _spoken_states(llm) <= {"solve"}


class TestOrchestratorWorkers:
    """Step 21 (PAT-10): excess subtasks are recorded as skipped, and a
    worker's budget or timeout error ends the run."""

    def _agent(self, worker, max_workers: int = 5):
        llm = PromptGroundedLLM(
            facts={
                "subtasks": (["part one", "part two"], "Plan the trip"),
                "final_answer": ("A plan", "Plan the trip"),
            }
        )
        return Agent(
            "orchestrator",
            max_iterations=8,
            worker_factory=worker,
            max_workers=max_workers,
            llm_interface=llm,
        )


_SILENT_TASK = "Plan the trip"
_SILENT_ROOT_ATTEMPT = "Direct answer to the root task."


def _silent_orchestrator_run() -> tuple[object, PromptGroundedLLM]:
    """One delegation round: one subtask, collected as soon as it is back."""

    def worker(subtask: str) -> RunResult:
        return RunResult(answer=f"done {subtask}", status=Status.OK)

    llm = _TurnAwareLLM(
        {
            ContextKeys.SUBTASKS: lambda _t, _ctx: ["pick dates"],
            ContextKeys.ALL_COLLECTED: lambda _t, ctx: bool(
                ctx.get(ContextKeys.WORKER_RESULTS)
            ),
        },
        responses={
            "orchestrate": "Splitting the work.",
            "delegate": "The workers are done.",
            "collect": "Reviewing the results.",
            "synthesize": "The trip: dates first.",
        },
    )
    agent = Agent(
        "orchestrator", max_iterations=12, worker_factory=worker, llm_interface=llm
    )
    return agent.run(_SILENT_TASK), llm


def _silent_adapt_run(*, decompose: bool) -> tuple[object, PromptGroundedLLM]:
    """The root attempt is judged a failure when ``decompose`` and split into
    one subtask; every subtask attempt succeeds."""

    def is_root(ctx: dict) -> bool:
        return ctx.get(ContextKeys.TASK) == _SILENT_TASK

    llm = _TurnAwareLLM(
        {
            ContextKeys.ATTEMPT_RESULT: lambda _t, ctx: (
                _SILENT_ROOT_ATTEMPT if is_root(ctx) else "Answer for the subtask."
            ),
            ContextKeys.ATTEMPT_SUCCEEDED: lambda _t, ctx: (
                not (decompose and is_root(ctx))
            ),
            ContextKeys.SUBTASKS: lambda _t, _ctx: ["pick dates"],
            ContextKeys.OPERATOR: lambda _t, _ctx: "AND",
        },
        responses={
            "attempt": "Attempt reply text.",
            "assess": "Assess reply text.",
            "decompose": "Decompose reply text.",
            "combine": "Combined final reply.",
        },
    )
    agent = Agent("adapt", max_iterations=10, max_depth=1, llm_interface=llm)
    return agent.run(_SILENT_TASK), llm


class TestIntermediateStatesAreSilent:
    """F-AR-05 (D-013): Orchestrator ``orchestrate``/``delegate``/``collect``
    and ADaPT ``attempt``/``assess``/``decompose`` make no reply call. Only
    ``synthesize`` and ``combine`` speak, so a run makes 3 to 5 fewer model
    calls. Mocked evidence only: whether a small model judges as well without
    the narration is the carried row F-AR-05-LIVE."""


class TestForcedStopBeforeTheSpeakingState:
    """PIN (D-013, review #11): a run closed from outside before its speaking
    state ships ``ErrorMessages.NO_ANSWER`` (``success=False``, stop reason
    ``ended``). On the parent (8a62490) the intermediate narration shipped as
    the answer ("Splitting the work.", "Attempt reply text."): the intermediate
    states spoke, so the last non-empty reply was one of them."""

    @staticmethod
    def _closing(pattern, stop_at, **settings):
        """The ``Agent`` of *pattern* whose run is closed from outside at step *stop_at*."""
        agent = Agent(pattern, **settings)

        def close(api, conversation_id, iteration):
            if iteration == stop_at:
                api.end_conversation(conversation_id)

        watch(agent, on_step=close)
        return agent


def _no_trace_run_requests(pattern: str) -> tuple[PromptGroundedLLM, dict]:
    """Run ``pattern`` through the real API on the grounded fake with a
    caller hint; returns the fake and the caller context used."""

    hint = {"audience": "hint-for-kids"}
    if pattern == "rewoo":
        llm = PromptGroundedLLM(
            facts={
                "plan_blueprint": ([_lookup_step(1, "capital")], "capital of France"),
                "final_answer": ("Paris", "capital of France"),
            }
        )
        Agent("rewoo", _rewoo_registry([]), llm_interface=llm).run(
            _REWOO_TASK, initial_context=hint
        )
    elif pattern == "orchestrator":
        llm = PromptGroundedLLM(
            facts={
                "subtasks": (["part one"], "Plan the trip"),
                "all_collected": (True, "done part one"),
            }
        )
        Agent(
            "orchestrator",
            worker_factory=lambda t: RunResult(answer=f"done {t}", status=Status.OK),
            max_iterations=8,
            llm_interface=llm,
        ).run("Plan the trip", initial_context=hint)
    elif pattern.startswith("adapt"):
        decompose = pattern == "adapt_decompose"
        llm = PromptGroundedLLM(
            facts={
                "attempt_result": ("A direct answer to the plan", "Plan the trip"),
                "attempt_succeeded": (not decompose, "A direct answer"),
                "subtasks": (["pick dates"], "A direct answer"),
            }
        )
        Agent("adapt", max_iterations=10, max_depth=1, llm_interface=llm).run(
            "Plan the trip", initial_context=hint
        )
    else:
        llm = _TurnAwareLLM(_debate_derived(), responses={"conclude": _CONCLUDE_TEXT})
        Agent("debate", max_rounds=2, llm_interface=llm).run(_DEBATE_TASK)
    return llm, hint


_NARROWED_FIELDS: dict[str, list[str]] = {
    "orchestrator": [ContextKeys.SUBTASKS, ContextKeys.ALL_COLLECTED],
    "adapt": [ContextKeys.ATTEMPT_RESULT, ContextKeys.ATTEMPT_SUCCEEDED],
    "adapt_decompose": [ContextKeys.SUBTASKS],
    "rewoo": [ContextKeys.PLAN_BLUEPRINT],
    "debate": [ContextKeys.CONSENSUS_REACHED],
}


class TestCoveredStatesMakeNoBulkCall:
    """plan 07ad3f8c step 10 (D-031): REWOO ``plan_all`` and the orchestrator's
    ``orchestrate`` / ``collect`` extract through their typed fields only."""


class TestNarrowedPlannerFields:
    """Fix 21.1 (review loops #7): the fields core used to auto-mint with the
    whole context (``agent_trace`` included) are explicit typed configs whose
    prompts show the task, the values they judge and the caller's keys."""

    def test_field_prompts_exclude_agent_trace(self, subtests):
        for pattern in list(_NARROWED_FIELDS):
            with subtests.test(pattern=pattern):
                llm, hint = _no_trace_run_requests(pattern)

                for name in _NARROWED_FIELDS[pattern]:
                    requests = _field_requests(llm, name)
                    assert requests, name
                    for request in requests:
                        assert ContextKeys.AGENT_TRACE not in (request.context or {}), (
                            name
                        )
                        assert ContextKeys.TASK in request.context, name
                        if pattern != "debate":
                            assert request.context.get("audience") == hint["audience"]


def _field_instructions(fsm: dict, state: str) -> dict[str, str]:
    return {
        f["field_name"]: f["extraction_instructions"]
        for f in fsm["states"][state]["conversation"].get("field_extractions", [])
    }


class TestGeneratedFieldsAreComposed:
    """Step 21 sweep: live qwen3.5:4b returned null for the Reflexion
    reflection/lessons and PlanExecute step_result ("not in the user
    message"); every generated text field opens with the compose sentence,
    the tool selection fields do not."""

    _SENTENCE = "compose it yourself now and never return null"


# Step 24 (API-01): the only evidence for the tool call is in the instructions.
_POLICY = "Follow POLICY-7: look every fact up before answering."
_POLICY_FACTS: dict[str, tuple[object, str]] = {
    "tool_name": ("lookup", "POLICY-7"),
    "tool_input": ({"query": "capital of France"}, "POLICY-7"),
    "should_terminate": (True, "is Paris"),
}


def _spoken_replies(llm: PromptGroundedLLM) -> list:
    """Pass-2 requests (core makes none for a silent state)."""
    return llm.calls("generate_response")


class TestAgentInstructions:
    """Step 24 (API-01): ``system_prompt`` / ``AgentSettings.instructions``
    reach the prompts the model decides on, and silent states stay silent."""

    def _react(self, *args: object, **kwargs: object):
        from fsm_llm.agents import create_agent

        runs: list[str] = []
        llm = PromptGroundedLLM(facts=_POLICY_FACTS, default_response="Paris")
        agent = create_agent(
            *args,  # type: ignore[arg-type]
            tools=_lookup_registry(runs),
            max_iterations=6,
            llm_interface=llm,
            **kwargs,
        )
        return runs, llm, agent.run("What is the capital of France?")


# ---------------------------------------------------------------------------
# Fix 13.1: ``success`` reflects who concluded (D-051 of plan 06a5ec0a)
# ---------------------------------------------------------------------------


def _haiku_output(text: str, _ctx: dict) -> object:
    if "ADD-IMAGERY" in text:
        return "HAIKU-2"
    return "HAIKU-1" if "haiku" in text else None


def _haiku_evaluation(out: str, _ctx: dict) -> object:
    from fsm_llm.agents.definitions import EvaluationResult

    ok = out == "HAIKU-2"
    return EvaluationResult(
        passed=ok, score=1.0 if ok else 0.2, feedback="ok" if ok else "ADD-IMAGERY"
    )


# should_terminate is grounded only once the lookup observation ("is Paris")
# is in the think prompt, so turn 1 selects the tool and turn 2 concludes.
_NO_TERMINATE = {k: v for k, v in _REACT_FACTS.items() if k != "should_terminate"}


class _PlantingLLM(PromptGroundedLLM):
    """Every bulk extraction also returns ``planted`` (a model writing
    framework keys through a state's bulk call)."""

    def __init__(self, planted: dict, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.planted = dict(planted)

    def extract_bulk_data(self, request: BulkExtractionRequest):
        response = super().extract_bulk_data(request)
        response.extracted_data.update(self.planted)
        return response


class TestSuccessReflectsWhoConcluded:
    """A forced reason is reported only when the framework, not the model or
    judge, decided the outcome; a genuine pass on the budget's last round is a
    success. Framework keys cannot be planted by extraction."""

    # -- EvalOpt / MakerChecker: forced_pass only on an overridden verdict --

    def _evalopt(self, max_iterations: int):
        return Agent(
            "evaluator_optimizer",
            max_iterations=max_iterations,
            **with_evaluator(_haiku_evaluation),
            max_refinements=3,
            llm_interface=_TurnAwareLLM({ContextKeys.GENERATED_OUTPUT: _haiku_output}),
        ).run("Write a haiku about rain")

    def test_evalopt_pass_on_the_limiter_round_is_success(self, subtests):
        for max_iterations in [3, 4, 5]:
            with subtests.test(max_iterations=max_iterations):
                result = self._evalopt(max_iterations)

                assert result.answer == "HAIKU-2"
                assert result.outputs[ContextKeys.EVALUATION_RESULT]["passed"] is True
                assert (result.success, result.detail["stop_reason"]) == (
                    True,
                    "answered",
                )

    def test_evalopt_budget_forced_failing_output_is_forced_pass(self):
        result = self._evalopt(2)

        assert result.answer == "HAIKU-1"
        assert (result.success, result.detail["stop_reason"]) == (False, "forced_pass")

    def _maker_checker(self, max_iterations: int):
        return Agent(
            "maker_checker",
            max_iterations=max_iterations,
            maker_instructions="Write a haiku.",
            checker_instructions="Check.",
            max_revisions=3,
            llm_interface=_TurnAwareLLM(_maker_checker_derived()),
        ).run(_MC_TASK)

    def test_maker_checker_budget_forced_failing_draft_is_forced_pass(self):
        result = self._maker_checker(2)

        assert result.answer == "DRAFT-1"
        assert (result.success, result.detail["stop_reason"]) == (False, "forced_pass")

    # -- Reflexion: the max_reflections cap is a forced stop --

    # -- ReAct family: a model conclusion on the last think turn succeeds --

    def _react_family(self, pattern: str, facts: dict, max_iterations: int):
        runs: list[str] = []
        result = Agent(
            pattern,
            tools=_lookup_registry(runs),
            max_iterations=max_iterations,
            llm_interface=PromptGroundedLLM(facts=facts),
        ).run("What is the capital of France?")
        return runs, result

    def test_limiter_forced_conclusion_is_still_max_iterations(self, subtests):
        for pattern in ["react", "reasoning_react"]:
            for max_iterations in [1, 2, 3]:
                with subtests.test(pattern=pattern, max_iterations=max_iterations):
                    runs, result = self._react_family(
                        pattern, _NO_TERMINATE, max_iterations
                    )

                    assert runs
                    assert result.answer
                    assert (result.success, result.detail["stop_reason"]) == (
                        False,
                        "max_iterations",
                    )

    def test_documented_react_budget_counts(self, subtests):
        for max_iterations, tool_turns, think_turns in [
            (1, 1, 2),
            (2, 1, 2),
            (3, 2, 3),
        ]:
            with subtests.test(
                max_iterations=max_iterations,
                tool_turns=tool_turns,
                think_turns=think_turns,
            ):
                # D-028 as documented: N >= 2 gives N think turns and N - 1 tool
                # turns; N = 1 behaves like N = 2.
                runs, result = self._react_family(
                    "react", _NO_TERMINATE, max_iterations
                )

                assert len(runs) == tool_turns
                assert result.outputs[ContextKeys.ITERATION_COUNT] == think_turns

    # -- Debate: a forced consensus is forced; the success key survives --

    def _debate(self, derived: dict, num_rounds: int = 2):
        llm = _TurnAwareLLM(derived, responses={"conclude": _CONCLUDE_TEXT})
        return Agent("debate", max_rounds=num_rounds, llm_interface=llm).run(
            _DEBATE_TASK
        )

    # -- Framework keys are handler-only on every agent FSM --
