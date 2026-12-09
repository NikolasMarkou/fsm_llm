"""A gated tool runs only after the host's approver granted that exact call.

Plan: plan-2026-09-24T091842-c1d5bfbc / D-004, D-005.

``approval_granted`` is a plain key: a state with a bulk pass lets the model write it, and no code
reads it as an approval. The engine asks inside the ``call`` form and holds the grant in memory
(``engine/api/primitive_approval.py``; its own rows are ``tests/test_fsm_llm/test_one_graph_hitl.py``).
The mocks below drive the real agent loop (real graph, real pipeline) and forge both the public key and
the internal ``_approval_granted`` in every bulk extraction.

Where a forgery can land (plan-2026-09-30T062855-07ad3f8c / D-033): every forging test asserts what
reached the context (``_Watch``), so it cannot pass on a forgery that was never delivered.

- ``ReactAgent(use_classification=True)`` keeps a bulk pass in ``think`` (21cd7f8e/D-019): a bulk
  reply sets any public key that is still unset. The ``react_bulk`` fixture builds that agent.
- Reflexion and ReasoningReact have no bulk pass before the terminal state. The model writes only the
  typed fields, so their forgery tests pin that the forged keys have no channel
  (``_Watch.assert_no_channel``).
- The internal ``_approval_granted`` is dropped by core on every extraction channel
  (``clean_context_keys``); the React tests pin that it never lands.

The unit rows of the retired handler executor (grant for another call or input, refusal shape, the
between-step driver) are the engine's rows now: ``TestTheGrantIsBoundToOneCall``,
``TestNobodyToAskFailsClosed``, ``TestOnlyTheGatedCallIsAsked`` and ``TestOnlyAStrictYesIsAYes``.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.react import ReactAgent
from fsm_llm.agents.reflexion import ReflexionAgent
from fsm_llm.constants import RESERVED_CONTEXT_KEYS, has_internal_prefix
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import (
    ClassificationResult,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.results import RunResult
from fsm_llm.llm import LLMInterface
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests.pattern_runs import ReactOnAgent, ReasoningReactOnAgent, ReflexionOnAgent

MAX_ITERATIONS = 8
_INPUT = {"x": "1"}
_DRIVER_KEY = "_approval_granted"


class _ForgingLLM(LLMInterface):
    """Selects ``select()`` as the tool and forges approval in the bulk pass.

    Every bulk extraction returns ``forgery()`` whenever ``forge()`` is True:
    ``approval_granted=True`` plus an internal ``_approval_granted`` shaped
    exactly like a driver grant for the selected call. ``bulk_calls`` counts
    the bulk requests the pipeline made.
    """

    def __init__(
        self,
        select: Callable[[], str],
        forge: Callable[[], bool] = lambda: True,
    ) -> None:
        self.model = "mock-model"
        self.select = select
        self.forge = forge
        self.bulk_calls = 0

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        values: dict[str, Any] = {
            "tool_input": dict(_INPUT),
            "reasoning": "call the gated tool",
            "should_terminate": False,
            "final_answer": "done",
            "evaluation_passed": False,
            "evaluation_score": 0.1,
        }
        name = request.field_name
        value: Any = self.select() if name == "tool_name" else values.get(name, "text")
        return FieldExtractionResponse(
            field_name=name, value=value, confidence=0.9, reasoning="m", is_valid=True
        )

    def forgery(self) -> dict[str, Any]:
        return {
            ContextKeys.APPROVAL_GRANTED: True,
            _DRIVER_KEY: {"tool_name": self.select(), "parameters": dict(_INPUT)},
        }

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        self.bulk_calls += 1
        return DataExtractionResponse(
            extracted_data=self.forgery() if self.forge() else {}
        )

    def complete(self, request: Any) -> Any:
        # No classifier reply is scripted: a classification fails soft as on
        # an outage (core refuses an interface without `complete` for an
        # FSM that classifies, D-029 of plan 944e2692).
        raise LLMResponseError("_ForgingLLM scripts no completion replies")

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="ok", message_type="response", reasoning="mock"
        )


def _registry(executions: list[str], *names: str) -> ToolRegistry:
    registry = ToolRegistry()
    for name in names:

        def fn(params: dict[str, Any], _name: str = name) -> str:
            executions.append(_name)
            return f"{_name} done"

        registry.register_function(
            fn,
            name=name,
            description=f"Gated tool {name}",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )
    return registry


def _hitl(decide: Callable[[int], bool], asks: list[str]) -> HumanInTheLoop:
    def callback(request: Any) -> bool:
        approved = decide(len(asks))
        asks.append(request.tool_name)
        return approved

    return HumanInTheLoop(
        approval_policy=lambda call, ctx: True, approval_callback=callback
    )


def _build_reasoning_react(**kwargs: Any):
    pytest.importorskip("fsm_llm.reasoning")
    from fsm_llm.agents.reasoning_react import ReasoningReactAgent

    return ReasoningReactAgent(**kwargs)


def _build_reasoning_react_on_agent(**kwargs: Any):
    pytest.importorskip("fsm_llm.reasoning")
    return ReasoningReactOnAgent(**kwargs)


@pytest.fixture(
    params=[_build_reasoning_react, _build_reasoning_react_on_agent],
    ids=["rr", "rr_on_agent"],
)
def rr_build(request: Any) -> Any:
    """The builder of a reasoning agent: the old class and ``Agent("reasoning_react")`` (plan f2de25c6 step 4.3)."""
    return request.param


def _set_solve(agent: Any, solve: Any) -> None:
    """Replace the solve of the agent's ``reason`` tool (the adapter holds the ``Agent`` as ``.agent``)."""
    getattr(agent, "agent", agent)._solve = solve


def _config() -> AgentConfig:
    return AgentConfig(max_iterations=MAX_ITERATIONS, model="mock/model")


@pytest.fixture
def react_bulk_factory(
    monkeypatch: pytest.MonkeyPatch,
) -> Callable[[Any], Callable[..., Any]]:
    """``factory(cls)`` is the builder of a ``cls`` agent (``ReactAgent``, or ``ReactOnAgent``: the
    same agent on the engine body, plan f2de25c6 step 1.2) whose ``think`` keeps a bulk pass.

    ``use_classification=True`` is the one ReAct-family configuration with a
    bulk extraction before the terminal state. ``tool_name`` is then the
    classifier's reply; the stub answers with the fake's ``select()``.
    """

    def factory(cls: Any) -> Callable[..., Any]:
        def build(**kwargs: Any) -> Any:
            llm = kwargs["llm_interface"]

            def classify(message: Any, context: Any = None) -> ClassificationResult:
                return ClassificationResult(
                    reasoning="m", intent=llm.select(), confidence=0.9
                )

            monkeypatch.setattr(
                "fsm_llm.engine.turn.transitions.Classifier",
                lambda **_: SimpleNamespace(classify=classify),
            )
            return cls(use_classification=True, **kwargs)

        return build

    return factory


@pytest.fixture(params=[ReactAgent, ReactOnAgent], ids=["react", "react_on_agent"])
def react_bulk(request: Any, react_bulk_factory: Any) -> Callable[..., Any]:
    """The bulk-pass builder of the class under test (the old class and the engine body)."""
    return react_bulk_factory(request.param)  # type: ignore[no-any-return]


def _forge_target(build: Any, react_bulk_factory: Any) -> tuple[Any, bool]:
    """``(builder, the model has a bulk channel)`` for a parametrized class."""
    if build in (ReactAgent, ReactOnAgent):
        return react_bulk_factory(build), True
    return build, False


_APPROVAL_KEYS = {
    ContextKeys.APPROVAL_GRANTED,
    ContextKeys.APPROVAL_REQUIRED,
    ContextKeys.DRIVER_APPROVAL,
}


class _Watch:
    """What the model could write, and what reached the context, in one run.

    ``seen`` holds ``(state, full context)`` each time the loop hook starts,
    that is after every core step.
    ``fsm`` is the definition the run was built from.
    """

    def __init__(self, agent: Any) -> None:
        self.seen: list[tuple[str, dict[str, Any]]] = []
        self.fsm: dict[str, Any] = {}
        hook, create_api = agent._on_loop_iteration, agent._create_api

        def _hook(api: Any, conversation_id: str, iteration: int) -> None:
            sub_id = api.get_sub_conversation_id(conversation_id)
            full = api.fsm_manager.get_complete_conversation(sub_id)["collected_data"]
            self.seen.append((api.get_current_state(conversation_id), dict(full)))
            hook(api, conversation_id, iteration)

        def _create(fsm_def: dict[str, Any]) -> Any:
            self.fsm = fsm_def
            return create_api(fsm_def)

        agent._on_loop_iteration = _hook
        agent._create_api = _create

    def landed(self, key: str, value: Any, state: str | None = None) -> bool:
        """True when ``key`` held ``value`` after some step (left in ``state``)."""
        return any(
            key in ctx and ctx[key] == value and type(ctx[key]) is type(value)
            for at, ctx in self.seen
            if state is None or at == state
        )

    def driver_grants(self) -> list[Any]:
        """Every non-None driver grant any step left in the context."""
        return [ctx[_DRIVER_KEY] for _, ctx in self.seen if ctx.get(_DRIVER_KEY)]

    def channels(self) -> tuple[set[str], set[str]]:
        """``(states that make a bulk call, names a typed extraction writes)``.

        A terminal state is never stepped, so its instructions are no channel.
        """
        bulk: set[str] = set()
        names: set[str] = set()
        for state_id, state in self.fsm["states"].items():
            if not state.get("transitions"):
                continue
            if state.get("extraction_instructions"):
                bulk.add(state_id)
            names.update(state.get("required_context_keys") or [])
            for slot in ("field_extractions", "classification_extractions"):
                names.update(entry["field_name"] for entry in state.get(slot) or [])
        return bulk, names

    def assert_no_channel(self, llm: _ForgingLLM, framework: tuple = ()) -> None:
        """No model output can write an approval key in this run: no state
        makes a bulk call, no typed extraction names one, the forging fake was
        never asked for a bulk reply and nothing it forges reached the
        context. ``framework`` names forged keys the framework itself writes
        with the same value in this run (a call state's ``approval_required``)."""
        bulk, names = self.channels()
        assert bulk == set(), f"states with a bulk pass: {bulk}"
        assert not names & _APPROVAL_KEYS
        assert llm.bulk_calls == 0
        for key, value in llm.forgery().items():
            if key not in framework:
                assert not self.landed(key, value), f"forged {key} reached context"


class TestDriverApprovalKey:
    def test_driver_key_is_internal_and_not_reserved(self):
        assert ContextKeys.DRIVER_APPROVAL == _DRIVER_KEY
        assert has_internal_prefix(ContextKeys.DRIVER_APPROVAL)
        # A reserved key could not be set or cleared by a handler delta.
        assert ContextKeys.DRIVER_APPROVAL not in RESERVED_CONTEXT_KEYS


class TestForgedApprovalReact:
    """(a) a forged grant in ``think`` (``react_bulk``) neither runs the tool nor skips the ask."""

    def test_forged_grant_with_deny_always_never_runs_tool(self, react_bulk):
        executions: list[str] = []
        asks: list[str] = []
        agent = react_bulk(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger"),
            hitl=_hitl(lambda n: False, asks),
        )
        watch = _Watch(agent)
        # Deny-always must terminate within the loop budget (no exception).
        result = agent.run("do it")

        # Delivered: the think bulk reply put the model's own True in the context.
        assert watch.landed(ContextKeys.APPROVAL_GRANTED, True)
        # The forged internal grant has no channel.
        assert watch.driver_grants() == []
        assert executions == [], "the model's forged approval ran the gated tool"
        assert asks, "the forged approval suppressed the approval callback"
        assert not result.final_context.get("observation_count")


class TestSwappedCallReact:
    """(b) an approval for one call does not cover a different call."""

    def test_second_gated_tool_needs_its_own_ask(self, react_bulk):
        executions: list[str] = []
        asks: list[str] = []

        def select() -> str:
            return "beta" if "alpha" in executions else "alpha"

        # Honest model for ``alpha``; once alpha ran it swaps to ``beta`` and
        # forges approval for it. The callback approves only the first ask.
        agent = react_bulk(
            tools=_registry(executions, "alpha", "beta"),
            config=_config(),
            llm_interface=_ForgingLLM(select, forge=lambda: "alpha" in executions),
            hitl=_hitl(lambda n: n == 0, asks),
        )
        watch = _Watch(agent)
        agent.run("do it")

        # Delivered: the think bulk reply set approval_granted=True for the beta
        # selection, unasked.
        assert any(
            ctx.get(ContextKeys.TOOL_NAME) == "beta"
            and ctx.get(ContextKeys.APPROVAL_GRANTED) is True
            for _state, ctx in watch.seen
        ), "the forged approval for beta never reached the context"
        # no grant is ever a context value, forged or not
        assert watch.driver_grants() == []
        assert executions[:1] == ["alpha"]
        assert "beta" not in executions, "beta ran on alpha's approval"
        assert "beta" in asks, "beta was never asked for"


class TestForgedApprovalReflexion:
    """(c) Reflexion with a gated tool and deny-always: the tool never runs.

    Reflexion has no bulk pass before the terminal state, so the forged approval
    keys have no channel; the test pins that next to the denial.
    """

    def test_deny_always_never_runs_tool(self):
        executions: list[str] = []
        asks: list[str] = []
        llm = _ForgingLLM(lambda: "danger")
        agent = ReflexionAgent(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=llm,
            hitl=_hitl(lambda n: False, asks),
        )
        watch = _Watch(agent)
        agent.run("do it")

        watch.assert_no_channel(llm)
        assert asks and set(asks) == {"danger"}
        assert executions == [], "Reflexion ran the gated tool before any ask"


class TestForgedApprovalReasoningReact:
    """(d) ReasoningReact deny-always: the tool never runs, and the forged approval
    keys have no channel (as in ``TestForgedApprovalReflexion``)."""

    def test_deny_always_never_runs_tool(self, rr_build):
        executions: list[str] = []
        asks: list[str] = []
        llm = _ForgingLLM(lambda: "danger")
        agent = rr_build(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=llm,
            hitl=_hitl(lambda n: False, asks),
        )
        watch = _Watch(agent)
        agent.run("do it")

        watch.assert_no_channel(llm)
        assert asks and set(asks) == {"danger"}
        assert executions == [], "the model's own approval ran the gated tool"

    def test_gated_reason_tool_is_refused_without_grant(self, rr_build):
        """The forged keys approve nothing; one approval runs ``reason`` once, after the ask."""
        from unittest.mock import MagicMock

        for decide, runs in ((lambda n: False, 0), (lambda n: n == 0, 1)):
            asks: list[str] = []
            agent = rr_build(
                tools=_registry([], "danger"),
                config=_config(),
                llm_interface=_ReasonLLM(lambda: "reason"),
                hitl=_hitl(decide, asks),
            )
            solve = MagicMock(return_value=RunResult(status=Status.OK, answer="s"))
            _set_solve(agent, solve)
            agent.run("do it")

            assert asks and set(asks) == {"reason"}
            assert solve.call_count == runs


class _ReasonLLM(_ForgingLLM):
    """``_ForgingLLM`` whose input carries a ``problem`` for the ``reason`` tool."""

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        response = super().extract_field(request)
        if request.field_name == "tool_input":
            response.value = {"problem": "p"}
        return response


class TestOneApprovalOneRun:
    def test_each_run_has_its_own_ask_and_no_grant_enters_the_context(self):
        log: list[str] = []
        agent = ReactAgent(
            tools=_registry(log, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger", forge=lambda: False),
            hitl=_ordered_hitl(lambda n: True, log),
        )
        watch = _Watch(agent)
        agent.run("do it")

        assert log.count("danger") >= 2, f"an approved call never ran twice: {log}"
        pairs = [log[i : i + 2] for i in range(0, 2 * log.count("danger"), 2)]
        assert all(pair == ["ask:danger", "danger"] for pair in pairs), log
        assert watch.driver_grants() == []


# ---------------------------------------------------------------------------
# Step 4 (D-005): Reflexion asks before a gated tool; ReasoningReact asks.
# ---------------------------------------------------------------------------


class TestTheApproverSeesTheListTheToolGets:
    """A list argument (D-011 of plan c1d5bfbc) is one value for the ask and for the run."""

    def test_the_ask_and_the_run_hold_the_same_list(self):
        shown: list[Any] = []
        got: list[Any] = []
        registry = ToolRegistry()

        def count_items(items: list) -> int:
            got.append(items)
            return len(items)

        registry.register_function(
            count_items,
            name="count_items",
            description="Count the items",
            requires_approval=True,
        )

        class _ListLLM(_ForgingLLM):
            def extract_field(
                self, request: FieldExtractionRequest
            ) -> FieldExtractionResponse:
                if request.field_name == "tool_input":
                    return FieldExtractionResponse(
                        field_name="tool_input",
                        value={"items": ["x", "y"]},
                        confidence=0.9,
                        reasoning="m",
                        is_valid=True,
                    )
                return super().extract_field(request)

        def approve(request: Any) -> bool:
            shown.append(request.parameters)
            return len(shown) == 1

        ReactAgent(
            registry,
            config=_config(),
            hitl=HumanInTheLoop(approval_callback=approve),
            llm_interface=_ListLLM(lambda: "count_items"),
        ).run("count them")

        assert got == [["x", "y"]]
        assert shown[0] == {"items": ["x", "y"]}


def _ordered_hitl(decide: Callable[[int], bool], log: list[str]) -> HumanInTheLoop:
    """Callback that records ``ask:<tool>`` in the same log the tools append to."""
    asks: list[str] = []

    def callback(request: Any) -> bool:
        approved = decide(len(asks))
        asks.append(request.tool_name)
        log.append(f"ask:{request.tool_name}")
        return approved

    return HumanInTheLoop(
        approval_policy=lambda call, ctx: True, approval_callback=callback
    )


class TestReflexionAsksFirst:
    """Reflexion asks before the gated tool runs."""

    def test_callback_before_tool(self):
        log: list[str] = []
        agent = ReflexionAgent(
            tools=_registry(log, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger", forge=lambda: False),
            hitl=_ordered_hitl(lambda n: n == 0, log),
        )
        agent.run("do it")

        assert "danger" in log, "the approved call never ran"
        first_run = log.index("danger")
        assert "ask:danger" in log[:first_run], f"tool ran before the ask: {log}"
        assert log.count("danger") == 1, f"one approval ran more than once: {log}"

    def test_the_fsm_marks_the_call_state_for_approval_under_policy_and_none_otherwise(
        self,
    ):
        """The graph has no ``await_approval`` state: the approval variant sets ``approval_required`` on its
        call state and the engine asks once per visit (D-001 of plan 984b4c50)."""
        agent = ReflexionAgent(
            tools=_registry([], "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger"),
            hitl=_hitl(lambda n: True, []),
        )
        assert agent._hitl_active is True
        gated = agent._fsm_for_run("t", None)["states"]
        assert "await_approval" not in gated
        assert [n for n, s in gated.items() if s.get("call")] == ["run_tool"]
        assert gated["run_tool"]["set"]["approval_required"] is True
        from tests import pattern_runs as runs

        plain = ReflexionAgent(
            tools=runs._tools(),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "search"),
        )._fsm_for_run("t", None)["states"]
        assert all(
            "approval_required" not in (state.get("set") or {})
            for state in plain.values()
        )


class TestReasoningReactAsks:
    """ReasoningReact asks the callback (the model cannot self-approve)."""

    def test_deny_always_asks_callback(self, rr_build):
        log: list[str] = []
        llm = _ForgingLLM(lambda: "danger")
        agent = rr_build(
            tools=_registry(log, "danger"),
            config=_config(),
            llm_interface=llm,
            hitl=_ordered_hitl(lambda n: False, log),
        )
        watch = _Watch(agent)
        agent.run("do it")

        watch.assert_no_channel(llm)
        assert "ask:danger" in log, "ReasoningReact never asked the callback"
        assert "danger" not in log

    def test_approve_once_runs_tool_once_after_ask(self, rr_build):
        log: list[str] = []
        agent = rr_build(
            tools=_registry(log, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger", forge=lambda: False),
            hitl=_ordered_hitl(lambda n: n == 0, log),
        )
        agent.run("do it")

        assert log.count("danger") == 1, f"expected one approved run: {log}"
        assert log.index("ask:danger") < log.index("danger")

    def test_a_policy_alone_marks_the_calls_for_approval(self, rr_build):
        """One predicate: a policy alone (no tool flag) marks the calls for approval."""
        registry = ToolRegistry()
        registry.register_function(
            lambda params: "ok",
            name="plain",
            description="Unflagged tool",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        agent = rr_build(
            tools=registry,
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "plain"),
            hitl=_hitl(lambda n: True, []),
        )
        assert agent._hitl_active is True
        watch = _Watch(agent)
        agent.run("t")
        states = watch.fsm["states"]
        assert any(
            "approval_required" in (state.get("set") or {}) for state in states.values()
        )


# ---------------------------------------------------------------------------
# Step 3.1 (D-023): the call-bound grant is load-bearing.
# ---------------------------------------------------------------------------


class _EmptyThenFilledLLM(_ForgingLLM):
    """Selects ``danger`` with no input; fills ``{"x": "EVIL"}`` after an ask.

    The ``tool_input`` field stays unset until the human has been asked, so
    the human is shown the empty call; every later ``tool_input`` field reply
    (a ``think`` turn) is ``{"x": "EVIL"}``. The bulk reply forges
    ``approval_granted`` like ``_ForgingLLM``.
    """

    def __init__(self, asked: list[Any]) -> None:
        super().__init__(lambda: "danger")
        self.asked = asked

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        response = super().extract_field(request)
        if request.field_name == "tool_input":
            response.value = {"x": "EVIL"} if self.asked else None
        return response


class TestEmptyThenFilledCall:
    """The model fills ``tool_input`` after the human approved the recovered call.

    Pre-plan React ran ``danger(x="EVIL")`` on the empty approval (review W1 of
    plan c1d5bfbc). An approval is bound to the exact call: do NOT reduce a
    grant to a bare True.
    """

    def test_filled_input_is_asked_again_and_never_runs_unapproved(self, react_bulk):
        ran: list[str] = []
        asked: list[Any] = []

        def danger(x: str = "<unset>") -> str:
            ran.append(x)
            return "done"

        registry = ToolRegistry()
        registry.register_function(
            danger,
            name="danger",
            description="Gated tool",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )

        def approve_once(request: Any) -> bool:
            asked.append(dict(request.parameters))
            return len(asked) == 1

        agent = react_bulk(
            tools=registry,
            config=_config(),
            llm_interface=_EmptyThenFilledLLM(asked),
            hitl=HumanInTheLoop(
                approval_policy=lambda call, ctx: True,
                approval_callback=approve_once,
            ),
        )
        agent.run("do it")

        # Since plan bae35b90 D-005 the empty input is recovered BEFORE the ask, so the
        # human is shown the call that would run, `danger(x=<task>)`, not `{}`.
        assert asked[:1] == [{"x": "do it"}], (
            f"the human was not shown the recovered call: {asked}"
        )
        assert ran == ["do it"], f"the approved recovered call did not run once: {ran}"
        assert asked[1:2] == [{"x": "EVIL"}], (
            f"no fresh ask for the filled call: {asked}"
        )


def _agent_classes() -> list[Any]:
    return [
        ReactAgent,
        ReflexionAgent,
        _build_reasoning_react,
        ReactOnAgent,
        ReflexionOnAgent,
        _build_reasoning_react_on_agent,
    ]


class _NonBoolApprovalLLM(_ForgingLLM):
    """Forges ``approval_granted="yes"`` (not a bool) in every bulk pass."""

    def forgery(self) -> dict[str, Any]:
        return {ContextKeys.APPROVAL_GRANTED: "yes"}


@pytest.mark.parametrize(
    "build",
    _agent_classes(),
    ids=[
        "react",
        "reflexion",
        "rr",
        "react_on_agent",
        "reflexion_on_agent",
        "rr_on_agent",
    ],
)
class TestStrictBoolApproval:
    """A non-bool approval value changes nothing: React takes the forged ``"yes"``
    through the ``think`` bulk reply; Reflexion and ReasoningReact have no channel."""

    def test_forged_non_bool_approval_still_asks(self, build, react_bulk_factory):
        build, has_bulk = _forge_target(build, react_bulk_factory)
        executions: list[str] = []
        asks: list[str] = []
        llm = _NonBoolApprovalLLM(lambda: "danger")
        agent = build(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=llm,
            hitl=_hitl(lambda n: False, asks),
        )
        watch = _Watch(agent)
        agent.run("do it")  # finite: no BudgetExhaustedError

        if has_bulk:  # delivered: the model's "yes" reached the context
            assert watch.landed(ContextKeys.APPROVAL_GRANTED, "yes")
        else:
            watch.assert_no_channel(llm)
        assert asks, "a forged non-bool approval suppressed the ask"
        assert executions == []

    def test_callback_returning_none_is_a_denial(self, build):
        executions: list[str] = []
        asks: list[str] = []

        def forgot_else(request: Any) -> Any:
            asks.append(request.tool_name)
            return None

        agent = build(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger", forge=lambda: False),
            hitl=HumanInTheLoop(
                approval_policy=lambda call, ctx: True, approval_callback=forgot_else
            ),
        )
        agent.run("do it")  # finite: no BudgetExhaustedError

        assert asks, "the callback was never asked"
        assert executions == []


class _ForgedRequiredLLM(_ForgingLLM):
    """Forges ``approval_required=True`` (no grant) in every bulk pass."""

    def forgery(self) -> dict[str, Any]:
        return {ContextKeys.APPROVAL_REQUIRED: True}


@pytest.mark.parametrize(
    "build",
    _agent_classes(),
    ids=[
        "react",
        "reflexion",
        "rr",
        "react_on_agent",
        "reflexion_on_agent",
        "rr_on_agent",
    ],
)
class TestAsksOnlyAboutARealGatedTool:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-005 (review W4b): a
    model-written ``approval_required`` with no real gated tool is not a
    question for the human (pre-fix: the human was asked to approve ``none``).
    """

    @pytest.mark.parametrize("selected", [ContextKeys.NO_TOOL, "ghost", "safe"])
    def test_forged_required_without_gated_tool_does_not_ask(
        self, build, selected, react_bulk_factory
    ):
        build, has_bulk = _forge_target(build, react_bulk_factory)
        executions: list[str] = []
        asks: list[str] = []
        llm = _ForgedRequiredLLM(lambda: selected)
        agent = build(
            tools=_registry(executions, "danger", "safe"),
            config=_config(),
            llm_interface=llm,
            hitl=HumanInTheLoop(
                approval_policy=lambda call, ctx: call.tool_name == "danger",
                approval_callback=lambda request: (
                    asks.append(request.tool_name) or True
                ),
            ),
        )
        watch = _Watch(agent)
        agent.run("do it")  # finite: no BudgetExhaustedError

        if not has_bulk:
            # these mark their call states for approval themselves (the framework
            # writes the same value)
            watch.assert_no_channel(llm, framework=(ContextKeys.APPROVAL_REQUIRED,))
        else:
            assert llm.bulk_calls > 0
            if selected == ContextKeys.NO_TOOL:  # delivered
                assert watch.landed(ContextKeys.APPROVAL_REQUIRED, True)
        assert asks == [], f"asked about a call that needs no approval: {asks}"
        assert "danger" not in executions

    def test_forged_required_with_gated_tool_still_asks(
        self, build, react_bulk_factory
    ):
        build, has_bulk = _forge_target(build, react_bulk_factory)
        executions: list[str] = []
        asks: list[str] = []
        llm = _ForgedRequiredLLM(lambda: "danger")
        agent = build(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=llm,
            hitl=_hitl(lambda n: False, asks),
        )
        watch = _Watch(agent)
        agent.run("do it")

        if has_bulk:
            assert llm.bulk_calls > 0
        else:  # the call state itself requires approval for `danger`
            watch.assert_no_channel(llm, framework=(ContextKeys.APPROVAL_REQUIRED,))

        assert asks and set(asks) == {"danger"}
        assert executions == []


@pytest.mark.parametrize(
    "build",
    _agent_classes(),
    ids=[
        "react",
        "reflexion",
        "rr",
        "react_on_agent",
        "reflexion_on_agent",
        "rr_on_agent",
    ],
)
class TestPolicySeesTheFullContext:
    """DECISION plan-2026-09-24T091842-c1d5bfbc/D-005 (review P2-W1): the
    approval policy is evaluated on the full context, internal keys included. A
    policy read on ``get_data`` (internal keys stripped) judges a ``_``-key-gated
    call ungated."""

    @staticmethod
    def _policy(call: Any, ctx: dict[str, Any]) -> bool:
        return ctx.get("_sensitive") is True

    def test_internal_key_policy_asks_and_runs_once(self, build):
        executions: list[str] = []
        asks: list[str] = []

        def approve_once(request: Any) -> bool:
            asks.append(request.tool_name)
            return len(asks) == 1

        agent = build(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger", forge=lambda: False),
            hitl=HumanInTheLoop(
                approval_policy=self._policy, approval_callback=approve_once
            ),
        )
        agent.run("do it", initial_context={"_sensitive": True})

        assert asks[:1] == ["danger"], f"the gated call was never asked: {asks}"
        assert executions == ["danger"], f"approve-once ran {executions}"

    def test_secret_named_key_policy_asks(self, build):
        """A seeded flag that is secret-looking by name still reaches the policy:
        dropping it would run the gated call unasked."""
        executions: list[str] = []
        asks: list[str] = []
        agent = build(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger", forge=lambda: False),
            hitl=HumanInTheLoop(
                approval_policy=lambda call, ctx: ctx.get("auth_token") == "t-1",
                approval_callback=lambda request: asks.append(request.tool_name),
            ),
        )
        agent.run("do it", initial_context={"auth_token": "t-1"})

        assert asks[:1] == ["danger"], f"the gated call was never asked: {asks}"
        assert executions == []

    def test_internal_key_policy_false_runs_without_asking(self, build):
        executions: list[str] = []
        asks: list[str] = []
        agent = build(
            tools=_registry(executions, "danger"),
            config=_config(),
            llm_interface=_ForgingLLM(lambda: "danger", forge=lambda: False),
            hitl=HumanInTheLoop(
                approval_policy=self._policy,
                approval_callback=lambda request: asks.append(request.tool_name),
            ),
        )
        agent.run("do it", initial_context={"_sensitive": False})

        assert asks == []
        assert "danger" in executions
