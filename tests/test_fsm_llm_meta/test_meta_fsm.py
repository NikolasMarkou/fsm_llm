"""The meta-builder document and its two primitives.

``build_meta_builder_fsm()`` is the definition the engine runs for the meta-builder: ``start``
(initial, silent, routes the first message) -> ``collect`` (speaking) -> ``request`` (a ``call``:
the transcript of the build) -> ``build`` (the one ``llm`` state) -> ``judge`` (a ``call``: the
verdict) -> ``done`` (terminal), ``build`` again while a repair round is open, or
``build_failed`` (silent, rests until a user turn). These tests pin the structure, drive the
definition through core with a scripted ``LLMInterface`` and judge replies with the primitive.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import (
    CompletionRequest,
    CompletionResponse,
    FSMContext,
    FSMDefinition,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.core.verify import FSMValidator
from fsm_llm.meta.constants import (
    MetaBuilderStates,
    MetaBuildOutcome,
    MetaContextKeys,
)
from fsm_llm.meta.definition import build_meta_builder_fsm
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.prompts import (
    build_artifact_prompt,
    build_response_format,
)
from tests.test_fsm_llm_meta.conftest import agent_reply

from .conftest import ScriptedMetaLLM

S = MetaBuilderStates
K = MetaContextKeys

# (source, target, priority) of every edge, the documented routing.
_EDGES = {
    (S.START, S.REQUEST, 10),
    (S.START, S.COLLECT, 900),
    (S.COLLECT, S.REQUEST, 20),
    (S.REQUEST, S.BUILD_FAILED, 1),
    (S.REQUEST, S.BUILD, 10),
    (S.BUILD, S.BUILD_FAILED, 5),
    (S.BUILD, S.JUDGE, 10),
    (S.JUDGE, S.BUILD_FAILED, 1),
    (S.JUDGE, S.DONE, 10),
    (S.JUDGE, S.BUILD, 20),
    (S.JUDGE, S.BUILD_FAILED, 900),
    (S.BUILD_FAILED, S.REQUEST, 20),
    (S.BUILD_FAILED, S.COLLECT, 900),
}


@pytest.fixture
def fsm_dict() -> dict[str, Any]:
    return build_meta_builder_fsm()


@pytest.fixture
def fsm(fsm_dict: dict[str, Any]) -> FSMDefinition:
    return FSMDefinition(**fsm_dict)


def _targets(fsm: FSMDefinition, state: str) -> set[str]:
    return {t.target_state for t in fsm.states[state].transitions}


class TestStructure:
    def test_validator_reports_no_error_and_no_warning(self, fsm_dict):
        result = FSMValidator(fsm_dict).validate()
        assert result.is_valid
        assert result.errors == []
        assert result.warnings == []

    def test_the_edges_are_the_documented_routing(self, fsm):
        assert {
            (source, edge.target_state, edge.priority)
            for source, state in fsm.states.items()
            for edge in state.transitions
        } == _EDGES


class TestRouting:
    """Transitions on the documented keys, through core's evaluator."""

    @staticmethod
    def _evaluate(fsm: FSMDefinition, state: str, data: dict[str, Any]) -> Any:
        return TransitionEvaluator().evaluate_transitions(
            fsm.states[state], FSMContext(data=data)
        )

    def _next(self, fsm: FSMDefinition, state: str, data: dict[str, Any]) -> str | None:
        return self._evaluate(fsm, state, data).deterministic_transition


class TestBuildRequest:
    @staticmethod
    def _run(schema: dict[str, Any]) -> dict[str, Any]:
        return schema["properties"]["steps"]["items"]["properties"]["run"]


# ---------------------------------------------------------------------------
# Through core: the definition runs on API with a scripted interface
# ---------------------------------------------------------------------------


def _hints(**overrides: Any) -> dict[str, Any]:
    hints: dict[str, Any] = {
        K.REQUIREMENTS: [],
        K.LATEST_REQUEST: "",
        K.BUILD_REQUESTED: False,
        K.ARTIFACT_TYPE: "fsm",
    }
    hints.update(overrides)
    return hints


_SPEC = json.dumps({"name": "Bot", "description": "A bot", "states": []})


class TestThroughCore:
    def test_start_collect_request_build_judge_build_failed(self):
        from fsm_llm.meta.builder import MetaBuilderAgent

        llm = ScriptedMetaLLM(builds=[_SPEC])
        api = MetaBuilderAgent(llm_interface=llm)._create_api()
        message = "I want a support chatbot"
        conv, greeting = api.start_conversation(
            initial_context=_hints(
                **{K.REQUIREMENTS: [message], K.LATEST_REQUEST: message}
            )
        )
        assert greeting == ""  # start is silent
        assert llm.replies == []

        reply = api.converse(message, conv)
        assert api.get_current_state(conv) == S.COLLECT
        assert api.get_data(conv)[K.ARTIFACT_TYPE] == "fsm"
        assert reply == "Noted. Say 'build it' when you're ready."
        assert llm.requests == []  # the first message makes no model call

        fmt = build_response_format(ArtifactType.FSM)
        api.update_context(
            conv, {K.BUILD_REQUESTED: True, K.BUILD_RESPONSE_FORMAT: fmt}
        )
        assert api.converse("build it", conv) == ""  # request is silent
        assert api.get_current_state(conv) == S.REQUEST
        assert llm.requests == []  # the request primitive makes no model call

        # the engine runs the build alone: no step is decided outside it
        results = api.run_until_terminal(conv, max_steps=8, dwell_steps=2)
        (build_request,) = llm.requests
        assert build_request.call_type == "completion"
        prompt = build_artifact_prompt(ArtifactType.FSM, message)
        assert build_request.messages == [{"role": "user", "content": prompt}]
        assert build_request.response_format == fmt
        assert build_request.tools is None
        # a spec with no state: the judge faults it, and with no round open the build fails
        assert [r.state_after for r in results[:3]] == [
            S.BUILD,
            S.JUDGE,
            S.BUILD_FAILED,
        ]
        data = api.get_data(conv)
        assert data[K.BUILD_REPLY]["status"] == "ok"
        assert data[K.BUILD_REPLY]["value"]["text"] == _SPEC
        assert data[K.BUILD_OUTCOME] == MetaBuildOutcome.INVALID
        assert "_build_messages" not in data
        # `request` dropped the flag, so a step with no user message stays in build_failed
        assert K.BUILD_REQUESTED not in data
        assert api.get_current_state(conv) == S.BUILD_FAILED
        assert results[-1].suspended is Reason.NEEDS_USER_INPUT
        assert len(llm.replies) == 1  # the collect reply: resting made no model call


# ---------------------------------------------------------------------------
# The judge runs the real check (plan 276ef57a, step 2)
# ---------------------------------------------------------------------------


def _fsm_reply(*states: tuple[str, tuple[str, ...], bool], edges: list[dict]) -> str:
    """A build reply: ``(state_id, keys, speaks)`` per state, then the edges."""
    return json.dumps(
        {
            "name": "Bot",
            "description": "A bot",
            "states": [
                {
                    "state_id": sid,
                    "description": f"{sid} state",
                    "purpose": f"{sid} purpose",
                    "extraction_instructions": (
                        f"Extract {', '.join(keys)}" if keys else ""
                    ),
                    "response_instructions": f"Reply in {sid}" if speaks else "",
                    "required_context_keys": list(keys),
                }
                for sid, keys, speaks in states
            ],
            "transitions": edges,
        }
    )


def _go(a: str, b: str, key: str = "") -> dict[str, Any]:
    edge: dict[str, Any] = {"from_state": a, "target_state": b, "description": "go"}
    if key:
        edge["when"] = {"key": key, "op": "exists", "value": ""}
    return edge


def _judged(reply: str, **inputs: Any) -> dict[str, Any]:
    """The outputs of the judge primitive for ``reply``, as the ``judge`` state applies it."""
    from fsm_llm.meta.builder import MetaBuilderAgent

    given: dict[str, Any] = {
        "artifact_type": "fsm",
        "reply": {"status": "ok", "value": {"text": reply}},
        "messages": [{"role": "user", "content": "build a bot"}],
        "started": 0.0,
        "repair_open": False,
        "standing": {},
        **inputs,
    }
    return MetaBuilderAgent()._judge_build(**given)


class TestJudgeRunsTheRealCheck:
    def test_a_flow_error_of_the_check_makes_the_build_invalid(self):
        # b and c loop and never reach `end`: the assembly accepts it, the check does not
        out = _judged(
            _fsm_reply(
                ("a", ("x",), True),
                ("b", (), True),
                ("c", (), True),
                ("end", (), True),
                edges=[
                    _go("a", "b", "x"),
                    _go("a", "end"),
                    _go("b", "c"),
                    _go("c", "b"),
                ],
            )
        )
        assert out[K.BUILD_OUTCOME] == MetaBuildOutcome.INVALID
        assert any(
            "loop and can never reach a terminal" in e for e in out[K.VALIDATION_ERRORS]
        )
        assert out[K.REVIEW_PRESENTATION] == ""  # a `call` return is never null
        assert out["verdict"] == MetaBuildOutcome.INVALID
        assert len(out["messages"]) == 1  # no round is open: no repair turn

    def test_an_assembly_error_is_reported_alone_not_with_its_flow_cascade(self):
        # b and c would be a trap, but the dropped edge is the one thing to fix first
        out = _judged(
            _fsm_reply(
                ("a", ("x",), True),
                ("b", (), True),
                ("c", (), True),
                ("end", (), True),
                edges=[
                    _go("a", "gone", "x"),
                    _go("a", "end", "x"),
                    _go("a", "b"),
                    _go("b", "c"),
                    _go("c", "b"),
                ],
            )
        )
        assert out[K.BUILD_OUTCOME] == MetaBuildOutcome.INVALID
        assert len(out[K.VALIDATION_ERRORS]) == 1
        assert out[K.VALIDATION_ERRORS][0].startswith("Transition 'a' -> 'gone'")

    def test_an_open_round_adds_the_repair_turn_and_data_never_instructions(self):
        out = _judged(_bad(1), repair_open=True)
        assert out["verdict"] == MetaBuildOutcome.INVALID
        assert [m["role"] for m in out["messages"]] == ["user", "assistant", "user"]
        assert out["messages"][1]["content"] == _bad(1)  # the reply, echoed as data
        assert "gone1" in out["messages"][2]["content"]
        assert out[K.BUILD_PROGRESS]["repair_rounds_used"] == 0

    def test_a_worse_reply_leaves_the_build_accepted_with_warnings_standing(self):
        first = _judged(_hollow(), repair_open=True)
        assert first[K.BUILD_OUTCOME] == MetaBuildOutcome.REPAIR
        standing = {
            key: first[key] for key in first if key not in ("verdict", "messages")
        }
        echo = '{"type": "object", "properties": {}}'
        out = _judged(echo, messages=first["messages"], standing=standing)
        assert out["verdict"] == MetaBuildOutcome.MALFORMED  # routes the document
        assert out[K.BUILD_OUTCOME] == MetaBuildOutcome.REPAIR  # the result that stands
        assert out[K.ARTIFACT] == first[K.ARTIFACT]
        assert out[K.BUILD_PROGRESS]["repair_rounds_used"] == 1
        # a build that is only invalid is replaced by the next verdict
        again = _judged(_bad(2), standing={**standing, K.BUILD_OUTCOME: "invalid"})
        assert any("gone2" in e for e in again[K.VALIDATION_ERRORS])


# ---------------------------------------------------------------------------
# The bounded repair loop of the driver (plan 276ef57a, step 3, D-016)
# ---------------------------------------------------------------------------

from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.meta.builder import MetaBuilderAgent
from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm.meta.exceptions import BuilderError, MetaValidationError


def _clean() -> str:
    return _fsm_reply(
        ("ask", ("size",), True), ("done", (), True), edges=[_go("ask", "done", "size")]
    )


def _bad(n: int = 1) -> str:
    """A reply whose edge to ``gone<n>`` assembly refuses (an error that names it)."""
    return _fsm_reply(
        ("ask", ("size",), True),
        ("done", (), True),
        edges=[_go("ask", f"gone{n}", "size"), _go("ask", "done", "size")],
    )


def _hollow() -> str:
    """No error, two warnings: a state that does not wait and a closing state that is silent."""
    return _fsm_reply(
        ("ask", ("size",), True), ("done", (), False), edges=[_go("ask", "done")]
    )


def _pass_through() -> str:
    """The live 9b pizza shape: the first state gates on `size`, the second collects and gates
    on it again, so the second passes on the first message."""
    return _fsm_reply(
        ("start", (), True),
        ("ask_size", ("size",), True),
        ("done", (), True),
        edges=[_go("start", "ask_size", "size"), _go("ask_size", "done", "size")],
    )


def _agent(llm: ScriptedMetaLLM, **config: Any) -> MetaBuilderAgent:
    return MetaBuilderAgent(MetaBuilderConfig(model="m", **config), llm_interface=llm)


def _roles(request: CompletionRequest) -> list[str]:
    return [m["role"] for m in request.messages if m["role"] != "system"]


class _Clock:
    """A clock a test moves: the ``time`` of the engine's run loop and the primitives' clock."""

    now = 0.0

    def __call__(self) -> float:
        return self.now

    monotonic = __call__


class _SlowLLM(ScriptedMetaLLM):
    """Every build call takes ``seconds`` of the injected clock."""

    def __init__(self, clock: _Clock, seconds: float, **kw: Any) -> None:
        super().__init__(**kw)
        self.clock, self.seconds = clock, seconds

    def complete(self, request: CompletionRequest) -> Any:
        self.clock.now += self.seconds
        return super().complete(request)


class TestRepairLoop:
    def test_the_rounds_bound_ends_an_invalid_build_with_the_last_errors(self):
        llm = ScriptedMetaLLM(builds=[_bad(1), _bad(2), _bad(3), _bad(4)])
        result = _agent(llm, max_repair_rounds=2).run("a bot")
        assert not result.is_valid
        assert (
            len(llm.build_requests()) == 3
        )  # the first call and two rounds, never a fourth
        assert result.repair_rounds_used == 2
        assert any("gone3" in e for e in result.validation_errors)
        assert not any("gone1" in e for e in result.validation_errors)

    def test_the_seconds_bound_starts_no_call_and_the_last_build_stands(
        self, monkeypatch
    ):
        clock = _Clock()
        monkeypatch.setattr("fsm_llm.engine.api.run.time", clock)
        monkeypatch.setattr("fsm_llm.meta.builder.primitives._clock", clock)
        llm = _SlowLLM(clock, 6.0, builds=[_bad(1), _bad(2), _bad(3)])
        result = _agent(llm, max_repair_rounds=5, max_repair_seconds=10.0).run("a bot")
        # the round at 6 s starts, the one at 12 s does not: a judged build is never cut
        assert len(llm.build_requests()) == 2
        assert not result.is_valid
        assert any("gone2" in e for e in result.validation_errors)
        assert (result.repair_rounds_used, result.repair_seconds) == (1, 12.0)

    def test_a_malformed_round_after_a_valid_build_does_not_raise(self):
        echo = '{"type": "object", "properties": {}}'
        llm = ScriptedMetaLLM(builds=[_hollow(), echo])
        result = _agent(llm, max_repair_rounds=1).run("a bot")
        assert result.is_valid and len(result.validation_warnings) == 2

    def test_a_reply_the_provider_marks_malformed_is_judged_not_a_failed_call(self):
        class Malformed(ScriptedMetaLLM):
            def complete(self, request: CompletionRequest) -> Any:
                super().complete(request)
                return CompletionResponse(kind="malformed", text=None)

        agent = _agent(Malformed(builds=[""]))
        agent.start("a bot")
        assert agent.send("build it").startswith("I couldn't complete the build yet:")
        api, conversation_id = agent._session()
        data = api.get_data(conversation_id)
        # the `build` record is `failed` for the engine, and the judge still judged the reply
        assert data[K.BUILD_REPLY]["reason"] == "malformed_output"
        assert data[K.BUILD_OUTCOME] == MetaBuildOutcome.INVALID

    def test_an_outage_of_the_first_call_still_raises(self):
        llm = ScriptedMetaLLM(builds=[LLMResponseError("down")])
        with pytest.raises(BuilderError):
            _agent(llm, max_repair_rounds=2).run("a bot")
        assert len(llm.build_requests()) == 1

    def test_a_reply_malformed_in_every_round_raises_as_before(self):
        echo = '{"type": "object", "properties": {}}'
        llm = ScriptedMetaLLM(builds=[echo, echo, echo])
        with pytest.raises(MetaValidationError):
            _agent(llm, max_repair_rounds=2).run("a bot")
        assert len(llm.build_requests()) == 3

    def test_the_type_is_the_callers_and_fsm_when_none_is_given(self):
        llm = ScriptedMetaLLM(builds=[_clean()])
        result = _agent(llm).run("a research agent with web search")
        assert result.artifact_type.value == "fsm" and result.is_valid
        assert "FSM" in llm.build_requests()[0].messages[-1]["content"]
        agent_llm = ScriptedMetaLLM(builds=[agent_reply()])
        picked = _agent(agent_llm).run("a bot", artifact_type="agent")
        assert picked.artifact_type.value == "agent"
        assert "AGENT" in agent_llm.build_requests()[0].messages[-1]["content"]

    def test_an_unknown_fixed_type_is_refused_before_any_call(self):
        llm = ScriptedMetaLLM(builds=[_clean()])
        with pytest.raises(ValueError):
            _agent(llm).run("a bot", artifact_type="spreadsheet")
        assert llm.requests == []
