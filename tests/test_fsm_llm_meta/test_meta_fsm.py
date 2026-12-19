"""The meta-builder FSM definition (plan 944e2692, step 10, D-011).

``build_meta_builder_fsm()`` is the definition core runs for the
meta-builder: ``start`` (initial, silent, routes the first message)
-> ``collect`` (speaking) -> ``build`` (silent structured completion state)
-> ``done`` (terminal) or ``build_failed`` (silent). These tests pin the
structure, the routing on the driver-written keys, the build state's
completion config and the build request pieces (response format with the
c1d5bfbc/D-010 enum, the agent-pattern enum, the build prompt), and drive the
definition through core with a scripted ``LLMInterface``. The driver itself
(``MetaBuilderAgent``) is wired in step 11.

On the parent commit (b44f79c) none of ``build_meta_builder_fsm``,
``MetaBuilderStates``, ``MetaContextKeys``, ``build_response_format`` or
``build_collect_response_instructions`` exists, so every test fails there.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import CompletionRequest, FSMContext, FSMDefinition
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

_SILENT = (S.START, S.BUILD, S.BUILD_FAILED, S.DONE)

# (source, target, priority) of every edge, the documented routing.
_EDGES = {
    (S.START, S.BUILD, 10),
    (S.START, S.COLLECT, 900),
    (S.COLLECT, S.BUILD, 20),
    (S.BUILD, S.DONE, 10),
    (S.BUILD, S.BUILD_FAILED, 900),
    (S.BUILD_FAILED, S.BUILD, 20),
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
    def test_start_collect_build_failed(self):
        llm = ScriptedMetaLLM(builds=[_SPEC])
        api = API(build_meta_builder_fsm(), llm_interface=llm)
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

        api.update_context(conv, {K.BUILD_REQUESTED: True})
        assert api.converse("build it", conv) == ""  # build is silent
        assert api.get_current_state(conv) == S.BUILD
        assert llm.requests == []  # entering build makes no call

        prompt = build_artifact_prompt(ArtifactType.FSM, message)
        fmt = build_response_format(ArtifactType.FSM)
        api.update_context(
            conv,
            {
                K.BUILD_MESSAGES: [{"role": "user", "content": prompt}],
                K.BUILD_RESPONSE_FORMAT: fmt,
            },
        )
        result = api.advance(conv)
        build_request = llm.requests[-1]
        assert build_request.call_type == "completion"
        assert build_request.messages == [{"role": "user", "content": prompt}]
        assert build_request.response_format == fmt
        assert build_request.tools is None
        # No handler wrote build_outcome: the build fails.
        assert result.state_after == S.BUILD_FAILED
        assert result.response is None
        reply_data = api.get_data(conv)[K.BUILD_REPLY]
        assert reply_data["kind"] == "final"
        assert reply_data["text"] == _SPEC
        assert K.BUILD_MESSAGES not in api.get_data(conv)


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


def _judged(
    reply: str, artifact_type: str = "fsm", targets_for: Any = None
) -> dict[str, Any]:
    from fsm_llm.meta.builder import MetaBuilderAgent

    context = {
        K.BUILD_REPLY: {"kind": "final", "text": reply},
        K.ARTIFACT_TYPE: artifact_type,
        K.REQUIREMENTS: ["a bot"],
    }
    if targets_for is None:
        return MetaBuilderAgent._judge_build_reply(context)
    return MetaBuilderAgent._judge_build_reply(context, targets_for)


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
        assert out[K.REVIEW_PRESENTATION] is None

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
    now = 0.0

    def __call__(self) -> float:
        return self.now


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

    def test_a_malformed_round_after_a_valid_build_does_not_raise(self):
        echo = '{"type": "object", "properties": {}}'
        llm = ScriptedMetaLLM(builds=[_hollow(), echo])
        result = _agent(llm, max_repair_rounds=1).run("a bot")
        assert result.is_valid and len(result.validation_warnings) == 2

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
