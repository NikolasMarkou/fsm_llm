"""A terminal ``result`` whose status or reason is an expression: read once, by one function."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    ComputedResult,
    FSMDefinition,
    ResponseGenerationResponse,
    State,
    StateResult,
)
from fsm_llm.core.definitions.arrival import (
    definition_counts_visits,
    definition_reads_visits,
)
from fsm_llm.core.verify.eval_gate import judge_eval_graph, read_graph_value
from fsm_llm.core.verify.executable_model import arrival_key_problems
from fsm_llm.core.verify.flow import analyze_data_flow
from fsm_llm.logging import logger
from fsm_llm.synthesis.policy import SynthesisPolicy, check_policy
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm.test_call_settle import _TARGET, _flow

_CUT = {"if": [{"var": "last_reply.cut"}, "failed", "ok"]}
_TEXT = {"if": [{"var": "last_reply.text"}, "ok", "failed"]}


def _fsm(result: Any, *, says: str = "Speak.", **first: Any) -> dict[str, Any]:
    """``c1 -> c2``: the child of ``test_call_settle``, ``c2`` with *result*."""
    return {
        "name": "Child",
        "description": "d",
        "initial_state": "c1",
        "states": {
            "c1": {
                "id": "c1",
                "description": "d",
                "transitions": [{"target_state": "c2", "description": "go"}],
                **first,
            },
            "c2": {
                "id": "c2",
                "description": "d",
                "conversation": {"purpose": "end", "response_instructions": says},
                "result": result,
            },
        },
    }


class _Reply(ScriptedLLM):
    """Answers every Pass 2 with one reply, cut or whole."""

    def __init__(self, text: str = "r", *, cut: bool = False) -> None:
        super().__init__(default_response=text)
        self.reply = ResponseGenerationResponse(message=text, truncated=cut)

    def generate_response(self, request):
        return self.reply

    async def agenerate_response(self, request):
        return self.reply


@pytest.fixture
def warned():
    seen: list[str] = []
    logger.enable("fsm_llm")
    sink = logger.add(lambda m: seen.append(m.record["message"]), level="WARNING")
    yield lambda: [m for m in seen if "result cannot be read" in m]
    logger.remove(sink)
    logger.disable("fsm_llm")


def _ended(result: Any, llm: Any = None, context: Any = None, **first: Any) -> Any:
    api = API.from_definition(_fsm(result, **first), llm_interface=llm or _Reply())
    cid, _ = api.start_conversation(context or {})
    return api.advance(cid).result


class TestReading:
    def test_a_literal_is_reported_as_it_stands(self):
        assert _ended({"status": "failed", "reason": "run_lost"}) == StateResult(
            status=Status.FAILED, reason=Reason.RUN_LOST
        )

    def test_an_expression_reads_the_context_and_the_visits(self):
        rule = {
            "status": {"if": [{"var": "bad"}, "aborted", "ok"]},
            "reason": {"if": [{"==": [{"var": "visits.c2"}, 1]}, "budget_spent"]},
        }
        got = _ended(rule, context={"bad": True})
        assert got == StateResult(status=Status.ABORTED, reason=Reason.BUDGET_SPENT)
        assert _ended({"status": rule["status"]}) == StateResult()

    @pytest.mark.parametrize(
        ("rule", "llm", "status"),
        [
            (_CUT, _Reply(cut=True), "failed"),
            (_CUT, _Reply(), "ok"),
            (_TEXT, _Reply(" \n"), "failed"),
            (_TEXT, _Reply(), "ok"),
        ],
    )
    def test_an_expression_reads_the_reply_of_its_own_state(self, rule, llm, status):
        assert _ended({"status": rule}, llm).status.value == status

    @pytest.mark.parametrize(
        ("value", "status"), [(" \n", "failed"), ("", "failed"), ("0", "ok")]
    )
    def test_a_blank_text_reads_as_missing(self, value, status):
        rule = {"status": {"if": [{"var": "made"}, "ok", "failed"]}}
        assert _ended(rule, context={"made": value}).status.value == status

    def test_a_cut_reply_is_still_cut_after_a_silent_state(self):
        first = {
            "conversation": {"purpose": "p", "response_instructions": "Speak."},
        }
        definition = _fsm({"status": _CUT}, says="", **first)
        api = API.from_definition(definition, llm_interface=_Reply("Par", cut=True))
        cid, _ = api.start_conversation()
        assert api.advance(cid).result.status is Status.FAILED

    def test_a_context_key_cannot_stand_in_for_the_overlay(self):
        forged = {"last_reply": {"text": True, "cut": False}}
        got = _ended({"status": _CUT}, _Reply(cut=True), forged)
        assert got.status is Status.FAILED

    @pytest.mark.parametrize(
        "rule",
        [
            {"status": {"var": "nothing"}},
            {"status": {"cat": ["fine"]}},
            {"status": {"cat": ["running"]}},
            {"status": {"/": [1, 0]}},
            {"status": "ok", "reason": {"cat": ["because"]}},
        ],
    )
    def test_a_verdict_that_cannot_be_read_is_a_failure(self, rule, warned):
        failed = StateResult(status=Status.FAILED, reason=Reason.UNEXPECTED_ERROR)
        assert _ended(rule) == failed
        assert len(warned()) == 1

    @pytest.mark.parametrize(("cut", "status"), [(True, "failed"), (False, "ok")])
    async def test_a_plain_call_takes_the_computed_status(self, cut, status):
        flow = await _flow(
            known={_TARGET: _fsm({"status": _CUT})}, llm=_Reply("Par", cut=cut)
        )
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        assert flow.record()["status"] == status

    async def test_a_plain_call_takes_an_unreadable_verdict_as_a_failure(self, warned):
        flow = await _flow(known={_TARGET: _fsm({"status": {"var": "nothing"}})})
        await flow.api.arun_until_terminal(flow.cid, max_steps=10)
        record = flow.record()
        assert (record["status"], record["reason"]) == ("failed", "unexpected_error")
        assert len(warned()) == 1


class TestLoading:
    def test_a_literal_keeps_its_type_and_an_expression_gets_its_own(self):
        states = FSMDefinition(**_fsm({"status": "ok"})).states
        assert type(states["c2"].result) is StateResult
        states = FSMDefinition(**_fsm({"status": _CUT})).states
        assert type(states["c2"].result) is ComputedResult
        assert states["c2"].model_dump(mode="json")["result"]["status"] == _CUT

    @pytest.mark.parametrize(
        ("result", "message"),
        [
            ({"status": "fine"}, "status"),
            ({"status": {"nope": [1]}}, "result status is not valid JsonLogic"),
            ({"reason": {"nope": [1]}}, "result reason is not valid JsonLogic"),
            ({"status": {"var": {"var": "x"}}}, "computed or empty name"),
            ({"status": _CUT, "why": "x"}, "why"),
        ],
    )
    def test_a_bad_result_is_refused(self, result, message):
        with pytest.raises(ValidationError, match=message):
            FSMDefinition(**_fsm(result))

    def test_an_expression_stands_on_a_terminal_state_only(self):
        with pytest.raises(ValidationError, match="only on a terminal state"):
            State(
                id="a",
                description="d",
                transitions=[{"target_state": "b", "description": "go"}],
                result={"status": _CUT},
            )

    def test_the_counter_is_kept_and_never_changes_a_decision(self):
        rule = {"status": {"if": [{"var": "visits.c1"}, "ok", "failed"]}}
        definition = FSMDefinition(**_fsm(rule))
        assert definition_counts_visits(definition)
        assert not definition_reads_visits(definition)


class TestChecks:
    def test_only_a_key_nothing_declares_is_a_finding(self):
        def codes(key: str, **first: Any) -> list[tuple[str, str]]:
            rule = {"status": {"if": [{"var": key}, "ok", "failed"]}}
            definition = FSMDefinition(**_fsm(rule, **first))
            found = analyze_data_flow(definition, inputs=["topic"])
            return [(f.code, f.state) for f in found]

        assert codes("ghost") == [("undeclared-read", "c2")]
        assert codes("topic") == codes("last_reply.cut") == codes("visits.c1") == []
        assert codes("made", set={"made": True}) == []

    def test_a_document_of_a_model_may_use_one_under_the_rules_of_set(self):
        graph = _fsm({"status": _CUT})
        assert arrival_key_problems("s", graph["states"]["c2"], frozenset()) == []
        assert check_policy(graph, SynthesisPolicy()) == []
        assert not judge_eval_graph(read_graph_value(graph), allow=()).codes

    @pytest.mark.parametrize("key", ["_secret", "api_key"])
    def test_a_document_of_a_model_may_not_read_a_refused_key(self, key):
        graph = _fsm({"status": {"if": [{"var": key}, "ok", "failed"]}})
        state = copy.deepcopy(graph["states"]["c2"])
        assert arrival_key_problems("s", state, frozenset())
        assert check_policy(graph, SynthesisPolicy())
        assert judge_eval_graph(read_graph_value(graph), allow=()).codes

    def test_a_document_of_a_model_may_not_read_a_handler_only_key(self):
        state = _fsm({"status": {"if": [{"var": "granted"}, "ok", "failed"]}})
        problems = arrival_key_problems(
            "s", state["states"]["c2"], frozenset({"granted"})
        )
        assert problems and "handler-only" in problems[0]
