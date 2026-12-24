"""``API.advance``: one turn of the current state with no user message.

A step runs the same turn body as ``converse``. The three differences are
pinned here: no user exchange in the history, no ``[state]`` marker and no
Pass-2 LLM call for a silent state, and prompts without a user message.
"""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from pydantic import ValidationError

import fsm_llm
from fsm_llm import API, AdvanceResult, FSMError
from fsm_llm.aio import run_sync
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    ClassificationResult,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
    TransitionEvaluationResult,
)
from fsm_llm.llm import LLMInterface
from fsm_llm.memory import WorkingMemory
from fsm_llm.runtime import EventLog
from fsm_llm.testing import MockLLM2Interface
from tests.state_shapes import raw_state
from tests.test_fsm_llm.support import _TWO_STATE, calling_api, push_child

_REPLY = "Here is the plan for your trip."


class _ScriptedLLM(LLMInterface):
    """Offline LLM: fixed field values, a fixed bulk payload, a fixed reply.

    Records every request so a test can assert which calls were made.
    """

    def __init__(
        self,
        fields: dict[str, Any] | None = None,
        bulk: dict[str, Any] | None = None,
        *,
        fail_response: bool = False,
    ) -> None:
        self.fields = dict(fields or {})
        self.bulk = dict(bulk or {})
        self.fail_response = fail_response
        # called inside every field extraction: host code that runs in the middle of Pass 1
        self.on_extract: Any = None
        self.model = "gpt-4"
        self.field_requests: list[FieldExtractionRequest] = []
        self.bulk_requests: list[BulkExtractionRequest] = []
        self.response_requests: list[ResponseGenerationRequest] = []

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        self.response_requests.append(request)
        if self.fail_response:
            raise LLMResponseError("provider down")
        return ResponseGenerationResponse(message=_REPLY)

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        self.field_requests.append(request)
        if self.on_extract is not None:
            self.on_extract()
        value = self.fields.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            is_valid=value is not None,
        )

    def extract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        self.bulk_requests.append(request)
        return DataExtractionResponse(extracted_data=dict(self.bulk))

    def reset(self) -> None:
        self.field_requests.clear()
        self.bulk_requests.clear()
        self.response_requests.clear()


def _state(
    state_id: str,
    *,
    speaks: bool = False,
    transitions: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    return raw_state(
        {
            "id": state_id,
            "description": f"State {state_id}",
            "purpose": f"Purpose of {state_id}",
            "response_instructions": "Tell the user the plan." if speaks else "",
            "transitions": transitions or [],
            **extra,
        }
    )


def _when_set(target: str, key: str, priority: int = 100) -> dict[str, Any]:
    return {
        "target_state": target,
        "description": f"Go to {target} once {key} is known",
        "priority": priority,
        "conditions": [
            {
                "description": f"{key} is set",
                "requires_context_keys": [key],
                "logic": {"!!": [{"var": key}]},
            }
        ],
    }


def _always(target: str, priority: int = 100) -> dict[str, Any]:
    return {
        "target_state": target,
        "description": f"Go to {target}",
        "priority": priority,
    }


def _trip_fsm(*, plan_speaks: bool = False, **fsm_extra: Any) -> dict[str, Any]:
    """collect (silent, needs ``city``) -> plan -> done (terminal, speaking)."""
    return {
        "name": "trip",
        "description": "Plan a trip",
        "initial_state": "collect",
        "states": {
            "collect": _state(
                "collect",
                required_context_keys=["city"],
                transitions=[_when_set("plan", "city")],
            ),
            "plan": _state("plan", speaks=plan_speaks, transitions=[_always("done")]),
            "done": _state("done", speaks=True),
        },
        **fsm_extra,
    }


def _ambiguous_fsm() -> dict[str, Any]:
    """route (silent, two tied transitions) -> billing | support (terminal)."""
    return {
        "name": "route",
        "description": "Route a request",
        "initial_state": "route",
        "states": {
            "route": _state(
                "route", transitions=[_always("billing"), _always("support")]
            ),
            "billing": _state("billing", speaks=True),
            "support": _state("support", speaks=True),
        },
    }


def _start(
    fsm: dict[str, Any],
    llm: _ScriptedLLM,
    initial_context: dict[str, Any] | None = None,
    **api_kwargs: Any,
) -> tuple[API, str]:
    api = API.from_definition(fsm, llm_interface=llm, **api_kwargs)
    conv_id, _ = api.start_conversation(initial_context)
    llm.reset()
    return api, conv_id


def _instance(api: API, conv_id: str) -> Any:
    return api.fsm_manager.instances[conv_id]


def _logged(fsm: dict[str, Any], llm: _ScriptedLLM) -> tuple[API, EventLog]:
    """An API that writes a log of the test's own, so the lines outlive the turn."""
    log = EventLog()
    return API.from_definition(fsm, llm_interface=llm, event_log=log), log


def _turn_events(log: EventLog, conv_id: str, since: int) -> list[str]:
    """What the turns after line *since* did, model calls left out: one name per event,
    a transition as ``moved`` or ``stayed``."""
    names: list[str] = []
    for event in log.read(conv_id, since_seq=since):
        kind = event["type"]
        if kind in ("llm/request", "llm/response"):
            continue
        if kind == "transition":
            kind = "moved" if event["executed"] else "stayed"
        names.append(kind)
    return names


def _last_seq(log: EventLog, conv_id: str) -> int:
    return max((event["seq"] for event in log.read(conv_id)), default=0)


def _touching(fsm: dict[str, Any], llm: _ScriptedLLM, **api_kwargs: Any):
    """A started ``trip`` conversation whose step out of ``collect`` writes data (a ``set``
    of ``plan``), metadata and working memory (host code inside the extraction)."""
    fsm["states"]["plan"]["set"] = {"entered_plan": True}
    api, conv_id = _start(fsm, llm, **api_kwargs)
    instance = _instance(api, conv_id)
    instance.context.working_memory = WorkingMemory()
    instance.context.working_memory.set("core", "seen", "before")

    def _touch() -> None:
        instance.context.working_memory.set("core", "seen", "during")
        instance.context.metadata["touched"] = True

    llm.on_extract = _touch
    return api, conv_id


def _classifier_choosing(intent: str) -> MagicMock:
    classifier = MagicMock()
    classifier.classify.return_value = ClassificationResult(
        reasoning="mock", intent=intent, confidence=0.9
    )
    return classifier


# ---------------------------------------------------------------------------


class TestAdvanceResult:
    def test_exported_in_static_all(self):
        assert "AdvanceResult" in fsm_llm.__all__
        assert fsm_llm.AdvanceResult is AdvanceResult

    def test_is_frozen(self):
        result = AdvanceResult(
            state_before="a",
            state_after="b",
            transition_outcome=TransitionEvaluationResult.DETERMINISTIC,
            ended=False,
        )
        assert result.response is None
        with pytest.raises(ValidationError):
            result.state_after = "c"

    def test_fields_of_a_deterministic_step(self):
        api, conv_id = _start(_trip_fsm(), _ScriptedLLM({"city": "Paris"}))
        result = api.advance(conv_id)
        assert result == AdvanceResult(
            state_before="collect",
            state_after="plan",
            transition_outcome=TransitionEvaluationResult.DETERMINISTIC,
            response=None,
            ended=False,
        )

    def test_step_into_a_terminal_state_reports_ended(self):
        api, conv_id = _start(_trip_fsm(), _ScriptedLLM({"city": "Paris"}))
        api.advance(conv_id)
        result = api.advance(conv_id)
        assert (result.state_before, result.state_after) == ("plan", "done")
        assert result.ended is True
        assert result.response == _REPLY
        assert api.has_conversation_ended(conv_id)

    def test_blocked_step_stays(self):
        api, conv_id = _start(_trip_fsm(), _ScriptedLLM())
        result = api.advance(conv_id)
        assert result.transition_outcome is TransitionEvaluationResult.BLOCKED
        assert (result.state_before, result.state_after) == ("collect", "collect")
        assert result.ended is False


# The suspension reasons, spelled out here (not read from the code under test): a run that
# stopped without ending because it waits for a user message, a notice or the approver.
_SUSPENSIONS = ("needs_user_input", "awaiting_notice", "awaiting_approval")


def _blocked_step(**fields: Any) -> AdvanceResult:
    """A step that stayed in a non-terminal state, with *fields* added or replaced."""
    return AdvanceResult(
        **{
            "state_before": "collect",
            "state_after": "collect",
            "transition_outcome": TransitionEvaluationResult.BLOCKED,
            "response": None,
            "ended": False,
            **fields,
        }
    )


class TestAdvanceResultSuspended:
    """``AdvanceResult.suspended``: a suspension reason or ``None``."""

    def test_old_keyword_constructions_stay_equal(self):
        # Mutant: a default other than None, or the field placed before an old one.
        old = _blocked_step()
        assert old.suspended is None
        assert old == _blocked_step(suspended=None)
        assert list(AdvanceResult.model_fields) == [
            "state_before",
            "state_after",
            "transition_outcome",
            "response",
            "ended",
            "result",
            "suspended",
        ]

    def test_each_suspension_reason_is_accepted(self, subtests):
        # Mutant: a validator that refuses a suspension reason, or no coercion of the string.
        for value in _SUSPENSIONS:
            with subtests.test(reason=value):
                member = Reason(value)
                assert _blocked_step(suspended=member).suspended is member
                assert _blocked_step(suspended=value).suspended is member

    def test_cancelled_is_refused(self):
        # Mutant: no membership check (any Reason accepted). A cancel ends a run; it is never a
        # suspension, and `aborted/cancelled` is its outcome.
        with pytest.raises(ValidationError) as raised:
            _blocked_step(suspended=Reason.CANCELLED)
        message = str(raised.value)
        assert "suspended must be one of" in message
        assert "'cancelled'" in message

    def test_every_reason_that_is_no_suspension_is_refused(self, subtests):
        # Mutant: a membership set that holds an outcome reason too.
        outcomes = [reason for reason in Reason if reason.value not in _SUSPENSIONS]
        assert outcomes
        for reason in outcomes:
            with subtests.test(reason=reason.value):
                with pytest.raises(ValidationError, match="suspended must be one of"):
                    _blocked_step(suspended=reason)

    def test_a_suspension_on_a_step_that_ended_is_refused(self, subtests):
        # Mutant: no `ended` check. A suspended run has not ended.
        for value in _SUSPENSIONS:
            with subtests.test(reason=value):
                with pytest.raises(ValidationError, match="on a step that ended"):
                    _blocked_step(state_after="done", ended=True, suspended=value)

    def test_a_value_outside_the_vocabulary_is_refused(self, subtests):
        # Mutant: a plain `str` field.
        for bad in ("waiting", "", "AWAITING_NOTICE", 3):
            with subtests.test(bad=bad):
                with pytest.raises(ValidationError):
                    _blocked_step(suspended=bad)

    def test_suspended_is_frozen(self):
        result = _blocked_step(suspended=Reason.AWAITING_NOTICE)
        with pytest.raises(ValidationError):
            result.suspended = None

    def test_a_single_blocked_step_is_no_suspension(self):
        # A stall is something a run loop observes over several steps, never one step.
        api, conv_id = _start(_trip_fsm(), _ScriptedLLM())
        result = api.advance(conv_id)
        assert result.transition_outcome is TransitionEvaluationResult.BLOCKED
        assert result.suspended is None


class TestAdvanceEventParity:
    """The events of a step equal those of a converse turn, model calls aside."""

    def _events(self, fsm: dict[str, Any], fields: dict[str, Any], *, step: bool):
        api, log = _logged(fsm, _ScriptedLLM(fields))
        conv_id, _ = api.start_conversation()
        started = _last_seq(log, conv_id)
        if step:
            api.advance(conv_id)
        else:
            api.converse("go on", conv_id)
        return _turn_events(log, conv_id, started), api.get_current_state(conv_id)

    def test_deterministic(self):
        step, step_state = self._events(_trip_fsm(), {"city": "Paris"}, step=True)
        turn, turn_state = self._events(_trip_fsm(), {"city": "Paris"}, step=False)
        assert step == turn
        assert step_state == turn_state == "plan"
        assert step == [
            "turn/start",
            "executor/start",
            "executor/result",
            "extraction",
            "moved",
            "turn/end",
        ]

    def test_blocked_never_moves(self):
        fsm = _trip_fsm()
        fsm["states"]["collect"]["conversation"]["required_context_keys"] = [
            "city",
            "days",
        ]
        fsm["states"]["collect"]["transitions"] = [_when_set("plan", "days")]
        step, step_state = self._events(fsm, {"city": "Paris"}, step=True)
        turn, turn_state = self._events(fsm, {"city": "Paris"}, step=False)
        assert step == turn
        assert step_state == turn_state == "collect"
        assert step == [
            "turn/start",
            "executor/start",
            "executor/result",
            "extraction",
            "extraction/miss",
            "stayed",
            "turn/end",
        ]

    def test_ambiguous(self):
        with patch("fsm_llm.engine.turn.transitions.Classifier") as classifier_cls:
            classifier_cls.return_value = _classifier_choosing("billing")
            step, step_state = self._events(_ambiguous_fsm(), {}, step=True)
            turn, turn_state = self._events(_ambiguous_fsm(), {}, step=False)
        assert step == turn
        assert step_state == turn_state == "billing"
        assert step == [
            "turn/start",
            "executor/start",
            "executor/result",
            "moved",
            "turn/end",
        ]


class TestAdvanceHistory:
    def test_silent_state_adds_nothing(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = _start(_trip_fsm(), llm)
        before = api.get_conversation_history(conv_id)

        result = api.advance(conv_id)

        assert result.state_after == "plan"
        assert result.response is None
        assert api.get_conversation_history(conv_id) == before
        assert llm.response_requests == []

    def test_no_user_exchange_and_no_marker_over_a_whole_run(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = _start(_trip_fsm(), llm)
        before = api.get_conversation_history(conv_id)

        api.advance(conv_id)
        api.advance(conv_id)

        added = api.get_conversation_history(conv_id)[len(before) :]
        assert added == [{"system": _REPLY}]
        assert all("user" not in entry for entry in added)


class TestAdvanceExtraction:
    def test_skip_if_set(self):
        llm = _ScriptedLLM({"city": "Rome"})
        api, conv_id = _start(_trip_fsm(), llm, {"city": "Paris"})
        result = api.advance(conv_id)
        assert llm.field_requests == []
        assert result.state_after == "plan"
        assert api.get_data(conv_id)["city"] == "Paris"

    def test_handler_only_keys_are_never_extracted(self):
        fsm = _trip_fsm(handler_only_keys=["is_admin"])
        fsm["states"]["collect"]["conversation"]["required_context_keys"] = [
            "city",
            "is_admin",
        ]
        llm = _ScriptedLLM({"city": "Paris", "is_admin": True})
        api, conv_id = _start(fsm, llm)
        api.advance(conv_id)
        assert [r.field_name for r in llm.field_requests] == ["city"]
        assert "is_admin" not in api.get_data(conv_id)

    def test_provenance_recorded(self):
        api, conv_id = _start(_trip_fsm(), _ScriptedLLM({"city": "Paris"}))
        api.advance(conv_id)
        metadata = api.fsm_manager.get_complete_conversation(conv_id)["metadata"]
        assert "city" in metadata["_pipeline_extracted"]


class TestAdvanceBulkNeverOverwrites:
    """Decision D-023 end to end: with no message the additive bulk pass fills
    only unset keys, never overwrites a set value, reports no correction.
    """

    def _fsm(self) -> dict[str, Any]:
        fsm = _trip_fsm()
        collect = fsm["states"]["collect"]
        collect["conversation"]["extraction_instructions"] = (
            "Extract the city and the budget."
        )
        collect["transitions"] = [_when_set("plan", "approved")]
        return fsm

    def _after_first_step(self) -> tuple[API, str, _ScriptedLLM]:
        llm = _ScriptedLLM({"city": "Paris"}, bulk={"budget": "low"})
        api, conv_id = _start(self._fsm(), llm)
        api.advance(conv_id)
        data = api.get_data(conv_id)
        assert (data["city"], data["budget"]) == ("Paris", "low")
        # The model now re-reads the context and proposes other values.
        llm.bulk = {"city": "Rome", "budget": "high", "season": "spring"}
        llm.reset()
        return api, conv_id, llm

    def test_step_fills_unset_keys_only(self):
        api, conv_id, llm = self._after_first_step()

        result = api.advance(conv_id)

        assert len(llm.bulk_requests) == 1
        data = api.get_data(conv_id)
        assert data["city"] == "Paris"
        assert data["budget"] == "low"
        assert data["season"] == "spring"
        extraction = _instance(api, conv_id).last_extraction_response
        assert extraction.extracted_data == {"season": "spring"}
        assert extraction.rejected_corrections == {}
        assert result.transition_outcome is TransitionEvaluationResult.BLOCKED


class TestAdvanceAtomicity:
    def _snapshot(self, api: API, conv_id: str) -> dict[str, Any]:
        instance = _instance(api, conv_id)
        return {
            "state": instance.current_state,
            "data": dict(instance.context.data),
            "metadata": dict(instance.context.metadata),
            "memory": instance.context.working_memory.to_dict(),
            "history": list(instance.context.conversation.exchanges),
        }

    def _prepared(self, llm: _ScriptedLLM, **api_kwargs: Any) -> tuple[API, str]:
        return _touching(_trip_fsm(plan_speaks=True), llm, **api_kwargs)

    def test_pass_2_failure_restores_the_whole_step(self):
        llm = _ScriptedLLM({"city": "Paris"}, fail_response=True)
        api, conv_id = self._prepared(llm)
        before = self._snapshot(api, conv_id)

        with pytest.raises(LLMResponseError):
            api.advance(conv_id)

        assert len(llm.response_requests) == 1
        assert self._snapshot(api, conv_id) == before
        assert before["state"] == "collect"

        llm.fail_response = False
        assert api.advance(conv_id).state_after == "plan"

    def test_a_step_that_succeeds_keeps_what_it_wrote(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = self._prepared(llm)
        before = self._snapshot(api, conv_id)

        assert api.advance(conv_id).state_after == "plan"

        after = self._snapshot(api, conv_id)
        assert after["data"]["entered_plan"] is True
        assert after["metadata"]["touched"] is True
        assert after["memory"] != before["memory"]

    def test_failed_step_is_logged_with_the_error_type_and_never_its_text(self):
        llm = _ScriptedLLM({"city": "Paris"}, fail_response=True)
        log = EventLog()
        api, conv_id = self._prepared(llm, event_log=log)
        with pytest.raises(LLMResponseError):
            api.advance(conv_id)
        (end,) = log.query(conv_id, types=["turn/end"])
        assert end["error_type"] == "LLMResponseError"
        assert end["outcome"] == "rolled_back"
        assert "provider down" not in str(end)

    def test_failed_step_pops_no_unrelated_history_entry(self):
        llm = _ScriptedLLM({"city": "Paris"}, fail_response=True)
        api, conv_id = self._prepared(llm)
        # A bare user entry left by an earlier turn is the last exchange.
        _instance(api, conv_id).context.conversation.add_user_message("earlier")
        before = self._snapshot(api, conv_id)
        assert before["history"][-1] == {"user": "earlier"}

        with pytest.raises(LLMResponseError):
            api.advance(conv_id)

        assert self._snapshot(api, conv_id)["history"] == before["history"]

    def test_unexpected_error_is_wrapped_as_fsm_error(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = _start(_trip_fsm(), llm)
        with patch.object(
            api.fsm_manager._pipeline, "aadvance", side_effect=RuntimeError("bug")
        ):
            with pytest.raises(FSMError, match="Failed to advance conversation: bug"):
                api.advance(conv_id)
        assert api.advance(conv_id).state_after == "plan"


class TestAdvanceGuards:
    def test_unknown_conversation_raises_value_error(self):
        api, _ = _start(_trip_fsm(), _ScriptedLLM())
        with pytest.raises(ValueError, match="Unknown conversation ID"):
            api.advance("nope")

    def test_terminal_state_raises(self):
        api, conv_id = _start(_trip_fsm(), _ScriptedLLM({"city": "Paris"}))
        api.advance(conv_id)
        api.advance(conv_id)
        history = api.get_conversation_history(conv_id)
        with pytest.raises(FSMError, match="Conversation has ended"):
            api.advance(conv_id)
        assert api.get_conversation_history(conv_id) == history

    def test_reentrant_call_from_inside_the_step_raises(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = _start(_trip_fsm(), llm)
        caught: list[BaseException] = []

        def _reenter() -> None:
            try:
                api.advance(conv_id)
            except FSMError as e:
                caught.append(e)

        llm.on_extract = _reenter

        result = api.advance(conv_id)

        assert len(caught) == 1
        assert "already being processed" in str(caught[0])
        assert result.state_after == "plan"
        assert len(llm.field_requests) == 1

    def test_concurrent_call_raises(self):
        inside = threading.Event()
        release = threading.Event()

        class _BlockingLLM(_ScriptedLLM):
            def extract_field(
                self, request: FieldExtractionRequest
            ) -> FieldExtractionResponse:
                inside.set()
                assert release.wait(timeout=10)
                return super().extract_field(request)

        api, conv_id = _start(_trip_fsm(), _BlockingLLM({"city": "Paris"}))
        results: list[AdvanceResult] = []
        worker = threading.Thread(target=lambda: results.append(api.advance(conv_id)))
        worker.start()
        try:
            assert inside.wait(timeout=10)
            with pytest.raises(FSMError, match="already being processed"):
                api.advance(conv_id)
            with pytest.raises(FSMError, match="already being processed"):
                api.converse("hello", conv_id)
        finally:
            release.set()
            worker.join(timeout=10)
        assert [r.state_after for r in results] == ["plan"]


class TestAdvanceStack:
    def test_step_runs_the_child_of_a_call(self):
        api = calling_api(
            _ambiguous_fsm(),
            llm=_ScriptedLLM({"city": "Paris"}),
            parent=_trip_fsm(),
            at="plan",
        )
        conv_id, _ = api.start_conversation()
        api.advance(conv_id)
        assert api.get_current_state(conv_id) == "plan"

        push_child(api, conv_id)
        with patch("fsm_llm.engine.turn.transitions.Classifier") as classifier_cls:
            classifier_cls.return_value = _classifier_choosing("billing")
            result = api.advance(conv_id)

        assert (result.state_before, result.state_after) == ("route", "billing")
        assert result.ended is True

        assert api.get_stack_depth(conv_id) == 1  # the call popped it
        path = [api.advance(conv_id).state_after for _ in range(2)]
        assert path == ["plan", "done"]


class TestConverseOnASilentState:
    """Plan 07ad3f8c step 16: a ``converse`` turn that ends on
    a silent state keeps the user exchange, makes no Pass-2 call, returns the
    empty string and records no ``[state]`` marker.
    """

    def test_converse_and_advance_interleave(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = _start(_trip_fsm(), llm)
        api.converse("Paris please", conv_id)
        result = api.advance(conv_id)
        assert (result.state_before, result.state_after) == ("plan", "done")
        assert api.get_conversation_history(conv_id)[-2:] == [
            {"user": "Paris please"},
            {"system": _REPLY},
        ]

    def test_failed_converse_still_pops_its_user_message(self):
        llm = _ScriptedLLM({"city": "Paris"}, fail_response=True)
        api, conv_id = _start(_trip_fsm(plan_speaks=True), llm)
        before = api.get_conversation_history(conv_id)
        with pytest.raises(LLMResponseError):
            api.converse("Paris", conv_id)
        assert api.get_conversation_history(conv_id) == before


class TestStepResponsePrompt:
    """Plan 07ad3f8c step 13: a step's Pass-2 prompt has the
    no-message wording; a ``converse`` turn and the greeting keep theirs.
    """

    _ACK = "Acknowledge this transition naturally."

    def test_advance_reply_prompt_asks_for_no_acknowledgement(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = _start(_trip_fsm(plan_speaks=True), llm)

        result = api.advance(conv_id)

        assert (result.state_before, result.state_after) == ("collect", "plan")
        (request,) = llm.response_requests
        assert "<current_state>plan</current_state>" in request.system_prompt
        assert "No user message was sent on this step." in request.system_prompt
        assert "cknowledge" not in request.system_prompt
        assert "<transition_info>" not in request.system_prompt
        # The request says "no user message" with None.
        assert request.user_message is None

    def test_converse_reply_prompt_keeps_the_conversational_wording(self):
        llm = _ScriptedLLM({"city": "Paris"})
        api, conv_id = _start(_trip_fsm(plan_speaks=True), llm)

        api.converse("I want to go to Paris", conv_id)

        (request,) = llm.response_requests
        assert "<current_state>plan</current_state>" in request.system_prompt
        assert self._ACK in request.system_prompt
        assert "No user message was sent" not in request.system_prompt

    def test_greeting_prompt_keeps_the_conversational_wording(self):
        llm = _ScriptedLLM()
        fsm = _trip_fsm()
        fsm["states"]["collect"]["conversation"]["response_instructions"] = (
            "Ask for the city."
        )
        api = API.from_definition(fsm, llm_interface=llm)

        api.start_conversation()

        (request,) = llm.response_requests
        assert "conversational AI system" in request.system_prompt
        assert "No user message was sent" not in request.system_prompt


class TestAdvanceOnATerminalStateIsRefusedBeforeAnyWork:
    """F-PI-05: sync ``advance`` used to run the whole turn, then raise."""

    def _terminal(self):
        llm = MockLLM2Interface(response_text="hello")
        api = API.from_definition(_TWO_STATE, llm_interface=llm)
        cid, _ = api.start_conversation()
        api.converse("go", cid)
        assert api.get_current_state(cid) == "e"
        return api, llm, cid

    def test_sync_makes_no_llm_call_and_leaves_history_alone(self):
        api, llm, cid = self._terminal()
        pipeline = api.fsm_manager._pipeline
        instance = api.fsm_manager.instances[cid]
        calls = len(llm.call_history)
        exchanges = len(instance.context.conversation.exchanges)
        with pytest.raises(FSMError, match="Cannot advance from terminal state 'e'"):
            run_sync(pipeline.aadvance(instance, cid))
        assert len(llm.call_history) == calls
        assert len(instance.context.conversation.exchanges) == exchanges
