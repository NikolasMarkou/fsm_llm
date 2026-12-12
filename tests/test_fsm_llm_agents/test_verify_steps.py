"""The verify step of ``verified_react``: one ``call`` state of the ``verify`` variant of ``react``.

``verified_react`` extends ``react`` and takes a host verifier (``Agent(verification_fn=)``). Its run applies one
private primitive of ``agents/verify_steps.py`` in a ``verify`` call state after ``conclude``: the verdict ends the
run (``done_*``), sends it back to ``think`` with the rejection note folded into the task (a retry keeps the
conversation and the observations, one clock, one step ceiling) or ends it in ``failed_verification``
(``verification_failed``). What this file holds:

1. THE BODY: ``verify_step`` as a function (verdict forms, a raising verifier, the bound, a forced stop, no verifier).
2. THE FORMS: the variant is chosen by the file, the private tool sits beside the agent's tools and cannot be named
   by a model or shadowed by a host tool, a caller cannot seed the record or the verdict.
3. THE RETRY: the note, what is kept, the bound (a visit past it ends the run), REVISITS at visit 2 and 3.
4. STOPS: a cancel or a spent clock during the verifier or a retry is a stop, never a rejection; a verifier that
   outlives ``handler_timeout`` is a rejection with no retry.
5. APPROVAL: the verify state asks no approver; a flagged tool inside a retried loop still asks per call.
6. WHAT THE VERIFIER SEES: the last reply and a copy of the public outputs, and nothing a model chose reaches it
   another way.
7. A FILE THAT TAKES A STORE TOO: conclude, verify, remember; a rejected answer is never stored.
8. A CANCEL ON THE SILENT TURN OF A STEP: neither the verifier nor the store is called.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fsm_llm import HandlerTiming, create_handler
from fsm_llm.agents import Agent, pattern_primitives
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import RESULT_DROPPED_CONTEXT_KEYS
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.verify_steps import (
    VERIFY_TOOL,
    VERIFY_VARIANT,
    is_verify_file,
    rejection_note,
    verify_step,
)
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.names import NameCollisionError
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.agent_reads import fsm_for_run, tool_calls
from tests.conftest import bind_api_clock
from tests.pattern_runs import ScriptedModel
from tests.test_fsm_llm.kind_corpus import _frozen_today

#: the text of the rejection note the parent folded into the task, byte for byte
_NOTE = (
    "[A previous answer was rejected by verification: again\n"
    "Produce a corrected answer that addresses this.]"
)


class _Verifier:
    """A host verifier that records what it was shown and rejects the first ``accept_from - 1`` answers."""

    def __init__(self, accept_from: int = 2, feedback: str = "again") -> None:
        self.accept_from = accept_from
        self.feedback = feedback
        self.answers: list[str] = []
        self.outputs: list[dict[str, Any]] = []

    def __call__(self, answer: str, outputs: dict[str, Any]) -> dict[str, Any]:
        self.answers.append(answer)
        self.outputs.append(outputs)
        return {"ok": len(self.answers) >= self.accept_from, "feedback": self.feedback}


class _Script(ScriptedModel):
    """A model whose ``should_terminate`` answers follow a list (the last entry repeats)."""

    def __init__(self, terminate: list[bool], **kw: Any) -> None:
        super().__init__(**kw)
        self.terminate = terminate

    def extract_field(self, request: Any) -> Any:
        response = super().extract_field(request)
        if request.field_name == "should_terminate":
            n = self.counts["should_terminate"]
            response.value = self.terminate[min(n, len(self.terminate)) - 1]
        return response


def _agent(verifier: Any, model: ScriptedModel | None = None, **kw: Any) -> Agent:
    tools = kw.pop("tools", None) or runs._tools()
    return Agent(
        "verified_react",
        tools,
        verification_fn=verifier,
        llm_interface=model or ScriptedModel(),
        **{"max_iterations": 10, "model": "mock-model", **kw},
    )


def _run(agent: Agent) -> Any:
    with _frozen_today():
        return agent.run(runs._TASK)


def _tasks(model: ScriptedModel) -> list[str]:
    """The ``task`` of the context of every ``tool_name`` extraction the model was asked."""
    return [
        req["context"]["task"]
        for call, req in model.log
        if req.get("field_name") == "tool_name"
    ]


class TestTheBody:
    @staticmethod
    def _step(verifier: Any, **context: Any) -> dict[str, Any]:
        return verify_step(
            {"task": "T", "attempt": 1, **context},
            verifier=verifier,
            base_task="B",
            answer=lambda: "the answer",
            outputs=lambda: {"k": 1},
            max_retries=1,
        )

    def test_no_verifier_accepts_and_keeps_the_task(self) -> None:
        assert self._step(None) == {
            "task": "T",
            "verdict": {"ok": True, "retry": False},
        }

    @pytest.mark.parametrize(
        ("verdict", "ok"),
        [
            (True, True),
            (False, False),
            ("", False),
            ({"ok": True}, True),
            ({"passed": True}, True),
            ({"ok": False, "passed": True}, False),
            ({}, False),
        ],
    )
    def test_the_verdict_forms(self, verdict: Any, ok: bool) -> None:
        assert self._step(lambda a, o: verdict)["verdict"]["ok"] is ok

    def test_a_rejection_with_a_retry_left_folds_the_note_into_the_caller_task(
        self,
    ) -> None:
        got = self._step(lambda a, o: {"ok": False, "feedback": "again"})

        assert got["verdict"] == {"ok": False, "retry": True}
        # the caller's own task, never the task of the context a first retry already changed
        assert got["task"] == f"B\n\n{_NOTE}"

    def test_the_verifier_gets_the_answer_and_the_outputs(self) -> None:
        seen: list[Any] = []
        self._step(lambda a, o: seen.append((a, o)) or True)
        assert seen == [("the answer", {"k": 1})]

    def test_a_verifier_that_raises_is_a_rejection(self) -> None:
        def boom(answer: str, outputs: Any) -> bool:
            raise RuntimeError("boom")

        got = self._step(boom)

        assert got["verdict"] == {"ok": False, "retry": True}
        assert "the verifier raised an error: boom" in got["task"]

    def test_the_bound_is_the_number_of_the_visit(self, subtests: Any) -> None:
        """Visit 1 and 2 of ``max_retries=1``: one retry, then the run ends. Kills: a bound that is skipped, or
        off by one either way."""
        for attempt, retry in [(1, True), (2, False), (3, False)]:
            with subtests.test(attempt=attempt):
                got = self._step(lambda a, o: False, attempt=attempt)
                assert got["verdict"] == {"ok": False, "retry": retry}

    def test_no_retry_with_no_retries_allowed(self) -> None:
        got = verify_step(
            {"task": "T", "attempt": 1},
            verifier=lambda a, o: False,
            base_task="B",
            answer=lambda: "x",
            outputs=dict,
            max_retries=0,
        )
        assert got["verdict"] == {"ok": False, "retry": False}
        assert got["task"] == "T"

    @pytest.mark.parametrize(
        "forced", [{"forced_stop_reason": "stalled"}, {"max_iterations_reached": True}]
    )
    def test_a_forced_stop_is_judged_and_never_retried(
        self, forced: dict[str, Any]
    ) -> None:
        """A spent iteration budget cannot be spent again: a retry would only ask ``conclude`` the same question."""
        got = self._step(lambda a, o: False, **forced)
        assert got["verdict"] == {"ok": False, "retry": False}
        assert self._step(lambda a, o: True, **forced)["verdict"]["ok"] is True

    def test_a_reader_that_raises_is_an_empty_answer_and_never_an_error(self) -> None:
        def broken() -> Any:
            raise RuntimeError("no conversation")

        got = verify_step(
            {"task": "T", "attempt": 1},
            verifier=lambda a, o: (a, o) == ("", {}),
            base_task=None,
            answer=broken,
            outputs=dict,
            max_retries=1,
        )
        assert got["verdict"]["ok"] is True

    def test_the_note_text_is_the_one_the_parent_folded_into_the_task(self) -> None:
        assert rejection_note("again") == _NOTE


class TestTheForms:
    def test_the_variant_is_chosen_by_the_file(self) -> None:
        names = {
            n: is_verify_file(pf.load_envelope(n))
            for n in ("react", "verified_react", "auto_memory", "reflexion", "rewoo")
        }
        assert names == {
            "react": False,
            "verified_react": True,
            "auto_memory": False,
            "reflexion": False,
            "rewoo": False,
        }

    def _states(self, pattern: str) -> dict[str, Any]:
        return pattern_fsm(
            pf.load_envelope(pattern),
            tools=runs._tools(),
            variables={"tool_names": "search"},
        )["states"]

    def test_verified_react_has_the_two_states_and_react_has_none(self) -> None:
        verified, plain = self._states("verified_react"), self._states("react")

        assert {"verify", "failed_verification"} <= set(verified)
        assert not {"verify", "failed_verification"} & set(plain)
        call = verified["verify"]["call"]
        assert call["target"] == VERIFY_TOOL
        assert call["on_failure"] == "failed_verification"
        assert verified["failed_verification"]["result"] == {"status": "failed"}
        assert verified["failed_verification"]["transitions"] == []

    def test_a_preset_over_verified_react_takes_the_variant_too(self) -> None:
        from fsm_llm.core.verify.executable import load_executable

        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "mine",
            "body": {"extends": "verified_react"},
        }
        envelope, _ = load_executable(
            document,
            origin="operator",
            allow={
                "executables": ["verified_react"],
                "tools": [],
                "callables": ["tools"],
            },
            bases=pf._as_written,
        )

        assert envelope is not None and is_verify_file(envelope)

    def test_conclude_goes_to_verify_and_the_variant_applies_with_the_others(
        self,
    ) -> None:
        envelope = pf.load_envelope("verified_react")
        every = pattern_fsm(
            envelope,
            tools=runs._tools(),
            variables={"tool_names": "search"},
            reflect_every_n=2,
            output_schema=None,
        )
        first = every["states"]["conclude"]["transitions"][0]
        assert (first["target_state"], first["priority"]) == ("verify", 100)
        assert VERIFY_VARIANT in envelope.body.variants

    def test_the_private_tool_is_not_a_target_a_model_can_name(self) -> None:
        agent = _agent(_Verifier())
        states = fsm_for_run(agent, runs._TASK)["states"]

        assert states["run_tool"]["call"]["choose"]["targets"] == ["search"]

    def test_a_model_that_names_the_private_tool_runs_no_tool_and_the_verifier_judges_the_stalled_answer(
        self,
    ) -> None:
        verifier = _Verifier(accept_from=1)
        result = _run(_agent(verifier, ScriptedModel(tool=VERIFY_TOOL)))

        assert tool_calls(result) == []
        # three turns with no tool: the stall is a verdict that ships an answer, and the verifier judges it once
        assert len(verifier.answers) == 1
        assert result.detail["stop_reason"] == "stalled"

    def test_a_host_tool_named_like_the_private_one_is_refused(self) -> None:
        registry = ToolRegistry()
        registry.register_function(
            lambda x="": "r",
            name=VERIFY_TOOL,
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        agent = _agent(_Verifier(), tools=registry)

        with pytest.raises(NameCollisionError, match=VERIFY_TOOL):
            _run(agent)

    def test_a_caller_cannot_seed_the_record_or_the_verdict(self) -> None:
        """The two keys are run outputs: the seed of the run drops them (``run_owned_keys``). Kills: a file whose
        step keys are left out of ``graph_run_output_keys``."""
        from fsm_llm.agents.pattern_graph import graph_run_output_keys

        owned = graph_run_output_keys(pf.load_envelope("verified_react"))

        assert {"verify_result", "verification"} <= owned
        assert not {"verify_result", "verification"} & graph_run_output_keys(
            pf.load_envelope("react")
        )

    def test_the_record_and_the_verdict_are_no_outputs(self) -> None:
        verifier = _Verifier(accept_from=2)
        result = _run(_agent(verifier))

        assert {"verify_result", "verification"} <= RESULT_DROPPED_CONTEXT_KEYS
        assert "verify_result" not in result.outputs
        assert "verification" not in result.outputs
        assert all(
            "verification" not in o and "verify_result" not in o
            for o in verifier.outputs
        )


class TestTheRetry:
    def test_a_rejection_retries_in_the_same_conversation_and_keeps_the_observations(
        self,
    ) -> None:
        """Red on the parent: a retry was a whole new run (14 requests, the tool run twice). The retry here
        reads its observations, asks for no second tool and concludes again. Kills: a retry that starts over."""
        ran: list[str] = []
        tools = ToolRegistry()
        tools.register_function(
            lambda x="": ran.append(x) or "found",
            name="search",
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )
        model, verifier = ScriptedModel(), _Verifier(2)
        result = _run(_agent(verifier, model, tools=tools))

        assert (result.status, result.detail["stop_reason"]) == (Status.OK, "answered")
        assert len(verifier.answers) == 2 and ran == ["1"]
        assert len(model.log) == 11
        assert result.outputs["observation_count"] == 1
        assert tool_calls(result)[0].tool_name == "search"

    def test_the_retried_task_carries_the_note_of_the_parent_and_nothing_else_moved(
        self,
    ) -> None:
        model = ScriptedModel()
        result = _run(_agent(_Verifier(2), model))

        tasks = _tasks(model)
        assert tasks[0] == runs._TASK
        assert tasks[-1] == f"{runs._TASK}\n\n{_NOTE}"
        assert result.outputs["task"] == f"{runs._TASK}\n\n{_NOTE}"

    def test_the_bound_ends_the_run_as_verification_failed(self) -> None:
        """Kills: a retry edge with no bound (the verifier would be asked until the iteration budget is spent)."""
        verifier = _Verifier(accept_from=99)
        result = _run(_agent(verifier, max_verify_retries=2))

        assert len(verifier.answers) == 3
        assert (result.status, result.detail["stop_reason"]) == (
            Status.FAILED,
            "verification_failed",
        )
        assert result.answer == "Answer: ok"

    def test_no_retry_with_zero_retries(self) -> None:
        verifier = _Verifier(accept_from=99)
        result = _run(_agent(verifier, max_verify_retries=0))

        assert len(verifier.answers) == 1
        assert result.detail["stop_reason"] == "verification_failed"

    @pytest.mark.parametrize("accept_from", [2, 3, 4])
    def test_the_state_entered_a_second_and_a_third_time_judges_again(
        self, accept_from: int
    ) -> None:
        """REVISITS: ``verify`` and ``conclude`` are re-entered (each blanks the record it wrote); the verdict of
        visit 2 and 3 is its own and the run ends on the first accept."""
        verifier = _Verifier(accept_from=accept_from)
        model = _Script([False, True, True, True, True])
        result = _run(_agent(verifier, model, max_verify_retries=3))

        assert len(verifier.answers) == accept_from
        assert (result.status, result.detail["stop_reason"]) == (Status.OK, "answered")

    def test_a_retry_that_runs_a_tool_again_adds_its_observation(self) -> None:
        """The model answers the note with one more tool call: observations are appended, not restarted."""
        verifier = _Verifier(2)
        model = _Script([False, True, False, True])
        result = _run(_agent(verifier, model))

        assert result.outputs["observation_count"] == 2
        assert [c.tool_name for c in tool_calls(result)] == ["search", "search"]
        assert (result.status, result.detail["stop_reason"]) == (Status.OK, "answered")

    def test_a_forced_stop_is_judged_once_and_ships_rejected(self) -> None:
        """Red on the parent (it retried with a fresh budget). The iteration budget is spent: no retry."""
        verifier = _Verifier(accept_from=99)
        result = _run(
            _agent(verifier, ScriptedModel(terminate_at=None), max_iterations=3)
        )

        assert len(verifier.answers) == 1
        assert (result.status, result.detail["stop_reason"]) == (
            Status.FAILED,
            "verification_failed",
        )

    def test_an_accepted_forced_stop_keeps_its_own_reason(self) -> None:
        verifier = _Verifier(accept_from=1)
        result = _run(
            _agent(verifier, ScriptedModel(terminate_at=None), max_iterations=3)
        )

        assert len(verifier.answers) == 1
        assert result.detail["stop_reason"] == "max_iterations"

    def test_no_verifier_changes_no_request_of_the_run(self) -> None:
        model = ScriptedModel()
        result = _run(
            Agent(
                "verified_react",
                runs._tools(),
                model="mock-model",
                max_iterations=5,
                llm_interface=model,
            )
        )

        assert len(model.log) == 7
        assert (result.status, result.detail["stop_reason"]) == (Status.OK, "answered")

    def test_an_output_schema_run_still_ends_and_is_verified(self) -> None:
        from pydantic import BaseModel

        class _Out(BaseModel):
            answer: str

        verifier = _Verifier(accept_from=1)
        result = _run(_agent(verifier, output_schema=_Out))

        assert len(verifier.answers) == 1
        assert result.status is Status.OK


class TestStops:
    def test_a_cancel_during_the_verifier_is_a_cancel_never_a_rejection(self) -> None:
        """Kills: a ``failed/cancelled`` record read as a rejection that goes on to ``verification_failed``."""
        token = CancelToken()

        def verifier(answer: str, outputs: Any) -> bool:
            token.cancel()
            return False

        calls: list[str] = []
        agent = _agent(
            lambda a, o: calls.append(a) or verifier(a, o),
            context=RunContext(cancel=token),
        )
        result = _run(agent)

        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)
        assert len(calls) == 1
        assert "verification_failed" not in str(result.detail)

    def test_a_spent_clock_during_a_retry_is_a_budget_stop_not_a_rejection(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _Clock:
            now = 1000.0

            def monotonic(self) -> float:
                return self.now

            def __getattr__(self, name: str) -> Any:
                return getattr(time, name)

        clock = _Clock()
        bind_api_clock(monkeypatch, clock)
        seen: list[str] = []

        def verifier(answer: str, outputs: Any) -> bool:
            seen.append(answer)
            clock.now += 100.0  # the verifier alone spends the run's clock
            return False

        result = _run(_agent(verifier, timeout_seconds=30.0))

        assert (result.status, result.reason) == (Status.ABORTED, Reason.BUDGET_SPENT)
        assert result.detail["budget"] == "seconds"
        assert len(seen) == 1
        assert "verification_failed" not in str(result.detail)

    def test_a_provider_outage_is_a_failed_run_the_verifier_never_sees(self) -> None:
        verifier = _Verifier(accept_from=1)

        class _Down(ScriptedModel):
            def generate_response(self, request: Any) -> Any:
                from fsm_llm.core.definitions import LLMResponseError

                raise LLMResponseError("down")

        result = _run(_agent(verifier, _Down()))

        assert verifier.answers == []
        assert result.status is not Status.OK
        assert result.detail.get("stop_reason") != "verification_failed"

    def test_a_verifier_that_outlives_the_handler_timeout_is_a_rejection_with_no_retry(
        self,
    ) -> None:
        """Red on the parent (nothing bounded the verifier, so a late ``True`` was an accept). Kills: a verify
        tool built with no timeout."""
        calls: list[str] = []

        def slow(answer: str, outputs: Any) -> bool:
            calls.append(answer)
            time.sleep(0.6)
            return True

        result = _run(_agent(slow, handler_timeout=0.1))

        assert len(calls) == 1
        assert (result.status, result.detail["stop_reason"]) == (
            Status.FAILED,
            "verification_failed",
        )

    def test_a_timeout_on_a_second_visit_is_a_rejection_not_the_verdict_of_the_first(
        self,
    ) -> None:
        """REVISIT: the first visit leaves ``verification.retry`` set; the second times out and writes no verdict.
        The retry edge needs the record of its own visit to say ``ok``. Kills: a retry edge that reads the old
        verdict alone (a third call, a run that retries on a call that never answered)."""
        calls: list[str] = []

        def verifier(answer: str, outputs: Any) -> bool:
            calls.append(answer)
            if len(calls) == 2:
                time.sleep(0.6)
            return False

        result = _run(_agent(verifier, max_verify_retries=3, handler_timeout=0.1))

        assert len(calls) == 2
        assert (result.status, result.detail["stop_reason"]) == (
            Status.FAILED,
            "verification_failed",
        )


class TestApproval:
    def test_the_verify_state_asks_no_approver_whatever_the_policy_gates(self) -> None:
        """A policy decides every call a ``call`` state applies. Kills: an approver passed unwrapped."""
        asked: list[str] = []

        def callback(request: Any) -> bool:
            asked.append(request.tool_name)
            return True

        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: True, approval_callback=callback
        )
        result = _run(_agent(_Verifier(2), tools=runs._tools(flagged=True), hitl=hitl))

        assert asked == ["search"]
        assert (result.status, result.detail["stop_reason"]) == (Status.OK, "answered")

    def test_a_retried_loop_asks_again_for_every_flagged_call(self) -> None:
        """A grant is bound to one call: a second tool call after a rejection is asked again."""
        asked: list[str] = []
        hitl = HumanInTheLoop(
            approval_callback=lambda request: asked.append(request.tool_name) or True
        )
        result = _run(
            _agent(
                _Verifier(2),
                _Script([False, True, False, True]),
                tools=runs._tools(flagged=True),
                hitl=hitl,
            )
        )

        assert asked == ["search", "search"]
        assert [c.tool_name for c in tool_calls(result)] == ["search", "search"]

    def test_a_denied_tool_never_runs_on_any_pass(self) -> None:
        ran: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda x="": ran.append(x) or "r",
            name="search",
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )
        _run(
            _agent(
                _Verifier(99), tools=registry, hitl=runs._denying(), max_iterations=3
            )
        )

        assert ran == []


class TestWhatTheVerifierSees:
    def test_the_answer_is_the_last_reply_and_the_outputs_are_the_public_context(
        self,
    ) -> None:
        verifier = _Verifier(accept_from=1)
        result = _run(_agent(verifier))

        assert verifier.answers == ["Answer: ok"]
        seen = verifier.outputs[0]
        assert seen["task"] == runs._TASK
        assert seen["observation_count"] == 1
        assert not [k for k in seen if k.startswith("_")]
        # what the run returns as outputs is that view a step later (no key the steps after it add)
        assert set(result.outputs) - set(seen) <= {"forced_stop_reason"}

    def test_the_outputs_are_a_copy_a_verifier_cannot_use_to_change_the_run(
        self,
    ) -> None:
        def vandal(answer: str, outputs: dict[str, Any]) -> bool:
            outputs["task"] = "changed"
            outputs.clear()
            return True

        result = _run(_agent(vandal))

        assert result.outputs["task"] == runs._TASK

    def test_a_secret_looking_or_internal_entry_is_no_output(self) -> None:
        """The view the verifier gets is the one the result gets (``_public_outputs``). Kills: a view that drops
        the secret filter or the internal-prefix filter."""
        agent = _agent(_Verifier())

        got = agent._public_outputs(
            {
                "api_key": "sk-123456789012345678901234",
                "_internal": 1,
                "verify_result": {"status": "ok"},
                "verification": {"ok": True},
                "color": "red",
            }
        )

        assert got == {"color": "red"}


class _Store:
    """A store that keeps what it is given and recalls one fixed line."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, text: str, metadata: Any = None) -> None:
        self.items.append(text)

    def search(self, query: str, k: int = 3) -> list[Any]:
        return [("the user likes tea", 1.0, {})]


_RECALLED = "[Relevant things you remember]\n- the user likes tea\n\n"


def _memory_and_verify(verifier: Any, store: _Store, **kw: Any) -> Agent:
    """A host's preset over ``auto_memory`` that takes a verifier too, run through ``Agent``."""
    from fsm_llm.core.verify.executable import load_executable

    retries = {"type": "integer", "minimum": 0}
    document = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "mine",
        "body": {
            "extends": "auto_memory",
            "options_schema": {
                "type": "object",
                "properties": {"max_verify_retries": retries},
            },
            "options": {"max_verify_retries": kw.pop("max_verify_retries", 1)},
        },
    }
    envelope, report = load_executable(document, bases=pf._as_written)
    assert envelope is not None and report.is_valid, report.errors
    return Agent(
        envelope,
        runs._tools(),
        memory=store,
        verification_fn=verifier,
        llm_interface=kw.pop("model", None) or ScriptedModel(),
        **{"max_iterations": 10, "model": "mock-model", **kw},
    )


class TestAFileThatTakesAStoreAndAVerifier:
    """``conclude``, then ``verify``, then ``remember``. Each variant alone ends ``conclude`` its own way."""

    def test_an_accepted_answer_is_stored_once(self) -> None:
        store, verifier = _Store(), _Verifier(accept_from=1)
        result = _run(_memory_and_verify(verifier, store))

        assert (result.status, result.detail["stop_reason"]) == (Status.OK, "answered")
        assert result.detail["final_state"] == "done_ok"
        assert store.items == [f"Q: {runs._TASK}\nA: {result.answer}"]

    def test_only_the_accepted_answer_of_a_retried_run_is_stored(self) -> None:
        """Visits 2 and 3 of ``verify``; a retry keeps the recalled block in its task."""
        store, verifier = _Store(), _Verifier(accept_from=3)
        model = ScriptedModel()
        result = _run(
            _memory_and_verify(verifier, store, max_verify_retries=2, model=model)
        )

        assert len(verifier.answers) == 3
        assert (result.status, result.detail["stop_reason"]) == (Status.OK, "answered")
        assert store.items == [f"Q: {runs._TASK}\nA: {result.answer}"]
        assert _tasks(model)[-1] == f"{_RECALLED}{runs._TASK}\n\n{_NOTE}"

    def test_a_rejected_answer_is_never_stored(self) -> None:
        store, verifier = _Store(), _Verifier(accept_from=99)
        result = _run(_memory_and_verify(verifier, store, max_verify_retries=2))

        assert len(verifier.answers) == 3
        assert (result.status, result.detail["stop_reason"]) == (
            Status.FAILED,
            "verification_failed",
        )
        assert store.items == []

    @pytest.mark.parametrize(("only_on_success", "stored"), [(False, 1), (True, 0)])
    def test_an_accepted_forced_stop_follows_remember_only_on_success(
        self, only_on_success: bool, stored: int
    ) -> None:
        store = _Store()
        result = _run(
            _memory_and_verify(
                _Verifier(accept_from=1),
                store,
                model=ScriptedModel(terminate_at=None),
                max_iterations=3,
                remember_only_on_success=only_on_success,
            )
        )

        assert result.detail["stop_reason"] == "max_iterations"
        assert len(store.items) == stored

    def test_an_output_schema_run_ends_verified_and_stored(self) -> None:
        from pydantic import BaseModel

        class _Out(BaseModel):
            answer: str

        store = _Store()
        result = _run(
            _memory_and_verify(_Verifier(accept_from=1), store, output_schema=_Out)
        )

        assert result.status is Status.OK and len(store.items) == 1

    def test_the_preview_draws_the_edges_the_run_has(self) -> None:
        from fsm_llm.agents.executables import PatternExecutable
        from fsm_llm.core.definitions import FSMDefinition

        agent = _memory_and_verify(_Verifier(accept_from=1), _Store())
        preview = PatternExecutable(
            agent.envelope.id, envelope=agent.envelope
        ).preview_definition()

        assert preview is not None

        def edges(fsm: dict[str, Any]) -> set[tuple[str, str]]:
            return {
                (name, edge["target_state"])
                for name, state in fsm["states"].items()
                for edge in state.get("transitions", ())
            }

        FSMDefinition.model_validate(preview)  # what a drawing loads
        assert edges(preview) == edges(fsm_for_run(agent, runs._TASK))


class TestACancelOnTheSilentTurnOfAPrivateStep:
    """A cancel that lands after the run loop checked the token, on the turn that enters the step: the engine
    runs an ungated tool whatever the token says, so the step reads it."""

    @staticmethod
    def _cancel_in(state: str, token: CancelToken) -> Any:
        def cancel(context: dict[str, Any]) -> dict[str, Any]:
            if context.get("_current_state") == state:
                token.cancel()
            return {}

        return create_handler("cancel").at(HandlerTiming.PRE_PROCESSING).do(cancel)

    def test_the_verifier_is_not_called(self) -> None:
        token, verifier = CancelToken(), _Verifier(accept_from=99)
        result = _run(
            _agent(
                verifier,
                context=RunContext(cancel=token),
                handlers=[self._cancel_in("verify", token)],
            )
        )

        assert token.cancelled and verifier.answers == []
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)

    def test_nothing_is_stored(self) -> None:
        token, store = CancelToken(), _Store()
        result = _run(
            Agent(
                "auto_memory",
                runs._tools(),
                memory=store,
                context=RunContext(cancel=token),
                handlers=[self._cancel_in("remember", token)],
                llm_interface=ScriptedModel(),
                model="mock-model",
            )
        )

        assert token.cancelled and store.items == []
        assert (result.status, result.reason) == (Status.ABORTED, Reason.CANCELLED)


class TestOnlyAStepThatRunsNoHostToolIsExempt:
    def test_a_private_step_that_runs_tools_is_asked_like_any_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kills: an exemption of every private step name, whatever the step does."""
        step = pattern_primitives._PRIMITIVES[VERIFY_TOOL]
        monkeypatch.setitem(
            pattern_primitives._PRIMITIVES,  # type: ignore[arg-type]
            VERIFY_TOOL,
            step._replace(runs_tools=True),
        )
        asked: list[str] = []
        hitl = HumanInTheLoop(
            approval_policy=lambda call, ctx: True,
            approval_callback=lambda request: asked.append(request.tool_name) or True,
        )
        _run(_agent(_Verifier(accept_from=1), hitl=hitl))

        assert asked == ["search", VERIFY_TOOL]
