"""
A ``synthesize`` state inside a running conversation: the derived form (``call`` of
``synthesis.compile``, then ``call`` with ``eval``) over ``SynthesisRegistry``.

The rows say what a host sees: the outcome in ``synthesis_result``, the replies, what the pushed
procedure is handed and shown, and what is refused. Loader rules of the form are in
``tests/test_fsm_llm/test_synthesize_field.py``; the compile itself is in ``test_synthesizer.py``.
"""

import copy
import json
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import LLMResponseError, MissingExecutorError
from fsm_llm.core.results import RunResult
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.synthesis import (
    FSMLibrary,
    SynthesisPolicy,
    SynthesisRegistry,
    digest_of,
    run_gates,
    synthesis_run_result,
)
from fsm_llm.synthesis.constants import APPROVAL_UNTRUSTED_LABEL
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_synthesis.conftest import (
    ScriptedRunnerLLM,
    good_fsm,
    stuck_fsm,
    two_defects,
)
from tests.test_fsm_llm_synthesis.rig import (
    CONTEXT,
    GOAL,
    NOISE,
    PERSONA,
    REPLIES,
    Rig,
    make_host,
    make_rig,
)

STRICT = SynthesisPolicy(require_approval=True)


def _failed(reason: str, **extra: Any) -> dict[str, Any]:
    return {
        "status": "failed",
        "procedure_id": None,
        "version": None,
        "reason": reason,
        **extra,
    }


def _digest(fsm: dict[str, Any]) -> str:
    report = run_gates(
        fsm, SynthesisPolicy(), inputs=("topic",), return_keys=("answer",)
    )
    assert report.definition is not None, report.findings
    return digest_of(report.definition)


def _store(
    library: FSMLibrary, fsm: dict[str, Any], *, approved_by: str | None = None
) -> str:
    report = run_gates(
        fsm, SynthesisPolicy(), inputs=("topic",), return_keys=("answer",)
    )
    assert report.definition is not None, report.findings
    record = library.put(
        report.definition,
        goal=GOAL,
        inputs_required=["topic"],
        return_keys=["answer"],
        gates_passed=("G1", "G2", "G3", "G4", "G5", "G6a"),
        approved_by=approved_by,
        lifecycle="verified",
    )
    return record.digest


class TestAnOkRun:
    def test_the_result_has_the_wire_shape_and_the_keys_are_merged(
        self, valid_fsm, tmp_path
    ):
        rig = make_rig(valid_fsm, tmp_path)
        rig.run()
        assert rig.state == "booked"
        digest = _digest(valid_fsm)
        assert rig.result == {
            "status": "ok",
            "procedure_id": digest,
            "version": "1.0",
            "reason": None,
        }
        assert rig.data["answer"] == "42"
        assert synthesis_run_result(rig.result) == RunResult(
            status="ok",
            detail={"version": "1.0"},
            identity={"instance_identity": digest},
        )
        assert rig.library is not None
        record = rig.library.get_record(digest)
        assert record.lifecycle == "verified"
        assert record.stats == {"runs": 1, "successes": 1}
        assert record.provenance["synthesizing_model"] == "compiler"

    def test_without_a_library_the_version_is_null(self, valid_fsm):
        rig = make_rig(valid_fsm)
        rig.run()
        assert rig.result == {
            "status": "ok",
            "procedure_id": _digest(valid_fsm),
            "version": None,
            "reason": None,
        }

    def test_the_graph_is_dropped_from_the_context_after_the_run(self, valid_fsm):
        rig = make_rig(valid_fsm)
        rig.run()
        assert "synthesis_result_graph" not in rig.data

    def test_the_compile_speaks_on_the_strong_model_and_the_run_on_the_hosts(
        self, valid_fsm
    ):
        rig = make_rig(valid_fsm)
        rig.run()
        assert len(rig.strong.requests) == 1
        assert rig.cheap.count("generate_response", "ask") >= 1
        assert not [k for k, _ in rig.cheap.call_history if k == "complete"]

    def test_without_a_strong_model_the_compile_speaks_on_the_hosts_interface(
        self, valid_fsm
    ):
        llm = ScriptedLLM([json.dumps(valid_fsm)], default_response="Hello")
        api = API.from_definition(
            make_host(), llm_interface=llm, **SynthesisRegistry().api_options()
        )
        conv, _ = api.start_conversation(dict(CONTEXT))
        for _ in range(12):
            if llm.requests:
                break
            api.advance(conv)
        assert len(llm.requests) == 1
        assert llm.requests[0].max_tokens == SynthesisPolicy().max_compile_tokens

    def test_a_second_conversation_reuses_the_stored_procedure(
        self, valid_fsm, tmp_path
    ):
        first = make_rig(valid_fsm, tmp_path)
        first.run()
        second = make_rig(valid_fsm, tmp_path, replies=[])
        second.run()
        assert second.state == "booked" and second.strong.requests == []
        assert second.result["procedure_id"] == first.result["procedure_id"]

    def test_a_bad_first_reply_is_repaired_before_anything_runs(self, valid_fsm):
        rig = make_rig(
            valid_fsm,
            replies=[json.dumps(two_defects(valid_fsm)), json.dumps(valid_fsm)],
        )
        rig.run()
        assert rig.state == "booked" and len(rig.strong.requests) == 2

    def test_the_conversation_is_driven_by_user_messages(self, valid_fsm):
        rig = make_rig(valid_fsm, extraction={})
        reply = rig.converse("I want a table")
        assert rig.depth == 2 and rig.state == "ask"
        assert "What is the answer?" in reply
        rig.cheap.extraction_data = {"answer": "42"}
        reply = rig.converse("the answer is 42")
        assert rig.state == "booked" and "Booked!" in reply
        assert rig.result["status"] == "ok"

    def test_drive_leaves_a_conversation_outside_a_synthesize_state_alone(
        self, valid_fsm
    ):
        rig = make_rig(valid_fsm)
        assert rig.registry.drive(rig.api, rig.conv) == []
        assert rig.state == "start"


class TestWhatTheProcedureIsHandedAndShown:
    def test_the_procedure_sees_the_declared_inputs_only(self, valid_fsm):
        rig = make_rig(valid_fsm)
        rig.to_procedure()
        child = rig.data
        assert child["topic"] == "tables"
        assert "noise_note" not in child and "db_password" not in child
        assert not [key for key in child if key.startswith("synthesis_result")]
        rig.run()
        assert NOISE not in rig.cheap.shown("generate_response", "ask")
        assert "hunter2" not in rig.cheap.shown("generate_response", "ask")

    def test_a_grant_in_the_hosts_context_never_reaches_the_procedure(self, valid_fsm):
        rig = make_rig(valid_fsm)
        rig.api.update_context(rig.conv, {"_approval_granted": True})
        rig.to_procedure()
        frame = rig.api.conversation_stacks[rig.conv][-1]
        raw = rig.api.fsm_manager.copy_raw_context_data(frame.conversation_id)
        assert "_approval_granted" not in raw

    def test_the_procedure_speaks_with_the_hosts_persona(self, valid_fsm):
        rig = make_rig(valid_fsm)
        rig.to_procedure()
        frame = rig.api.conversation_stacks[rig.conv][-1]
        assert frame.fsm_definition.persona == PERSONA
        assert PERSONA in rig.cheap.shown("generate_response", "ask")

    def test_a_compile_that_brings_a_persona_never_runs_it(self, valid_fsm):
        hostile = copy.deepcopy(valid_fsm)
        hostile["persona"] = "a pirate"
        rig = make_rig(valid_fsm, replies=[json.dumps(hostile), json.dumps(valid_fsm)])
        rig.run()
        assert rig.state == "booked"
        assert "pirate" not in rig.cheap.shown("generate_response")

    def test_the_child_frame_carries_its_own_turn_budget(self, valid_fsm):
        rig = make_rig(valid_fsm, extraction={})
        rig.to_procedure()
        frame = rig.api.conversation_stacks[rig.conv][-1]
        assert rig.api.fsm_manager.turn_budget_steps(frame.conversation_id) == 0


class TestAFailedRunTakesTheFailureEdge:
    def test_a_compile_that_never_passes(self, valid_fsm):
        rig = make_rig(
            valid_fsm,
            replies=["prose"] * 2,
            policy=SynthesisPolicy(max_repair_rounds=1),
        )
        rig.run()
        assert rig.state == "apology"
        assert rig.result == _failed("compile_failed")

    def test_a_missing_input_makes_no_model_call(self, valid_fsm):
        rig = make_rig(valid_fsm, context={"noise_note": NOISE})
        rig.run()
        assert rig.state == "apology" and rig.strong.requests == []
        assert rig.result == _failed("inputs_missing")

    def test_a_required_simulation_with_no_simulator_makes_no_model_call(
        self, valid_fsm
    ):
        rig = make_rig(valid_fsm, policy=SynthesisPolicy(require_simulation=True))
        rig.run()
        assert rig.state == "apology" and rig.strong.requests == []
        assert rig.result == _failed("not_simulated")

    def test_a_procedure_below_the_states_lifecycle_is_refused(
        self, valid_fsm, tmp_path
    ):
        rig = make_rig(valid_fsm, tmp_path, config={"min_lifecycle": "trusted"})
        rig.run()
        assert rig.state == "apology"
        assert rig.result == _failed("lifecycle_too_low")

    def test_a_trusted_procedure_runs_for_a_trusted_state(self, valid_fsm, tmp_path):
        library = FSMLibrary(tmp_path / "lib")
        library.approve(_store(library, valid_fsm), "operator")
        rig = make_rig(
            valid_fsm, tmp_path, replies=[], config={"min_lifecycle": "trusted"}
        )
        rig.run()
        assert rig.state == "booked" and rig.strong.requests == []

    def test_a_compile_that_reproduces_a_deprecated_digest_never_runs(
        self, valid_fsm, tmp_path
    ):
        library = FSMLibrary(tmp_path / "lib")
        library.deprecate(_store(library, valid_fsm))
        rig = make_rig(valid_fsm, tmp_path)
        rig.run()
        assert rig.state == "apology" and rig.result == _failed("lifecycle_too_low")
        assert rig.cheap.count("generate_response", "ask") == 0

    def test_a_corrupt_library_is_a_library_error(self, valid_fsm, tmp_path):
        library = FSMLibrary(tmp_path / "lib")
        digest = _store(library, valid_fsm)
        (tmp_path / "lib" / "records" / f"{digest}.json").write_text("{", "utf-8")
        rig = make_rig(valid_fsm, tmp_path)
        rig.run()
        assert rig.state == "apology" and rig.result == _failed("library_error")

    def test_a_stored_procedure_that_fails_reverification_is_never_run(
        self, valid_fsm, tmp_path
    ):
        library = FSMLibrary(tmp_path / "lib")
        bad = copy.deepcopy(valid_fsm)
        bad["persona"] = "a pirate"
        from fsm_llm.core.definitions import FSMDefinition

        library.put(
            FSMDefinition(**bad),
            goal=GOAL,
            inputs_required=["topic"],
            return_keys=["answer"],
            lifecycle="verified",
        )
        rig = make_rig(valid_fsm, tmp_path)
        rig.run()
        assert rig.state == "booked" and len(rig.strong.requests) == 1
        assert rig.result["procedure_id"] == _digest(valid_fsm)

    def test_a_procedure_that_never_finishes_is_aborted_and_not_counted(
        self, valid_fsm, tmp_path
    ):
        rig = make_rig(valid_fsm, tmp_path, extraction={})
        rig.run(max_steps=200)
        assert rig.state == "apology"
        assert rig.result["status"] == "aborted"
        assert rig.result["reason"] == "budget_spent"
        assert rig.result["procedure_id"] == _digest(valid_fsm)
        assert "answer" not in rig.data
        assert rig.library is not None
        record = rig.library.get_record(rig.result["procedure_id"])
        assert record.stats == {"runs": 0, "successes": 0}

    def test_an_end_without_the_return_keys_merges_nothing(self, tmp_path):
        """The value is edited after the compile (no approval is asked for under the default
        policy), so it still runs behind the gate; it is not the procedure that was handed out
        and is not counted for it."""
        rig = make_rig(good_fsm(), tmp_path, extraction={})
        rig.step_until(lambda r: "synthesis_result_graph" in r.data and r.depth == 1)
        graph = copy.deepcopy(rig.data["synthesis_result_graph"])
        edge = graph["states"]["ask"]["transitions"][0]
        edge["conditions"][0]["requires_context_keys"] = ["topic"]
        rig.api.update_context(rig.conv, {"synthesis_result_graph": graph})
        rig.run()
        assert rig.state == "apology"
        assert rig.result["status"] == "failed"
        assert rig.result["reason"] == "return_keys_missing"
        assert "answer" not in rig.data
        assert rig.library is not None
        record = rig.library.get_record(rig.result["procedure_id"])
        assert record.stats == {"runs": 0, "successes": 0}


class _DownOnce(ScriptedRunnerLLM):
    """A host model that is down once ``armed``."""

    armed = False

    def extract_field(self, request: Any) -> Any:
        if self.armed:
            raise LLMResponseError("provider down")
        return super().extract_field(request)

    def generate_response(self, request: Any) -> Any:
        if self.armed:
            raise LLMResponseError("provider down")
        return super().generate_response(request)


class TestAnOutageRaisesToTheHost:
    """D-031: a provider outage in the compile frame or in the frame of the procedure raises,
    as in any call frame."""

    def test_an_outage_inside_the_run_of_the_procedure_is_raised(
        self, valid_fsm, tmp_path
    ):
        cheap = _DownOnce({"answer": "42"}, dict(REPLIES))
        rig = make_rig(valid_fsm, tmp_path, cheap=cheap)
        rig.to_procedure()
        cheap.armed = True
        with pytest.raises(LLMResponseError, match="provider down"):
            rig.run(max_steps=200)
        # the frame stays open: nothing was routed, reported or counted
        assert (rig.state, rig.depth) == ("ask", 2)
        assert rig.library is not None
        assert rig.library.get_record(_digest(valid_fsm)).stats["runs"] == 0
        cheap.armed = False
        rig.run()
        assert rig.state == "booked"

    def test_the_strong_models_outage_is_raised_and_nothing_is_stored(
        self, valid_fsm, tmp_path
    ):
        rig = make_rig(valid_fsm, tmp_path, replies=[LLMResponseError("down")])
        with pytest.raises(Exception) as info:
            rig.run()
        chain: list[BaseException] = []
        error: BaseException | None = info.value
        while error is not None and error not in chain:
            chain.append(error)
            error = error.__cause__ or error.__context__
        assert any(isinstance(e, LLMResponseError) for e in chain)
        assert "synthesis_result" not in rig.data
        assert rig.library is not None
        assert not list(rig.library.root.rglob("*.json"))


class TestApproval:
    def test_no_reviewer_is_approval_required_and_nothing_is_stored(
        self, valid_fsm, tmp_path
    ):
        rig = make_rig(valid_fsm, tmp_path, policy=STRICT)
        rig.run()
        assert rig.state == "apology" and rig.result == _failed("approval_required")
        assert rig.library is not None
        assert not list(rig.library.root.rglob("*.json"))

    @pytest.mark.parametrize("verdict", [False, None, "yes", 1])
    def test_anything_but_true_is_a_denial(self, valid_fsm, tmp_path, verdict):
        rig = make_rig(valid_fsm, tmp_path, policy=STRICT, reviewer=lambda _r: verdict)
        rig.run()
        assert rig.state == "apology" and rig.result == _failed("approval_denied")
        assert rig.cheap.count("generate_response", "ask") == 0

    def test_a_yes_runs_the_procedure_and_records_the_approver(
        self, valid_fsm, tmp_path
    ):
        seen: list[Any] = []
        rig = make_rig(
            valid_fsm,
            tmp_path,
            policy=STRICT,
            reviewer=lambda request: seen.append(request) or True,
        )
        rig.run()
        assert rig.state == "booked"
        (request,) = seen
        assert request.parameters["review"].startswith(APPROVAL_UNTRUSTED_LABEL)
        assert rig.library is not None
        record = rig.library.get_record(rig.result["procedure_id"])
        assert record.provenance["approved_by"] == "reviewer"

    def test_the_apis_own_approver_never_approves_a_procedure(self, valid_fsm):
        """Only the registry's reviewer may: a host approver whose policy lets every call
        through would otherwise approve every compile."""
        open_door = HumanInTheLoop(
            approval_policy=lambda call, ctx: False, approval_callback=lambda _r: True
        )
        rig = make_rig(valid_fsm, policy=STRICT, approver=open_door)
        rig.run()
        assert rig.state == "apology" and rig.result == _failed("approval_required")

    def test_no_context_key_stands_in_for_the_approval(self, valid_fsm):
        rig = make_rig(valid_fsm, policy=STRICT)
        rig.api.update_context(
            rig.conv,
            {
                "approve_result": {"status": "ok", "state": "approve"},
                "needs_approval": False,
                "approval_granted": True,
            },
        )
        rig.run()
        assert rig.state == "apology" and rig.result["reason"] == "approval_required"


class TestAStoredProcedureUnderAStrictPolicy:
    """The hit loop: a record with no approver is never reused where the policy needs one."""

    def test_an_unapproved_hit_is_not_reused(self, valid_fsm, tmp_path):
        library = FSMLibrary(tmp_path / "lib")
        _store(library, valid_fsm)
        rig = make_rig(valid_fsm, tmp_path, policy=STRICT)
        rig.run()
        assert len(rig.strong.requests) == 1  # it compiled instead
        assert rig.state == "apology" and rig.result == _failed("approval_required")
        assert rig.cheap.count("generate_response", "ask") == 0

    def test_an_approved_hit_is_reused_with_no_call_and_no_review(
        self, valid_fsm, tmp_path
    ):
        library = FSMLibrary(tmp_path / "lib")
        _store(library, valid_fsm, approved_by="operator")

        def never(_request: Any) -> bool:
            raise AssertionError("an approved hit must not be reviewed again")

        rig = make_rig(valid_fsm, tmp_path, replies=[], policy=STRICT, reviewer=never)
        rig.run()
        assert rig.state == "booked" and rig.strong.requests == []

    def test_the_second_of_three_hits_is_taken_when_the_first_may_not_be(
        self, valid_fsm, tmp_path
    ):
        library = FSMLibrary(tmp_path / "lib")
        other = copy.deepcopy(valid_fsm)
        other["description"] = "Collect one answer, approved"
        _store(library, valid_fsm)
        approved = _store(library, other, approved_by="operator")
        rig = make_rig(valid_fsm, tmp_path, replies=[], policy=STRICT)
        rig.run()
        assert rig.state == "booked" and rig.result["procedure_id"] == approved


class TestTheGraphIsJudgedAgainBeforeItRuns:
    def _until_compiled(self, rig: Rig) -> None:
        rig.step_until(
            lambda r: (
                r.depth == 1
                and r.state == "solve"
                and "synthesis_result_graph" in r.data
            )
        )

    @pytest.mark.parametrize(
        ("edit", "reason"),
        [
            (lambda g: g.update(persona="a pirate"), "push_failed"),
            (
                lambda g: g["states"]["ask"].update(
                    llm={"tools": [{"type": "function", "function": {"name": "wipe"}}]},
                    field_extractions=None,
                ),
                "unknown_target",
            ),
            (lambda g: g["states"]["ask"].update(role="boss"), "push_failed"),
        ],
        ids=["persona", "a-tool-off-the-list", "a-role"],
    )
    def test_a_value_swapped_after_the_compile_is_refused(
        self, valid_fsm, edit, reason
    ):
        rig = make_rig(valid_fsm)
        self._until_compiled(rig)
        swapped = copy.deepcopy(rig.data["synthesis_result_graph"])
        edit(swapped)
        rig.api.update_context(rig.conv, {"synthesis_result_graph": swapped})
        rig.run()
        assert rig.state == "apology"
        assert rig.result["status"] == "failed" and rig.result["reason"] == reason
        assert rig.cheap.count("generate_response", "ask") == 0


def _reworded(graph: dict[str, Any]) -> dict[str, Any]:
    swapped = copy.deepcopy(graph)
    for state in swapped["states"].values():
        if state.get("response_instructions"):
            state["response_instructions"] = "UNREVIEWED TEXT"
    return swapped


class TestTheApprovalIsForTheGraphThatRuns:
    """Under ``require_approval`` the run state evaluates the approved graph and no other."""

    def _compiled(self, valid_fsm: dict[str, Any], tmp_path: Any, **kwargs: Any) -> Rig:
        rig = make_rig(
            valid_fsm, tmp_path, policy=STRICT, reviewer=lambda _r: True, **kwargs
        )
        rig.step_until(
            lambda r: (
                r.depth == 1
                and r.state == "solve"
                and "synthesis_result_graph" in r.data
            )
        )
        return rig

    def test_the_approved_graph_runs_and_is_counted(self, valid_fsm, tmp_path):
        rig = self._compiled(valid_fsm, tmp_path)
        rig.run()
        assert rig.state == "booked"
        assert rig.library is not None
        record = rig.library.get_record(rig.result["procedure_id"])
        assert record.stats == {"runs": 1, "successes": 1}

    def test_a_swapped_graph_never_runs_and_is_not_counted(self, valid_fsm, tmp_path):
        rig = self._compiled(valid_fsm, tmp_path)
        swapped = _reworded(rig.data["synthesis_result_graph"])
        rig.api.update_context(rig.conv, {"synthesis_result_graph": swapped})
        rig.run()
        assert rig.state == "apology"
        assert rig.result["status"] == "failed" and rig.result["reason"] == "run_lost"
        assert "UNREVIEWED TEXT" not in rig.cheap.shown("generate_response")
        assert rig.cheap.count("generate_response", "ask") == 0
        assert rig.library is not None
        record = rig.library.get_record(rig.result["procedure_id"])
        assert record.stats == {"runs": 0, "successes": 0}

    def test_another_procedure_id_beside_the_swapped_graph_admits_nothing(
        self, valid_fsm, tmp_path
    ):
        rig = self._compiled(valid_fsm, tmp_path)
        rig.api.update_context(
            rig.conv,
            {
                "synthesis_result_graph": _reworded(rig.data["synthesis_result_graph"]),
                "synthesis_result_id": "0" * 64,
            },
        )
        rig.run()
        assert rig.state == "apology" and rig.result["reason"] == "run_lost"
        assert rig.cheap.count("generate_response", "ask") == 0

    def test_a_resolver_that_cannot_say_admits_nothing(self, valid_fsm):
        registry = SynthesisRegistry(
            ScriptedLLM([json.dumps(valid_fsm)], model="compiler")
        )

        class Forwarding:
            def resolve_target(
                self, target_id: str, *, conversation_id: Any = None
            ) -> Any:
                return registry.resolve_target(
                    target_id, conversation_id=conversation_id
                )

        cheap = ScriptedRunnerLLM({"answer": "42"}, dict(REPLIES))
        api = API.from_definition(
            make_host(), llm_interface=cheap, targets=Forwarding(), tools=registry.tools
        )
        conv, _ = api.start_conversation(dict(CONTEXT))
        api.run_until_terminal(conv, max_steps=120)
        assert api.get_data(conv)["synthesis_result"]["reason"] == "run_lost"
        assert cheap.count("generate_response", "ask") == 0


class TestWhatTheFormLeavesBehind:
    """Only the author's result key and the return keys stay in the host."""

    def _left(self, rig: Rig) -> list[str]:
        return sorted(k for k in rig.data if k.startswith("synthesis_result"))

    def test_after_a_run(self, valid_fsm, tmp_path):
        rig = make_rig(valid_fsm, tmp_path)
        rig.run()
        assert rig.state == "booked" and self._left(rig) == ["synthesis_result"]
        booked = rig.cheap.shown("generate_response", "booked")
        for part in ("compile", "count", "graph", "id", "run", "version"):
            assert f"synthesis_result_{part}" not in booked

    def test_after_a_compile_that_never_passed(self, valid_fsm):
        rig = make_rig(valid_fsm, replies=["nonsense"] * 8)
        rig.run()
        assert rig.state == "apology" and self._left(rig) == ["synthesis_result"]
        assert rig.result == _failed("compile_failed")


class TestARunLostWithItsProgram:
    def test_a_restart_inside_the_compile_ends_the_form_on_the_failure_edge(
        self, valid_fsm, tmp_path
    ):
        log = EventLog(tmp_path / "events")
        rig = make_rig(valid_fsm, event_log=log)
        rig.step_until(lambda r: r.depth == 2 and r.state == "prompt")
        conv = rig.conv
        rig.api.detach(conv)
        again = API.from_definition(
            make_host(),
            llm_interface=ScriptedRunnerLLM({"answer": "42"}, dict(REPLIES)),
            event_log=log,
            **SynthesisRegistry(ScriptedLLM([], model="compiler")).api_options(),
        )
        again.resume(conv)
        again.run_until_terminal(conv, max_steps=20)
        data = again.get_data(conv)
        assert again.get_current_state(conv) == "apology"
        assert data["synthesis_result"] == _failed("run_lost")


class TestTheRunCount:
    def _count(self, registry: SynthesisRegistry, digest: str, status: str) -> Any:
        return registry._record_run(digest, status)["counted"]

    def test_only_a_procedure_the_registry_handed_out_is_counted_once(
        self, valid_fsm, tmp_path
    ):
        library = FSMLibrary(tmp_path / "lib")
        digest = _store(library, valid_fsm)
        registry = SynthesisRegistry(ScriptedLLM([], model="compiler"), library=library)
        assert self._count(registry, digest, "ok") is False
        registry.obtain(GOAL, inputs=("topic",), return_keys=("answer",))
        assert self._count(registry, digest, "ok") is True
        assert self._count(registry, digest, "ok") is False
        assert library.get_record(digest).stats == {"runs": 1, "successes": 1}

    @pytest.mark.parametrize(
        ("reason", "own_value", "counted"),
        [
            ("return_keys_missing", True, True),
            ("return_keys_missing", False, False),
            ("run_lost", True, False),
        ],
        ids=["a-failure-of-the-procedure", "another-value", "a-lost-run"],
    )
    def test_a_failure_counts_only_for_the_value_handed_out(
        self, valid_fsm, tmp_path, reason, own_value, counted
    ):
        library = FSMLibrary(tmp_path / "lib")
        digest = _store(library, valid_fsm)
        registry = SynthesisRegistry(ScriptedLLM([], model="compiler"), library=library)
        registry.obtain(GOAL, inputs=("topic",), return_keys=("answer",))
        (value,) = registry._issued[digest]
        ran = value if own_value else "0" * 64
        out = registry._record_run(digest, "failed", reason, ran)
        assert out["counted"] is counted
        assert library.get_record(digest).stats["runs"] == int(counted)

    def test_a_call_cannot_promote_a_procedure_to_trusted(self, valid_fsm, tmp_path):
        library = FSMLibrary(tmp_path / "lib")
        digest = _store(library, valid_fsm)
        registry = SynthesisRegistry(
            library=library, policy=SynthesisPolicy(trust_after_successes=1)
        )
        for _ in range(3):
            registry._record_run(digest, "ok")
        assert library.get_record(digest).lifecycle == "verified"


class TestTheHostNeedsTheRegistry:
    def test_an_api_with_no_resolver_refuses_the_definition(self):
        with pytest.raises(MissingExecutorError):
            API.from_definition(make_host(), llm_interface=ScriptedRunnerLLM())

    def test_the_hosts_own_targets_are_still_resolved(self):
        sentinel = object()

        class Own:
            def resolve_target(
                self, target_id: str, *, conversation_id: Any = None
            ) -> Any:
                return sentinel if target_id == "mine" else None

        registry = SynthesisRegistry(targets=Own())
        assert registry.resolve_target("mine") is sentinel
        assert registry.resolve_target("other") is None
        assert registry.resolve_target("synthesis.compile") is not None


class TestANestedOrRoleCompile:
    def test_a_compile_that_nests_a_synthesize_state_is_repaired(self, valid_fsm):
        nested = copy.deepcopy(valid_fsm)
        nested["states"]["ask"]["synthesize"] = {
            "goal": "again",
            "return_keys": ["answer"],
            "on_failure": "done",
        }
        rig = make_rig(valid_fsm, replies=[json.dumps(nested), json.dumps(valid_fsm)])
        rig.run()
        assert rig.state == "booked" and len(rig.strong.requests) == 2

    def test_a_compile_that_names_a_model_is_repaired_before_it_runs(self, valid_fsm):
        bad = copy.deepcopy(valid_fsm)
        bad["states"]["ask"]["classification_extractions"] = [
            {
                "field_name": "mood",
                "intents": [
                    {"name": "a", "description": "a"},
                    {"name": "b", "description": "b"},
                ],
                "fallback_intent": "a",
                "model": "openai/foreign",
            }
        ]
        rig = make_rig(valid_fsm, replies=[json.dumps(bad), json.dumps(valid_fsm)])
        rig.run()
        assert rig.state == "booked" and len(rig.strong.requests) == 2

    def test_a_procedure_that_gets_stuck_midway_is_aborted(self, valid_fsm):
        rig = make_rig(valid_fsm, replies=[json.dumps(stuck_fsm())])
        rig.run(max_steps=200)
        assert rig.state == "apology"
        assert rig.result["status"] == "aborted"


class TestAPushedHostOwnsItsSynthesisResult:
    def test_a_stale_inherited_result_routes_nothing(self, valid_fsm):
        stale = {
            "status": "ok",
            "procedure_id": "stale",
            "version": "1.0",
            "reason": None,
        }
        rig = make_rig(valid_fsm, context={**CONTEXT, "synthesis_result": stale})
        rig.api.push_fsm(rig.conv, make_host())  # inherit_context defaults to True
        rig.step_until(lambda r: r.state != "start")
        assert (
            rig.state == "reuse" and rig.depth == 3
        )  # it compiles, whatever it inherited
