"""The rows of ``test_runner.py`` that carried an invariant of the ENGINE, ported
to ``SynthesizeExecutor`` when ``ProcedureRunner`` was deleted (plan baa37f40, step 22, D-041).

What they pin, each on a real ``API``:

- the engine bounds the child, not the executor: the child frame carries ``max_steps=
  policy.max_turns`` and the host none, an ended child is never aborted on its last budgeted
  turn, a spent HOST budget still raises and is never taken for the child's (5a6a1f80/D-012);
- a refused start is the same turn's failure edge, in ``converse`` as in ``run``;
- a result that is settled is never obtained twice, and a conversation ended under a running
  child counts no run.
"""

import json
from typing import Any

import pytest

from fsm_llm.core.definitions import (
    FSMDefinition,
    FSMError,
    LLMResponseError,
    RunBudgetExceededError,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.synthesis import (
    FSMSynthesizer,
    SynthesisPolicy,
    SynthesizeExecutor,
)
from fsm_llm.testing import ScriptedLLM
from tests.conftest import refuse_end_once
from tests.test_fsm_llm_synthesis.conftest import ScriptedRunnerLLM
from tests.test_fsm_llm_synthesis.rig import (
    CONTEXT,
    REPLIES,
    SECRET,
    Rig,
    make_host,
    make_rig,
)


class TestTheEngineBoundsTheChild:
    def test_the_child_frame_carries_the_policy_budget_and_the_host_none(
        self, valid_fsm
    ):
        rig = make_rig(valid_fsm, extraction={}, policy=SynthesisPolicy(max_turns=2))
        rig.converse("hello")  # the arrival obtains and settle pushes the child
        assert rig.depth == 2
        manager, child = rig.api.fsm_manager, rig.api.get_sub_conversation_id(rig.conv)
        assert child != rig.conv
        assert (manager.turn_budget_steps(child), manager.turn_budget_spent(child)) == (
            0,
            None,
        )
        assert manager.turn_budget_steps(rig.conv) is None  # the host has no limit

        rig.api.advance(rig.conv)  # the child's first turn, counted by the engine

        assert manager.turn_budget_steps(child) == 1
        assert manager.turn_budget_spent(child) is None and rig.depth == 2

        rig.api.advance(
            rig.conv
        )  # the second spends the budget: settle at its end pops the child

        assert rig.depth == 1 and rig.result["reason"] == "budget_spent"
        assert rig.result["status"] == "aborted"

    def test_an_ended_child_is_never_aborted_even_on_its_last_budgeted_turn(
        self, valid_fsm
    ):
        rig = make_rig(valid_fsm, policy=SynthesisPolicy(max_turns=1))

        rig.converse("hello")
        rig.converse("forty-two")  # the one turn the budget allows

        assert rig.result["status"] == "ok" and rig.data["answer"] == "42"

    def test_a_spent_host_budget_still_raises_and_is_not_the_childs(self, valid_fsm):
        host = make_host()
        cheap = ScriptedRunnerLLM({"answer": "42"}, dict(REPLIES))
        synth = FSMSynthesizer(ScriptedLLM([json.dumps(valid_fsm)]))
        # the API default reaches the host's own frame; the child's explicit limit wins
        api = API.from_definition(
            definition=host,
            llm_interface=cheap,
            max_steps=1,
            executors=[SynthesizeExecutor(synth)],
        )
        conv, _ = api.start_conversation(CONTEXT)
        api.converse("hello", conv)  # the host's one turn; the child is pushed
        assert api.get_stack_depth(conv) == 2

        with pytest.raises(RunBudgetExceededError) as spent:
            # the child ends, then the host steps on and finds its own budget spent
            api.converse("forty-two", conv)
            api.advance(conv)

        assert (spent.value.budget, spent.value.limit) == ("steps", 1)
        assert api.get_stack_depth(conv) == 1
        assert api.get_data(conv)["synthesis_result"]["status"] == "ok"
        assert api.get_data(conv)["answer"] == "42"


class TestASettledResultIsFinal:
    def test_a_settled_result_is_never_obtained_twice(self, valid_fsm):
        rig = make_rig(valid_fsm, replies=[LLMResponseError(SECRET)])
        rig.to_solve()

        rig.api.advance(rig.conv)  # the failure edge of the settled result
        assert rig.state == "apology" and rig.result["reason"] == "provider_error"

        rig.run(5)  # nothing obtains again
        assert len(rig.strong.requests) == 1

    def test_ending_the_conversation_with_a_child_on_top_counts_no_run(
        self, valid_fsm, tmp_path
    ):
        rig = make_rig(valid_fsm, tmp_path)
        rig.converse("hello")
        assert rig.depth == 2

        rig.api.end_conversation(rig.conv)  # straight on the API: no raise

        with pytest.raises(ValueError):
            rig.api.get_stack_depth(rig.conv)
        assert rig.library is not None
        assert rig.library.get_record(rig.digest).stats["runs"] == 0


class TestARefusedStartIsTheSameTurnsFailureEdge:
    """A start refused before any push writes ``failed`` and the SAME turn takes ``on_failure``,
    so the parent never sits on its silent synthesize state and eats the next user message; in
    ``converse`` as in ``run`` (plan 52ce5464 E4, now the executor's rule, D-038 (5))."""

    @staticmethod
    def _refuse(
        kind: str, valid_fsm: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> Rig:
        policy = None
        kw: dict[str, Any] = {}
        if kind == "inputs_missing":
            kw["context"] = {"unrelated": 1}
        elif kind == "compile_failed":
            kw["replies"] = ["no json here"]
            policy = SynthesisPolicy(max_repair_rounds=0)
        elif kind == "approval_denied":
            policy = SynthesisPolicy(require_approval=True)
        rig = make_rig(valid_fsm, policy=policy, **kw)
        if kind == "approval_denied":
            rig.synth.reviewer = lambda request: False
        if kind == "push_failed":

            async def refuse(*args: Any, **kwargs: Any) -> Any:
                raise FSMError(SECRET)

            monkeypatch.setattr(rig.api, "apush_fsm", refuse)
        return rig

    @pytest.mark.parametrize(
        "kind", ["inputs_missing", "compile_failed", "approval_denied", "push_failed"]
    )
    def test_the_first_turn_returns_the_apology_and_matches_run(
        self, valid_fsm, monkeypatch, kind
    ):
        rig = self._refuse(kind, valid_fsm, monkeypatch)
        reply = rig.converse("hello")

        control = self._refuse(kind, valid_fsm, monkeypatch)
        control.run(10)

        assert reply == "Sorry"
        assert (rig.state, rig.depth) == (control.state, control.depth)
        assert (rig.state, rig.depth) == ("apology", 1)
        assert rig.result == control.result and rig.result["reason"] == kind
        with pytest.raises(FSMError, match="ended"):
            rig.converse("again")


class TestExemptStatesOfARunOnAnEndedSynthesizedChild:
    """Plan 0bcc06f1 step 14.1 (the step 14 probe for the other kind that pushes a frame): a
    run whose top is an ENDED CHILD OF A SYNTHESIZE STATE goes on, because ``_run_rounds`` lets
    ``settle`` pop it first, so the ids of ``seconds_exempt_states`` are checked against the
    frames below it even with no ``before_step`` (as for a ``call`` child)."""

    def _ended_child(self, valid_fsm: dict[str, Any]) -> Rig:
        rig = make_rig(valid_fsm)
        rig.converse("hello")  # the arrival obtains and settle pushes the child
        assert rig.depth == 2
        child = rig.api.get_sub_conversation_id(rig.conv)
        manager = rig.api.fsm_manager
        refuse_end_once(manager, child)
        rig.converse("forty-two")  # the child's last step; its pop is refused
        assert rig.depth == 2 and rig.api.has_conversation_ended(rig.conv)
        return rig

    def test_an_unknown_id_is_refused_naming_it(self, valid_fsm):
        """RED on the parent: the run was accepted and went on on the parent frame."""
        rig = self._ended_child(valid_fsm)
        with pytest.raises(ValueError, match="no_such_state"):
            rig.api.run_until_terminal(
                rig.conv, max_steps=10, seconds_exempt_states=["no_such_state"]
            )
        assert rig.depth == 2  # refused at call time: nothing was popped

    def test_a_state_of_the_parent_is_accepted_and_the_run_goes_on(self, valid_fsm):
        """Control, passes on the parent too."""
        rig = self._ended_child(valid_fsm)
        rig.api.run_until_terminal(
            rig.conv, max_steps=10, seconds_exempt_states=["apology"]
        )
        assert rig.depth == 1

    def test_an_ended_pushed_frame_that_is_no_synthesized_child_is_not_checked(
        self, valid_fsm
    ):
        """Control, passes on the parent: a frame the host pushed is no request of the parent's
        record, so no run would pop it and nothing is checked."""
        rig = make_rig(valid_fsm)
        leaf = FSMDefinition.model_validate(
            {
                "name": "Leaf",
                "description": "d",
                "initial_state": "leaf_done",
                "states": {
                    "leaf_done": {
                        "id": "leaf_done",
                        "description": "d",
                        "purpose": "p",
                        "response_instructions": "r",
                    }
                },
            }
        )
        rig.api.push_fsm(rig.conv, leaf)
        assert rig.depth == 2 and rig.api.has_conversation_ended(rig.conv)
        assert (
            rig.api.run_until_terminal(
                rig.conv, max_steps=10, seconds_exempt_states=["no_such_state"]
            )
            == ()
        )
