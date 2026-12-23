"""Drive shipped example FSMs offline with the public `fsm_llm.testing` module.

This is the consumer test of row 0.9: it uses only names a user project can
import (`ScriptedUser`, `ScriptedLLM`, `PromptGroundedLLM`, `PathRecorder` and
the four assertions), reads the example FSM files as they are (no example is
edited, no example `run.py` is executed) and reaches no model, no network and
no clock. A conversation here is a path through a real example definition, so
a change to an example's transitions fails with the first state that differs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import pytest

from fsm_llm import API
from fsm_llm.core.state_kinds import raw_conversation
from fsm_llm.testing import (
    PathRecorder,
    PromptGroundedLLM,
    ScriptedLLM,
    ScriptedUser,
    assert_context,
    assert_path,
    assert_result,
    assert_state,
    final_reply,
    state_in_prompt,
    tool_call_reply,
)

pytestmark = pytest.mark.examples

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


def _api(relative: str, llm, **kwargs) -> API:
    return API.from_file(str(_EXAMPLES / relative), llm_interface=llm, **kwargs)


class TestSimpleGreeting:
    """`basic/simple_greeting`: a scripted user, a scripted model, every assertion."""

    _REPLIES: ClassVar[dict] = {
        "greeting": "Hi! How are you?",
        "conversation": "Glad to hear it.",
        "farewell": "Goodbye!",
    }

    def _run(self):
        llm = ScriptedLLM(
            extraction_data={"mood": "happy", "intent": "chat"},
            responses=self._REPLIES,
        )
        api = _api("basic/simple_greeting/fsm.json", llm)
        return llm, ScriptedUser(["hello", "doing great"]).run(api)

    def test_the_conversation_walks_the_whole_example(self):
        llm, run = self._run()
        assert_path(run, ["greeting", "conversation", "farewell"])
        assert_state(run, "farewell")
        assert run.replies == ("Glad to hear it.", "Goodbye!")
        assert run.ended is True
        llm.assert_exhausted()

    def test_the_extracted_value_is_in_the_context(self):
        _, run = self._run()
        assert_context(run, mood="happy")

    def test_a_subsequence_path_ignores_the_states_in_between(self):
        _, run = self._run()
        assert_path(run, ["greeting", "farewell"], exact=False)

    def test_a_wrong_path_names_the_first_difference(self):
        _, run = self._run()
        with pytest.raises(AssertionError, match="index 1"):
            assert_path(run, ["greeting", "farewell"])

    def test_a_wrong_state_fails_with_both_names(self):
        _, run = self._run()
        with pytest.raises(AssertionError, match="greeting"):
            assert_state(run, "greeting")


class TestGroundedExtraction:
    """`basic/multi_turn_extraction` with `PromptGroundedLLM`.

    A fact comes back only when its evidence is in the prompt, so the path
    proves the data reached the model, not that a fixed dict was replayed.
    """

    _FACTS: ClassVar[dict] = {
        "full_name": ("Ada Lovelace", "Ada Lovelace"),
        "age": (36, "36"),
        "email": ("ada@example.org", "ada@example.org"),
        "phone": ("555-0100", "555-0100"),
        "confirmation": (True, "yes"),
    }
    _REPLIES: ClassVar[dict] = {
        "collect_personal": "Your name and age?",
        "collect_contact": "Your email and phone?",
        "confirm": "Is that correct?",
        "complete": "All done.",
    }

    def _api(self):
        llm = PromptGroundedLLM(facts=self._FACTS, responses=self._REPLIES)
        return llm, _api("basic/multi_turn_extraction/fsm.json", llm)

    def test_grounded_messages_reach_the_terminal_state(self):
        llm, api = self._api()
        run = ScriptedUser(
            [
                "I am Ada Lovelace, 36 years old",
                "ada@example.org and 555-0100",
                "yes",
            ]
        ).run(api)
        assert_path(run, ["collect_personal", "collect_contact", "confirm", "complete"])
        assert_context(run, full_name="Ada Lovelace", age=36)
        assert run.ended is True
        assert llm.calls("generate_response")

    def test_a_message_without_the_evidence_stays_in_the_state(self):
        _, api = self._api()
        run = ScriptedUser(["hello there", "still nothing"]).run(api)
        assert_path(run, ["collect_personal"] * 3)
        assert_state(run, "collect_personal")
        assert run.ended is False


def _verdict(intent: str):
    """One scripted classifier verdict (a queued `final_reply`)."""
    return final_reply(
        json.dumps({"reasoning": "scripted", "intent": intent, "confidence": 0.9})
    )


class TestRulesOnAStory:
    """`basic/story_time`: a per-state classification gate (`story_intent`).

    Plan 2026-12-02T201646-fbd481b2 D-006: the story used to carry open edges,
    so every message moved it on and no state could be discussed. Now each
    state classifies the message (`continue_story` or `discuss`) and every
    edge waits for `continue_story`; a `discuss` message stays and is answered.
    """

    _DATA: ClassVar[dict] = {
        "user_opinion_straw": "weak",
        "user_opinion_sticks": "so so",
        "user_prediction": "the brick house holds",
        "user_suggestion": "use the chimney",
        "user_feedback": "lovely",
    }
    # the ten non-terminal states each classify the message once
    _STATES_TO_END = 10

    def test_a_user_who_always_continues_reaches_the_end_with_the_five_keys(self):
        llm = ScriptedLLM(
            [_verdict("continue_story")] * self._STATES_TO_END,
            extraction_data=self._DATA,
            default_response="The story goes on.",
        )
        api = _api("basic/story_time/fsm.json", llm)
        user = ScriptedUser(
            ["Tell me the story"], rules=[("story", "Go on.")], max_turns=20
        )
        run = user.run(api)
        assert_path(
            run,
            ["introduction", "first_pig_house", "wolf_attacks_straw"],
            exact=False,
        )
        assert_state(run, "end")
        assert run.ended is True
        assert len(run.messages) < 20
        # the five keys run.py and the eval scorer read are set (pass 2, concern 8)
        data = api.get_data(run.conversation_id)
        for key, value in self._DATA.items():
            assert data.get(key) == value, key
        llm.assert_exhausted()

    def test_a_question_in_a_narration_state_stays_and_is_answered(self):
        llm = ScriptedLLM(
            [
                _verdict("continue_story"),  # introduction -> first_pig_house
                _verdict("continue_story"),  # first_pig_house -> wolf_attacks_straw
                _verdict("discuss"),  # a question: stay in wolf_attacks_straw
            ],
            extraction_data=self._DATA,
            responses={"wolf_attacks_straw": "The wolf was hungry, little one."},
            default_response="The story goes on.",
        )
        api = _api("basic/story_time/fsm.json", llm)
        run = ScriptedUser(
            ["Begin", "I think straw is weak", "Why is he so hungry?"]
        ).run(api)
        assert_path(
            run,
            [
                "introduction",
                "first_pig_house",
                "wolf_attacks_straw",
                "wolf_attacks_straw",
            ],
        )
        assert_state(run, "wolf_attacks_straw")
        assert run.ended is False
        assert run.replies[-1] == "The wolf was hungry, little one."
        llm.assert_exhausted()

    def test_a_continue_verdict_after_a_question_moves_one_state(self):
        llm = ScriptedLLM(
            [_verdict("discuss"), _verdict("continue_story")],
            extraction_data=self._DATA,
            default_response="The story goes on.",
        )
        api = _api("basic/story_time/fsm.json", llm)
        run = ScriptedUser(["Who are the pigs?", "ok, go on"]).run(api)
        assert_path(run, ["introduction", "introduction", "first_pig_house"])
        llm.assert_exhausted()

    def test_the_reply_reads_the_stored_verdict_and_not_the_message(self):
        """Plan fbd481b2 step 6.1 (review R7): the reply instructions of every non-terminal
        state key on the stored `story_intent`, so the reply and the transition cannot
        disagree about the same message (an opinion the classifier read as `continue_story`
        advanced the story and the next state's reply used to re-judge it as a comment)."""
        states = json.loads(
            (_EXAMPLES / "basic/story_time/fsm.json").read_text(encoding="utf-8")
        )["states"]
        moving = {k: s for k, s in states.items() if s.get("transitions")}
        assert len(moving) == self._STATES_TO_END
        for name, state in moving.items():
            text = state["conversation"]["response_instructions"]
            assert "story_intent is discuss" in text, name
            assert "continue_story" in text and "not set yet" in text, name
            assert "latest message" not in text, name

    def test_the_prompt_of_each_turn_carries_the_verdict_and_the_instruction(self):
        llm = ScriptedLLM(
            [_verdict("continue_story"), _verdict("discuss")],
            extraction_data=self._DATA,
            default_response="The story goes on.",
        )
        api = _api("basic/story_time/fsm.json", llm)
        ScriptedUser(["Begin", "Why is he so hungry?"]).run(api)
        greeting, entered, stayed = (
            r.system_prompt for r in llm.calls("generate_response")
        )
        # the greeting runs before any verdict: the key is not set yet
        assert '"story_intent":' not in greeting
        # the entered state narrates its scene: the verdict is continue_story
        assert state_in_prompt(entered) == "first_pig_house"
        assert '"story_intent": "continue_story"' in entered
        assert "Describe how the first little pig decided" in entered
        assert "If story_intent is discuss" in entered
        # a question stays and the reply is told to answer it
        assert state_in_prompt(stayed) == "first_pig_house"
        assert '"story_intent": "discuss"' in stayed
        assert "answer the user's question or comment briefly in character" in stayed

    _VIEWS: ClassVar[dict[str, str]] = {
        "user_opinion_straw": "opinion",
        "user_opinion_sticks": "opinion",
        "user_prediction": "prediction",
        "user_suggestion": "suggestion",
        "user_feedback": "feedback",
    }

    def test_a_field_extraction_fills_from_a_view_stated_beside_a_question(self):
        """Plan fbd481b2 step 8.1 (pass 3, concern 6; step 7.1 had told each field to stay unset
        on ANY question). A message that asks something and also states the view ("Wasn't sticks
        just as bad? Please continue") left the key empty, because the state is left at once.
        Each of the five fields now fills from the view the user states even when the same
        message also asks something, and stays unset only when the message states none."""
        states = json.loads(
            (_EXAMPLES / "basic/story_time/fsm.json").read_text(encoding="utf-8")
        )["states"]
        fields = {
            f["field_name"]: f["extraction_instructions"]
            for state in states.values()
            for f in raw_conversation(state).get("field_extractions", [])
        }
        assert sorted(fields) == sorted(self._DATA)
        assert sorted(fields) == sorted(self._VIEWS)
        for name, text in fields.items():
            noun = self._VIEWS[name]
            assert f"Fill it from the {noun} the user states themselves" in text, name
            assert "even when the same message also asks something" in text, name
            assert f"leave it unset only when the message states no {noun}" in text, (
                name
            )
            assert "If the message asks a question, leave it unset" not in text, name

    def test_the_extraction_prompt_of_a_scene_carries_the_view_sentence(self):
        llm = ScriptedLLM(
            [_verdict("continue_story")],
            extraction_data={},
            default_response="The story goes on.",
        )
        api = _api("basic/story_time/fsm.json", llm)
        ScriptedUser(["Begin"]).run(api)
        prompts = [r.system_prompt for r in llm.calls("extract_field")]
        assert prompts, "the entered scene extracts its field"
        assert any(
            "even when the same message also asks something" in p for p in prompts
        )

    def test_the_turn_cap_stops_a_user_that_never_runs_out(self):
        llm = ScriptedLLM(
            [_verdict("continue_story")] * 3, default_response="The story goes on."
        )
        api = _api("basic/story_time/fsm.json", llm)
        run = ScriptedUser(["Tell me"], fallback="more", max_turns=3).run(api)
        assert len(run.messages) == 3
        assert run.ended is False
        assert_state(run, run.final_state)


class TestClassifiedRouting:
    """`classification/classified_transitions`: a tie goes to the classifier."""

    def _llm(self) -> ScriptedLLM:
        verdict = {"reasoning": "an invoice", "intent": "billing", "confidence": 0.9}
        return ScriptedLLM(
            [final_reply(json.dumps(verdict))],
            extraction_data={"billing_issue_type": "refund"},
            default_response="Understood.",
        )

    def test_the_scripted_verdict_picks_the_branch(self):
        llm = self._llm()
        api = _api("classification/classified_transitions/fsm.json", llm)
        run = ScriptedUser(["I was charged twice", "a refund please"]).run(api)
        assert_path(run, ["welcome", "billing", "resolved"])
        assert_context(run, billing_issue_type="refund")
        llm.assert_exhausted()

    def test_a_path_recorder_sees_the_same_route(self):
        llm = self._llm()
        recorder = PathRecorder()
        api = _api(
            "classification/classified_transitions/fsm.json",
            llm,
            event_log=recorder.event_log,
        )
        run = ScriptedUser(["I was charged twice", "a refund please"]).run(api)
        assert_path(
            recorder.path(run.conversation_id), ["welcome", "billing", "resolved"]
        )
        assert_path(run, recorder.path(run.conversation_id))

    def test_an_unused_verdict_fails_the_exhaustion_check(self):
        llm = self._llm()
        api = _api("classification/classified_transitions/fsm.json", llm)
        # a user who says nothing never reaches the tie, so the scripted
        # verdict stays in the queue and the exhaustion check says so
        ScriptedUser([]).run(api)
        with pytest.raises(AssertionError):
            llm.assert_exhausted()


class TestCompletionResult:
    """`assert_result` reads a completion result: no example FSM has one, so the
    scripted `complete` reply is checked directly."""

    def test_a_scripted_reply_has_the_expected_kind(self):
        from fsm_llm.llm import CompletionRequest

        llm = ScriptedLLM([tool_call_reply(("lookup", {"q": "rome"})), "It is sunny."])
        request = CompletionRequest(
            messages=[{"role": "user", "content": "weather?"}], call_type="completion"
        )
        assert_result(llm.complete(request), kind="calls")
        assert_result(llm.complete(request), kind="final")
        llm.assert_exhausted()

    def test_a_typo_in_the_expected_kind_raises_value_error(self):
        with pytest.raises(ValueError, match="final"):
            assert_result({"kind": "final"}, kind="finale")
