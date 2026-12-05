"""The Pass 2 guidelines of a closing (terminal) state (plan 276ef57a, step 23, D-050).

A state with no transitions ends the conversation. Its reply is written from the
guidelines list, whose follow-up line ("Ask follow-up questions if more
information is needed") made a 9b close an appointment with a question in 10 of
10 runs. The closing line replaces that one line, for a terminal state of a
conversational prompt only. Everything else stays byte equal to the parent:

- ``tests/fixtures/closing_prompt_golden.json`` holds, per FSM file of the
  repository and per prompt mode, the sha256 of every state's prompt as the PARENT
  wrote it (the fixture was written on a ``git archive`` of the parent commit);
  the tree's prompt of a terminal state is compared after the closing line is
  put back as the old line, so the one difference allowed is that line.
- the engine rows read the state the reply is written for, after the transition.

Regenerate only on a tree whose prompts are the parent's:
``python -m tests.test_fsm_llm.test_closing_reply_prompt --write``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.context.layout import ResponseGenerationPromptBuilder
from fsm_llm.core.definitions import FSMContext, FSMDefinition, FSMInstance, State
from fsm_llm.testing import MockLLM2Interface
from tests.test_fsm_llm.kind_corpus import EXAMPLES_AFTER_THE_PARENT

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "closing_prompt_golden.json"

OLD_LINE = "- Ask follow-up questions if more information is needed."
CLOSING_LINE = (
    "- This is the last reply: the conversation ends after it and the user "
    "cannot answer. Confirm what was done and say goodbye. Do not ask a "
    "question and do not offer more help, unless the <response_instructions> "
    "tell you to."
)
# (user_message, plain_text_response): the conversational prompt of a message, the
# greeting ("") and the no-message step (None), each as JSON envelope and as plain text.
MODES = [
    ("hello", False),
    ("hello", True),
    ("", False),
    ("", True),
    (None, False),
    (None, True),
]


def _mode_key(user_message: str | None, plain: bool) -> str:
    shown = "none" if user_message is None else repr(user_message)
    return f"{shown}/{'plain' if plain else 'json'}"


def _fsm_files() -> list[Path]:
    found = []
    for root in ("examples", "src", "tests/fixtures"):
        for path in sorted((REPO / root).rglob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if isinstance(data, dict) and "initial_state" in data and "states" in data:
                try:
                    FSMDefinition.model_validate(data)
                except ValueError:
                    continue  # a fixture that is meant not to load
                if path.relative_to(REPO).as_posix() in EXAMPLES_AFTER_THE_PARENT:
                    continue  # no parent bytes to compare with (see kind_corpus)
                found.append(path)
    return found


def _build(
    definition: FSMDefinition,
    state: State,
    user_message: str | None,
    plain: bool,
    transition_occurred: bool,
) -> str:
    instance = FSMInstance(
        fsm_id="golden",
        current_state=state.id,
        context=FSMContext(data={"topic": "tea", "count": 3}),
    )
    return ResponseGenerationPromptBuilder().build_response_prompt(
        instance,
        state,
        definition,
        extracted_data={"topic": "tea"},
        transition_occurred=transition_occurred,
        previous_state="before" if transition_occurred else None,
        user_message=user_message,
        plain_text_response=plain,
    )


def _digests(path: Path) -> dict[str, str]:
    """The digest per mode of every prompt of one FSM file, closing line put back."""
    definition = FSMDefinition.model_validate_json(path.read_text(encoding="utf-8"))
    out = {}
    for user_message, plain in MODES:
        sha = hashlib.sha256()
        for state_id in sorted(definition.states):
            state = definition.states[state_id]
            for occurred in (False, True):
                prompt = _build(definition, state, user_message, plain, occurred)
                sha.update(prompt.replace(CLOSING_LINE, OLD_LINE).encode("utf-8"))
        out[_mode_key(user_message, plain)] = sha.hexdigest()
    return out


def _golden() -> dict[str, dict[str, str]]:
    return {p.relative_to(REPO).as_posix(): _digests(p) for p in _fsm_files()}


def _definition(*, closing_instructions: str = "Say goodbye.") -> FSMDefinition:
    return FSMDefinition.model_validate(
        {
            "name": "Closing",
            "description": "d",
            "initial_state": "ask",
            "persona": "A clerk",
            "states": {
                "ask": {
                    "id": "ask",
                    "description": "asking",
                    "purpose": "ask the name",
                    "response_instructions": "Ask the name.",
                    "required_context_keys": ["name"],
                    "transitions": [
                        {
                            "target_state": "done",
                            "description": "name known",
                            "priority": 100,
                            "conditions": [
                                {
                                    "description": "has name",
                                    "requires_context_keys": ["name"],
                                    "logic": {"has_context": "name"},
                                }
                            ],
                        }
                    ],
                },
                "done": {
                    "id": "done",
                    "description": "closing",
                    "purpose": "close",
                    "response_instructions": closing_instructions,
                },
            },
        }
    )


class TestPromptBytesAgainstTheParent:
    """The golden fixture holds the parent's bytes; the tree differs on one line only."""

    def test_the_fixture_covers_every_fsm_file(self):
        golden = json.loads(FIXTURE.read_text(encoding="utf-8"))
        assert sorted(golden) == [p.relative_to(REPO).as_posix() for p in _fsm_files()]
        assert len(golden) >= 50

    @pytest.mark.parametrize("path", _fsm_files(), ids=lambda p: p.name)
    def test_every_prompt_equals_the_parent_but_the_closing_line(self, path):
        golden = json.loads(FIXTURE.read_text(encoding="utf-8"))
        assert _digests(path) == golden[path.relative_to(REPO).as_posix()]


class TestClosingLine:
    @pytest.mark.parametrize("plain", [False, True], ids=["json", "plain"])
    @pytest.mark.parametrize("message", ["hello", ""], ids=["message", "greeting"])
    def test_a_terminal_state_gets_the_closing_line_instead(self, message, plain):
        definition = _definition()
        state = definition.states["done"]

        prompt = _build(definition, state, message, plain, True)

        assert CLOSING_LINE in prompt
        assert "Ask follow-up questions" not in prompt
        # Only that line moved: the lines around it are the parent's.
        with_edge = state.model_copy(
            update={"transitions": definition.states["ask"].transitions}
        )
        assert prompt.replace(CLOSING_LINE, OLD_LINE) == _build(
            definition, with_edge, message, plain, True
        )

    @pytest.mark.parametrize("plain", [False, True], ids=["json", "plain"])
    @pytest.mark.parametrize("message", ["hello", ""], ids=["message", "greeting"])
    def test_a_state_with_transitions_keeps_the_old_line(self, message, plain):
        definition = _definition()
        prompt = _build(definition, definition.states["ask"], message, plain, False)

        assert OLD_LINE in prompt
        assert "the conversation ends after it" not in prompt

    @pytest.mark.parametrize("plain", [False, True], ids=["json", "plain"])
    def test_a_step_without_a_message_has_neither_line(self, plain):
        definition = _definition()
        for state_id in ("ask", "done"):
            prompt = _build(definition, definition.states[state_id], None, plain, True)
            assert "follow-up" not in prompt
            assert "the conversation ends after it" not in prompt

    def test_the_guidelines_of_a_terminal_state_read_in_full(self):
        definition = _definition()
        prompt = _build(definition, definition.states["done"], "hello", False, True)

        block = prompt.split("<guidelines>\n", 1)[1].split("\n</guidelines>", 1)[0]
        assert block == (
            "Response Generation Guidelines:\n"
            "- Acknowledge new information the user has provided when it's "
            "significant.\n"
            "- Guide the conversation toward the current state's purpose when "
            "appropriate.\n" + CLOSING_LINE + "\n"
            "- Maintain consistent persona based on the <persona>.\n"
            "- Don't mention technical system details or internal states to users."
        )

    def test_the_line_yields_to_the_response_instructions(self):
        # Three shipped closing states tell the model to ask; the line says so.
        definition = _definition(closing_instructions="Ask if they need more help.")
        prompt = _build(definition, definition.states["done"], "hello", False, True)

        assert "unless the <response_instructions> tell you to" in prompt
        assert "<response_instructions>\nAsk if they need more help." in prompt


def _pass2_prompts(llm: MockLLM2Interface) -> list[str]:
    return [r.system_prompt for n, r in llm.call_history if n == "generate_response"]


class TestEngineReadsTheStateTheReplyIsWrittenFor:
    """Pass 2 is written from the post-transition state: the turn that enters the
    closing state gets the closing line, the turn before it does not."""

    def _run(self, definition: FSMDefinition) -> list[str]:
        llm = MockLLM2Interface()
        api = API.from_definition(definition, llm_interface=llm)
        conversation_id, _ = api.start_conversation()
        api.converse("hello there", conversation_id)
        llm.extraction_data = {"name": "Maria"}
        api.converse("My name is Maria", conversation_id)
        return _pass2_prompts(llm)

    def test_the_greeting_and_the_turn_before_the_transition_ask(self):
        prompts = self._run(_definition())

        assert len(prompts) >= 3
        assert OLD_LINE in prompts[0]
        assert CLOSING_LINE not in prompts[0]
        assert OLD_LINE in prompts[1]
        assert CLOSING_LINE not in prompts[1]

    def test_the_turn_that_enters_the_closing_state_closes(self):
        prompts = self._run(_definition())

        assert CLOSING_LINE in prompts[-1]
        assert OLD_LINE not in prompts[-1]
        assert "<current_state>done</current_state>" in prompts[-1]

    def test_a_terminal_initial_state_greets_with_the_closing_line(self):
        data: dict[str, Any] = {
            "name": "One",
            "description": "d",
            "initial_state": "only",
            "states": {
                "only": {
                    "id": "only",
                    "description": "x",
                    "purpose": "say hi",
                    "response_instructions": "Say hello.",
                }
            },
        }
        llm = MockLLM2Interface()
        api = API.from_definition(data, llm_interface=llm)
        api.start_conversation()

        prompts = _pass2_prompts(llm)
        assert len(prompts) == 1
        assert CLOSING_LINE in prompts[0]


def _terminal_child(instructions: str = "Say hello.") -> dict[str, Any]:
    return {
        "name": "Child",
        "description": "d",
        "initial_state": "only",
        "states": {
            "only": {
                "id": "only",
                "description": "x",
                "purpose": "say hi",
                "response_instructions": instructions,
            }
        },
    }


class TestAPushedFrameIsNotTheLastReply:
    """Step 20.1 (D-075, review of iteration 2): the closing line says the conversation ends and
    the user cannot answer. That is true of the ROOT frame only; after the pop of a pushed child
    (``push_fsm``, a ``call`` target, a ``synthesize`` run) the parent goes on, so the child's
    terminal reply keeps the old follow-up line, byte equal to the parent of this change."""

    def _root(self) -> tuple[API, MockLLM2Interface, str]:
        llm = MockLLM2Interface()
        api = API.from_definition(_definition(), llm_interface=llm)
        conversation_id, _ = api.start_conversation()
        return api, llm, conversation_id

    def test_the_greeting_of_a_pushed_terminal_child_keeps_the_old_line(self):
        api, llm, conversation_id = self._root()
        before = len(_pass2_prompts(llm))
        api.push_fsm(conversation_id, _terminal_child())

        prompt = _pass2_prompts(llm)[before]
        assert OLD_LINE in prompt and CLOSING_LINE not in prompt

    def test_the_turn_that_reaches_a_child_terminal_state_keeps_the_old_line(self):
        api, llm, conversation_id = self._root()
        child = _definition()
        api.push_fsm(conversation_id, child)
        llm.extraction_data = {"name": "Maria"}
        api.converse("My name is Maria", conversation_id)  # the child reaches `done`

        prompt = _pass2_prompts(llm)[-1]
        assert "<current_state>done</current_state>" in prompt
        assert OLD_LINE in prompt and CLOSING_LINE not in prompt

    def test_the_parent_closes_again_after_the_pop(self):
        api, llm, conversation_id = self._root()
        api.push_fsm(conversation_id, _terminal_child())
        api.pop_fsm(conversation_id)
        llm.extraction_data = {"name": "Maria"}
        api.converse("My name is Maria", conversation_id)

        prompt = _pass2_prompts(llm)[-1]
        assert "<current_state>done</current_state>" in prompt
        assert CLOSING_LINE in prompt and OLD_LINE not in prompt

    def test_a_forked_conversation_marks_its_pushed_frames_too(self, tmp_path):
        from fsm_llm.runtime import EventLog

        llm = MockLLM2Interface()
        api = API.from_definition(
            _definition(), llm_interface=llm, event_log=EventLog(tmp_path)
        )
        conversation_id, _ = api.start_conversation()
        api.converse("hello", conversation_id)
        api.push_fsm(conversation_id, _definition())
        api.converse("hello again", conversation_id)
        forked, _ = api.fork(conversation_id, at_turn=2)
        top = api.conversation_stacks[forked][-1].conversation_id
        assert api.fsm_manager.instances[top].context.metadata.get("nested_frame")
        root = api.conversation_stacks[forked][0].conversation_id
        assert "nested_frame" not in api.fsm_manager.instances[root].context.metadata


if __name__ == "__main__":
    if "--write" not in sys.argv:
        raise SystemExit(__doc__)
    golden = _golden()
    FIXTURE.write_text(
        json.dumps(golden, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {len(golden)} files to {FIXTURE}")
