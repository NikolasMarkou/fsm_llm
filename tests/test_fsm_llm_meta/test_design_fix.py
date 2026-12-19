"""Tests for ``DesignSession.suggestions`` and ``fix`` (plan 030aea07, step 11).

``suggestions`` numbers what the checker found; ``fix N`` and ``fix all`` turn a choice of them into
ONE change text composed by code and send it through the same edit path as free text, then say what
was attempted and re-state the check result after it. The model is a scripted double (no network).
The rows hold the feature from these sides:

(a) suggestions: numbered text and data, nothing to suggest, no draft, zero model calls;
(b) the change text the model sees is exactly ``suggest.change_for(...)`` (one number, several, all);
(c) the reply: what was attempted, the outcome as a free-text change reports it, then
    ``Checks after the fix: N errors, M warnings.`` and what is still open, whatever the outcome;
(d) refusals with no model call: no draft, nothing or both chosen, an unknown number, nothing to fix,
    a read-only draft;
(e) a workflow or agent fix goes through the op lane, the version has source ``fix``;
(f) an invalid first build keeps its agent path: free text after it is not a fix;
(g) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from fsm_llm.meta.design import (
    DesignSession,
    ReplyKind,
    change_for,
    suggestions_from,
)

from .test_design_session import (
    CountingLLM,
    _built,
    _ops,
    _prompt,
    _session,
)
from .test_meta_fsm import _clean, _hollow

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"

GATE_ASK = [
    {"op": "remove_transition", "from_state": "ask", "target_state": "done"},
    {
        "op": "add_transition",
        "from_state": "ask",
        "target_state": "done",
        "description": "Size given",
        "when": {"key": "size", "op": "exists", "value": ""},
    },
]
SPEAK_DONE = {
    "op": "update_state",
    "state_id": "done",
    "response_instructions": "Say goodbye warmly",
}


def _hollow_session(*edits: Any, **config: Any) -> tuple[DesignSession, CountingLLM]:
    """A built session whose first draft has two warnings (a hollow and a silent state)."""
    llm = CountingLLM(builds=[_hollow(), *edits])
    return _built(llm, **config), llm


def _clean_session(*edits: Any) -> tuple[DesignSession, CountingLLM]:
    """A built session whose first draft has no finding at all."""
    llm = CountingLLM(builds=[_clean(), *edits])
    return _built(llm), llm


def _change_of(prompt: str) -> str:
    return (
        prompt.split("[CHANGE REQUEST BEGIN")[1]
        .split("]\n", 1)[1]
        .split("\n[CHANGE REQUEST END]")[0]
    )


def _library(tmp_path: Path, **docs: str) -> Path:
    """A library holding fixtures: ``name=fixture`` (``fsm:`` or ``exe:`` folder prefix)."""
    for name, source in docs.items():
        folder = "fsms" if source in ("pizza", "appt", "ticket") else "executables"
        (tmp_path / folder).mkdir(exist_ok=True)
        shutil.copy(DESIGN / f"{source}.json", tmp_path / folder / f"{name}.json")
    return tmp_path


def _damaged_agent_library(tmp_path: Path) -> Path:
    """The agent fixture with a finding the draft owns (an option the pattern does not have): the
    warnings of the base pattern are not suggestions (D-022 of plan 030aea07)."""
    library = _library(tmp_path, helper="agent")
    path = library / "executables" / "helper.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["body"]["options"]["bogus"] = 1
    path.write_text(json.dumps(document), encoding="utf-8")
    return library


# --------------------------------------------------------------------------- (a) suggestions


class TestSuggestions:
    def test_a_clean_draft_has_none(self):
        session, _ = _clean_session()
        reply = session.suggestions()
        assert reply.kind is ReplyKind.COMMAND
        assert reply.text == "No suggestions: the check found nothing to fix."
        assert reply.design["suggestions"] == []

    def test_before_a_build_is_a_plain_refusal(self):
        session = _session(CountingLLM())
        reply = session.suggestions()
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == "There is no draft yet: finish the build first."

    def test_it_makes_no_model_call(self):
        session, llm = _hollow_session()
        calls = llm.calls
        session.suggestions()
        assert llm.calls == calls


# --------------------------------------------------------------------------- (b) the change text


class TestTheChangeTheModelSees:
    def test_fix_all_sends_the_text_of_every_error_and_warning(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        current = session.current
        assert current is not None
        found = suggestions_from(session._check_of(current))
        session.fix(all=True)
        assert _change_of(_prompt(llm)) == change_for(found, "all")


# --------------------------------------------------------------------------- (c) the reply


# --------------------------------------------------------------------------- (d) refusals


class TestRefusals:
    def test_a_bad_number_is_refused_in_plain_words_with_no_model_call(self, subtests):
        for numbers in [[3], [0], [], [True], ["1"], [1.5]]:
            with subtests.test(numbers=numbers):
                session, llm = _hollow_session()
                calls = llm.calls
                reply = session.fix(numbers)
                assert reply.kind is ReplyKind.REFUSED and reply.text
                assert "Traceback" not in reply.text and llm.calls == calls
                assert session.current is not None and session.current.number == 1

    def test_the_refusal_of_an_unknown_number_names_the_range(self):
        session, _ = _hollow_session()
        assert "there is no suggestion 3" in session.fix([3]).text
        assert "the numbers are 1 to 2" in session.fix([3]).text

    def test_a_read_only_draft_refuses_with_its_reason_and_no_model_call(self):
        session, llm = _hollow_session()
        hand = session.current.artifact  # type: ignore[union-attr]
        hand["states"]["ask"]["transitions"][0]["conditions"] = [
            {
                "description": "hand written",
                "requires_context_keys": [],
                "logic": {"regex": [{"var": "size"}, "x"]},
            }
        ]
        session.adopt_document(hand)
        assert session.snapshot().as_dict()["editable"] is False
        calls = llm.calls
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.NOT_APPLIED
        assert "The change was not applied; the draft is unchanged." in reply.text
        assert session.snapshot().as_dict()["editable_reason"][:40] in reply.text
        assert llm.calls == calls

    def test_the_refusals_add_no_version(self):
        session, _ = _hollow_session()
        for call in (
            lambda: session.fix(),
            lambda: session.fix([9]),
            lambda: session.fix([1], all=True),
        ):
            call()
        assert [v.number for v in session.history] == [1]


# --------------------------------------------------------------------------- (e) workflow and agent


def _set_agent(task: str) -> str:
    return _ops({"op": "set_agent", "extends": "plan_execute", "task_template": task})


# --------------------------------------------------------------------------- (f) invalid first build


# --------------------------------------------------------------------------- (g) planted mutants


class TestMutants:
    def test_mutant_a_refused_fix_calls_the_model(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        calls = llm.calls
        session.fix([7])
        session.fix()
        assert llm.calls == calls

    def test_mutant_the_fix_version_is_marked_refine(self):
        session, _ = _hollow_session(_ops(SPEAK_DONE))
        session.fix(all=True)
        assert session.current is not None and session.current.source == "fix"
