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
(e) a workflow or agent fix goes through ``refine``, the version has source ``fix``;
(f) an invalid first build keeps its agent path: free text after it is not a fix;
(g) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.meta_design import (
    DesignSession,
    ReplyKind,
    change_for,
    suggestions_from,
)
from fsm_llm.agents.meta_design import session_fix as fix_module
from fsm_llm.agents.meta_design.session_surface import count

from .conftest import ScriptedMetaLLM, agent_reply
from .test_design_session import (
    REQUEST,
    CountingLLM,
    _built,
    _ops,
    _prompt,
    _session,
    say,
)
from .test_meta_fsm import _bad, _clean, _hollow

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
    llm = CountingLLM(intents=["fsm"], builds=[_hollow(), *edits])
    return _built(llm, **config), llm


def _clean_session(*edits: Any) -> tuple[DesignSession, CountingLLM]:
    """A built session whose first draft has no finding at all."""
    llm = CountingLLM(intents=["fsm"], builds=[_clean(), *edits])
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
    def test_the_findings_are_listed_numbered_as_text_and_as_data(self):
        session, _ = _hollow_session()
        reply = session.suggestions()
        assert reply.kind is ReplyKind.COMMAND
        assert reply.text.startswith("2 suggestions:\n1. [warning] ")
        assert "\n2. [warning] State 'done' says nothing (done)" in reply.text
        assert reply.text.endswith("/fix N or /fix all applies them.")
        rows = reply.design["suggestions"]
        assert [r["number"] for r in rows] == [1, 2]
        assert [r["code"] for r in rows] == ["hollow-state", "silent-state"]

    def test_a_clean_draft_has_none(self):
        session, _ = _clean_session()
        reply = session.suggestions()
        assert reply.kind is ReplyKind.COMMAND
        assert reply.text == "No suggestions: the check found nothing to fix."
        assert reply.design["suggestions"] == []

    def test_one_suggestion_reads_singular(self):
        assert count(1, "suggestion") == "1 suggestion"
        assert count(0, "error") == "0 errors"

    def test_before_a_build_is_a_plain_refusal(self):
        session = _session(CountingLLM(intents=["fsm"]))
        reply = session.suggestions()
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == "There is no draft yet: finish the build first."

    def test_it_makes_no_model_call(self):
        session, llm = _hollow_session()
        calls = llm.calls
        session.suggestions()
        assert llm.calls == calls

    def test_it_agrees_with_the_design_object_of_every_reply(self):
        session, _ = _hollow_session()
        assert (
            session.suggestions().design["suggestions"]
            == (session.snapshot().as_dict()["suggestions"])
        )


# --------------------------------------------------------------------------- (b) the change text


class TestTheChangeTheModelSees:
    def test_fix_one_sends_exactly_the_change_text_of_that_suggestion(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        current = session.current
        assert current is not None
        found = suggestions_from(session._check_of(current))
        session.fix([2])
        sent = _change_of(_prompt(llm))
        assert sent == change_for(found, [2])
        assert sent.startswith(
            "Fix this problem in the draft and change nothing else: "
        )
        assert (
            "State 'done' says nothing" not in sent
        )  # the title is ours, the change is code's

    def test_fix_several_numbers_sends_one_text_naming_each(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        current = session.current
        assert current is not None
        found = suggestions_from(session._check_of(current))
        session.fix([2, 1])
        sent = _change_of(_prompt(llm))
        assert sent == change_for(found, [1, 2])
        assert sent.startswith(
            "Fix these problems in the draft and change nothing else: "
        )
        assert "(1) " in sent and "(2) " in sent

    def test_fix_all_sends_the_text_of_every_error_and_warning(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        current = session.current
        assert current is not None
        found = suggestions_from(session._check_of(current))
        session.fix(all=True)
        assert _change_of(_prompt(llm)) == change_for(found, "all")

    def test_it_is_one_model_call_not_one_per_finding(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        before = len(llm.build_requests())
        session.fix(all=True)
        assert len(llm.build_requests()) == before + 1

    def test_the_change_carries_no_fence_or_control_character(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        session.fix(all=True)
        sent = _change_of(_prompt(llm))
        assert "\n" not in sent and not any(c in sent for c in "[]<>`")
        assert all(ord(c) >= 32 for c in sent)

    def test_the_version_it_adds_has_source_fix_and_the_change_as_its_change(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        session.fix(all=True)
        assert session.current is not None and session.current.number == 2
        assert session.current.source == "fix"
        assert session.current.change == _change_of(_prompt(llm))

    def test_a_fix_is_carried_as_codes_line_never_as_the_finding_text(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE), _ops(say("again")))
        session.fix(all=True)
        current = session.current
        assert current is not None
        assert current.requirements[-1] == fix_module.FIX_CARRY
        assert "says nothing there" not in " ".join(current.requirements)
        assert (
            "says nothing there" in current.change
        )  # the version still shows what was asked
        session.send("another change")
        requirement = _prompt(llm).split("<requirement>")[1].split("</requirement>")[0]
        assert fix_module.FIX_CARRY in requirement
        assert "says nothing" not in requirement and "moves on" not in requirement

    def test_a_users_own_change_is_still_carried_in_their_words(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE), _ops(say("again")))
        session.send("make the end speak")
        session.send("another change")
        requirement = _prompt(llm).split("<requirement>")[1].split("</requirement>")[0]
        assert "make the end speak" in requirement

    def test_a_free_text_change_still_has_source_refine(self):
        session, _ = _hollow_session(_ops(SPEAK_DONE))
        session.send("make the end speak")
        assert session.current is not None and session.current.source == "refine"


# --------------------------------------------------------------------------- (c) the reply


class TestTheReply:
    def test_it_says_what_was_attempted_then_the_outcome_then_the_check(self):
        session, _ = _hollow_session(_ops(SPEAK_DONE))
        reply = session.fix([2])
        assert reply.kind is ReplyKind.EDIT and reply.version == 2
        lines = reply.text.split("\n")
        assert lines[0] == "Fixing 1 suggestion: (2) State 'done' says nothing."
        assert lines[1].startswith("Version 2 is the draft now.")
        assert "Checks after the fix: 0 errors, 1 warning." in reply.text
        assert reply.text.splitlines()[-1].startswith(
            "Still open: (1) State 'ask' asks for data"
        )

    def test_the_check_after_is_the_check_of_the_new_version(self):
        session, _ = _hollow_session(_ops(*GATE_ASK, SPEAK_DONE))
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.EDIT
        assert "Checks after the fix: 0 errors, 0 warnings." in reply.text
        assert "Still open" not in reply.text
        assert reply.design["suggestions"] == []
        assert reply.design["check"]["warnings"] == []

    def test_a_fix_that_changes_nothing_still_restates_the_check(self):
        session, _ = _hollow_session(_ops())
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.NO_CHANGE
        assert "No change: that gives the draft it already is." in reply.text
        assert "Checks after the fix: 0 errors, 2 warnings." in reply.text
        assert "Still open: (1)" in reply.text and "(2)" in reply.text
        assert reply.version == 1

    def test_a_fix_the_model_cannot_apply_says_so_and_the_draft_stands(self):
        bad_op = {"op": "remove_state", "state_id": "nowhere"}
        session, _ = _hollow_session(_ops(bad_op))
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.NOT_APPLIED
        assert "The change was not applied; the draft is unchanged." in reply.text
        assert "Checks after the fix: 0 errors, 2 warnings." in reply.text
        assert reply.version == 1 and session.current is not None
        assert session.current.number == 1

    def test_an_outage_is_told_and_the_draft_is_checked_again_all_the_same(self):
        from fsm_llm.core.definitions import LLMResponseError

        session, _ = _hollow_session(LLMResponseError("down"))
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.NOT_APPLIED
        assert "The model could not be reached; the draft is unchanged." in reply.text
        assert "Checks after the fix: 0 errors, 2 warnings." in reply.text

    def test_a_long_list_of_open_suggestions_is_cut_at_three(self, monkeypatch):
        session, _ = _hollow_session(_ops())
        found = suggestions_from(session._check_of(session.current))  # type: ignore[arg-type]
        monkeypatch.setattr(fix_module, "suggestions_from", lambda check: found * 3)
        reply = session.fix(all=True)
        line = reply.text.splitlines()[-1]
        assert line.startswith("Still open: (1) ") and line.endswith("and 3 more.")
        assert line.count("; ") == 2

    def test_the_head_names_the_chosen_titles_defanged_and_capped(self):
        session, _ = _hollow_session(_ops(SPEAK_DONE))
        reply = session.fix(all=True)
        head = reply.text.split("\n")[0]
        assert head.startswith("Fixing 2 suggestions: (1) ")
        assert len(head) <= 400 and not any(c in head for c in "[]<>`")


# --------------------------------------------------------------------------- (d) refusals


class TestRefusals:
    def test_no_draft_yet(self):
        llm = CountingLLM(intents=["fsm"])
        session = _session(llm)
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.REFUSED
        assert reply.text == "There is no draft yet: finish the build first."
        assert llm.calls == 0

    @pytest.mark.parametrize(
        ("kwargs", "text"),
        [
            ({}, "Say which suggestions to fix: /fix N, or /fix all."),
            (
                {"numbers": [1], "all": True},
                "Give suggestion numbers or all, not both.",
            ),
        ],
    )
    def test_nothing_chosen_or_both_chosen(self, kwargs, text):
        session, llm = _hollow_session()
        calls = llm.calls
        reply = session.fix(**kwargs)
        assert reply.kind is ReplyKind.REFUSED and reply.text == text
        assert llm.calls == calls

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

    def test_a_clean_draft_has_nothing_to_fix(self):
        session, llm = _clean_session()
        calls = llm.calls
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.REFUSED
        assert "there is nothing to fix" in reply.text
        assert llm.calls == calls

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


class TestFixThroughRefine:
    def test_a_loaded_agent_fix_is_one_refine_with_the_change_text(self, tmp_path):
        library = _damaged_agent_library(tmp_path)
        llm = CountingLLM(builds=[agent_reply(extends="plan_execute")])
        session = DesignSession(
            llm, config=MetaBuilderConfig(model="m"), library_dir=library
        )
        session.load("helper", "agent")
        current = session.current
        assert current is not None
        found = suggestions_from(session._check_of(current))
        assert found, "the fixture agent has warnings"
        reply = session.fix(all=True)
        requests = llm.build_requests()
        assert len(requests) == 1
        prompt = requests[0].messages[0]["content"]
        assert _change_of(prompt) == change_for(found, "all")
        assert "[CURRENT AGENT BEGIN" in prompt
        assert "Checks after the fix:" in reply.text
        assert reply.kind is ReplyKind.EDIT and reply.version == 2
        assert session.current is not None and session.current.source == "fix"

    def test_the_agent_fix_that_the_builder_judges_valid_is_a_version(self, tmp_path):
        library = _damaged_agent_library(tmp_path)
        changed = agent_reply(
            extends="plan_execute", task="Plan this carefully: {{request}}"
        )
        llm = CountingLLM(builds=[changed])
        session = DesignSession(
            llm, config=MetaBuilderConfig(model="m"), library_dir=library
        )
        session.load("helper", "agent")
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.EDIT and reply.version == 2
        assert session.current is not None and session.current.source == "fix"
        task = session.current.artifact["contract"]["input_templates"]["task"]
        assert task.startswith("Plan this carefully")


# --------------------------------------------------------------------------- (f) invalid first build


class TestAnInvalidFirstBuild:
    def test_fix_it_as_free_text_goes_to_the_agent_not_to_fix(self):
        llm = CountingLLM(intents=["fsm"], builds=[_bad(), _clean()])
        session = _session(llm)
        session.start(REQUEST)
        first = session.send("build it")
        assert first.kind is ReplyKind.COLLECT and first.version is None
        assert "Target state 'gone1' not found" in first.text
        said = session.send("fix it")
        assert said.kind is ReplyKind.COLLECT and session.current is None
        built = session.send("build it")
        assert built.kind is ReplyKind.BUILD and built.version == 1
        assert session.current is not None and session.current.source == "build"

    def test_fix_the_command_has_no_draft_to_work_on_then(self):
        llm = CountingLLM(intents=["fsm"], builds=[_bad()])
        session = _session(llm)
        session.start(REQUEST)
        session.send("build it")
        calls = llm.calls
        reply = session.fix(all=True)
        assert reply.kind is ReplyKind.REFUSED and llm.calls == calls

    def test_a_scripted_model_is_asked_for_the_build_only_through_the_agent(self):
        llm = ScriptedMetaLLM(intents=["fsm"], builds=[_bad(), _clean()])
        session = _session(llm)
        session.start(REQUEST)
        session.send("build it")
        session.send("fix it")
        session.send("build it")
        assert len(llm.build_requests()) == 2


# --------------------------------------------------------------------------- (g) planted mutants


class TestMutants:
    def test_mutant_fix_sends_the_titles_not_the_change_text(self, monkeypatch):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        current = session.current
        assert current is not None
        found = suggestions_from(session._check_of(current))
        monkeypatch.setattr(
            fix_module, "change_for", lambda s, w: " ".join(x.title for x in s)
        )
        session.fix(all=True)
        assert _change_of(_prompt(llm)) != change_for(found, "all")

    def test_mutant_fix_all_makes_one_call_per_suggestion(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE), _ops(SPEAK_DONE))
        before = len(llm.build_requests())
        session.fix(all=True)
        assert len(llm.build_requests()) - before == 1

    def test_mutant_the_check_after_is_the_check_before(self):
        session, _ = _hollow_session(_ops(*GATE_ASK, SPEAK_DONE))
        reply = session.fix(all=True)
        assert "0 errors, 2 warnings" not in reply.text

    def test_mutant_a_not_applied_fix_hides_the_check(self):
        session, _ = _hollow_session(_ops({"op": "remove_state", "state_id": "no"}))
        reply = session.fix(all=True)
        assert "Checks after the fix:" in reply.text

    def test_mutant_a_refused_fix_calls_the_model(self):
        session, llm = _hollow_session(_ops(SPEAK_DONE))
        calls = llm.calls
        session.fix([7])
        session.fix()
        assert llm.calls == calls

    def test_mutant_the_finding_text_is_carried_like_a_users_change(self):
        session, _ = _hollow_session(_ops(SPEAK_DONE))
        session.fix(all=True)
        assert session.current is not None
        assert session.current.change not in session.current.requirements

    def test_mutant_the_fix_version_is_marked_refine(self):
        session, _ = _hollow_session(_ops(SPEAK_DONE))
        session.fix(all=True)
        assert session.current is not None and session.current.source == "fix"
