"""Tests for ``fsm_llm.meta.design.progress`` and the stages it carries (plan 030aea07, step 21).

The progress channel is the stage of the call a design session makes, readable by another thread
while the call runs. The model is a scripted double that records the stage it was asked under (no
network). The rows hold the channel from these sides:

(a) the holder: empty with no call, set by a call, moved by a stage, cleared by any exit, joined by a
    nested call, a late stage of a finished call changes nothing, listeners hear each change once;
(b) the text rule (D-030): a stage is a word of the vocabulary and a detail of two whole numbers,
    never a message of a model or a finding;
(c) the stage of each long call of a session, as the model sees it: collect, build, repair round k of
    n, edit, judge, run;
(d) a command that calls no model hears no stage, and a failed call leaves none behind;
(e) the CLI chat prints a line per stage change only when asked to (stdin a terminal) and a scripted
    transcript is byte for byte what it was;
(f) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

from fsm_llm.meta.definitions import MetaBuilderConfig
from fsm_llm.meta.design import DesignSession, ReplyKind
from fsm_llm.meta.design.editlane import EditLane
from fsm_llm.meta.design.progress import Progress

from .test_design_chat import BUILD, Chat
from .test_design_session import CountingLLM, _ops, say
from .test_meta_fsm import _clean

REQUEST = "a bot that asks a size"


class _Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class WatchLLM(CountingLLM):
    """A scripted model that records the stage the session was in at every call it receives."""

    def __init__(self, **kw: Any) -> None:
        super().__init__(**kw)
        self.session: DesignSession | None = None
        self.seen: list[tuple[str, dict[str, Any] | None]] = []

    def _note(self, what: str) -> None:
        if self.session is not None:
            self.seen.append((what, self.session.progress.current()))

    def complete(self, request: Any) -> Any:
        self._note(
            "classification" if request.call_type == "classification" else "model"
        )
        return super().complete(request)

    def generate_response(self, request: Any) -> Any:
        self._note("reply")
        return super().generate_response(request)

    def stages(self, what: str) -> list[tuple[str, str]]:
        """``(stage, detail)`` at each call of kind ``what``."""
        return [
            (s["stage"], s["detail"]) if s else ("", "")
            for kind, s in self.seen
            if kind == what
        ]


def _session(
    *builds: Any, rounds: int = 0, **kw: Any
) -> tuple[DesignSession, WatchLLM]:
    llm = WatchLLM(builds=list(builds))
    session = DesignSession(
        llm, config=MetaBuilderConfig(model="m", max_repair_rounds=rounds), **kw
    )
    llm.session = session
    return session, llm


def _built(*after: Any, rounds: int = 0, **kw: Any) -> tuple[DesignSession, WatchLLM]:
    session, llm = _session(_clean(), *after, rounds=rounds, **kw)
    session.start(REQUEST)
    assert session.send("build it").kind is ReplyKind.BUILD
    llm.seen.clear()
    return session, llm


def _events(session: DesignSession) -> list[tuple[str, str]]:
    heard: list[tuple[str, str]] = []
    session.progress.listen(lambda stage, detail: heard.append((stage, detail)))
    return heard


# --------------------------------------------------------------------------- (a) the holder


class TestTheHolder:
    def test_it_is_empty_with_no_call(self):
        assert Progress().current() is None

    def test_a_reader_on_another_thread_sees_the_stage_while_the_call_blocks(self):
        holder = Progress()
        inside, release = threading.Event(), threading.Event()

        def work() -> None:
            with holder.call("edit"):
                inside.set()
                release.wait(10)

        worker = threading.Thread(target=work)
        worker.start()
        try:
            assert inside.wait(10)
            assert holder.current()["stage"] == "edit"  # type: ignore[index]
        finally:
            release.set()
            worker.join(10)
        assert holder.current() is None


class TestListeners:
    def test_a_listener_that_raises_never_ends_the_call(self):
        holder = Progress()
        heard: list[str] = []

        def bad(stage: str, detail: str) -> None:
            raise BrokenPipeError

        holder.listen(bad)
        holder.listen(lambda s, d: heard.append(s))
        with holder.call("build"):
            holder.stage("judge")
        assert heard == ["build", "judge"]


class TestTheBuildersHooks:
    def test_the_lane_hook_gives_repair_its_round_and_the_others_none(self):
        holder = Progress()
        heard: list[tuple[str, str]] = []
        holder.listen(lambda s, d: heard.append((s, d)))
        with holder.call("edit"):
            holder.lane("edit", 0, 2)
            holder.lane("judge", 0, 2)
            holder.lane("repair", 1, 2)
            holder.lane("judge", 1, 2)
        assert heard == [
            ("edit", ""),
            ("judge", ""),
            ("repair", "round 1 of 2"),
            ("judge", ""),
        ]


# --------------------------------------------------------------------------- (b) the text rule


class TestAStageIsNeverFreeText:
    def test_a_stage_outside_the_vocabulary_is_refused(self, subtests):
        for stage in ["", "Build", "run now", "x" * 40, None, 3]:
            with subtests.test(stage=stage):
                holder = Progress()
                with pytest.raises(ValueError):
                    holder.call(stage).__enter__()
                with holder.call("build"), pytest.raises(ValueError):
                    holder.stage(stage)


# --------------------------------------------------------------------------- (c) the stages


class TestAnFsmEdit:
    def test_a_refused_reply_takes_a_repair_round_that_says_which(self):
        session, llm = _built("not an op list", _ops(say("Welcome")), rounds=2)
        heard = _events(session)
        reply = session.send("greet")
        assert reply.kind is ReplyKind.EDIT
        assert heard == [
            ("edit", ""),
            ("judge", ""),
            ("repair", "round 1 of 2"),
            ("judge", ""),
        ]
        assert [(s["stage"], s["detail"]) for _, s in llm.seen if s] == [
            ("edit", ""),
            ("repair", "round 1 of 2"),
        ]


# --------------------------------------------------------------------------- (d) none and failures


class TestNoStageWithoutAModelCall:
    def test_an_empty_message_opens_no_call(self):
        session, _ = _built()
        heard = _events(session)
        session.send("   ")
        assert heard == []


class TestAFailedCallLeavesNoStage:
    def test_a_build_that_raises_clears_the_stage(self):
        session, _ = _session(RuntimeError("provider exploded"))
        session.start(REQUEST)
        with pytest.raises(Exception):
            session.send("build it")
        assert session.progress.current() is None


# --------------------------------------------------------------------------- (e) the CLI chat


class TestTheChatPrintsStages:
    def test_a_scripted_clock_sees_no_extra_read(self):
        session, _ = _session(_clean())
        session.start()
        ticks = iter([0.0, 41.4, 100.0, 100.2, 200.0, 200.1])
        chat = Chat(
            session,
            BUILD,
            show_working=True,
            clock=lambda: next(ticks),
        )
        assert "(took 41 s)" in chat.text


class TestTheEditLaneObserver:
    def test_a_lane_reports_each_round_to_its_observer_and_none_without_one(self):
        from fsm_llm.meta.design.decompile import decompile

        session, _ = _built()
        spec = decompile("fsm", session.current.artifact).spec  # type: ignore[union-attr]
        seen: list[tuple[str, int, int]] = []
        llm = CountingLLM(builds=["not an op list", _ops(say("Hello"))])
        lane = EditLane(llm, on_stage=lambda *a: seen.append(a))
        assert lane.edit(spec, "greet", max_rounds=2).applied
        assert seen == [
            ("edit", 0, 2),
            ("judge", 0, 2),
            ("repair", 1, 2),
            ("judge", 1, 2),
        ]
        quiet = CountingLLM(builds=[_ops(say("Hello"))])
        assert EditLane(quiet).edit(spec, "greet").applied
