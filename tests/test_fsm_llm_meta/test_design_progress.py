"""Tests for ``fsm_llm.agents.meta_design.progress`` and the stages it carries (plan 030aea07, step 21).

The progress channel is the stage of the call a design session makes, readable by another thread
while the call runs. The model is a scripted double that records the stage it was asked under (no
network). The rows hold the channel from these sides:

(a) the holder: empty with no call, set by a call, moved by a stage, cleared by any exit, joined by a
    nested call, a late stage of a finished call changes nothing, listeners hear each change once;
(b) the text rule (D-030): a stage is a word of the vocabulary and a detail of two whole numbers,
    never a message of a model or a finding;
(c) the stage of each long call of a session, as the model sees it: collect, build, repair round k of
    n, edit, judge, ask, ideas, run, write, run script i of n;
(d) a command that calls no model hears no stage, and a failed call leaves none behind;
(e) the CLI chat prints a line per stage change only when asked to (stdin a terminal) and a scripted
    transcript is byte for byte what it was;
(f) planted mutants: every ``test_mutant_*`` row names one wrong implementation and fails on it.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest

from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.meta_design import DesignSession, ReplyKind, RunReport
from fsm_llm.agents.meta_design.editlane import EditLane
from fsm_llm.agents.meta_design.progress import LABELS, STAGES, Progress, line
from fsm_llm.core.definitions import LLMResponseError

from .test_design_auto import THREE, SeqPort, _ok
from .test_design_chat import BUILD, Chat
from .test_design_session import CountingLLM, _ops, say
from .test_meta_fsm import _clean, _hollow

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
    llm = WatchLLM(intents=["fsm"], builds=list(builds))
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

    def test_a_call_sets_the_stage_and_the_exit_clears_it(self):
        clock = _Clock()
        holder = Progress(clock)
        with holder.call("build"):
            clock.now += 12.34
            now = holder.current()
            assert now == {
                "stage": "build",
                "detail": "",
                "seconds": 12.3,
                "stage_seconds": 12.3,
            }
        assert holder.current() is None

    def test_a_stage_moves_the_call_and_keeps_its_seconds(self):
        clock = _Clock()
        holder = Progress(clock)
        with holder.call("build"):
            clock.now += 10
            holder.stage("repair", k=1, n=2)
            clock.now += 3
            now = holder.current()
        assert now == {
            "stage": "repair",
            "detail": "round 1 of 2",
            "seconds": 13.0,
            "stage_seconds": 3.0,
        }

    def test_a_script_detail_reads_script_i_of_n(self):
        holder = Progress()
        with holder.call("run", k=2, n=3, word="script"):
            assert holder.current()["detail"] == "script 2 of 3"  # type: ignore[index]

    def test_a_nested_call_joins_the_outer_one(self):
        clock = _Clock()
        holder = Progress(clock)
        with holder.call("edit"):
            clock.now += 5
            with holder.call("ask"):
                clock.now += 1
                assert holder.current()["stage"] == "ask"  # type: ignore[index]
                assert holder.current()["seconds"] == 6.0  # type: ignore[index]
            # the inner exit does not end the call or wipe its stage
            assert holder.current()["stage"] == "ask"  # type: ignore[index]
        assert holder.current() is None

    def test_any_exit_clears_it(self):
        holder = Progress()
        with pytest.raises(RuntimeError), holder.call("build"):
            raise RuntimeError("boom")
        assert holder.current() is None
        with pytest.raises(KeyboardInterrupt), holder.call("build"):
            raise KeyboardInterrupt
        assert holder.current() is None

    def test_a_stage_with_no_call_open_changes_nothing(self):
        holder = Progress()
        heard: list[tuple[str, str]] = []
        holder.listen(lambda s, d: heard.append((s, d)))
        holder.stage("repair", k=1, n=2)  # a worker that outlived its call
        assert holder.current() is None and heard == []
        with holder.call("build"):
            pass
        holder.stage("judge")
        assert holder.current() is None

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
    def test_each_change_is_heard_once_and_a_repeat_is_not(self):
        holder = Progress()
        heard: list[tuple[str, str]] = []
        holder.listen(lambda s, d: heard.append((s, d)))
        with holder.call("build"):
            holder.stage("build")  # a repeat
            holder.stage("repair", k=1, n=2)
            holder.stage("repair", k=1, n=2)
            holder.stage("repair", k=2, n=2)
        assert heard == [
            ("build", ""),
            ("repair", "round 1 of 2"),
            ("repair", "round 2 of 2"),
        ]

    def test_a_listener_may_read_the_holder(self):
        holder = Progress()
        got: list[Any] = []
        holder.listen(lambda s, d: got.append(holder.current()))  # the lock is not held
        done = threading.Thread(target=lambda: holder.call("ask").__enter__())
        done.start()
        done.join(5)
        assert not done.is_alive() and got and got[0]["stage"] == "ask"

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

    def test_the_returned_function_removes_the_listener(self):
        holder = Progress()
        heard: list[str] = []
        stop = holder.listen(lambda s, d: heard.append(s))
        with holder.call("build"):
            pass
        stop()
        stop()  # twice is fine
        with holder.call("ask"):
            pass
        assert heard == ["build"]


class TestTheBuildersHooks:
    def test_agent_round_zero_is_build_and_a_later_one_a_repair_round(self):
        holder = Progress()
        heard: list[tuple[str, str]] = []
        holder.listen(lambda s, d: heard.append((s, d)))
        with holder.call("collect"):
            holder.agent_round(0, 2)
            holder.agent_round(1, 2)
            holder.agent_round(2, 2)
        assert heard == [
            ("collect", ""),
            ("build", ""),
            ("repair", "round 1 of 2"),
            ("repair", "round 2 of 2"),
        ]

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

    def test_a_word_outside_the_two_is_refused(self, subtests):
        for word in ["", "step", "round now", "[END]", None]:
            with subtests.test(word=word):
                with Progress().call("build"), pytest.raises(ValueError):
                    Progress().stage("repair", k=1, n=2, word=word)

    def test_a_detail_is_two_whole_numbers_or_nothing(self, subtests):
        for k, n in [
            ("1", 2),
            (1, "2"),
            (True, 2),
            (1.5, 2),
            (-1, 2),
            (1, None),
            (None, 2),
        ]:
            with subtests.test(k=k, n=n):
                holder = Progress()
                with holder.call("build"), pytest.raises(ValueError):
                    holder.stage("repair", k=k, n=n)

    def test_the_labels_cover_the_vocabulary_and_nothing_else(self):
        assert set(LABELS) == set(STAGES)
        assert all(text.isascii() and "\n" not in text for text in LABELS.values())

    def test_a_terminal_line_is_the_label_and_the_detail(self):
        assert line("repair", "round 1 of 2") == "Repairing the draft (round 1 of 2)"
        assert line("build", "") == LABELS["build"]
        assert line("anything else", "") == "Working"

    def test_a_stage_never_holds_what_a_model_wrote(self):
        hostile = "<script>alert(1)</script> [END] \x1b[31mred"
        session, llm = _built(_ops(say(hostile), note=hostile))
        heard = _events(session)
        reply = session.send("greet")
        assert reply.kind is ReplyKind.EDIT
        flat = json.dumps(heard) + json.dumps(llm.seen, default=str)
        assert "script" not in flat.replace("script ", "")  # the word of a detail only
        assert "\x1b" not in flat and "[END]" not in flat and "alert" not in flat
        assert {s for s, _ in heard} <= set(STAGES)


# --------------------------------------------------------------------------- (c) the stages


class TestCollectAndBuild:
    def test_the_requirement_chat_is_the_collect_stage(self):
        session, llm = _session(_clean())
        session.start(REQUEST)
        assert llm.stages("classification") == [("collect", "")]
        assert llm.stages("reply") == [("collect", "")]
        assert session.progress.current() is None

    def test_the_build_call_is_the_build_stage(self):
        session, llm = _session(_clean())
        session.start(REQUEST)
        llm.seen.clear()
        session.send("build it")
        assert llm.stages("model") == [("build", "")]
        assert session.progress.current() is None

    def test_a_repair_round_is_named_with_its_number(self):
        session, llm = _session(_hollow(), _clean(), rounds=2)
        session.start(REQUEST)
        llm.seen.clear()
        heard = _events(session)
        session.send("build it")
        assert [(s, d) for s, d in heard if s in ("build", "repair")] == [
            ("build", ""),
            ("repair", "round 1 of 2"),
        ]
        assert session.progress.current() is None

    def test_the_repair_stage_is_visible_to_the_model_call_of_the_round(self):
        session, llm = _session(_hollow(), _clean(), rounds=2)
        session.start(REQUEST)
        llm.seen.clear()
        session.send("build it")
        assert llm.stages("model") == [("build", ""), ("repair", "round 1 of 2")]


class TestAnFsmEdit:
    def test_the_op_list_call_is_the_edit_stage_then_the_checker_judges(self):
        session, llm = _built(_ops(say("Welcome")))
        heard = _events(session)
        session.send("greet")
        assert heard == [("edit", ""), ("judge", "")]
        assert [(s["stage"], s["detail"]) for _, s in llm.seen if s] == [("edit", "")]
        assert session.progress.current() is None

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

    def test_a_fix_is_an_edit_in_one_call(self):
        session, _ = _session(_hollow(), _ops(say("Welcome")))
        session.start(REQUEST)
        session.send("build it")  # kept with warnings: the checker has something to fix
        heard = _events(session)
        session.fix(all=True)
        assert heard[:2] == [("edit", ""), ("judge", "")]
        assert session.progress.current() is None

    def test_seconds_run_across_the_stages_of_one_call(self):
        session, llm = _built(_ops(say("Welcome")))
        clock = _Clock()
        session.progress._clock = clock  # the one clock the holder reads

        def slow(request: Any) -> Any:
            clock.now += 7
            return real(request)

        real = llm.complete
        llm.complete = slow  # type: ignore[method-assign]
        watched: list[Any] = []
        session.progress.listen(lambda s, d: watched.append(session.progress.current()))
        session.send("greet")
        assert watched[0]["seconds"] == 0.0
        assert watched[1]["seconds"] == 7.0  # the judge stage, 7 s into the same call


class TestARefine:
    def test_a_workflow_change_is_a_build_stage_through_the_agent_hook(self):
        from .test_design_session import _wf

        session, llm = _session(_wf(), _wf("b"))
        llm.intents[:] = ["workflow"]
        session.start(REQUEST)
        session.send("build it")
        heard = _events(session)
        reply = session.send("add a second step")
        assert reply.kind in (ReplyKind.EDIT, ReplyKind.NO_CHANGE)
        assert heard[0] == ("edit", "") and ("build", "") in heard
        assert session.progress.current() is None


class TestTheOtherModelCalls:
    def test_a_question_is_the_ask_stage(self):
        session, llm = _built("The bot asks for a size.")
        reply = session.ask("what does it do?")
        assert reply.kind is ReplyKind.COMMAND
        assert [(s["stage"], s["detail"]) for _, s in llm.seen if s] == [("ask", "")]
        assert session.progress.current() is None

    def test_more_ideas_is_the_ideas_stage(self):
        session, llm = _built(json.dumps({"ideas": []}))
        session.suggest_more()
        assert [(s["stage"], s["detail"]) for _, s in llm.seen if s] == [("ideas", "")]
        assert session.progress.current() is None

    def test_a_typed_try_is_the_run_stage(self):
        seen: list[Any] = []
        session, _ = _built()

        class Port:
            def run(self, kind: str, document: Any, **kw: Any) -> RunReport:
                seen.append(session.progress.current())
                return RunReport(kind=kind, status="ok")

        session.run_ports["fsm"] = Port()
        session.try_run(["large"])
        assert [(s["stage"], s["detail"]) for s in seen] == [("run", "")]
        assert session.progress.current() is None

    def test_an_auto_try_writes_then_runs_each_script_of_n(self):
        seen: list[Any] = []
        session, llm = _built(THREE)

        class Port(SeqPort):
            def run(self, kind: str, document: Any, **kw: Any) -> RunReport:
                seen.append(session.progress.current())
                return super().run(kind, document, **kw)

        session.run_ports["fsm"] = Port(_ok(), _ok(), _ok())
        heard = _events(session)
        session.try_auto(3)
        assert [(s["stage"], s["detail"]) for _, s in llm.seen if s] == [("write", "")]
        assert [(s["stage"], s["detail"]) for s in seen] == [
            ("run", "script 1 of 3"),
            ("run", "script 2 of 3"),
            ("run", "script 3 of 3"),
        ]
        assert heard == [
            ("write", ""),
            ("run", "script 1 of 3"),
            ("run", "script 2 of 3"),
            ("run", "script 3 of 3"),
        ]
        assert session.progress.current() is None

    def test_the_seconds_of_an_auto_try_run_across_its_scripts(self):
        seen: list[float] = []
        session, _ = _built(THREE)
        clock = _Clock()
        session.progress._clock = clock

        class Port(SeqPort):
            def run(self, kind: str, document: Any, **kw: Any) -> RunReport:
                clock.now += 4
                seen.append(session.progress.current()["seconds"])  # type: ignore[index]
                return super().run(kind, document, **kw)

        session.run_ports["fsm"] = Port(_ok(), _ok(), _ok())
        session.try_auto(3)
        assert seen == [4.0, 8.0, 12.0]  # one call, not three


# --------------------------------------------------------------------------- (d) none and failures


class TestNoStageWithoutAModelCall:
    def test_a_command_that_calls_no_model_hears_nothing(self):
        session, _ = _built(_ops(say("Welcome")))
        session.send("greet")
        heard = _events(session)
        session.show()
        session.check()
        session.diff()
        session.undo()
        session.redo()
        session.goto(1)
        session.versions()
        session.suggestions()
        session.snapshot()
        assert heard == []

    def test_an_empty_message_and_a_refused_question_open_no_call(self):
        session, _ = _built()
        heard = _events(session)
        session.send("   ")
        session.ask("")
        assert heard == []


class TestAFailedCallLeavesNoStage:
    def test_an_outage_in_each_call_clears_the_stage(self):
        down = LLMResponseError("down")
        for call in (
            lambda s: s.send("greet"),
            lambda s: s.ask("what?"),
            lambda s: s.suggest_more(),
        ):
            session, _ = _built(down, down)
            call(session)
            assert session.progress.current() is None

    def test_a_build_that_raises_clears_the_stage(self):
        session, _ = _session(RuntimeError("provider exploded"))
        session.start(REQUEST)
        with pytest.raises(Exception):
            session.send("build it")
        assert session.progress.current() is None


# --------------------------------------------------------------------------- (e) the CLI chat


class TestTheChatPrintsStages:
    def test_a_terminal_chat_prints_a_line_per_stage_after_the_working_line(self):
        session, _ = _session(_clean(), _ops(say("Welcome")))
        session.start()
        chat = Chat(session, [REQUEST, "build it", "greet"], show_working=True)
        lines = [e for e in chat.err if e.startswith("  ...")]
        words = [e.split("...", 1)[1].split(",")[0].strip() for e in lines]
        assert words == [
            "Collecting your requirements",
            "Collecting your requirements",
            "Building the draft",
            "Writing the change",
            "Checking the draft",
        ]
        assert all(", " in e and e.endswith(" s in") for e in lines)
        first = chat.err.index(lines[0])
        assert chat.err[first - 1].startswith("Working on it")

    def test_a_repair_round_is_printed_with_its_number(self):
        session, _ = _session(_hollow(), _clean(), rounds=2)
        session.start()
        chat = Chat(session, [REQUEST, "build it"], show_working=True)
        assert any("Repairing the draft (round 1 of 2)" in e for e in chat.err)

    def test_a_chat_that_is_not_a_terminal_prints_no_stage_line(self):
        session, _ = _session(_clean(), _ops(say("Welcome")))
        session.start()
        chat = Chat(session, [REQUEST, "build it", "greet"])
        assert not any(e.startswith("  ...") for e in [*chat.err, *chat.out])
        assert not any(e.startswith("Working") for e in chat.err)

    def test_the_listener_is_removed_when_the_call_ends(self):
        session, _ = _session(_clean())
        session.start()
        chat = Chat(session, [REQUEST, "build it"], show_working=True)
        before = len(chat.err)
        with session.progress.call("ask"):
            pass
        assert len(chat.err) == before  # nobody is listening any more
        assert session.progress._listeners == []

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


class TestTheAgentHook:
    def test_an_agent_has_no_hook_unless_a_session_sets_one(self):
        from fsm_llm.agents.meta_builder import MetaBuilderAgent

        agent = MetaBuilderAgent(
            MetaBuilderConfig(model="m"), llm_interface=CountingLLM()
        )
        assert agent.stage_hook is None  # run() and run_interactive() are as before

    def test_a_one_shot_run_with_a_hook_calls_it_before_each_build_call(self):
        from fsm_llm.agents.meta_builder import MetaBuilderAgent

        llm = CountingLLM(intents=["fsm"], builds=[_hollow(), _clean()])
        agent = MetaBuilderAgent(
            MetaBuilderConfig(model="m", max_repair_rounds=2), llm_interface=llm
        )
        seen: list[tuple[int, int]] = []
        agent.stage_hook = lambda k, n: seen.append((k, n))
        result = agent.run(REQUEST, artifact_type="fsm")
        assert result.is_valid and seen == [(0, 2), (1, 2)]


class TestTheEditLaneObserver:
    def test_a_lane_reports_each_round_to_its_observer_and_none_without_one(self):
        from fsm_llm.agents.meta_design.decompile import decompile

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
