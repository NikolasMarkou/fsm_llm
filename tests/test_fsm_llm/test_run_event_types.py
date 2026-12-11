"""The run event vocabulary (plan ace7a8c8 step 22.3, roadmap E2.1, D-059).

``run/start``, ``run/end`` and ``executable/resolve`` are declared event types, and all three are
produced. ``run/start`` and ``run/end`` had a producer from plan baa37f40 K7.4 until delegated
mode was removed (plan 984b4c50 step 4); since plan 9ee64bbc step 7 (D-024) a RESUMABLE executable
run writes them into its own root log at frame 0 (the product rows are in
``test_executable_resume.py`` and the producer matrix). ``executable/resolve`` has a producer
since plan 3f4530d3 step 5 (``test_event_log_handlers.py``). Adding members is additive: no
``LOG_FORMAT_VERSION`` bump, an unknown type is still refused on write, and a log that holds the
types reads and folds like one that does not, whatever frame the event names (the run pair is a
non-moving type of the stack fold).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.monitor.eventlog import timeline
from fsm_llm.runtime import EventLog, is_checkpoint
from fsm_llm.runtime.constants import LOG_FORMAT_VERSION
from fsm_llm.runtime.events import (
    DECLARED_TYPES,
    PRODUCED_TYPES,
    EventPayloadError,
    EventType,
)
from fsm_llm.runtime.stores import fold_session, fold_stack
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc

RUN_TYPES = [EventType.EXECUTABLE_RESOLVE, EventType.RUN_START, EventType.RUN_END]


def test_the_three_types_are_declared_and_produced() -> None:
    """The pin of plan 984b4c50 step 4 ("declared, no producer") is rewritten by plan 9ee64bbc step
    7 (D-024): a resumable executable run produces the pair again, in its own root log."""
    assert [t.value for t in RUN_TYPES] == [
        "executable/resolve",
        "run/start",
        "run/end",
    ]
    for member in RUN_TYPES:
        assert member in DECLARED_TYPES
        assert EventType.from_string(member.value) is member
        assert (
            member in PRODUCED_TYPES
        )  # resolve since plan 3f4530d3, the pair since 9ee64bbc
    assert is_checkpoint(EventType.RUN_START, {})  # fsynced before the run's first step
    assert not is_checkpoint(EventType.RUN_END, {})
    assert LOG_FORMAT_VERSION == 1  # additive: the format version did not move


def test_an_unknown_type_is_still_refused_on_write(tmp_path: Path) -> None:
    log = EventLog(tmp_path)
    with pytest.raises((ValueError, EventPayloadError)):
        log.append("c1", "run/finish")


@pytest.mark.parametrize("frame", [0, 1])
@pytest.mark.parametrize("member", RUN_TYPES)
def test_each_type_is_written_and_read_back_and_folds_ignore_it(
    member: EventType, frame: int, tmp_path: Path
) -> None:
    """At frame 0 (where a resumable run writes the pair) and at frame 1 (the top frame of a
    parent, where delegated mode wrote it in an older log): no fold reads it as a stack move."""
    fsm = kc._fsm(
        "Probe",
        "a",
        kc._state("a", response_instructions="A.", transitions=[kc._go("b")]),
        kc._state("b", response_instructions="B."),
    )
    log = EventLog(tmp_path)
    api = API.from_definition(
        fsm, llm_interface=ScriptedLLM(default_response="r"), event_log=log
    )
    cid, _ = api.start_conversation()
    api.run_until_terminal(cid, max_steps=5)
    before = list(log.read(cid))
    folded = fold_session(before, log.get_json)
    stack = fold_stack(before, log.get_json)
    assert folded is not None and stack is not None

    seq = log.append(
        cid,
        member,
        frame=frame,
        template_identity="t" * 64,
        instance_identity="i" * 64,
        source="run",
    )
    after = list(log.read(cid))
    assert after[-1]["seq"] == seq and after[-1]["type"] == member.value
    assert after[-1]["template_identity"] == "t" * 64
    assert after[:-1] == before  # the new event changed nothing before it
    # the folds read a log with the event as they read it without
    # only the position of the last event moves (``last_seq``); the conversation is the same
    again = fold_session(after, log.get_json)
    assert again is not None and again.last_seq == seq
    assert again.model_dump(exclude={"last_seq"}) == folded.model_dump(
        exclude={"last_seq"}
    )
    stack_again = fold_stack(after, log.get_json)
    assert stack_again is not None and stack_again.root.last_seq == seq
    assert stack_again.model_dump(exclude={"root": {"last_seq"}}) == stack.model_dump(
        exclude={"root": {"last_seq"}}
    )
    # the monitor browse lists it by type
    shown = timeline(log, cid, limit=500)
    assert shown["events"][-1]["type"] == member.value
    assert shown["skipped"] == 0 and shown["corrupt_after_seq"] is None
    api.close()


@pytest.mark.parametrize("member", [EventType.RUN_START, EventType.RUN_END])
def test_a_run_event_at_frame_0_under_a_pushed_frame_moves_no_frame(
    member: EventType, tmp_path: Path
) -> None:
    """A resumable run writes its pair at frame 0 whatever frame is on top (D-024 of plan
    9ee64bbc), and the stack fold never reads it as the lost pop an event at a lower frame
    otherwise means. Kills: the pair dropped from ``NON_MOVING_TYPES``."""
    root = kc._fsm(
        "Root",
        "a",
        kc._state("a", response_instructions="A.", transitions=[kc._go("b")]),
    )
    root["states"]["b"] = kc._state("b", response_instructions="B.")
    child = kc._fsm("Child", "c", kc._state("c", response_instructions="C."))
    log = EventLog(tmp_path)
    api = API.from_definition(
        root, llm_interface=ScriptedLLM(default_response="r"), event_log=log
    )
    cid, _ = api.start_conversation()
    api.push_fsm(cid, child)
    before = fold_stack(log.read(cid), log.get_json)
    assert before is not None and before.depth == 2
    log.append(cid, member, frame=0, handle=cid, target="t")
    after = fold_stack(log.read(cid), log.get_json)
    assert after is not None and after.depth == 2

    def frames(projection: Any) -> list[dict[str, Any]]:
        return [
            f.model_dump(exclude={"state": {"last_seq"}}) for f in projection.frames
        ]

    assert frames(after) == frames(before)  # only the position of the last event moved
    api.close()
