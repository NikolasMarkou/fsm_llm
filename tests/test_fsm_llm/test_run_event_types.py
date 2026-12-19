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

import pytest

from fsm_llm.runtime import EventLog
from fsm_llm.runtime.events import (
    EventPayloadError,
    EventType,
)

RUN_TYPES = [EventType.EXECUTABLE_RESOLVE, EventType.RUN_START, EventType.RUN_END]


def test_an_unknown_type_is_still_refused_on_write(tmp_path: Path) -> None:
    log = EventLog(tmp_path)
    with pytest.raises((ValueError, EventPayloadError)):
        log.append("c1", "run/finish")
