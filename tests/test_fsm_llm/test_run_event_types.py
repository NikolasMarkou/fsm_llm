"""The run event vocabulary."""

from __future__ import annotations

from pathlib import Path

import pytest

from fsm_llm.runtime import EventLog
from fsm_llm.runtime.events import (
    EventPayloadError,
)


def test_an_unknown_type_is_still_refused_on_write(tmp_path: Path) -> None:
    log = EventLog(tmp_path)
    with pytest.raises((ValueError, EventPayloadError)):
        log.append("c1", "run/finish")
