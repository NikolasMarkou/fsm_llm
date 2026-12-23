"""The event log stream that holds the memory a tree of runs shares.

The team tools of a ``Runner(team=True)`` read and write ONE ``WorkingMemory`` per tree, kept
in the event log as the stream ``team-<root handle>``: each change appends a ``decision`` whose
blob is the whole memory, filtered as context values are. A restart reads the last one back,
and ``API.fork`` copies it to the fork. Two buffers are hidden from every memory tool:
``metadata`` (the roster) and ``CLAIMS_BUFFER`` (written by ``team_claim`` alone).
"""

from __future__ import annotations

from fsm_llm.logging import logger
from fsm_llm.memory import BUFFER_METADATA, WorkingMemory
from fsm_llm.runtime import (
    EventLog,
    EventType,
    RedactionKind,
    filter_context,
    to_jsonable,
)

__all__ = ["CLAIMS_BUFFER", "copy_team_memory", "load_team_memory", "save_team_memory"]

#: The buffer that holds the claims: ``{key: member name or "root"}``.
CLAIMS_BUFFER = "claims"
_PREFIX = "team-"
_KIND = "team_memory"


def _stored(log: EventLog, root: str) -> dict | None:
    ref = None
    for event in log.read(_PREFIX + root):
        if event.get("type") == EventType.DECISION.value and event.get("kind") == _KIND:
            ref = event.get("memory_ref")
    if not isinstance(ref, str):
        return None
    body = log.get_json(ref)
    buffers = body.get("buffers") if isinstance(body, dict) else None
    return buffers if isinstance(buffers, dict) else None


def load_team_memory(log: EventLog, root: str) -> WorkingMemory:
    """The memory the stream of the tree *root* last held, a new empty one when it holds none."""
    hidden = frozenset({BUFFER_METADATA, CLAIMS_BUFFER})
    buffers = _stored(log, root)
    if buffers is None:
        return WorkingMemory(hidden_buffers=hidden)
    return WorkingMemory.from_dict(buffers, hidden_buffers=hidden)


def save_team_memory(log: EventLog, root: str, memory: WorkingMemory) -> None:
    """Append the team memory of the tree *root* as it is now (nothing for a log that stores no
    values). Raises what the log raises: the write is what makes a change durable."""
    if not log.stores_values:
        return
    buffers = {
        name: filter_context(to_jsonable(memory.get_buffer(name)))
        for name in memory.list_buffers()
    }
    stream = _PREFIX + root
    ref = log.put_json({"buffers": buffers}, kind=RedactionKind.DELTA)
    log.append(stream, EventType.DECISION, frame=0, kind=_KIND, memory_ref=ref)
    log.release(stream)


def copy_team_memory(log: EventLog, source: str, target: str) -> None:
    """Give the tree *target* the team memory of *source* as it is now (a fork). Best effort:
    one WARNING, never raises an ``Exception``."""
    try:
        buffers = _stored(log, source)
        if buffers is None:
            return
        ref = log.put_json({"buffers": buffers}, kind=RedactionKind.DELTA)
        stream = _PREFIX + target
        log.append(stream, EventType.DECISION, frame=0, kind=_KIND, memory_ref=ref)
        log.release(stream)
    except Exception as error:
        logger.warning(
            f"fork: the team memory of {source} is not copied ({type(error).__name__})"
        )
