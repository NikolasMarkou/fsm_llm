"""The shipped team: a supervisor and its member, as two graph documents.

``agents.team`` spawns members on the todo list it is given, waits for their
``call_done`` notices and writes the report. ``agents.team_member`` takes entries
with ``team_claim`` and puts each result into the team memory. They run on a
``Runner(registry, context=..., team=True)`` with an event log.
"""

from __future__ import annotations

import json
from importlib import resources
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from fsm_llm.engine.executables import ExecutableRegistry

    _R = TypeVar("_R", bound=ExecutableRegistry)
else:
    _R = TypeVar("_R")

__all__ = ["add_team_executables"]

#: The member first: the supervisor names it as a ``call`` target.
_FILES = ("team_member.json", "team.json")


def add_team_executables(registry: _R) -> _R:
    """Register ``agents.team`` and ``agents.team_member`` on *registry* and return it.

    A host that wants another member graph registers its own ``agents.team_member`` with
    the same contract (inputs ``goal`` and ``todo``, output ``taken``).
    """
    for name in _FILES:
        path = resources.files("fsm_llm.agents").joinpath("teams", name)
        registry.add_document(json.loads(path.read_text(encoding="utf-8")))
    return registry
