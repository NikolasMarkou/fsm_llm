"""The shipped team: a supervisor and its member, as two graph documents.

``teams/team.json`` is ``agents.team``: it spawns three members named ``one``, ``two`` and
``three`` on the todo list it is given, waits for their ``call_done`` notices with one ``wait``
state, cancels the members that still run when the wait times out or is stopped, and writes the
report. ``teams/team_member.json`` is ``agents.team_member``: it walks the list, takes each entry
with ``team_claim`` (so no entry is done twice), does the ones it got and puts each result into
the team memory.

Interface contract:

- ``add_team_executables(registry) -> registry``: registers both documents on the given
  ``ExecutableRegistry`` and returns it. ``ExecutableCollisionError`` for a registry that already holds
  one of the two ids. A host that wants another member graph registers its own
  ``agents.team_member`` with the same contract (inputs ``goal`` and ``todo``, output ``taken``).

They run on ``Runner(registry, context=..., team=True)`` with an event log: ``call.spawn`` needs
the Runner and the ``team_*`` tools need ``team=True``. ``runner.start("agents.team", {"goal":
..., "todo": [...]})``; the run waits (``awaiting_notice``) while its members work.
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
    """Register ``agents.team`` and ``agents.team_member`` on *registry*; return *registry*."""
    for name in _FILES:
        path = resources.files("fsm_llm.agents").joinpath("teams", name)
        registry.add_document(json.loads(path.read_text(encoding="utf-8")))
    return registry
