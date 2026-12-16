"""The team rules of ``check_fsm``: a member name nobody declares, a wait nothing can end and a
spawn nobody joins.

They read a LOADED ``FSMDefinition``, evaluate nothing and sit beside ``check.py``, never inside
``FSMValidator.validate()`` (never stricter than the loader). Every rule is narrow on purpose: a
notice a host sends with ``API.notify`` or ``Runner.notify``, and whatever the graph of another
executable does, cannot be seen from one document, so a document that holds neither a spawn nor
a ``team_notify`` gets no finding, save a wait for ``call_done``.

Interface contract:

- ``team_findings(definition) -> list[CheckFinding]``: the findings below, in that order, each
  with a ``fix``; ``[]`` for a definition no rule speaks about. Never raises on a loaded
  definition. Callers: ``check_fsm`` and ``check_executable``.

Codes:

- ``team-unknown-member`` (error, not a load error): a ``call`` state or a ``parallel`` branch
  that can apply ``team_notify`` gives ``to`` a LITERAL string that is neither ``parent`` nor the
  ``as`` of a spawn of the document. Only judged when the document declares a member: a member's
  own graph names siblings its spawner declared, which this document cannot know. A ``to`` that
  is an expression is never judged.
- ``wait-unsent-notice`` (warning): a ``wait`` for ``call_done`` that nothing in the document can
  send. ``call_done`` is sent only by the end of a run this run spawned (a ``parallel`` state
  takes the ends of its own runs itself), so: the document spawns nothing, or the wait correlates
  on a key that no spawn writes as its ``handle_key`` and no ``set`` or ``returns`` writes. Every
  other notice name may come from a host or from a member and is never reported.
- ``spawn-unjoined`` (warning): a spawning ``call`` state from which no state can be reached that
  waits for its ``call_done`` (with no correlation, or on the spawn's ``handle_key``) or that
  applies ``team_cancel``.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import FSMDefinition, State
from fsm_llm.core.definitions.limits import NOTICE_CALL_DONE

from .check import CheckFinding

__all__ = ["team_findings"]

#: The two team tools a rule reads, by their registered names (``engine/executables/team.py``).
_NOTIFY = "team_notify"
_CANCEL = "team_cancel"
_PARENT = "parent"


def _applications(state: State) -> list[Any]:
    """What the state applies: its ``call``, or the branches of its ``parallel``."""
    if state.call is not None:
        return [state.call]
    if state.parallel is None:
        return []
    if state.parallel.map is not None:
        return [state.parallel.map]
    return list(state.parallel.branches or ())


def _targets(application: Any) -> tuple[str, ...]:
    if application.target is not None:
        return (application.target,)
    return application.choose.targets if application.choose is not None else ()


def _unknown_members(
    definition: FSMDefinition, members: frozenset[str]
) -> list[CheckFinding]:
    found: list[CheckFinding] = []
    names = ", ".join(f"'{name}'" for name in sorted(members))
    for sid, state in definition.states.items():
        for application in _applications(state):
            inputs = application.inputs
            if _NOTIFY not in _targets(application) or not isinstance(inputs, dict):
                continue
            to = inputs.get("to")
            if not isinstance(to, str) or to == _PARENT or to in members:
                continue
            found.append(
                CheckFinding(
                    "error",
                    "team-unknown-member",
                    sid,
                    f"state '{sid}' notifies '{to}', which is no member this document "
                    "declares, so the notice is never delivered",
                    f"set to to '{_PARENT}' or to a declared member ({names}), or give "
                    f'the spawn of that run "as": "{to}"',
                )
            )
    return found


def _written_keys(definition: FSMDefinition) -> set[str]:
    """The keys a ``set`` or a ``returns`` of the document writes."""
    keys: set[str] = set()
    for state in definition.states.values():
        keys.update(state.set or ())
        for form in (state.call, state.parallel, state.wait):
            if form is not None:
                keys.update(form.returns)
    return keys


def _unsent_waits(
    definition: FSMDefinition, spawns: dict[str, Any]
) -> list[CheckFinding]:
    handles = {call.handle_key for call in spawns.values()}
    found: list[CheckFinding] = []
    for sid, state in definition.states.items():
        wait = state.wait
        if wait is None or NOTICE_CALL_DONE not in wait.notice_names:
            continue
        key = wait.correlation_key
        if not spawns:
            found.append(
                CheckFinding(
                    "warning",
                    "wait-unsent-notice",
                    sid,
                    f"state '{sid}' waits for '{NOTICE_CALL_DONE}', which only the end of a "
                    "run this document spawns sends, and no state spawns one",
                    'add "spawn": true to the call that starts the run this state joins, '
                    "or wait for a notice that something sends",
                )
            )
        elif (
            key is not None
            and key not in handles
            and key not in _written_keys(definition)
        ):
            found.append(
                CheckFinding(
                    "warning",
                    "wait-unsent-notice",
                    sid,
                    f"state '{sid}' waits for the '{NOTICE_CALL_DONE}' whose correlation is "
                    f"'{key}', and nothing in the document writes a run handle to '{key}'",
                    f"set handle_key to '{key}' on the spawn this state joins, or "
                    "correlate on the handle_key of that spawn",
                )
            )
    return found


def _reachable(definition: FSMDefinition, start: str) -> set[str]:
    """The states one or more transitions after *start* (*start* itself only through a loop)."""
    seen: set[str] = set()
    todo = [start]
    while todo:
        state = definition.states.get(todo.pop())
        for edge in (state.transitions or []) if state is not None else ():
            if edge.target_state not in seen:
                seen.add(edge.target_state)
                todo.append(edge.target_state)
    return seen


def _closes(state: State, handle_key: str | None) -> bool:
    """Whether *state* joins the run whose handle is under *handle_key*, or cancels a run."""
    wait = state.wait
    if wait is not None and NOTICE_CALL_DONE in wait.notice_names:
        return wait.correlation_key in (None, handle_key)
    return any(_CANCEL in _targets(a) for a in _applications(state))


def _unjoined_spawns(
    definition: FSMDefinition, spawns: dict[str, Any]
) -> list[CheckFinding]:
    found: list[CheckFinding] = []
    for sid, call in spawns.items():
        later = _reachable(definition, sid)
        if any(
            state_id in definition.states
            and _closes(definition.states[state_id], call.handle_key)
            for state_id in later
        ):
            continue
        found.append(
            CheckFinding(
                "warning",
                "spawn-unjoined",
                sid,
                f"state '{sid}' spawns a run and no state after it waits for its "
                f"'{NOTICE_CALL_DONE}' or cancels it, so nothing reads how that run ended",
                f"add a wait state for the notice '{NOTICE_CALL_DONE}' after '{sid}', or a "
                f"call of {_CANCEL}",
            )
        )
    return found


def team_findings(definition: FSMDefinition) -> list[CheckFinding]:
    """The team findings of a loaded *definition* (see the module contract)."""
    spawns = {
        sid: state.call
        for sid, state in definition.states.items()
        if state.call is not None and state.call.spawn
    }
    members = frozenset(call.member for call in spawns.values() if call.member)
    found = _unknown_members(definition, members) if members else []
    return [
        *found,
        *_unsent_waits(definition, spawns),
        *_unjoined_spawns(definition, spawns),
    ]
