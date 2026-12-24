"""Plan 32019baf step 25: the monitor observes roles (events, usage, spans).

The events of a state that wears a role carry ``data["role"]`` (the role of the state the event is
about, only then); a role call counts ONCE in the monitor's usage total although it is not in the API's
own meter; the OTEL spans carry ``fsm_llm.role`` only for an event that has one. A run with no role
produces the event dicts it always did. No model, no network: every interface is a double.
"""

from __future__ import annotations

from unittest import mock

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.runtime.usage import LLMUsage
from fsm_llm.testing import ScriptedLLM
from fsm_llm_monitor.instance_manager.managed import (
    ManagedFSM,
)
from tests.state_shapes import raw_state
from tests.test_fsm_llm.support import calling, calling_api, push_child
from tests.test_fsm_llm_monitor.support import _manager

pytestmark = pytest.mark.usefixtures("reset_app")


def _two_state_fsm(name, *, role):
    """``a`` -> ``b``; with *role* the state ``b`` wears the role ``r`` of the table."""
    return {
        "name": name,
        "description": "d",
        "initial_state": "a",
        **({"roles": {"r": {"persona": "Parent persona"}}} if role else {}),
        "states": {
            "a": {
                "id": "a",
                "description": "a",
                "conversation": {
                    "purpose": "a",
                    "response_instructions": "hi",
                },
                "transitions": [{"target_state": "b", "description": "go"}],
            },
            "b": raw_state(
                {
                    "id": "b",
                    "description": "b",
                    "purpose": "b",
                    "response_instructions": "bye",
                    **({"role": "r"} if role else {}),
                }
            ),
        },
    }


class TestAPushedChildIsNotLabelledWithTheParentsRole:
    """Step 39.14 (B-04): the map of state id to role is the launched definition's, so only the
    frames of that definition read it; a pushed child with a state of the same id wears nothing.
    """

    def _events(self, child):
        from fsm_llm.runtime import EventLog
        from fsm_llm_monitor.collector import EventCollector
        from fsm_llm_monitor.instance_manager import LogFeed

        parent = _two_state_fsm("Parent", role=True)
        options = {
            "llm": ScriptedLLM([], default_response="ok"),
            "event_log": EventLog(),
        }
        if child is None:
            api = API.from_definition(
                parent,
                llm_interface=options["llm"],
                event_log=options["event_log"],
            )
        else:
            api = calling_api(child, parent=parent, at="a", **options)
        collector = EventCollector()
        LogFeed(api.event_log, [collector], state_roles={"b": "r"}, fsm_id=api.fsm_id)
        conversation_id, _ = api.start_conversation()
        if child is not None:
            push_child(api, conversation_id)
        api.converse("go", conversation_id)
        return [
            e
            for e in collector.get_events()
            if e.event_type in ("state_transition", "pre_processing", "post_processing")
        ]

    def test_a_child_frame_with_the_same_state_id_carries_none(self):
        events = self._events(_two_state_fsm("Child", role=False))
        assert events and all("role" not in e.data for e in events)

    def test_the_frames_of_the_launched_definition_carry_the_role(self):
        own = [e for e in self._events(None) if e.event_type == "state_transition"]
        assert [e.data for e in own] == [{"role": "r"}]
        pushed = self._events(  # the same definition
            calling(_two_state_fsm("Parent", role=True), "a")
        )
        moved = [e for e in pushed if e.target_state == "b"]
        assert [e.data for e in moved] == [{"role": "r"}]


def _metered(calls):
    """An interface whose meter says *calls* calls were made."""
    llm = ScriptedLLM([])
    llm.usage = lambda: LLMUsage(calls=calls)
    return llm


def test_an_interface_counts_once_however_many_roles_and_catalogs_name_it():
    own, shared = _metered(4), _metered(2)
    catalog = RoleCatalog(
        {"a": shared, "b": shared, "own": own, "unused": lambda: _metered(100)}
    )
    manager = _manager()
    manager.attach_roles(catalog)
    for name, base in (("f1", _metered(1)), ("f2", own)):
        api = mock.MagicMock()
        api.get_llm_interface.return_value = base
        api.list_active_conversations.return_value = []
        managed = ManagedFSM(instance_id=name, api=api)
        managed.roles = catalog
        manager._instances[name] = managed
    usage = manager.get_metrics().usage
    assert usage is not None and usage.calls == 1 + 4 + 2
