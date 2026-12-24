"""Plan 32019baf step 25: the monitor observes roles (events, usage, spans).

The events of a state that wears a role carry ``data["role"]`` (the role of the state the event is
about, only then); a role call counts ONCE in the monitor's usage total although it is not in the API's
own meter; the OTEL spans carry ``fsm_llm.role`` only for an event that has one. A run with no role
produces the event dicts it always did. No model, no network: every interface is a double.
"""

from __future__ import annotations

import pytest

from fsm_llm import API
from fsm_llm.testing import ScriptedLLM
from fsm_llm_monitor.instance_manager import fsm as fsm_mod
from fsm_llm_monitor.instance_manager.managed import (
    ManagedFSM,
)
from tests.state_shapes import raw_state
from tests.test_fsm_llm.support import calling, calling_api, push_child

pytestmark = pytest.mark.usefixtures("reset_app")


@pytest.fixture
def base(monkeypatch):
    """The launch's own interface is a double (and ``roles=`` still reaches ``API``)."""
    llm = ScriptedLLM(
        responses={"start": "Hello.", "draft": "from the base", "done": "Bye."}
    )
    real = API.from_definition

    def from_definition(definition, **kwargs):
        kwargs.pop("model", None)
        kwargs.pop("temperature", None)
        return real(definition, llm_interface=llm, **kwargs)

    monkeypatch.setattr(fsm_mod.API, "from_definition", from_definition)
    return llm


def _run(manager, definition):
    """Launch *definition*, greet, send one message; the events of that instance, oldest first."""
    managed = manager.launch_fsm(fsm_json=definition, model="m")
    conversation_id, _ = manager.start_conversation(managed.instance_id)
    manager.send_message(managed.instance_id, conversation_id, "go")
    collector = manager.get_instance_collector(managed.instance_id)
    return managed, list(reversed(collector.get_events()))


def _fsm(manager, instance_id, base, catalog=None):
    from unittest import mock

    api = mock.MagicMock()
    api.get_llm_interface.return_value = base
    api.list_active_conversations.return_value = []
    managed = ManagedFSM(instance_id=instance_id, api=api)
    managed.roles = catalog
    manager._instances[instance_id] = managed
    return managed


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
