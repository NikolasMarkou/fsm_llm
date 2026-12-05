"""Plan 32019baf step 25: the monitor observes roles (events, usage, spans).

The events of a state that wears a role carry ``data["role"]`` (the role of the state the event is
about, only then); a role call counts ONCE in the monitor's usage total although it is not in the API's
own meter; the OTEL spans carry ``fsm_llm.role`` only for an event that has one. A run with no role
produces the event dicts it always did. No model, no network: every interface is a double.
"""

from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient

from fsm_llm import API, LLMCallCounts, LLMUsage, RoleCatalog
from fsm_llm.monitor.definitions import MonitorEvent
from fsm_llm.monitor.instance_manager import fsm as fsm_mod
from fsm_llm.monitor.instance_manager.managed import (
    ManagedFSM,
    api_usage,
    catalog_usage,
)
from fsm_llm.monitor.server import app, configure
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_monitor.support import _manager
from tests.test_fsm_llm_monitor.test_roles_wiring import _PIPELINE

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


def _role_manager():
    manager = _manager()
    manager.attach_roles(
        RoleCatalog({"writer": ScriptedLLM(responses={"draft": "A draft."})})
    )
    return manager


def _plain_pipeline():
    plain = copy.deepcopy(_PIPELINE)
    del plain["roles"], plain["states"]["draft"]["role"]
    return plain


class TestTheRoleOnEvents:
    def test_the_transition_into_a_role_state_carries_the_role(self, base):
        _, events = _run(_role_manager(), _PIPELINE)
        (transition,) = [e for e in events if e.event_type == "state_transition"]
        assert (transition.source_state, transition.target_state) == ("start", "draft")
        assert transition.data == {"role": "writer"}

    def test_a_processing_event_carries_the_role_of_its_current_state_only(self, base):
        _, events = _run(_role_manager(), _PIPELINE)
        processing = [
            e for e in events if e.event_type in ("pre_processing", "post_processing")
        ]
        # the first one runs in the greeting state (no role), the last in the role state
        assert processing[0].event_type == "pre_processing"
        assert "role" not in processing[0].data
        assert processing[-1].event_type == "post_processing"
        assert processing[-1].data == {"role": "writer"}

    def test_only_transition_and_processing_events_carry_one(self, base):
        _, events = _run(_role_manager(), _PIPELINE)
        carrying = {e.event_type for e in events if "role" in e.data}
        assert carrying == {"state_transition", "post_processing"}
        for event in events:
            if event.event_type in ("conversation_start", "conversation_end"):
                assert "role" not in event.data

    def test_a_transition_into_a_roleless_state_has_no_role_key(self, base):
        manager = _role_manager()
        both = copy.deepcopy(_PIPELINE)
        both["states"]["draft"]["transitions"] = [
            {"target_state": "done", "description": "finish", "priority": 100}
        ]
        both["states"]["done"] = {
            "id": "done",
            "description": "Wrap up",
            "purpose": "End",
            "response_instructions": "Say goodbye",
        }
        managed = manager.launch_fsm(fsm_json=both, model="m")
        conversation_id, _ = manager.start_conversation(managed.instance_id)
        manager.send_message(managed.instance_id, conversation_id, "go")
        manager.send_message(managed.instance_id, conversation_id, "more")
        events = list(
            reversed(manager.get_instance_collector(managed.instance_id).get_events())
        )
        into = {
            e.target_state: e.data for e in events if e.event_type == "state_transition"
        }
        assert into == {"draft": {"role": "writer"}, "done": {}}

    def test_the_global_collector_sees_the_same_role(self, base):
        manager = _role_manager()
        _run(manager, _PIPELINE)
        transitions = [
            e for e in manager.get_events(100) if e.event_type == "state_transition"
        ]
        assert [e.data for e in transitions] == [{"role": "writer"}]

    def test_a_run_with_no_role_has_exactly_the_events_it_always_had(self, base):
        manager = _manager()
        _, plain = _run(manager, _plain_pipeline())
        assert plain  # the flow ran
        for event in plain:
            assert "role" not in event.data
            assert "role" not in json.loads(event.model_dump_json())["data"]

    def test_a_role_changes_the_events_by_that_one_key_and_nothing_else(self, base):
        _, plain = _run(_manager(), _plain_pipeline())
        _, roled = _run(_role_manager(), _PIPELINE)

        def shape(events):
            out = []
            for e in events:
                if e.event_type == "instance_launched":
                    continue
                data = {k: v for k, v in e.data.items() if k != "role"}
                text = e.message.split(":")[0]  # the ids in a message differ per run
                out.append((e.event_type, e.source_state, e.target_state, text, data))
            return out

        assert shape(plain) == shape(roled)
        assert sum("role" in e.data for e in roled) == 2

    def test_the_events_route_lists_the_role_in_data(self, base):
        manager = _role_manager()
        managed, _ = _run(manager, _PIPELINE)
        configure(manager=manager)
        body = (
            TestClient(app).get(f"/api/instances/{managed.instance_id}/events").json()
        )
        events = body["events"] if isinstance(body, dict) else body
        roles = [e["data"]["role"] for e in events if "role" in e["data"]]
        assert roles == ["writer", "writer"]


def _fixed(calls: int, tokens: int = 10) -> ScriptedLLM:
    """A scripted interface whose meter reads a fixed usage."""
    counts = LLMCallCounts(
        calls=calls,
        prompt_tokens=tokens - 1,
        completion_tokens=1,
        total_tokens=tokens,
    )
    usage = LLMUsage(**counts.model_dump(), by_kind={"complete": counts})

    class Fixed(ScriptedLLM):
        def usage(self):
            return usage

    return Fixed()


def _fsm(manager, instance_id, base, catalog=None):
    from unittest import mock

    api = mock.MagicMock()
    api.get_llm_interface.return_value = base
    api.list_active_conversations.return_value = []
    managed = ManagedFSM(instance_id=instance_id, api=api)
    managed.roles = catalog
    manager._instances[instance_id] = managed
    return managed


class TestARoleCallCountsOnceInTheTotal:
    def test_the_base_calls_and_the_role_calls_are_summed_not_doubled(self):
        manager = _manager()
        _fsm(manager, "f1", _fixed(1), RoleCatalog({"writer": _fixed(2)}))
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 3
        assert usage.total_tokens == 20

    def test_a_real_run_counts_the_role_connection_beside_the_base(self, base):
        manager = _role_manager()
        _run(manager, _PIPELINE)
        usage = manager.get_metrics().usage
        # the greeting is the base's one call, the draft is the writer's one call
        assert usage is not None and usage.calls == 2

    def test_a_connection_under_two_names_counts_once(self):
        manager = _manager()
        shared = _fixed(2)
        _fsm(manager, "f1", _fixed(1), RoleCatalog({"a": shared, "b": shared}))
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 3

    def test_a_connection_that_is_the_apis_own_interface_counts_once(self):
        manager = _manager()
        own = _fixed(2)
        _fsm(manager, "f1", own, RoleCatalog({"writer": own}))
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 2

    def test_one_catalog_shared_by_the_manager_and_two_instances_counts_once(self):
        manager = _manager()
        catalog = RoleCatalog({"writer": _fixed(2)})
        manager.attach_roles(catalog)
        _fsm(manager, "f1", _fixed(1), catalog)
        _fsm(manager, "f2", _fixed(4), catalog)
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 1 + 4 + 2

    def test_the_ids_decide_not_the_connection_names(self):
        manager = _manager()
        # two DIFFERENT interfaces under one name each, equal in every value: two counts
        _fsm(
            manager,
            "f1",
            _fixed(1),
            RoleCatalog({"writer": _fixed(2), "editor": _fixed(2)}),
        )
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 5

    def test_a_catalog_with_nothing_built_adds_nothing(self):
        manager = _manager()
        catalog = RoleCatalog({"later": lambda: _fixed(9)})
        _fsm(manager, "f1", _fixed(1), catalog)
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 1
        assert catalog.built_interfaces() == ()  # reading the meter built nothing

    def test_the_meters_are_read_never_reset(self):
        manager = _manager()
        writer = _fixed(2)
        resets = []
        writer.reset_usage = lambda: resets.append(1)  # type: ignore[method-assign]
        _fsm(manager, "f1", _fixed(1), RoleCatalog({"writer": writer}))
        manager.get_metrics()
        assert resets == []

    def test_the_helper_reports_each_built_interface_with_its_id(self):
        writer = _fixed(2)
        found = catalog_usage(RoleCatalog({"a": writer, "b": writer}))
        assert [(i, u.calls) for i, u in found] == [(id(writer), 2)]
        assert catalog_usage(None) == []
        assert api_usage(object()) is None

    def test_the_monitors_metrics_carry_no_role_split_without_an_event_log(self):
        manager = _manager()
        _fsm(manager, "f1", _fixed(1), RoleCatalog({"writer": _fixed(2)}))
        usage = manager.get_metrics().usage
        assert usage is not None and usage.by_role == {}


class TestTheFoldsKeepRoleUsage:
    def test_ending_an_instance_does_not_lose_or_double_the_role_usage(self):
        manager = _manager()
        catalog = RoleCatalog({"writer": _fixed(2)})
        manager.attach_roles(catalog)
        _fsm(manager, "f1", _fixed(1), catalog)
        _fsm(manager, "f2", _fixed(4), catalog)
        before = manager.get_metrics().usage
        manager.end_instance("f1")
        after = manager.get_metrics().usage
        assert before is not None and after is not None
        assert before.calls == after.calls == 7

    def test_the_last_holder_of_a_catalog_folds_its_role_usage_when_it_ends(self):
        manager = _manager()
        _fsm(manager, "f1", _fixed(1), RoleCatalog({"writer": _fixed(2)}))
        _fsm(manager, "f2", _fixed(4))
        before = manager.get_metrics().usage
        manager.end_instance("f1")
        after = manager.get_metrics().usage
        assert before is not None and after is not None
        assert before.calls == after.calls == 7

    def test_an_interface_that_is_also_the_apis_own_is_folded_once(self):
        manager = _manager()
        own = _fixed(2)
        _fsm(manager, "f1", own, RoleCatalog({"writer": own}))
        manager.end_instance("f1")
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 2

    def test_a_replaced_catalog_nobody_holds_keeps_what_it_used(self):
        manager = _manager()
        manager.attach_roles(RoleCatalog({"writer": _fixed(3)}))
        usage = manager.get_metrics().usage  # read through the manager's own handle
        assert usage is not None and usage.calls == 3
        manager.attach_roles(RoleCatalog({"writer": ScriptedLLM()}))
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 3

    def test_a_catalog_attached_again_after_a_swap_is_counted_once(self):
        """Step 39.10b (B-03/C-06): the old fold counted a replaced catalog and then read it live
        again once it was re-attached."""
        manager = _manager()
        first = RoleCatalog({"writer": _fixed(5)})
        manager.attach_roles(first)
        assert manager.get_metrics().usage.calls == 5
        manager.attach_roles(RoleCatalog({"writer": ScriptedLLM()}))
        assert manager.get_metrics().usage.calls == 5
        manager.attach_roles(first)
        assert manager.get_metrics().usage.calls == 5
        manager.attach_roles(first)  # the same one again changes nothing
        assert manager.get_metrics().usage.calls == 5

    def test_many_attaches_hold_a_bounded_table_and_the_total_does_not_move(self):
        """R2-06: every replaced catalog was kept for the life of the process."""
        from fsm_llm.monitor.constants import MAX_RETIRED_ROLE_CATALOGS

        manager = _manager()
        for _ in range(2000):
            manager.attach_roles(RoleCatalog({"writer": _fixed(1)}))
            assert len(manager._retired_roles) <= MAX_RETIRED_ROLE_CATALOGS
        # 1999 replaced catalogs used one call each and the current one is read live
        assert manager.get_metrics().usage.calls == 2000

    def test_a_shared_interface_is_counted_once_across_an_eviction(self):
        from fsm_llm.monitor.constants import MAX_RETIRED_ROLE_CATALOGS

        manager = _manager()
        shared = _fixed(4)
        for _ in range(MAX_RETIRED_ROLE_CATALOGS + 3):
            manager.attach_roles(RoleCatalog({"writer": shared}))
        assert manager.get_metrics().usage.calls == 4

    def test_a_catalog_an_instance_holds_is_never_evicted(self):
        from fsm_llm.monitor.constants import MAX_RETIRED_ROLE_CATALOGS

        manager = _manager()
        held = RoleCatalog({"writer": _fixed(7)})
        manager.attach_roles(held)
        _fsm(manager, "f1", _fixed(0), held)
        for _ in range(MAX_RETIRED_ROLE_CATALOGS * 2):
            manager.attach_roles(RoleCatalog({"writer": _fixed(1)}))
        assert id(held) in manager._retired_roles
        assert manager.get_metrics().usage.calls == 7 + MAX_RETIRED_ROLE_CATALOGS * 2

    def test_two_threads_replacing_one_catalog_count_it_once(self, monkeypatch):
        import threading

        from fsm_llm.monitor.instance_manager import manager as manager_mod

        manager = _manager()
        first = RoleCatalog({"writer": _fixed(5)})
        manager.attach_roles(first)
        barrier = threading.Barrier(2)
        real = manager_mod.catalog_usage

        def meet(
            catalog,
        ):  # both attaches would have read `first` before either swapped it
            out = real(catalog)
            if catalog is first:
                try:
                    barrier.wait(0.5)
                except threading.BrokenBarrierError:
                    pass
            return out

        monkeypatch.setattr(manager_mod, "catalog_usage", meet)
        threads = [
            threading.Thread(
                target=manager.attach_roles, args=(RoleCatalog({"w": ScriptedLLM()}),)
            )
            for _ in range(2)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        monkeypatch.setattr(manager_mod, "catalog_usage", real)
        assert manager.get_metrics().usage.calls == 5

    def test_ending_the_last_instance_of_a_replaced_catalog_does_not_count_it_twice(
        self,
    ):
        manager = _manager()
        old = RoleCatalog({"writer": _fixed(3)})
        manager.attach_roles(old)
        _fsm(manager, "f1", _fixed(1), old)
        manager.attach_roles(RoleCatalog({"writer": ScriptedLLM()}))
        manager.end_instance("f1")
        assert manager.get_metrics().usage.calls == 4

    def test_a_replaced_catalog_a_live_instance_holds_is_not_folded_twice(self):
        manager = _manager()
        old = RoleCatalog({"writer": _fixed(3)})
        manager.attach_roles(old)
        _fsm(manager, "f1", _fixed(1), old)
        manager.attach_roles(RoleCatalog({"writer": ScriptedLLM()}))
        usage = manager.get_metrics().usage
        assert usage is not None and usage.calls == 4


def _spans(event: MonitorEvent):
    pytest.importorskip("opentelemetry.sdk.trace")
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
        InMemorySpanExporter,
    )

    from fsm_llm.monitor.otel import OTELExporter

    memory = InMemorySpanExporter()
    exporter = OTELExporter(service_name="t", exporter=memory)
    try:
        exporter._route_event(event)
        exporter._provider.force_flush()
        return list(memory.get_finished_spans())
    finally:
        exporter.shutdown()


class TestTheSpanAttribute:
    @pytest.mark.parametrize("kind", ["state_transition", "post_processing"])
    def test_an_event_with_a_role_exports_it(self, kind):
        (span,) = _spans(
            MonitorEvent(
                event_type=kind,
                conversation_id="c1",
                source_state="a",
                target_state="b",
                data={"role": "writer"},
            )
        )
        assert span.attributes["fsm_llm.role"] == "writer"

    @pytest.mark.parametrize("kind", ["state_transition", "pre_processing"])
    def test_an_event_without_one_exports_no_attribute(self, kind):
        (span,) = _spans(MonitorEvent(event_type=kind, conversation_id="c1"))
        assert "fsm_llm.role" not in span.attributes

    @pytest.mark.parametrize("bad", [7, "", None, ["x"]])
    def test_a_role_that_is_not_a_name_is_not_exported(self, bad):
        (span,) = _spans(
            MonitorEvent(
                event_type="state_transition",
                conversation_id="c1",
                data={"role": bad},
            )
        )
        assert "fsm_llm.role" not in span.attributes

    def test_the_other_attributes_are_what_they_were(self):
        (span,) = _spans(
            MonitorEvent(
                event_type="state_transition",
                conversation_id="c1",
                source_state="a",
                target_state="b",
                data={"role": "writer"},
            )
        )
        assert dict(span.attributes) == {
            "fsm_llm.conversation_id": "c1",
            "fsm_llm.source_state": "a",
            "fsm_llm.target_state": "b",
            "fsm_llm.event_type": "state_transition",
            "fsm_llm.role": "writer",
        }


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
                "purpose": "a",
                "response_instructions": "hi",
                "transitions": [{"target_state": "b", "description": "go"}],
            },
            "b": {
                "id": "b",
                "description": "b",
                "purpose": "b",
                "response_instructions": "bye",
                **({"role": "r"} if role else {}),
            },
        },
    }


class TestAPushedChildIsNotLabelledWithTheParentsRole:
    """Step 39.14 (B-04): the map of state id to role is the launched definition's, so only the
    frames of that definition read it; a pushed child with a state of the same id wears nothing."""

    def _events(self, push_child):
        from fsm_llm.monitor.collector import EventCollector
        from fsm_llm.monitor.instance_manager.handlers import (
            register_monitor_handlers,
        )

        parent = _two_state_fsm("Parent", role=True)
        api = API.from_definition(
            parent, llm_interface=ScriptedLLM([], default_response="ok")
        )
        collector = EventCollector()
        register_monitor_handlers(api, collector, {"b": "r"})
        conversation_id, _ = api.start_conversation()
        if push_child:
            api.push_fsm(conversation_id, _two_state_fsm("Child", role=False))
        api.converse("go", conversation_id)
        return [
            e
            for e in collector.get_events()
            if e.event_type in ("state_transition", "pre_processing", "post_processing")
        ]

    def test_the_root_frame_still_carries_its_role(self):
        events = self._events(push_child=False)
        assert any(e.data == {"role": "r"} for e in events)

    def test_a_child_frame_with_the_same_state_id_carries_none(self):
        events = self._events(push_child=True)
        assert events and all("role" not in e.data for e in events)

    def test_with_a_definition_a_context_that_names_none_gets_no_role(self):
        from fsm_llm.monitor.collector import EventCollector

        collector = EventCollector()
        callbacks = collector.create_handler_callbacks({"b": "r"}, "fsm_X")
        context = {"_conversation_id": "c"}
        callbacks["PRE_TRANSITION"](
            context, "a", "b"
        )  # no `_fsm_id`: it cannot be told
        callbacks["PRE_TRANSITION"]({**context, "_fsm_id": "fsm_Y"}, "a", "b")
        callbacks["PRE_TRANSITION"]({**context, "_fsm_id": "fsm_X"}, "a", "b")
        by_age = list(reversed(collector.get_events()))
        assert [e.data for e in by_age] == [{}, {}, {"role": "r"}]
