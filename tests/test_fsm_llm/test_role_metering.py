"""Metering of role connections (plan 32019baf, step 13).

A role that names a model is served by a connection of the host's ``RoleCatalog``: a second
interface with its own meter. Three readers must see it and one must not:

- ``RoleCatalog.usage()`` reports it (and ``built_interfaces()`` lists it, once per object);
- the outage watch of ``settle`` (``runtime.usage.watch_provider_errors(..., more=)``) counts the
  errors of the role interfaces beside the API's own, so a provider outage on a role connection
  is an outage;
- the usage fold of the event log (``usage_by_role``) groups a call by the ``role`` label of its
  ``llm/request`` (these rows fold hand-built events; the label of a real log is proven in
  ``test_event_log_role.py``);
- the API's own meter does NOT absorb a role call: ``api.llm_interface.usage()`` counts the base
  interface only, and the two sums are never added.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.core.definitions import LLMUsage
from fsm_llm.llm.usage import _meter_of
from fsm_llm.runtime.constants import USAGE_UNATTRIBUTED_ROLE
from fsm_llm.runtime.usage import (
    usage_by_purpose,
    usage_by_role,
    usage_from_events,
    watch_provider_errors,
)
from fsm_llm.testing import ScriptedLLM


def _request(seq: int, role: Any = None, *, call_type: str = "response_generation"):
    event: dict[str, Any] = {
        "type": "llm/request",
        "seq": seq,
        "call_type": call_type,
        "purpose": "reply",
    }
    if role is not None:
        event["role"] = role
    return event


def _response(seq: int, request_seq: Any, tokens: int = 3, **extra: Any):
    return {
        "type": "llm/response",
        "seq": seq,
        "request_seq": request_seq,
        "call_type": "response_generation",
        "purpose": "reply",
        "prompt_tokens": tokens,
        "completion_tokens": tokens,
        "total_tokens": 2 * tokens,
        **extra,
    }


def _error(seq: int, request_seq: Any):
    return {
        "type": "provider/error",
        "seq": seq,
        "request_seq": request_seq,
        "call_type": "response_generation",
        "purpose": "reply",
    }


class TestUsageByRole:
    def test_a_call_is_counted_under_the_role_of_its_request(self) -> None:
        events = [
            _request(1, "writer"),
            _response(2, 1, tokens=5),
            _request(3, "reviewer"),
            _error(4, 3),
            _request(5),
            _response(6, 5, tokens=1),
            _request(7, "writer"),
            _response(8, 7, tokens=2),
        ]
        by_role = usage_by_role(events)
        assert set(by_role) == {"writer", "reviewer", USAGE_UNATTRIBUTED_ROLE}
        assert (by_role["writer"].calls, by_role["writer"].total_tokens) == (2, 14)
        assert (by_role["reviewer"].calls, by_role["reviewer"].errors) == (1, 1)
        assert (
            by_role[USAGE_UNATTRIBUTED_ROLE].calls,
            by_role[USAGE_UNATTRIBUTED_ROLE].total_tokens,
        ) == (1, 2)

    def test_a_role_call_is_never_also_in_the_unattributed_bucket(self) -> None:
        events = [_request(1, "writer"), _response(2, 1)]
        by_role = usage_by_role(events)
        assert by_role["writer"].calls == 1
        assert USAGE_UNATTRIBUTED_ROLE not in by_role

    def test_the_buckets_sum_to_the_one_fold_of_the_same_events(self) -> None:
        events = [
            _request(1, "writer"),
            _response(2, 1, tokens=4),
            _request(3, "reviewer"),
            _error(4, 3),
            _request(5),
            _response(6, 5),
            _response(7, 99),  # an outcome whose request is not in the events
        ]
        whole = usage_from_events(events)
        buckets = usage_by_role(events).values()
        assert sum(b.calls for b in buckets) == whole.calls
        assert sum(b.errors for b in buckets) == whole.errors
        assert sum(b.total_tokens for b in buckets) == whole.total_tokens
        # the same events by purpose sum the same way: one source, three groupings
        assert sum(b.calls for b in usage_by_purpose(events).values()) == whole.calls

    def test_an_old_log_with_no_role_label_is_all_unattributed(self) -> None:
        events = [_request(1), _response(2, 1), _request(3), _error(4, 3)]
        by_role = usage_by_role(events)
        assert set(by_role) == {USAGE_UNATTRIBUTED_ROLE}
        assert (by_role[USAGE_UNATTRIBUTED_ROLE].calls) == 2

    @pytest.mark.parametrize("label", ["", "9lives", "a/b", "x" * 101, 7, ["w"], {}])
    def test_a_label_that_is_not_a_role_name_is_unattributed(self, label: Any) -> None:
        by_role = usage_by_role([_request(1, label), _response(2, 1)])
        assert set(by_role) == {USAGE_UNATTRIBUTED_ROLE}

    def test_a_response_with_no_link_is_unattributed(self) -> None:
        events = [_request(1, "writer"), _response(2, None), _response(3, "1")]
        by_role = usage_by_role(events)
        assert by_role[USAGE_UNATTRIBUTED_ROLE].calls == 2
        assert "writer" not in by_role

    def test_the_other_folds_ignore_the_label(self) -> None:
        with_role = [_request(1, "writer"), _response(2, 1, tokens=4)]
        without = [_request(1), _response(2, 1, tokens=4)]
        assert usage_from_events(with_role) == usage_from_events(without)
        assert usage_by_purpose(with_role) == usage_by_purpose(without)


def _fail(llm: ScriptedLLM, kind: str = "extract") -> None:
    _meter_of(llm).record_error(kind)


class _Duck:
    """An interface with its own ``usage()`` and no ledger."""

    def __init__(self) -> None:
        self.errors = 0

    def usage(self) -> LLMUsage:
        return LLMUsage(errors=self.errors)


class TestBuiltInterfaces:
    def test_one_entry_per_object_and_only_the_built_ones(self) -> None:
        shared, other = ScriptedLLM(), ScriptedLLM()
        built: list[int] = []

        def lazy() -> ScriptedLLM:
            built.append(1)
            return ScriptedLLM()

        catalog = RoleCatalog({"a": shared, "b": shared, "c": other, "d": lazy})
        assert set(map(id, catalog.built_interfaces())) == {id(shared), id(other)}
        assert len(catalog.built_interfaces()) == 2
        assert built == []  # listing never calls a factory
        made = catalog.interface("d")
        assert id(made) in set(map(id, catalog.built_interfaces()))
        assert len(catalog.built_interfaces()) == 3

    def test_an_empty_catalog_lists_nothing(self) -> None:
        assert RoleCatalog().built_interfaces() == ()


class TestTheOutageWatchCoversRoleInterfaces:
    def test_an_error_on_a_role_connection_is_counted(self) -> None:
        base, role_llm = ScriptedLLM(), ScriptedLLM()
        catalog = RoleCatalog({"w": role_llm})
        read = watch_provider_errors(
            base, None, "root", 0, more=catalog.built_interfaces
        )
        assert read() == 0
        _fail(role_llm)
        assert read() == 1
        _fail(base)
        assert read() == 2

    def test_without_the_catalog_the_role_error_is_missed(self) -> None:
        base, role_llm = ScriptedLLM(), ScriptedLLM()
        read = watch_provider_errors(base, None, "root", 0)
        _fail(role_llm)
        assert read() == 0  # the documented limit the catalog argument removes

    def test_errors_from_before_the_position_are_not_counted(self) -> None:
        base, role_llm = ScriptedLLM(), ScriptedLLM()
        _fail(role_llm)
        _fail(role_llm)
        catalog = RoleCatalog({"w": role_llm})
        read = watch_provider_errors(
            base, None, "root", 0, more=catalog.built_interfaces
        )
        assert read() == 0
        _fail(role_llm)
        assert read() == 1

    def test_a_reset_of_a_role_meter_in_the_middle_loses_nothing(self) -> None:
        base, role_llm = ScriptedLLM(), ScriptedLLM()
        catalog = RoleCatalog({"w": role_llm})
        read = watch_provider_errors(
            base, None, "root", 0, more=catalog.built_interfaces
        )
        _fail(role_llm)
        role_llm.reset_usage()
        _fail(role_llm)
        assert read() == 2

    def test_one_object_under_two_names_or_also_the_base_counts_once(self) -> None:
        base, role_llm = ScriptedLLM(), ScriptedLLM()
        catalog = RoleCatalog({"a": role_llm, "b": role_llm, "c": base})
        read = watch_provider_errors(
            base, None, "root", 0, more=catalog.built_interfaces
        )
        _fail(role_llm)
        _fail(base)
        assert read() == 2

    def test_a_connection_built_after_the_position_counts_from_zero(self) -> None:
        base, made = ScriptedLLM(), []

        def factory() -> ScriptedLLM:
            made.append(ScriptedLLM())
            return made[0]

        catalog = RoleCatalog({"w": factory})
        read = watch_provider_errors(
            base, None, "root", 0, more=catalog.built_interfaces
        )
        assert read() == 0  # nothing built yet
        catalog.interface("w")  # built by the first use inside the run
        _fail(made[0])
        assert read() == 1

    def test_a_connection_with_its_own_usage_is_read_by_its_own_count(self) -> None:
        base, duck = ScriptedLLM(), _Duck()
        duck.errors = 4
        read = watch_provider_errors(base, None, "root", 0, more=lambda: [duck])
        assert read() == 0
        duck.errors = 6
        assert read() == 2

    def test_a_connection_with_no_meter_adds_nothing_and_breaks_nothing(self) -> None:
        base = ScriptedLLM()
        read = watch_provider_errors(base, None, "root", 0, more=lambda: [object()])
        _fail(base)
        assert read() == 1

    def test_a_role_meter_that_raises_at_read_time_adds_zero_and_the_rest_count(
        self,
    ) -> None:
        """B-06: each meter is read on its own. Kills: one ``try`` around the sum (the own
        interface's 3 errors read as 0 when a role connection's ``usage()`` failed)."""

        class Flaky(_Duck):
            broken = False

            def usage(self) -> LLMUsage:
                if self.broken:
                    raise RuntimeError("meter unavailable")
                return super().usage()

        own, flaky, fine = _Duck(), Flaky(), _Duck()
        read = watch_provider_errors(own, None, "root", 0, more=lambda: [flaky, fine])
        own.errors, fine.errors = 3, 2
        flaky.broken = True
        assert read() == 5
        flaky.broken = False
        flaky.errors = 1
        assert read() == 6  # it counts again once its meter can be read

    def test_a_catalog_that_raises_adds_nothing(self) -> None:
        base = ScriptedLLM()

        def broken() -> list[object]:
            raise RuntimeError("no")

        read = watch_provider_errors(base, None, "root", 0, more=broken)
        _fail(base)
        assert read() == 1

    def test_no_more_is_the_old_behaviour(self) -> None:
        duck = _Duck()
        read = watch_provider_errors(duck, None, "root", 0)
        duck.errors = 3
        assert read() == 3
        assert watch_provider_errors(object(), None, "root", 0)() == 0


def _fsm() -> dict[str, Any]:
    def state(sid: str, **fields: Any) -> dict[str, Any]:
        return {"id": sid, "description": sid, "purpose": sid, **fields}

    return {
        "name": "Meter",
        "description": "one plain state then one that wears a role with a model",
        "initial_state": "plain",
        "roles": {"ra": {"model": "conn_a", "persona": "Speaker A"}},
        "states": {
            "plain": state(
                "plain",
                response_instructions="Greet",
                field_extractions=[
                    {
                        "field_name": "name",
                        "field_type": "str",
                        "extraction_instructions": "the name",
                    }
                ],
                transitions=[
                    {
                        "target_state": "talk",
                        "description": "named",
                        "conditions": [
                            {
                                "description": "name known",
                                "requires_context_keys": ["name"],
                                "logic": {"!=": [{"var": "name"}, ""]},
                            }
                        ],
                    }
                ],
            ),
            "talk": state(
                "talk",
                role="ra",
                response_instructions="Talk",
                transitions=[
                    {
                        "target_state": "end",
                        "description": "never",
                        "conditions": [
                            {"description": "never", "logic": {"==": [1, 2]}}
                        ],
                    }
                ],
            ),
            "end": state("end", response_instructions="Bye"),
        },
    }


def _scripted(text: str) -> ScriptedLLM:
    return ScriptedLLM(extraction_data={"name": "Ada"}, default_response=text)


class TestARoleCallIsMeteredOnItsOwnConnection:
    def _walk(self) -> tuple[API, RoleCatalog, ScriptedLLM, ScriptedLLM]:
        base, conn = _scripted("base says"), _scripted("role says")
        catalog = RoleCatalog({"conn_a": conn})
        api = API.from_definition(_fsm(), llm_interface=base, roles=catalog)
        cid, _ = api.start_conversation()
        api.converse("I am Ada", cid)  # plain -> talk: the reply is the role's
        api.converse("more", cid)
        return api, catalog, base, conn

    def test_the_role_call_appears_in_the_catalog_usage(self) -> None:
        _api, catalog, _base, conn = self._walk()
        assert conn.usage().calls > 0
        assert catalog.usage().calls == conn.usage().calls > 0

    def test_the_api_meter_counts_the_base_calls_only(self) -> None:
        api, catalog, base, _conn = self._walk()
        own = api.llm_interface.usage()
        assert api.llm_interface is base
        # the base served the greeting and the extraction of the plain state; the role
        # connection served the two replies of the state that wears the role
        assert (
            own.calls,
            own.by_kind["generate"].calls,
            own.by_kind["extract"].calls,
        ) == (
            2,
            1,
            1,
        )
        assert [n for n, _ in base.call_history] == [
            "generate_response",
            "extract_field",
        ]
        assert catalog.usage().calls == 2
        assert catalog.usage().by_kind["generate"].calls == 2
        # two sources, never added by a reader: the role calls are in the catalog sum only
        assert own.calls + catalog.usage().calls == 4

    def test_a_conversation_with_no_role_reads_zero_from_the_catalog(self) -> None:
        base, conn = _scripted("b"), _scripted("c")
        definition = _fsm()
        for state in definition["states"].values():
            state.pop("role", None)
        definition.pop("roles")
        catalog = RoleCatalog({"conn_a": conn})
        api = API.from_definition(definition, llm_interface=base, roles=catalog)
        cid, _ = api.start_conversation()
        api.converse("I am Ada", cid)
        assert catalog.usage().calls == 0
        assert conn.usage().calls == 0
        assert base.usage().calls > 0


class TestARoleNameTheLoaderAcceptsIsAttributed:
    """The fold and the loader share ONE rule (``is_role_name``): a role named with a leading
    underscore, or 100 characters long, is a legal role and must not fall in the unattributed
    bucket (``ROLE_NAME_PATTERN`` is the narrower connection-name rule)."""

    @pytest.mark.parametrize("name", ["_hidden", "r" * 100, "Writer_2"])
    def test_a_legal_role_name_is_a_bucket(self, name: str) -> None:
        by_role = usage_by_role([_request(1, name), _response(2, 1)])
        assert set(by_role) == {name}
