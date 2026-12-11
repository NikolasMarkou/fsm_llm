"""The ``parallel`` state form, version 1: what core loads and refuses (plan e2f26d0e, step 9.1).

A parallel state applies several tools at once: ``branches`` (a fixed list of calls) or ``map``
(one call per item of a context list), joined into one record. Core only LOADS it; this file
pins the shape, the bounds, the loader's edge rule (the call kind's), the version tier and the
model-origin refusals. The engine's side is ``test_one_graph_parallel.py``. Offline.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm.core.definitions import FSMDefinition, ParallelStateConfig
from fsm_llm.core.definitions.arrival import (
    definition_counts_visits,
    definition_reads_visits,
)
from fsm_llm.core.definitions.limits import (
    PARALLEL_MAX_BRANCHES,
    PARALLEL_MAX_CONCURRENCY,
)
from fsm_llm.core.definitions.schema import newer_fields
from fsm_llm.core.state_kinds import get_kind, kind_of
from fsm_llm.core.verify.flow import analyze_data_flow
from fsm_llm.synthesis import SynthesisPolicy
from fsm_llm.synthesis.policy import check_policy

_STATUS = {"var": "parallel_result.status"}


def _edge(target: str, priority: int, logic: Any) -> dict[str, Any]:
    return {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
        "conditions": [
            {
                "description": "gate",
                "requires_context_keys": ["parallel_result"],
                "logic": logic,
            }
        ],
    }


def _map(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "over": "queries",
        "target": "search",
        "inputs": {"query": {"var": "item"}},
    }
    config.update(overrides)
    return config


def _parallel(**overrides: Any) -> dict[str, Any]:
    config: dict[str, Any] = {
        "map": _map(),
        "returns": {"hits": "value"},
        "on_failure": "apology",
    }
    config.update(overrides)
    return config


def _definition(config: dict[str, Any] | None = None, **state: Any) -> dict[str, Any]:
    work: dict[str, Any] = {
        "id": "work",
        "description": "Search all",
        "purpose": "Run the searches",
        "parallel": _parallel() if config is None else config,
        "transitions": [
            _edge("done", 1, {"==": [_STATUS, "ok"]}),
            _edge("apology", 2, {"in": [_STATUS, ["failed", "aborted"]]}),
        ],
    }
    work.update(state)
    return {
        "name": "Fan",
        "description": "One parallel state",
        "initial_state": "work",
        "states": {
            "work": work,
            "done": {"id": "done", "description": "d", "purpose": "p"},
            "apology": {"id": "apology", "description": "a", "purpose": "p"},
        },
    }


class TestLoads:
    def test_a_map_loads_and_the_state_is_of_the_parallel_kind(self):
        state = FSMDefinition(**_definition()).states["work"]
        assert state.kind == "parallel"
        assert kind_of(state) is get_kind("parallel")
        assert isinstance(state.parallel, ParallelStateConfig)
        assert state.parallel.max_concurrency == 4
        assert state.parallel.result_key == "parallel_result"

    def test_branches_load_and_each_is_a_call_application(self):
        config = _parallel(
            map=None,
            branches=[
                {"target": "a", "inputs": ["topic"]},
                {"choose": {"key": "picked", "targets": ["b", "c"]}},
            ],
        )
        del config["map"]
        state = FSMDefinition(**_definition(config)).states["work"]
        assert [b.target for b in state.parallel.branches] == ["a", None]
        assert state.parallel.reads == ("topic", "picked")

    def test_the_item_is_the_overlay_of_a_map_and_never_a_key_it_reads(self):
        parallel = FSMDefinition(**_definition()).states["work"].parallel
        assert parallel.reads == ("queries",)
        string_form = _parallel(map=_map(inputs="item.args"))
        assert FSMDefinition(**_definition(string_form)).states[
            "work"
        ].parallel.reads == ("queries",)

    def test_a_map_choose_reads_its_key_from_the_item_not_from_the_context(self):
        config = _parallel(
            map=_map(target=None, choose={"key": "tool", "targets": ["a", "b"]})
        )
        del config["map"]["target"]
        parallel = FSMDefinition(**_definition(config)).states["work"].parallel
        assert parallel.reads == ("queries",)

    def test_a_definition_that_omits_it_keeps_its_dump(self):
        dump = FSMDefinition(**_definition()).model_dump(exclude_defaults=True)
        assert "parallel" in dump["states"]["work"]
        done = dump["states"]["done"]
        assert "parallel" not in done

    def test_a_branch_input_that_reads_visits_makes_the_definition_count_visits(self):
        config = _parallel(
            map=None,
            branches=[{"target": "a", "inputs": {"n": {"var": "visits.work"}}}],
        )
        del config["map"]
        assert definition_counts_visits(FSMDefinition(**_definition(config)))
        assert not definition_counts_visits(FSMDefinition(**_definition()))
        # plan 9ee64bbc D-019: a branch input expression is a READ of the counter
        assert definition_reads_visits(FSMDefinition(**_definition(config)))
        assert not definition_reads_visits(FSMDefinition(**_definition()))


def _refusals() -> list[tuple[str, dict[str, Any]]]:
    big = [{"target": f"t{i}"} for i in range(PARALLEL_MAX_BRANCHES + 1)]
    return [
        ("both", _parallel(branches=[{"target": "a"}])),
        ("neither", {"on_failure": "apology"}),
        ("empty branches", {"branches": [], "on_failure": "apology"}),
        ("too many branches", {"branches": big, "on_failure": "apology"}),
        ("concurrency 0", _parallel(max_concurrency=0)),
        (
            "concurrency over cap",
            _parallel(max_concurrency=PARALLEL_MAX_CONCURRENCY + 1),
        ),
        ("concurrency bool", _parallel(max_concurrency=True)),
        ("concurrency text", _parallel(max_concurrency="2")),
        ("returns other output", _parallel(returns={"hits": "value.first"})),
        ("returns internal key", _parallel(returns={"_hits": "value"})),
        ("result key is a read", _parallel(result_key="queries")),
        ("result key is a return", _parallel(result_key="hits")),
        ("unknown key", _parallel(retries=3)),
        ("map without over", _parallel(map={"target": "search"})),
        ("map secret over", _parallel(map=_map(over="api_token"))),
        (
            "map both target and choose",
            _parallel(map=_map(choose={"key": "t", "targets": ["a"]})),
        ),
        (
            "branch with no target",
            {"branches": [{"inputs": ["a"]}], "on_failure": "apology"},
        ),
        ("on_failure not a target", _parallel(on_failure="done_elsewhere")),
    ]


class TestRefusals:
    @pytest.mark.parametrize(
        ("label", "config"), _refusals(), ids=lambda v: str(v)[:30]
    )
    def test_a_bad_shape_does_not_load(self, label, config):
        with pytest.raises((ValidationError, ValueError)):
            FSMDefinition(**_definition(config))

    def test_a_state_cannot_hold_a_call_and_a_parallel(self):
        data = _definition(call={"target": "x", "on_failure": "apology"})
        with pytest.raises(ValueError, match="parallel state cannot also declare"):
            FSMDefinition(**data)

    def test_a_parallel_state_declares_no_extraction_and_no_role(self):
        with pytest.raises(ValueError, match="cannot also declare"):
            FSMDefinition(**_definition(required_context_keys=["x"]))
        data = _definition(role="r")
        data["roles"] = {"r": {"persona": "p"}}
        with pytest.raises(ValueError, match="role"):
            FSMDefinition(**data)


class TestTheEdgeRuleIsTheCallKinds:
    def test_an_edge_that_fires_before_the_fan_out_has_a_result_is_refused(self):
        data = _definition()
        data["states"]["work"]["transitions"][0] = _edge(
            "done", 1, {"!=": [_STATUS, "ok"]}
        )
        with pytest.raises(ValueError, match="fires before the branches"):
            FSMDefinition(**data)

    def test_the_failure_edge_must_pass_for_failed_and_aborted(self):
        data = _definition()
        data["states"]["work"]["transitions"][1]["conditions"][0]["logic"] = {
            "==": [_STATUS, "failed"]
        }
        with pytest.raises(ValueError, match="no transition to 'apology' fires"):
            FSMDefinition(**data)

    def test_the_failure_edge_must_win_outright(self):
        rival = _edge("done", 1, {"in": [_STATUS, ["ok", "failed", "aborted"]]})
        data = _definition()
        data["states"]["work"]["transitions"][0] = rival
        with pytest.raises(ValueError, match="wins over the failure edge"):
            FSMDefinition(**data)
        rival["priority"] = 2
        with pytest.raises(ValueError, match="ties with the transition"):
            FSMDefinition(**data)

    def test_a_return_key_may_not_be_a_result_key(self):
        data = _definition(_parallel(returns={"parallel_result": "value"}))
        with pytest.raises(ValueError):
            FSMDefinition(**data)


class TestTheVersionTier:
    def test_parallel_is_a_5_0_field_and_an_older_declared_version_is_reported(self):
        data = _definition()
        data["version"] = "4.4"
        findings = newer_fields(FSMDefinition(**data))
        assert {(f.model, f.field) for f in findings} >= {("State", "parallel")}

    def test_the_default_version_reports_nothing(self):
        assert newer_fields(FSMDefinition(**_definition())) == ()


class TestDataFlow:
    def test_the_item_is_no_undeclared_input_and_the_list_key_is(self):
        definition = FSMDefinition(**_definition())
        codes = {f.code: f for f in analyze_data_flow(definition)}
        assert "undeclared-input" in codes
        assert "queries" in codes["undeclared-input"].message
        assert "item" not in codes["undeclared-input"].message
        assert not analyze_data_flow(definition, inputs=["queries"])

    def test_the_returned_key_counts_as_produced(self):
        data = _definition()
        data["states"]["done"]["required_context_keys"] = ["hits"]
        definition = FSMDefinition(**data)
        assert not [
            f
            for f in analyze_data_flow(definition, inputs=["queries"])
            if "hits" in f.message
        ]


class TestModelOrigin:
    @pytest.mark.parametrize(
        "config",
        [
            _parallel(),
            {},
            {"branches": []},
            {"branches": [5]},
            {"map": "x"},
            {"map": {"over": "xs"}},
        ],
        ids=["good", "empty", "no branches", "bad branch", "bad map", "no target"],
    )
    def test_g5_refuses_any_parallel_state_whatever_its_shape(self, config):
        data = copy.deepcopy(_definition())
        data["states"]["work"]["parallel"] = config
        codes = [f.code for f in check_policy(data, SynthesisPolicy())]
        assert "call-state" in codes
