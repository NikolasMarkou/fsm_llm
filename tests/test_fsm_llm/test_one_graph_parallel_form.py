"""The ``parallel`` state form, version 1: what core loads and refuses (plan e2f26d0e, step 9.1).

A parallel state applies several tools at once: ``branches`` (a fixed list of calls) or ``map``
(one call per item of a context list), joined into one record. Core only LOADS it; this file
pins the shape, the bounds, the loader's edge rule (the call kind's), the version tier and the
model-origin refusals. The engine's side is ``test_one_graph_parallel.py``. Offline.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.limits import (
    PARALLEL_MAX_BRANCHES,
    PARALLEL_MAX_CONCURRENCY,
)
from tests.state_shapes import raw_state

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
        "parallel": _parallel() if config is None else config,
        "transitions": [
            _edge("done", 1, {"==": [_STATUS, "ok"]}),
            _edge("apology", 2, {"in": [_STATUS, ["failed", "aborted"]]}),
        ],
    }
    work = raw_state({**work, **state})
    return {
        "name": "Fan",
        "description": "One parallel state",
        "initial_state": "work",
        "states": {
            "work": work,
            "done": {
                "id": "done",
                "description": "d",
                "conversation": {
                    "purpose": "p",
                },
            },
            "apology": {
                "id": "apology",
                "description": "a",
                "conversation": {
                    "purpose": "p",
                },
            },
        },
    }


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
