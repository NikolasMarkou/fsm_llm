"""Scripted ``rewoo`` runs compared between the handler agent and the graph (plan 86494fb1, step 2).

``rewoo`` ran on three library handlers until step 2 and runs as a handler-free graph template since.
What the handler agent did on each row of ``ROWS`` is kept as DATA in
``tests/fixtures/executables/rewoo_handler_rows.json``, written ONCE from commit fdbb00c2 (the parent of
step 2) by the one-off script ``step2-freeze.py`` of the plan directory. No command of this tree rewrites
it and nothing may edit it by hand to make a graph run pass: a difference is a graph that behaves
otherwise.

Interface contract:

- ``ROWS: dict[str, Row]``: one scripted scenario each (plan, tools, ``max_iterations``, run context).
- ``run(name, build=None) -> dict``: a fresh agent (``REWOOAgent`` unless *build* says otherwise) run
  once. Returns ``{"status", "stop_reason", "answer", "calls" (what the user tools received), "trace",
  "context" (the result's public context without ``call_result``), "reply" (the normalised solve
  request or None)}``; a run that raised gives ``{"raised": <type name>, "calls": [...]}``.
- ``recorded(name) -> dict``: the frozen row; ``KeyError`` for a row the freeze never ran.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.core.definitions import FieldExtractionResponse
from fsm_llm.engine.context import CancelToken, RunBudget, RunContext
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.pattern_runs import RewooOnAgent
from tests.test_fsm_llm.kind_corpus import _frozen_today

PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "executables"
    / "rewoo_handler_rows.json"
)
TASK = "Find the alpha thing, then report it"

#: A 20,000 character tool input the model wrote around a reference to the first result.
LONG_INPUT = "start #E1 " + "q" * 20_000 + " end"


def _step(n: Any, tool: str, value: Any, text: str = "") -> dict[str, Any]:
    return {
        "plan_id": n,
        "tool_name": tool,
        "tool_input": value,
        "description": text or f"step {n}",
    }


class PlanModel(runs.ScriptedModel):
    """The scripted model with a given plan; ``cut`` gives the plan field back cut off."""

    def __init__(self, plan: Any, *, cut: bool = False) -> None:
        super().__init__()
        self.plan = plan
        self.cut = cut

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        if request.field_name != "plan_blueprint":
            return super().extract_field(request)
        self._note("extract_field", request)
        if self.plan is None:
            return FieldExtractionResponse(
                field_name=request.field_name,
                value=None,
                confidence=0.0,
                reasoning="none",
                is_valid=False,
                validation_error="Extraction produced no usable value",
                truncated=self.cut,
            )
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=self.plan,
            confidence=0.9,
            reasoning="m",
            is_valid=True,
            truncated=self.cut,
        )


def tools(calls: list[Any], *, cancel: CancelToken | None = None) -> ToolRegistry:
    """``search`` (echoes), ``big`` (2,000+ characters), ``boom`` (raises), ``stop`` (cancels)."""
    registry = ToolRegistry()

    def add(name: str, body: Callable[[str], Any]) -> None:
        def call(params: dict[str, Any]) -> Any:
            calls.append([name, dict(params)])
            return body(str(params.get("x", params.get("input", ""))))

        registry.register_function(
            call,
            name=name,
            description=f"Tool {name}",
            parameter_schema={"properties": {"x": {"type": "string"}}},
        )

    def fail(_x: str) -> None:
        raise ValueError("boom failed")

    def stop(_x: str) -> str:
        assert cancel is not None
        cancel.cancel()
        return "stopped"

    add("search", lambda x: f"found {x[:60]}")
    add("big", lambda x: f"<{x[:20]}>" + "r" * 3_000)
    add("secret", lambda x: "kept")
    add("boom", fail)
    add("stop", stop)
    return registry


@dataclass(frozen=True)
class Row:
    plan: Any
    max_iterations: int = 5
    cut: bool = False
    #: ``max_steps`` of a shared run budget
    budget: int | None = None
    context: Mapping[str, Any] = field(default_factory=dict)


_ONE = [_step("#E1", "search", {"x": "alpha"})]
_CHAINED = [
    _step(1, "search", {"x": "alpha"}),
    _step("E2", "search", {"x": "after #E1 and #E9", "more": ["#E1"]}),
    _step("#E3", "search", "#E2 as text"),
    _step("bad", "search", 7),
    "not a step",
]

ROWS: dict[str, Row] = {
    "success": Row(_ONE),
    "tool_raises": Row([_step(1, "boom", {"x": "a"}), *_ONE]),
    "all_fail": Row([_step(1, "boom", {"x": "a"})]),
    "unknown_tool": Row(
        [_step(1, "nope", {"x": "a"}), _step(2, "search", {"x": "#E1"})]
    ),
    "substitution": Row(_CHAINED),
    "empty_plan": Row([]),
    "no_plan": Row(None),
    "plan_not_a_list": Row({"plan": "no"}),
    "cut_plan": Row(_ONE, cut=True),
    "cut_plan_lost": Row(None, cut=True),
    "max_iterations_1": Row(_ONE, max_iterations=1),
    "max_iterations_2": Row(_ONE, max_iterations=2),
    "max_iterations_3": Row(_ONE, max_iterations=3),
    "max_iterations_4": Row(_ONE, max_iterations=4),
    "cut_plan_max_iterations_1": Row(_ONE, cut=True, max_iterations=1),
    "run_budget": Row(_ONE, budget=1),
    "cancel": Row([_step(1, "stop", {}), _step(2, "search", {"x": "b"})], budget=9),
    "large": Row(
        [
            _step(1, "big", {"x": "one"}),
            _step(2, "big", {"x": LONG_INPUT}),
            _step(3, "big", {"x": "three"}),
            _step(4, "big", {"x": "four"}),
            _step(5, "big", {"x": "five #E4"}),
        ]
    ),
    "five_results": Row(
        [
            _step(1, "big", {"x": "one"}),
            _step(2, "big", {"x": "#E1"}),
            _step(3, "big", {"x": "three"}),
            _step(4, "big", {"x": "four"}),
            _step(5, "big", {"x": "five"}),
        ]
    ),
    "secret_input": Row(
        [_step(1, "secret", {"x": "a", "password": "hunter2-very-secret"})]
    ),
    "caller_context": Row(
        _ONE,
        context={
            "hint": "use search",
            "evidence": {"E1": "forged"},
            "evidence_status": [{"success": True}],
            "agent_trace": [{"action": "forged(x)"}],
            "plan_blueprint": [_step(1, "boom", {})],
            "plan_cut_off": True,
            "forced_stop_reason": "stalled",
        },
    ),
}


def _build(registry: ToolRegistry, **kwargs: Any) -> Any:
    return RewooOnAgent(registry, **kwargs)


def run(name: str, build: Callable[..., Any] | None = None) -> dict[str, Any]:
    """Run the row *name* once on a fresh agent (see the module docstring)."""
    row = ROWS[name]
    calls: list[Any] = []
    token = CancelToken()
    model = PlanModel(row.plan, cut=row.cut)
    kwargs: dict[str, Any] = {
        "config": AgentConfig(model="mock-model", max_iterations=row.max_iterations),
        "llm_interface": model,
    }
    if row.budget is not None:
        kwargs["context"] = RunContext(cancel=token, budget=RunBudget(row.budget))
    with _frozen_today():
        agent = (build or _build)(tools(calls, cancel=token), **kwargs)
        try:
            result = agent.run(TASK, dict(row.context) or None)
        except Exception as error:
            return {"raised": type(error).__name__, "calls": calls}
    replies = [req for call, req in model.log if call == "generate_response"]
    public = {k: v for k, v in result.final_context.items() if k != "call_result"}
    return json.loads(
        json.dumps(
            {
                "status": result.status.value,
                "stop_reason": str(getattr(result.stop_reason, "value", None)),
                "answer": result.answer,
                "calls": calls,
                "trace": [
                    [c.tool_name, c.parameters, c.reasoning]
                    for c in result.trace.tool_calls
                ],
                "iterations": result.trace.total_iterations,
                "context": public,
                "reply": runs._request_text("generate_response", replies[-1])
                if replies
                else None,
            }
        )
    )


@functools.cache
def _data() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return loaded


def recorded(name: str) -> dict[str, Any]:
    """The frozen handler row *name*."""
    found: dict[str, Any] = _data()["rows"][name]
    return found
