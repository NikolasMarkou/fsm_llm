"""The host tools of ``agents.host_tools`` for tests: an old-style callable as a named tool.

``evaluator_tools(fn)`` registers ``fn(output, context) -> EvaluationResult`` as the tool ``evaluator``
(``context`` holds ``task`` and the extra keys that have a value), ``with_evaluator(fn)`` is that as
the ``tools=`` keyword of ``Agent("evaluator_optimizer", ...)``, and ``gate_tools(name=fn)`` registers
``fn(context) -> verdict`` as gate tools (``context`` holds ``task``, the extra keys that have a value
and ``chain_step_result`` when it is not ``None``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.tools import ToolRegistry

EVALUATOR = "evaluator"


def gate_name(index: int) -> str:
    """The name the tests give the gate tool of step *index* of a chain."""
    return f"chain_gate_{index}"


def _context(task: Any, extra: dict[str, Any]) -> dict[str, Any]:
    return {"task": task, **{k: v for k, v in extra.items() if v is not None}}


def evaluator_tools(
    fn: Callable[..., Any],
    *,
    name: str = EVALUATOR,
    timeout_seconds: float | None = None,
    registry: ToolRegistry | None = None,
) -> ToolRegistry:
    def evaluate(output: Any, task: Any, **extra: Any) -> Any:
        return fn(output, _context(task, extra))

    return (registry or ToolRegistry()).register_function(
        evaluate,
        name=name,
        description="The test evaluator.",
        timeout_seconds=timeout_seconds,
    )


def with_evaluator(fn: Callable[..., Any], **kw: Any) -> dict[str, Any]:
    """The ``tools=`` keyword that gives an ``evaluator_optimizer`` agent *fn* as its evaluator."""
    return {"tools": evaluator_tools(fn, **kw)}


def gate_tools(
    *, timeout_seconds: float | None = None, **gates: Callable[[dict[str, Any]], Any]
) -> ToolRegistry:
    registry = ToolRegistry()
    for name, fn in gates.items():

        def gate(
            chain_step_result: Any, task: Any, __fn: Any = fn, **extra: Any
        ) -> Any:
            context = _context(task, extra)
            if chain_step_result is not None:
                context["chain_step_result"] = chain_step_result
            return __fn(context)

        registry.register_function(
            gate,
            name=name,
            description="The test gate.",
            timeout_seconds=timeout_seconds,
        )
    return registry
