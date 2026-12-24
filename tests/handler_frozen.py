"""What the handler react and reflexion did, recorded before they were deleted."""

from __future__ import annotations

import functools
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fsm_llm.core.results import RunResult
from tests.agent_reads import tool_calls

PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "executables"
    / "graph_mode_expected.json"
)

REGENERATE = (
    "the fixture is frozen from the handler path at commit 63e19c04 and has no command that rewrites it "
    "from this tree; a cell the freeze never ran is a test asking for something new: extend the freeze "
    "from a git archive of 63e19c04 (plan b6b24aef, step5-freeze.py), do not edit the file"
)


@functools.cache
def data() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return loaded


def section(name: str) -> dict[str, Any]:
    found: dict[str, Any] = data()[name]
    return found


def cell(name: str, key: str) -> Any:
    """One recorded cell of section *name*; ``KeyError`` (with the way to extend it) when absent."""
    try:
        return section(name)[key]
    except KeyError:
        raise KeyError(
            f"graph_mode_expected.json has no {name!r} cell {key!r}: {REGENERATE}"
        ) from None


def _plain(value: Any) -> Any:
    """A JSON-friendly copy (a pydantic model as its dump, anything else through ``str``)."""
    return json.loads(json.dumps(value, default=str))


def fields(result: RunResult, parsed: Any = None) -> dict[str, Any]:
    """The record of a run that a frozen cell and a live graph run are compared on: *result* is the
    ``RunResult`` of an ``Agent`` run and *parsed* what ``agent.parsed(result)`` gave (the structured
    output, a model or ``None``); the stop reason, tools and iterations are ``detail`` keys."""
    dump = getattr(parsed, "model_dump", None)
    return {
        "answer": result.answer if result.answer is not None else "",
        "status": str(result.status.value),
        "success": bool(result.success),
        "stop_reason": str(result.detail.get("stop_reason")),
        "structured_output": dump() if callable(dump) else parsed,
        "tools_used": list(result.detail.get("tools_used", [])),
        "total_iterations": result.detail.get("iterations_used", 0),
        "reasoning": [c.reasoning for c in tool_calls(result)],
    }


class Frozen(SimpleNamespace):
    """A recorded handler-path result read back with the attributes the tests used."""

    def __init__(self, record: dict[str, Any]) -> None:
        calls = [SimpleNamespace(**c) for c in record.get("tool_calls", [])]
        if not calls and record.get("reasoning"):
            # a ``pairs`` cell keeps the reasoning of each call and not the calls themselves
            calls = [SimpleNamespace(reasoning=r) for r in record["reasoning"]]
        super().__init__(
            answer=record["answer"],
            status=record["status"],
            success=record["success"],
            stop_reason=record["stop_reason"],
            structured_output=record["structured_output"],
            trace=SimpleNamespace(
                tools_used=record["tools_used"],
                total_iterations=record["total_iterations"],
                tool_calls=calls,
            ),
            final_context=record.get("final_context", {}),
            record=record,
        )


def model_signature(model: Any) -> list[Any]:
    """What a scripted model was built with: its class name, tool, the two script positions, its input."""
    return [
        type(model).__name__,
        model.tool,
        model.terminate_at,
        model.pass_at,
        model.tool_input,
    ]


def pair_key(
    document: str,
    *,
    approval: bool,
    schema: str | None,
    classification: bool,
    model: Any,
    max_iterations: int,
    hitl: str,
) -> str:
    """The key of one cell of ``pairs`` (a canonical JSON line)."""
    return json.dumps(
        {
            "document": document,
            "approval": approval,
            "schema": schema,
            "classification": classification,
            "model": model_signature(model),
            "max_iterations": max_iterations,
            "hitl": hitl,
        },
        sort_keys=True,
    )


def request_hashes(model: Any) -> list[str]:
    """The sha256 of every request *model* received (``pattern_runs._request_row``)."""
    from tests import pattern_runs as runs

    return [runs._request_row(call, req)["sha256"] for call, req in model.log]
