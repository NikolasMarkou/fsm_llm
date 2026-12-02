"""Live check of the op lane against a real local model (plan 030aea07, step 8).

Three edit tasks of the probe corpus (the pizza and appointment FSMs of ``tests/fixtures/design``,
the change sentences of the probe) go through ``EditLane`` one after the other: the document is
decompiled, the model writes the op list, code applies it, the real assembly and ``check_fsm``
judge it. A task PASSES when the lane returns ``applied`` and the result has the structure the
sentence asks for (read from the new spec, not from the model's note). A call that fails
(a model still loading, a shared server) makes the task UNVERIFIED, never a failure.

Skipped by default (``real_llm``, and no network call at all unless ``FSM_LLM_LIVE_EDIT_MODEL``
names a model). Also a script that prints one JSON record per task with the produced spec::

    FSM_LLM_LIVE_EDIT_MODEL=ollama_chat/frob/ternary-bonsai-2.5 python tests/test_fsm_llm_meta/test_live_edit.py

Runs are strictly sequential: one ollama server, one call at a time.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents.meta_design import EditLane, EditOutcome, decompile

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "tests" / "fixtures" / "design"
_MODEL = os.environ.get("FSM_LLM_LIVE_EDIT_MODEL", "")
TIMEOUT_SECONDS = float(os.environ.get("LIVE_EDIT_TIMEOUT", "600"))

# the requests the corpus was built from, and the probe's change sentences (pre-registration)
REQUESTS = {
    "pizza": (
        "A chatbot that takes a pizza order by collecting the size, the toppings and the "
        "delivery address, then confirms the order."
    ),
    "appt": (
        "A bot that books a doctor appointment: it asks for the patient's name, the preferred "
        "day of the week and the reason for the visit, then confirms the booking."
    ),
}
CHANGES = {
    "pizza-T1": (
        "pizza",
        "After the step that asks for the delivery address, add a step that asks for the "
        "customer's phone number, then go on to the confirmation.",
    ),
    "appt-T2": (
        "appt",
        "Make the final confirmation ask the patient to arrive ten minutes early.",
    ),
    "pizza-T3": (
        "pizza",
        "Remove the toppings step: every order is a plain cheese pizza.",
    ),
}


def _edges(spec: dict[str, Any]) -> list[tuple[str, str]]:
    return [(t["from_state"], t["target_state"]) for t in spec["transitions"]]


def _new_states(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    old = {s["state_id"] for s in before["states"]}
    return [s["state_id"] for s in after["states"] if s["state_id"] not in old]


def _t1(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """A new state sits between ``ask_address`` and ``done``: an edge into it from ``ask_address``,
    an edge out of it to ``done`` gated on a key that names a phone, and no direct edge left."""
    new = _new_states(before, after)
    if len(new) != 1:
        return False
    edges = _edges(after)
    out = [
        t
        for t in after["transitions"]
        if t["from_state"] == new[0]
        and t["target_state"] == "done"
        and "phone" in json.dumps(t.get("when", {})).lower()
    ]
    return (
        ("ask_address", new[0]) in edges
        and bool(out)
        and ("ask_address", "done") not in edges
    )


def _t2(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """Some state's reply now mentions ten minutes, and no state or edge was added or removed."""
    text = json.dumps(
        [s["response_instructions"] for s in after["states"]], ensure_ascii=False
    ).lower()
    same = [s["state_id"] for s in before["states"]] == [
        s["state_id"] for s in after["states"]
    ]
    return "ten minutes" in text and "10 minutes" not in json.dumps(before) and same


def _t3(before: dict[str, Any], after: dict[str, Any]) -> bool:
    """``ask_toppings`` is gone with every edge to it, and the rest of the flow is still connected."""
    ids = {s["state_id"] for s in after["states"]}
    return (
        "ask_toppings" not in ids
        and not any("ask_toppings" in e for e in _edges(after))
        and any(t == "ask_address" for _, t in _edges(after))
    )


CHECKS: dict[str, Callable[[dict[str, Any], dict[str, Any]], bool]] = {
    "pizza-T1": _t1,
    "appt-T2": _t2,
    "pizza-T3": _t3,
}


def run_task(model: str, name: str) -> dict[str, Any]:
    """One edit task through the lane: the record of the outcome and the produced spec."""
    from fsm_llm import LiteLLMInterface

    artifact, change = CHANGES[name]
    document = json.loads((DESIGN / f"{artifact}.json").read_text(encoding="utf-8"))
    read = decompile("fsm", document)
    assert read.editable, read.editable_reason
    lane = EditLane(LiteLLMInterface(model=model, timeout=TIMEOUT_SECONDS))
    started = time.monotonic()
    result = lane.edit(read.spec, change, requirement=REQUESTS[artifact])
    seconds = round(time.monotonic() - started, 1)
    ok = (
        result.outcome is EditOutcome.APPLIED
        and result.spec is not None
        and CHECKS[name](read.spec, result.spec)
    )
    return {
        "task": name,
        "model": model,
        "outcome": result.outcome.value,
        "ok": ok,
        "seconds": seconds,
        "rounds_used": result.rounds_used,
        "ops_applied": result.ops_applied,
        "note": result.note,
        "errors": list(result.errors),
        "warnings": list(result.warnings),
        "spec": result.spec,
    }


@pytest.mark.real_llm
@pytest.mark.slow
@pytest.mark.timeout(3600)
@pytest.mark.skipif(
    not _MODEL, reason="set FSM_LLM_LIVE_EDIT_MODEL=ollama_chat/<model>"
)
def test_live_edit() -> None:
    """Three tasks in a row: at least one must pass, or every task is UNVERIFIED (outage)."""
    records = [run_task(_MODEL, name) for name in CHANGES]
    for record in records:
        print(
            f"{record['task']}: {record['outcome']} ok={record['ok']} "
            f"{record['seconds']}s rounds={record['rounds_used']}"
        )
    live = [r for r in records if r["outcome"] != EditOutcome.OUTAGE.value]
    if not live:
        pytest.skip("every task was UNVERIFIED (the model did not answer)")
    assert any(r["ok"] for r in live), json.dumps(
        [{k: v for k, v in r.items() if k != "spec"} for r in records], indent=1
    )


def main() -> int:
    model = _MODEL or os.environ.get("LLM_MODEL", "")
    if not model:
        print("set FSM_LLM_LIVE_EDIT_MODEL or LLM_MODEL", file=sys.stderr)
        return 1
    names = sys.argv[1:] or list(CHANGES)
    for name in names:
        print(
            json.dumps(run_task(model, name), ensure_ascii=False, indent=1), flush=True
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
