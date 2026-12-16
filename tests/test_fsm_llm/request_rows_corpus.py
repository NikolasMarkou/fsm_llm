"""Request rows: what the model is asked, and what the caller gets back, for scripted runs.

The rows cover the model-driving paths no other golden pins: one full reasoning solve per
strategy the run context matrix does not solve, ``reasoning.solve``, a synthesis compile with one
repair round and a meta-builder build of a workflow and of an agent. Every run is offline on a
scripted double.

Interface contract:

- ``rows() -> dict[str, Callable[[Path], dict]]``: row name to its run. A run takes an empty work
  directory and returns plain JSON data: ``requests`` (``run_context_rig.request_row`` of every
  model request, in call order) and the outcome (``result``, or ``error`` as data).
- ``collect_row(name, work_dir) -> dict``: that data for one row.
- ``collect(work_dir) -> dict[str, dict]``: every row.
- ``python -m tests.test_fsm_llm.request_rows_corpus --write`` writes ``GOLDEN``. Regenerate only
  when a request or an outcome is meant to change, and read the diff.

``request_row`` is read through the ``rig`` module at call time, so a caller that wants the text
behind a hash can wrap it there.
"""

from __future__ import annotations

import json
import sys
import tempfile
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from tests import run_context_rig as rig

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "request_rows_golden.json"

#: the strategies whose full solve the run context matrix does not pin
STRATEGIES = (
    "inductive",
    "abductive",
    "analogical",
    "creative",
    "critical",
    "hybrid",
)


# ---- shared -----------------------------------------------------------------------------------


def model_rows(calls: list[tuple[str, Any]]) -> list[dict[str, str]]:
    """``rig.request_row`` of every ``(call, request model)``, in call order."""
    return [
        rig.request_row(call, json.loads(request.model_dump_json()))
        for call, request in calls
    ]


def recorded(body: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """``body`` as plain data, under the frozen date; an error is data, never propagated."""
    with rig.frozen_today():
        try:
            return rig.plain(body())
        except Exception as exc:
            return {"error": rig.error_of(exc)}


# ---- reasoning --------------------------------------------------------------------------------


def strategy_script(name: str) -> dict[str, Any]:
    """The valid solve script that picks ``name`` and answers every key its states require."""
    from fsm_llm.reasoning.strategy_files import load_document
    from tests.test_fsm_llm_reasoning.test_engine_scripted import _VALID_SCRIPT

    states = load_document(name)["body"]["fsm"]["states"].values()
    own = {
        key: f"{key} value"
        for state in states
        for key in state.get("required_context_keys") or ()
    }
    return {
        **own,
        **_VALID_SCRIPT,
        "recommended_reasoning_type": name,
        "reasoning_strategy": name,
    }


def _strategy_row(name: str, work_dir: Path) -> dict[str, Any]:
    record = rig._solve_record(work_dir, name, strategy_script(name))
    kept = ("requests", "completions", "result", "error")
    return {key: record[key] for key in kept if key in record}


def _solve_row(
    inputs: dict[str, Any], answers: str | None, work_dir: Path
) -> dict[str, Any]:
    """``reasoning.solve`` over a script that classifies the problem as deductive; ``answers``
    names the strategy whose state keys the script also holds."""
    from fsm_llm.engine.context import RunContext
    from fsm_llm.engine.executables import ExecutableRegistry
    from fsm_llm.reasoning.executables import SOLVE_ID
    from tests.test_fsm_llm_reasoning import test_engine_scripted as sc

    script = sc._VALID_SCRIPT
    if answers is not None:
        script = {**strategy_script(answers), **sc._VALID_SCRIPT}
    llm = sc._ScriptedLLM(script)

    def body() -> dict[str, Any]:
        registry = ExecutableRegistry()
        registry.load_sources()
        run = registry.get(SOLVE_ID).run(
            {"problem": sc._PROBLEM, **inputs},
            context=RunContext(llm_interface=llm),
        )
        return {"result": run.model_dump()}

    record = recorded(body)
    record["requests"] = model_rows([(type(r).__name__, r) for r in llm.requests])
    record["completions"] = model_rows([("complete", r) for r in llm.completions])
    return record


# ---- synthesis --------------------------------------------------------------------------------


def _synthesis_row(work_dir: Path) -> dict[str, Any]:
    from fsm_llm.synthesis import SynthesisRegistry, run_gates
    from fsm_llm.synthesis.policy import SynthesisPolicy
    from fsm_llm.testing import ScriptedLLM
    from tests.test_fsm_llm_synthesis.conftest import good_fsm, two_defects

    llm = ScriptedLLM(
        [json.dumps(two_defects(good_fsm())), json.dumps(good_fsm())],
    )

    def body() -> dict[str, Any]:
        obtained = SynthesisRegistry(llm).obtain(
            "collect an answer", return_keys=("answer",)
        )
        report = run_gates(obtained.data, SynthesisPolicy(), return_keys=("answer",))
        return {
            "result": {
                "rounds": len(obtained.rounds) + 1,
                "failures": obtained.rounds,
                "verdicts": report.verdicts,
                "definition": obtained.data,
            }
        }

    record = recorded(body)
    record["requests"] = model_rows(llm.call_history)
    return record


# ---- meta-builder -----------------------------------------------------------------------------

_BUILD_FIELDS = (
    "answer",
    "status",
    "artifact_type",
    "artifact",
    "is_valid",
    "validation_errors",
    "validation_warnings",
    "repair_rounds_used",
)


def _meta_row(kind: str, task: str, work_dir: Path) -> dict[str, Any]:
    from fsm_llm.meta.builder import MetaBuilderAgent
    from fsm_llm.meta.definitions import MetaBuilderConfig
    from tests.test_fsm_llm_meta.conftest import (
        ScriptedMetaLLM,
        agent_reply,
        workflow_reply,
    )

    calls: list[tuple[str, Any]] = []

    class Recording(ScriptedMetaLLM):
        def complete(self, request: Any) -> Any:
            calls.append(("complete", request))
            return super().complete(request)

        def generate_response(self, request: Any) -> Any:
            calls.append(("generate_response", request))
            return super().generate_response(request)

    reply = (
        workflow_reply(
            ("think", "reasoning.analytical", "input"),
            ("critique", "reasoning.critical", "think"),
        )
        if kind == "workflow"
        else agent_reply("plan_execute")
    )

    def body() -> dict[str, Any]:
        agent = MetaBuilderAgent(
            MetaBuilderConfig(model="m", max_repair_rounds=0),
            llm_interface=Recording(builds=[reply]),
        )
        result = agent.run(task, artifact_type=kind)
        return {
            "result": {name: getattr(result, name) for name in _BUILD_FIELDS},
        }

    record = recorded(body)
    record["requests"] = model_rows(calls)
    return record


# ---- the rows ---------------------------------------------------------------------------------


def rows() -> dict[str, Callable[[Path], dict[str, Any]]]:
    """Row name to its run, in the order of the golden."""
    out: dict[str, Callable[[Path], dict[str, Any]]] = {
        f"reasoning/{name}": partial(_strategy_row, name) for name in STRATEGIES
    }
    out["solve/default"] = partial(_solve_row, {}, None)
    out["solve/preferred"] = partial(
        _solve_row,
        {
            "context": {"constraints": "use one sentence"},
            "preferred_reasoning_type": "critical",
        },
        "critical",
    )
    out["synthesis/one_repair_round"] = _synthesis_row
    out["meta/workflow"] = partial(
        _meta_row, "workflow", "Build a workflow that analyses a claim and checks it"
    )
    out["meta/agent"] = partial(
        _meta_row, "agent", "Build an agent that plans a task and carries it out"
    )
    return out


def collect_row(name: str, work_dir: Path) -> dict[str, Any]:
    return rows()[name](work_dir)


def collect(work_dir: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name, run in rows().items():
        case_dir = work_dir / name.replace("/", "_")
        case_dir.mkdir(parents=True, exist_ok=True)
        out[name] = run(case_dir)
    return out


def render(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=True) + "\n"


def write(path: Path = GOLDEN) -> None:
    with tempfile.TemporaryDirectory() as work:
        text = render(collect(Path(work)))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit(
            "usage: python -m tests.test_fsm_llm.request_rows_corpus --write"
        )
    write()
