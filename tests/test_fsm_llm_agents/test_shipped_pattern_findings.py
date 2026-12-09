"""What the checkers say about every shipped pattern file, pinned (plan 791517ca, step 8).

``check_executable`` (operator origin, as the registry loads a built-in) over each file and ``check_fsm`` over
its instances (default and representative options, built by ``pattern_fsm`` as an agent builds them) give a
fixed set of findings, recorded in ``fixtures/shipped_pattern_findings.json``. A new finding, and a finding
that went away, both fail here. No instance has a load error.

The ``undeclared-input`` and ``undeclared-read`` lines of the graph templates are the conservative side of the
data-flow analysis, not defects: the read of an absent key is the designed meaning ("no forced stop yet", "no
earlier draft"), held equal to the handler path by the frozen scenarios (``test_wave2_frozen.py``,
``test_graph_pattern_bytes.py``). ``TestTheGraphReadsAreSafe`` holds the property that makes them harmless.

Rewrite the fixture after a deliberate change, and review the diff::

    python -m tests.test_fsm_llm_agents.test_shipped_pattern_findings --write
"""

from __future__ import annotations

import json
import re
import sys
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from fsm_llm.agents.definitions import AgentConfig, ChainStep
from fsm_llm.agents.fsm_definitions.debate import debate_texts
from fsm_llm.agents.fsm_definitions.maker_checker import maker_checker_texts
from fsm_llm.agents.pattern_chain import chain_options
from fsm_llm.agents.pattern_files import (
    PATTERN_ORDER,
    _as_written,
    load_document,
    load_envelope,
)
from fsm_llm.agents.pattern_graph import is_graph_pattern
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.react import ReactAgent
from fsm_llm.core.verify.check import CheckReport, check_executable, check_fsm
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.tools import ToolRegistry

FIXTURE = Path(__file__).parent / "fixtures" / "shipped_pattern_findings.json"
SHIPPED = PATTERN_ORDER
#: What ``BaseAgent._init_context`` seeds beside the task (held equal to it below).
DRIVER_SEED = (
    "agent_trace",
    "iteration_count",
    "max_iterations_reached",
    "observation_count",
)
REACT_FAMILY = (
    "react",
    "verified_react",
    "auto_memory",
    "code-review",
    "summarize",
    "data-extraction",
)
GRAPHS = (
    "native_fc",
    *REACT_FAMILY,
    "reflexion",
    "maker_checker",
    "evaluator_optimizer",
    "prompt_chain",
    "debate",
    "rewoo",
    "plan_execute",
    "orchestrator",
    "adapt",
    "self_consistency",
    "parallel_react",
)


class _Answer(BaseModel):
    answer: str = ""


def _tools() -> ToolRegistry:
    """Two tools of one parameter, the second one flagged for approval."""
    registry = ToolRegistry()
    for name, parameter, flagged in (
        ("search", "query", False),
        ("calc", "expression", True),
    ):
        registry.register_function(
            lambda **_: "x",
            name=name,
            description=name,
            parameter_schema={
                "properties": {parameter: {"type": "string"}},
                "required": [parameter],
            },
            requires_approval=flagged,
        )
    return registry


def _chain(count: int, gates: tuple[int, ...] = ()) -> dict[str, Any]:
    steps = [
        ChainStep(
            step_id=f"s{i}",
            name=f"Step {i}",
            extraction_instructions="Extract.",
            response_instructions="Say it.",
            validation_fn=(lambda _: True) if i in gates else None,
        )
        for i in range(count)
    ]
    return {"tools": None, "options": chain_options(steps)}


def _instances(name: str) -> dict[str, dict[str, Any]]:
    """The ``pattern_fsm`` arguments of the representative instances of the file *name*."""
    if name in REACT_FAMILY or name == "reflexion":
        base: dict[str, Any] = {"tools": _tools(), "variables": {"tool_names": "x"}}
        if name == "reflexion":
            base["options"] = {"max_reflections": 3}
        out = {
            "plain": base,
            "approval": {**base, "approval": True},
            "structured": {**base, "output_schema": _Answer},
        }
        if name != "reflexion":
            out["classification"] = {**base, "options": {"classification": True}}
        return out
    if name == "maker_checker":
        texts = maker_checker_texts("make", "check")
        return {
            label: {"tools": None, "options": {"cap": cap}, "variables": texts}
            for label, cap in (("cap", True), ("no_cap", False))
        }
    if name == "evaluator_optimizer":
        return {
            "default": {"tools": None},
            "context_keys": {
                "tools": None,
                "options": {"evaluation_context_keys": ["rubric"]},
            },
        }
    if name == "prompt_chain":
        return {
            "default": {"tools": None},
            "one": _chain(1),
            "three": _chain(3),
            "one_gated": _chain(1, (0,)),
            "three_middle_gated": _chain(3, (1,)),
            "three_all_gated": _chain(3, (0, 1, 2)),
        }
    if name == "debate":
        return {"default": {"tools": None, "variables": debate_texts("a", "b", "c", 3)}}
    if name == "native_fc":
        return {"default": {"tools": _tools(), "variables": {"system_message": "s"}}}
    if name in ("orchestrator", "adapt", "self_consistency"):
        return {"default": {"tools": None}}
    if name == "plan_execute":
        return {"default": {"tools": _tools()}, "without_tools": {"tools": None}}
    return {"default": {"tools": _tools()}}  # rewoo


@cache
def _fsm_text(name: str, label: str) -> str:
    return json.dumps(pattern_fsm(load_envelope(name), **_instances(name)[label]))


def _check(name: str, fsm: dict[str, Any], label: str) -> CheckReport:
    envelope = load_envelope(name)
    options = _instances(name)[label].get("options", {})
    inputs = [
        *(envelope.contract.inputs or ["task"]),
        *DRIVER_SEED,
        *envelope.body.run.context_seed,
        *options.get("evaluation_context_keys", ()),
    ]
    return check_fsm(fsm, inputs=inputs)


def _line(code: str, state: str, message: str) -> tuple[str, str]:
    """``(code, "state[:key]")`` of one finding; the load-step findings carry the inner code too."""
    if inner := re.match(r"(?:data-flow|liveness) ([a-z-]+) at state '", message):
        code = f"{code}/{inner[1]}"
    if not state and (named := re.search(r"[Ss]tate '([^']*)'", message)):
        state = named[1]
    key = re.search(r"reads '([^']*)'", message)
    return code, f"{state}:{key[1]}" if key else state


def _grouped(report: CheckReport) -> dict[str, str]:
    """``{"severity code": "state[:key] ..."}``, sorted, repeats kept."""
    found: dict[str, list[str]] = {}
    for finding in report.findings:
        code, where = _line(finding.code, finding.state, finding.message)
        found.setdefault(f"{finding.severity} {code}", []).append(where or "-")
    return {key: " ".join(sorted(found[key])) for key in sorted(found)}


def _record(name: str) -> dict[str, dict[str, str]]:
    document = check_executable(
        load_document(name),
        resolver=namespace_resolver(),
        bases=_as_written,
        origin="operator",
    )
    out = {"document": _grouped(document)}
    for label in _instances(name):
        out[label] = _grouped(_check(name, json.loads(_fsm_text(name, label)), label))
    return out


def _pinned() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(FIXTURE.read_text(encoding="utf-8"))
    return data


class TestTheFindingSetOfEveryShippedFile:
    def test_every_shipped_file_is_pinned(self):
        assert sorted(_pinned()) == sorted(SHIPPED)

    def test_the_graph_list_is_the_graphs_on_disk(self):
        graphs = {n for n in SHIPPED if is_graph_pattern(load_envelope(n))}

        assert graphs == set(GRAPHS)

    def test_the_driver_seed_is_what_a_run_seeds(self):
        tools = ToolRegistry().register_function(
            lambda: "x", name="ping", description="p"
        )
        context = ReactAgent(tools, config=AgentConfig(model="scripted"))._init_context(
            "task"
        )

        assert set(context) == {"task", *DRIVER_SEED}

    @pytest.mark.parametrize("name", SHIPPED)
    def test_the_findings_are_the_pinned_ones(self, name):
        assert _record(name) == _pinned()[name]

    @pytest.mark.parametrize("name", SHIPPED)
    def test_no_instance_has_a_load_error(self, name):
        for label in _instances(name):
            report = _check(name, json.loads(_fsm_text(name, label)), label)

            assert report.load_errors == [], label

    def test_a_new_undeclared_read_changes_the_set(self):
        """The pin can fail: a ``set`` expression reading a key nothing writes is a new line."""
        fsm = json.loads(_fsm_text("maker_checker", "cap"))
        fsm["states"]["check"]["set"]["draft_output"] = {"var": "never_written"}

        got = _grouped(_check("maker_checker", fsm, "cap"))

        assert got != _pinned()["maker_checker"]["cap"]
        assert "check:never_written" in got["error undeclared-input"]


class TestTheGraphReadsAreSafe:
    """Why the ``undeclared-*`` lines of a graph template are harmless: the key is one the graph alone
    writes (a caller cannot seed it, so absent means "not written yet"), or the read has a default."""

    @pytest.mark.parametrize("name", GRAPHS)
    def test_a_flagged_key_is_the_graphs_own_or_read_with_a_default(self, name):
        for label in _instances(name):
            fsm = json.loads(_fsm_text(name, label))
            own = set(fsm["handler_only_keys"])
            text = json.dumps(fsm)
            for finding in _check(name, fsm, label).findings:
                if finding.code not in ("undeclared-input", "undeclared-read"):
                    continue
                key = _line(finding.code, finding.state, finding.message)[1]
                key = key.partition(":")[2]

                defaulted = (f'{{"var": ["{key}", ', f'{{"var": ["{key}.')
                assert key in own or any(read in text for read in defaulted), (
                    label,
                    key,
                )


def _write() -> None:
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    records = {name: _record(name) for name in sorted(SHIPPED)}
    FIXTURE.write_text(
        json.dumps(records, indent=1, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    if sys.argv[1:] != ["--write"]:
        raise SystemExit("usage: python -m <this module> --write")
    _write()
