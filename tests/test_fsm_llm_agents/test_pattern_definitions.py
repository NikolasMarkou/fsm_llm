"""What holds for the definition of a run of every shipped pattern."""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent, tool
from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope
from fsm_llm.agents.pattern_inputs import takes_tools
from fsm_llm.testing import ScriptedLLM
from tests.pattern_runs import _chain

_TASK = "zyzzyva: buy forty two lamps"

#: the keywords a pattern cannot be built without
_NEEDED: dict[str, dict[str, Any]] = {
    "maker_checker": {"maker_instructions": "Write", "checker_instructions": "Check"},
    "prompt_chain": {"chain": _chain(gated=False)},
}
#: `swarm` takes members of a registry (``test_swarm_template.py`` runs it)
_PATTERNS = [name for name in PATTERN_ORDER if name != "swarm"]
#: the one pattern whose tool instructions quote the task
_QUOTES_THE_TASK = {"parallel_react"}


@tool
def evaluator(output: str) -> dict[str, Any]:
    """Judge an output."""
    return {"passed": True}


def _agent(name: str) -> Agent:
    from fsm_llm.tools import registry_from

    tools = registry_from([evaluator]) if takes_tools(load_envelope(name)) else None
    return Agent(name, tools, llm_interface=ScriptedLLM(), **_NEEDED.get(name, {}))


# The task is text of the user: it is context, never an instruction, a persona or a description.
@pytest.mark.parametrize("name", _PATTERNS)
def test_the_task_never_enters_the_definition_and_a_state_ends_it(name: str) -> None:
    definition = _agent(name)._prepare_run(_TASK, {"hint": _TASK}).definition
    quoted = "zyzzyva" in definition.model_dump_json()
    assert quoted is (name in _QUOTES_THE_TASK)
    assert definition.initial_state in definition.states
    assert [s for s in definition.states.values() if not s.transitions]
