"""A preset runs under the rules of the pattern it extends.

The per-pattern facts of an ``Agent`` (the keys a caller may not seed, the keywords, the answer and
success rules) follow the template of the file, not the id of the document: a preset has an id of
its own and the template of its base.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents import executables as ae
from fsm_llm.agents.run_guards import RunScope
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs


def _preset(base: str) -> ExecutableEnvelope:
    """The loaded envelope of a preset that changes nothing but the id of *base*."""
    registry = ExecutableRegistry()
    for held in ae.builtin_executables():
        registry.register(held)
    registry.add_document(
        {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": f"my-{base}",
            "name": f"my-{base}",
            "description": "d",
            "body": {"extends": base},
        }
    )
    envelope: ExecutableEnvelope = registry.get(f"my-{base}").envelope
    return envelope


def _keywords(base: str) -> dict[str, Any]:
    """The least an ``Agent`` of *base* is built with."""
    needs: dict[str, dict[str, Any]] = {
        "native_fc": {"tools": runs._tools()},
        "parallel_react": {"tools": runs._tools()},
        "reflexion": {"tools": runs._tools()},
        "rewoo": {"tools": runs._tools()},
        "prompt_chain": {"chain": runs._chain(gated=False)},
        "maker_checker": {
            "maker_instructions": "write it",
            "checker_instructions": "judge it",
        },
    }
    return {**runs._kw(runs.ScriptedModel()), **needs.get(base, {})}


_BASES = [
    "adapt",
    "debate",
    "maker_checker",
    "native_fc",
    "orchestrator",
    "parallel_react",
    "plan_execute",
    "prompt_chain",
    "reflexion",
    "rewoo",
    "self_consistency",
]

_FORGED = {
    "attempt_result": "FORGED",
    "attempt_succeeded": True,
    "operator": "OR",
}


@pytest.mark.parametrize("base", _BASES)
def test_a_preset_owns_the_run_output_keys_of_its_base(base):
    own = Agent(base, **_keywords(base))._run_output_keys
    assert own
    assert Agent(_preset(base), **_keywords(base))._run_output_keys == own


@pytest.mark.parametrize("base", _BASES)
def test_a_caller_seeds_a_preset_with_what_it_seeds_its_base_with(base):
    agent = Agent(base, **_keywords(base))
    forged = dict.fromkeys(agent._run_output_keys, "FORGED")
    scope = RunScope()
    wanted = agent._for_attempt(scope)._prepare_run("do it", forged).seed
    preset = Agent(_preset(base), **_keywords(base))
    assert preset._for_attempt(scope)._prepare_run("do it", forged).seed == wanted
    assert "FORGED" not in wanted.values()


@pytest.mark.parametrize("seed", [None, _FORGED], ids=["plain", "forged"])
def test_a_preset_over_adapt_is_judged_and_answers_as_adapt(seed):
    def run(pattern: Any) -> tuple[Any, ...]:
        result = Agent(pattern, **runs._kw(runs.ScriptedModel())).run(
            "do it", dict(seed) if seed else None
        )
        return result.status, result.reason, result.answer, result.outputs

    assert run(_preset("adapt")) == run("adapt")


@pytest.mark.parametrize("base", ["plan_execute", "orchestrator", "adapt"])
def test_a_preset_takes_the_tools_its_base_takes(base):
    registry = runs._tools()
    agent = Agent(_preset(base), registry, **runs._kw(runs.ScriptedModel()))
    assert agent.tools is registry


def test_a_preset_over_rewoo_starts_with_the_evidence_store():
    agent = Agent(_preset("rewoo"), **_keywords("rewoo"))
    assert agent._seed("do it", {})["evidence"] == {}


def test_a_preset_over_debate_takes_the_personas():
    agent = Agent(
        _preset("debate"),
        critic_persona="a patient gardener",
        **runs._kw(runs.ScriptedModel()),
    )
    plan = agent._for_attempt(RunScope())._prepare_run("do it", None)
    assert "a patient gardener" in plan.definition.model_dump_json()


def test_a_preset_over_native_fc_takes_the_system_policy():
    agent = Agent(
        _preset("native_fc"), system_policy="answer in French", **_keywords("native_fc")
    )
    assert agent.system_policy == "answer in French"


def test_a_preset_over_reflexion_refuses_an_evaluation_fn():
    with pytest.raises(AgentError, match="takes no evaluation_fn"):
        Agent(_preset("reflexion"), evaluation_fn=print, **_keywords("reflexion"))


def test_a_file_named_like_a_pattern_that_extends_another_gets_the_rules_of_its_base():
    envelope = _preset("react").model_copy(update={"id": "adapt"})
    assert Agent(envelope, **_keywords("reflexion"))._run_output_keys == frozenset()
