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


def test_a_preset_over_reflexion_refuses_an_evaluation_fn():
    with pytest.raises(AgentError, match="takes no evaluation_fn"):
        Agent(_preset("reflexion"), evaluation_fn=print, **_keywords("reflexion"))
