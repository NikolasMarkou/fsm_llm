"""The resolved options of a pattern agent (plan a555dcfe, step 28.2, D-035).

The Phase P1 review found that the factories and hooks of the handler library read only the options the
CALLER passed and fell back to Python constants, while the FSM was built from the file's defaults: a
preset that set a default (``max_verify_retries: 3``) got one value in the FSM and another in its
handlers. The agent now resolves its options once at construction (the caller's values checked against
the options schema, the file's default for every other declared option) and hands that one mapping to
the handler context, the hooks and the FSM builder; a bad ``options=`` is refused at construction.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import SemanticMemoryStore, create_agent
from fsm_llm.core.definitions import AgentError
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs


def lookup(query: str) -> str:
    """Look it up."""
    return "x"


def _registry(*docs: dict[str, Any]) -> ExecutableRegistry:
    import fsm_llm.agents.executables as ae

    registry = ExecutableRegistry()
    for held in ae.builtin_executables():
        registry.register(held)
    for doc in docs:
        registry.add_document(doc)
    return registry


def _preset(doc_id: str, base: str, **options: Any) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": doc_id,
        "name": doc_id,
        "description": "d",
        "body": {"extends": base, "options": options},
    }


def _verified(registry: ExecutableRegistry, doc_id: str, calls: list[str], **kw: Any):
    def never(answer: str, context: dict[str, Any]) -> bool:
        calls.append(answer)
        return False

    return create_agent(
        doc_id,
        [lookup],
        registry=registry,
        llm_interface=runs.ScriptedModel("lookup"),
        **kw,
        model="m",
        max_iterations=5,
        verification_fn=never,
    )


class TestOptionsAreCheckedAtConstruction:
    def _doc(self) -> dict[str, Any]:
        # a user file over the shipped preset
        return _preset("user.mem", "auto_memory")

    def test_an_unknown_option_is_refused_before_any_hook_or_model_call(self):
        model = runs.ScriptedModel("lookup")
        searched: list[str] = []

        class _Store(SemanticMemoryStore):
            def search(self, query: str, k: int = 3, **kw: Any):
                searched.append(query)
                return []

        registry = _registry(self._doc())
        with pytest.raises(AgentError, match="nope"):
            create_agent(
                "user.mem",
                [lookup],
                registry=registry,
                max_iterations=5,
                options={"nope": 1},
                memory=_Store(embed_fn=lambda t: [1.0, 0.0]),
                llm_interface=model,
            )
        assert model.log == [] and searched == []

    def test_an_invalid_value_is_refused_at_construction(self, subtests):
        for value in ["three", -1, 1.5, None, True]:
            with subtests.test(value=value):
                registry = _registry(self._doc())
                with pytest.raises(AgentError, match="recall_k"):
                    create_agent(
                        "user.mem",
                        [lookup],
                        registry=registry,
                        max_iterations=5,
                        options={"recall_k": value},
                        memory=SemanticMemoryStore(embed_fn=lambda t: [1.0]),
                        llm_interface=runs.ScriptedModel("lookup"),
                    )
