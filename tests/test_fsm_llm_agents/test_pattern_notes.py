"""The notes of the Phase P1 review.

(a) a file that requires tools built with none is an ``AgentError``, not a ``TypeError``; (b) a run of
a file that takes a verifier never ships an unverified answer; (c) the writer an ``on_iteration`` hook gets refuses a secret-looking entry as well
as an internal-prefixed key; (e) an option named like an ``AgentSettings`` field a file may not set
(``instructions``, ``force_final_tool``) stays the file's own option, so no option puts text into the prompt.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent, create_agent
from fsm_llm.agents import pattern_files as pf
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


@pytest.mark.parametrize("option", ["instructions", "force_final_tool"])
def test_a_file_option_named_like_a_setting_never_reaches_the_settings(option):
    base = pf.load_document("react")
    base["id"] = "op.base"
    base["body"]["options_schema"]["properties"][option] = {"type": "string"}
    base["body"]["options"][option] = "none"
    model = runs.ScriptedModel("lookup")
    agent = create_agent(
        "m.over",
        [lookup],
        registry=_registry(base, _preset("m.over", "op.base", **{option: "PWNED"})),
        llm_interface=model,
        model="m",
    )
    agent.run("q")
    assert getattr(agent.config, option) is None
    assert "PWNED" not in str(model.log)


class TestAFileThatRequiresToolsBuiltWithNone:
    def test_react_with_no_tools_is_an_agent_error_naming_the_pattern(self):
        with pytest.raises(AgentError, match="react"):
            Agent(
                pf.load_envelope("react"),
                None,
                max_iterations=5,
                llm_interface=runs.ScriptedModel(),
            )

    def test_an_empty_registry_is_still_the_old_error(self):
        from fsm_llm.tools import ToolRegistry

        with pytest.raises(AgentError, match="empty tool registry"):
            Agent(
                pf.load_envelope("react"),
                ToolRegistry(),
                max_iterations=5,
                llm_interface=runs.ScriptedModel(),
            )
