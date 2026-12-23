"""The graph-mode seams of plan 791517ca, step 2 (D-001: D1, D6, the ``without_tools`` prerequisite, D7).

Plan b6b24aef shipped graph mode with four refusals the wave-two conversions cannot live with. Each is
lifted here by a seam in agent-side code, and no operator, form, core rule or shipped byte moves:

- No handler binding (D1): a document that binds ``run.hooks`` or names ``requires.handlers`` does not
  load, at any origin. The callable refusal narrows to the host objects the file's private steps read
  (``memory``).
- Text variables (D1): ``_text_variables()`` reaches the instantiation of a graph run.
- The step ceiling (D6): ``run.step_budget`` is the STEPS PER ITERATION of a graph pattern; the ceiling is
  ``step_budget * max_iterations + GRAPH_STEP_MARGIN``; the default stays 8, the value of react.
- The empty registry: a template that declares ``without_tools`` is buildable with no tool at all; a
  template that does not (react, reflexion) keeps refusing it.
- The meta-builder's ``Target.takes`` lists the declared options a caller may give, never the ones the
  agent fills (``DERIVED_OPTIONS``).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import fsm_llm
from fsm_llm.agents import Agent, SemanticMemoryStore
from fsm_llm.agents.pattern_graph import (
    GRAPH_STEP_MARGIN,
    graph_step_ceiling,
)
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.test_fsm_llm_agents.support import _plain_doc

_SHIPPED = Path(fsm_llm.__file__).parent


def _react_doc(**agent: Any) -> dict[str, Any]:
    """The shipped graph ``react`` as a user document: a new id, a draft, an optional agent block."""
    doc = json.loads(runs.graph_doc("react").read_text(encoding="utf-8"))
    doc["id"] = "seam_react"
    doc["lifecycle"] = "draft"
    if agent:
        doc["body"]["agent"] = dict(agent)
    return doc


def _envelope(doc: dict[str, Any]) -> Any:
    from fsm_llm.agents.pattern_files import _as_written

    envelope, report = load_executable(
        doc,
        bases=_as_written,
    )
    assert report.is_valid, report.errors
    return envelope


def _agent(
    doc: dict[str, Any],
    *,
    model: runs.ScriptedModel | None = None,
    config: dict[str, Any] | None = None,
    tools: ToolRegistry | None = None,
    **kwargs: Any,
) -> Any:
    return Agent(
        _envelope(doc),
        tools=tools if tools is not None else runs._tools(),
        **(config or runs._config()),
        llm_interface=model or runs.ScriptedModel(),
        **kwargs,
    )


def _store() -> SemanticMemoryStore:
    return runs._memory_store()


def _requests(model: runs.ScriptedModel) -> str:
    return json.dumps([request for _, request in model.log], default=str)


# ---- D1: no handler binding -------------------------------------------------------------------


# ---- D1: the callable refusal narrows to the objects the file's private steps read ---------------------------


class TestCallablesOfAGraphPattern:
    def test_a_callable_added_after_construction_is_refused_at_run_start(self):
        agent = Agent(
            "auto_memory",
            runs._tools(),
            memory=_store(),
            llm_interface=runs.ScriptedModel(),
        )
        agent._callables["other"] = object()

        with pytest.raises(AgentError, match="other"):
            agent.run("go")


# ---- D1 note: text variables ------------------------------------------------------------------

_NOTE = "SEAM-NOTE-7f3a"


def _toy_doc(*, tools: bool = True) -> dict[str, Any]:
    """A tiny test-only graph template: one state per tool (``$each`` over ``tools``), a ``without_tools``
    variant, one declared option a caller may give and one text variable."""
    pick = {"$": {"cat": ["run_", {"var": "tool.name"}]}}
    to_answer = {"target_state": "answer"}
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "seam_toy",
        "name": "seam_toy",
        "description": "test template",
        "contract": {"inputs": ["task"], "outputs": []},
        "requires": {"tools": "some", "callables": []},
        "lifecycle": "draft",
        "variables": ["seam_note"],
        "body": {
            "fsm": {
                "template": {"id": "seam_toy"},
                "name": "seam_toy",
                "description": "d",
                "initial_state": "start",
                "persona": "p",
                "version": "6.0",
                "states": {
                    "start": {
                        "id": "start",
                        "description": "pick",
                        "conversation": {
                            "purpose": "pick a tool",
                            "required_context_keys": ["tool_name"],
                            "field_extractions": [
                                {
                                    "field_name": "tool_name",
                                    "field_type": "str",
                                    "extraction_instructions": "Extract the tool name.",
                                }
                            ],
                            "response_instructions": "",
                        },
                        "transitions": [
                            {
                                "$each": {
                                    "over": {"var": "options.tools"},
                                    "as": "tool",
                                    "index": "i",
                                    "do": {
                                        "target_state": pick,
                                        "description": "Apply the tool",
                                        "priority": {"$": {"+": [1, {"var": "i"}]}},
                                        "conditions": [
                                            {
                                                "description": "selected",
                                                "logic": {
                                                    "==": [
                                                        {"var": "tool_name"},
                                                        {"$": {"var": "tool.name"}},
                                                    ]
                                                },
                                            }
                                        ],
                                    },
                                }
                            },
                            {
                                **to_answer,
                                "description": "no tool",
                                "priority": 100,
                            },
                        ],
                    },
                    "answer": {
                        "id": "answer",
                        "description": "answer",
                        "conversation": {
                            "purpose": "answer",
                            "response_instructions": "Answer the task. {{seam_note}}",
                        },
                    },
                    "$each": [
                        {
                            "over": {"var": "options.tools"},
                            "as": "tool",
                            "do": {
                                "$key": {"cat": ["run_", {"var": "tool.name"}]},
                                "$value": {
                                    "id": pick,
                                    "description": "Apply",
                                    "call": {
                                        "target": {"$": {"var": "tool.name"}},
                                        "inputs": [],
                                        "on_failure": "answer",
                                        "result_key": "call_result",
                                    },
                                    "transitions": [
                                        {
                                            **to_answer,
                                            "description": "failed",
                                            "priority": 10,
                                            "conditions": [
                                                {
                                                    "description": "failed",
                                                    "logic": {
                                                        "in": [
                                                            {
                                                                "var": "call_result.status"
                                                            },
                                                            ["failed", "aborted"],
                                                        ]
                                                    },
                                                }
                                            ],
                                        },
                                        {
                                            **to_answer,
                                            "description": "ok",
                                            "priority": 100,
                                            "conditions": [
                                                {
                                                    "description": "ok",
                                                    "logic": {
                                                        "==": [
                                                            {
                                                                "var": "call_result.status"
                                                            },
                                                            "ok",
                                                        ]
                                                    },
                                                }
                                            ],
                                        },
                                    ],
                                },
                            },
                        }
                    ],
                },
            },
            "options_schema": {
                "type": "object",
                "properties": {
                    "tools": {
                        "type": "array",
                        "items": {"type": "json"},
                        "maxItems": 256,
                    },
                    "max_replans": {"type": "integer", "minimum": 0},
                },
            },
            "options": {
                "max_replans": 2,
                "tools": [
                    {
                        "name": "example_tool",
                        "keys": ["x"],
                        "parameters": [
                            {
                                "name": "x",
                                "required": True,
                                "type": "string",
                                "source": "task",
                            }
                        ],
                    }
                ],
            },
            "variants": {
                "without_tools": [
                    {
                        "op": "replace",
                        "path": "/states/answer/conversation/response_instructions",
                        "value": "Answer the task without tools. {{seam_note}}",
                    }
                ]
            },
        },
    }


class TestTextVariablesOfAGraphRun:
    def test_a_variable_nobody_fills_still_fails_the_instantiation(self):
        agent = _agent(_toy_doc())

        with pytest.raises(Exception, match="seam_note"):
            agent.run(runs._TASK)


# ---- D6: the step ceiling is per document ------------------------------------------------------


class TestStepCeilingOfAGraphDocument:
    def test_the_agent_reads_step_budget_of_a_graph_document(self):
        agent = _agent(_react_doc(step_budget=3))

        assert agent._step_ceiling(5) == 3 * 5 + GRAPH_STEP_MARGIN
        assert agent._step_ceiling(7) == 3 * 7 + GRAPH_STEP_MARGIN

    def test_a_document_without_step_budget_keeps_the_default(self):
        agent = _agent(_react_doc())

        assert agent._step_ceiling(5) == graph_step_ceiling(5)[0]

    def test_a_plain_pattern_still_refuses_step_budget(self):
        doc = _plain_doc("seam_plain")
        doc["body"]["agent"] = {"step_budget": 5}

        with pytest.raises(AgentError, match="not served by Agent yet"):
            Agent(
                _envelope(doc),
                runs._tools(),
                **runs._config(),
                llm_interface=runs.ScriptedModel(),
            )


class TestSecondsExemptStates:
    """Only ``native_fc`` has states in which a spent clock does not end the run; no document declares any."""

    @staticmethod
    def _spy(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
        from fsm_llm.engine.executables import adapters

        seen: list[Any] = []
        real = adapters.FsmInstance.arun

        async def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
            seen.append(kwargs.get("seconds_exempt_states"))
            return await real(self, *args, **kwargs)

        monkeypatch.setattr(adapters.FsmInstance, "arun", spy)
        return seen

    def test_a_file_that_declares_none_hands_none(self, monkeypatch):
        seen = self._spy(monkeypatch)
        _agent(_react_doc()).run("t")
        assert seen == [frozenset()]


# ---- the empty registry --------------------------------------------------------------------------


class TestAnEmptyRegistry:
    def test_react_and_reflexion_keep_refusing_an_empty_registry(self):
        for name in ("react", "reflexion"):
            with pytest.raises(AgentError, match="empty tool registry"):
                _agent(
                    json.loads(runs.graph_doc(name).read_text(encoding="utf-8")),
                    tools=ToolRegistry(),
                )

    def test_tool_options_of_a_document_without_the_variant_still_refuses(self):
        envelope = _envelope(_react_doc())

        with pytest.raises(AgentError, match="at least one tool"):
            pattern_fsm(envelope, tools=ToolRegistry(), approval=False)

    def test_a_template_that_declares_the_variant_takes_an_empty_option_list(self):
        fsm = pattern_fsm(
            _envelope(_toy_doc()), tools=ToolRegistry(), variables={"seam_note": "n"}
        )

        assert "run_search" not in fsm["states"]


# ---- D7: the derived options are not offered to a builder ----------------------------------------


class _Registry:
    def __init__(self, *executables: Any) -> None:
        self._executables = executables

    def list(self, kind: str | None = None) -> list[Any]:
        return list(self._executables)


def _executable(doc: dict[str, Any]) -> Any:
    envelope = _envelope(doc)
    return SimpleNamespace(
        id=envelope.id,
        envelope=envelope,
        contract=envelope.contract,
        requires=envelope.requires,
        capabilities=envelope.capabilities,
    )
