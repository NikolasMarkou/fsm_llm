"""The graph-mode seams of plan 791517ca, step 2 (D-001: D1, D6, the ``without_tools`` prerequisite, D7).

Plan b6b24aef shipped graph mode with four refusals the wave-two conversions cannot live with. Each is
lifted here by a seam in agent-side code, and no operator, form, core rule or shipped byte moves:

- Run hooks (D1): ``before_run``, ``after_run`` and ``on_iteration`` run in graph mode exactly as on the
  every other pattern (``Agent.run`` is the one seam), with the ``HookContext`` of the attempt. The write guard, the V7 refusal at model origin and the error propagation are unchanged.
  The callable refusal narrows to the host objects a bound hook declares (``memory``).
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
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm.agents import Agent, SemanticMemoryStore
from fsm_llm.agents.constants import StopReason
from fsm_llm.agents.meta_builders.executables import agent_bases
from fsm_llm.agents.pattern_graph import (
    GRAPH_STEP_MARGIN,
    GRAPH_STEPS_PER_ITERATION,
    graph_step_ceiling,
)
from fsm_llm.agents.pattern_inputs import DERIVED_OPTIONS, pattern_fsm
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables.namespaces import (
    HANDLERS,
    namespace_resolver,
)
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.test_fsm_llm_agents.support import _plain_doc

_ITERATE = "tests.iterate_note"  # an on_iteration hook only the tests register (no shipped file binds one)
_VERIFY = "agents.verify_retry"
_RECALL = "agents.memory_recall"
_REMEMBER = "agents.memory_remember"


def _react_doc(**run: Any) -> dict[str, Any]:
    """The shipped graph ``react`` as a user document: a new id, a draft, an optional run block."""
    doc = json.loads(runs.graph_doc("react").read_text(encoding="utf-8"))
    doc["id"] = "seam_react"
    doc["lifecycle"] = "draft"
    if run:
        doc["body"]["run"] = dict(run)
    return doc


def _hooked_doc(*hooks: tuple[str, str], **run: Any) -> dict[str, Any]:
    """The graph ``react`` with run hooks ``(name, at)``, each named in ``requires.handlers``."""
    doc = _react_doc(**run)
    doc["requires"]["handlers"] = [name for name, _ in hooks]
    doc["body"].setdefault("run", {})["hooks"] = [
        {"hook": name, "at": at} for name, at in hooks
    ]
    return doc


def _envelope(doc: dict[str, Any]) -> Any:
    from fsm_llm.agents.pattern_files import _as_written

    envelope, report = load_executable(
        doc,
        resolver=namespace_resolver(),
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


# ---- D1: run hooks run in graph mode ---------------------------------------------------------


class TestHooksRunInGraphMode:
    def test_before_run_recalls_and_after_run_remembers_on_a_graph_run(self):
        store = _store()
        model = runs.ScriptedModel()
        agent = _agent(
            _hooked_doc((_RECALL, "before_run"), (_REMEMBER, "after_run")),
            model=model,
            memory=store,
        )

        result = agent.run("alpha thing please")

        assert result.answer
        # the recalled memory reached a request of the run through the rewritten task
        assert "second shelf" in _requests(model)
        # and the interaction was persisted once the loop ended
        stored = [t for t, _, _ in store.search("alpha thing", k=50)]
        assert any(t.startswith("Q: alpha thing please") for t in stored)

    def test_a_note_written_by_an_on_iteration_hook_reaches_the_run(self, monkeypatch):
        def factory(ctx: Any, binding: Any) -> Any:
            def note(step: int, read: Any, write: Any) -> None:
                if step > 0:
                    write({"agent_feedback": "[Stub] pause and assess"})

            return note

        monkeypatch.setitem(HANDLERS._objects, _ITERATE, factory)
        model = runs.ScriptedModel(terminate_at=None, pass_at=None)
        agent = _agent(
            _hooked_doc((_ITERATE, "on_iteration")),
            model=model,
            config=dict(model="mock-model", max_iterations=3),
        )

        agent.run(runs._TASK)

        assert "[Stub] pause and assess" in _requests(model)

    def test_verify_retry_runs_the_graph_again_and_ships_the_accepted_attempt(self):
        model = runs.ScriptedModel()
        agent = _agent(
            _hooked_doc((_VERIFY, "after_run")),
            model=model,
            config=dict(
                model="mock-model",
                max_iterations=5,
                verification_fn=runs._rejecting(accept_from=2),
            ),
        )

        result = agent.run(runs._TASK)

        assert result.detail["stop_reason"] != StopReason.VERIFICATION_FAILED
        assert "rejected by verification" in _requests(model)
        # two attempts: the final answer was asked for twice
        assert sum(1 for call, _ in model.log if call == "generate_response") == 2

    def test_the_last_rejected_attempt_ships_as_verification_failed(self):
        agent = _agent(
            _preset_with_retries(),
            config=dict(
                model="mock-model",
                max_iterations=5,
                verification_fn=lambda answer, context: False,
            ),
        )

        result = agent.run(runs._TASK)

        assert result.detail["stop_reason"] == StopReason.VERIFICATION_FAILED
        assert not result.success

    def test_a_hook_that_raises_ends_the_graph_run(self, monkeypatch):
        def factory(ctx: Any, binding: Any) -> Any:
            def boom(task: str) -> str:
                raise RuntimeError("hook failed")

            return boom

        monkeypatch.setitem(HANDLERS._objects, "agents.verify_retry", factory)
        agent = _agent(_hooked_doc((_VERIFY, "before_run")))

        with pytest.raises(RuntimeError, match="hook failed"):
            agent.run(runs._TASK)

    @pytest.mark.parametrize("key", ["_approval_granted", "_anything", "__x"])
    def test_an_on_iteration_hook_cannot_write_an_internal_key_in_a_graph_run(
        self, monkeypatch, key
    ):
        def factory(ctx: Any, binding: Any) -> Any:
            return lambda step, read, write: write({"fine": 1, key: True})

        monkeypatch.setitem(HANDLERS._objects, _ITERATE, factory)
        model = runs.ScriptedModel()
        agent = _agent(_hooked_doc((_ITERATE, "on_iteration")), model=model)

        with pytest.raises(AgentError, match="internal keys"):
            agent.run(runs._TASK)

        assert model.log == []  # refused at the first step, before any model call

    def test_an_on_iteration_hook_cannot_write_a_secret_looking_entry(
        self, monkeypatch
    ):
        def factory(ctx: Any, binding: Any) -> Any:
            return lambda step, read, write: write({"api_key": "sk-123456789abcdef"})

        monkeypatch.setitem(HANDLERS._objects, _ITERATE, factory)
        agent = _agent(_hooked_doc((_ITERATE, "on_iteration")))

        with pytest.raises(AgentError, match="secret-looking"):
            agent.run(runs._TASK)

    def test_a_model_origin_document_still_may_not_bind_a_hook(self, monkeypatch):
        monkeypatch.setitem(HANDLERS._objects, _ITERATE, lambda ctx, binding: None)
        doc = _hooked_doc((_ITERATE, "on_iteration"))
        doc["lifecycle"] = "draft"

        _, report = load_executable(
            doc,
            origin="model",
            resolver=namespace_resolver(),
        )

        assert not report.is_valid
        assert any("body.run.hooks" in e for e in report.errors)


def _preset_with_retries() -> dict[str, Any]:
    """The graph ``react`` with ``verify_retry`` and the option the hook reads (one retry)."""
    doc = _hooked_doc((_VERIFY, "after_run"))
    doc["body"]["options_schema"]["properties"]["max_verify_retries"] = {
        "type": "integer",
        "minimum": 0,
    }
    doc["body"]["options"]["max_verify_retries"] = 1
    return doc


# ---- D1: the callable refusal narrows to what a bound hook declares ---------------------------


class TestCallablesOfAGraphPattern:
    def test_a_hook_declares_the_host_object_it_reads(self):
        agent = _agent(_hooked_doc((_RECALL, "before_run")), memory=_store())

        assert set(agent._callables) == {"memory"}

    def test_a_callable_added_after_construction_is_refused_at_run_start(self):
        agent = _agent(_hooked_doc((_RECALL, "before_run")), memory=_store())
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
        "kind": "pattern",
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
                "version": "5.0",
                "states": {
                    "start": {
                        "id": "start",
                        "description": "pick",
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
                        "purpose": "answer",
                        "response_instructions": "Answer the task. {{seam_note}}",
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
                                    "purpose": "run",
                                    "response_instructions": "",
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
                        "path": "/states/answer/response_instructions",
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
    def test_the_default_is_the_react_sized_ceiling(self):
        ceiling, formula = graph_step_ceiling(5)

        assert ceiling == GRAPH_STEPS_PER_ITERATION * 5 + GRAPH_STEP_MARGIN == 56
        assert "GRAPH_STEPS_PER_ITERATION" in formula

    def test_a_document_value_is_steps_per_iteration(self, subtests):
        for per_iteration in [1, 3, 8, 40]:
            with subtests.test(per_iteration=per_iteration):
                ceiling, formula = graph_step_ceiling(5, per_iteration)

                assert ceiling == per_iteration * 5 + GRAPH_STEP_MARGIN
                assert "step_budget" in formula and str(per_iteration) in formula

    def test_the_agent_reads_step_budget_of_a_graph_document(self):
        agent = _agent(_react_doc(step_budget=3))

        assert agent._step_ceiling(5) == 3 * 5 + GRAPH_STEP_MARGIN
        assert agent._step_ceiling(7) == 3 * 7 + GRAPH_STEP_MARGIN

    def test_a_document_without_step_budget_keeps_the_default(self):
        agent = _agent(_react_doc())

        assert agent._step_ceiling(5) == graph_step_ceiling(5)[0]

    def test_a_larger_value_lets_the_same_run_end_by_its_own_iteration_rule(
        self, subtests
    ):
        for per_iteration in [3, 8, 40]:
            with subtests.test(per_iteration=per_iteration):
                model = runs.ScriptedModel(terminate_at=None, pass_at=None)
                agent = _agent(_react_doc(step_budget=per_iteration), model=model)

                result = agent.run(runs._TASK)

                assert result.detail["stop_reason"] == StopReason.MAX_ITERATIONS

    def test_a_healthy_run_fits_a_one_step_iteration_document(self):
        agent = _agent(_react_doc(step_budget=1))

        assert agent.run(runs._TASK).detail["stop_reason"] == StopReason.ANSWERED

    def test_the_shipped_react_and_reflexion_keep_the_default(self):
        for name in ("react", "reflexion"):
            envelope = _envelope(
                json.loads(runs.graph_doc(name).read_text(encoding="utf-8"))
            )
            assert envelope.body.run.step_budget is None

    def test_a_plain_pattern_still_refuses_step_budget(self):
        doc = _plain_doc("seam_plain")
        doc["body"]["run"] = {"step_budget": 5}

        with pytest.raises(AgentError, match="not served by Agent yet"):
            Agent(
                _envelope(doc),
                runs._tools(),
                **runs._config(),
                llm_interface=runs.ScriptedModel(),
            )

    def test_run_output_keys_is_still_refused_on_a_graph(self):
        with pytest.raises(AgentError, match="run fields that have no seam"):
            _agent(_react_doc(run_output_keys=["answer"]))


class TestSecondsExemptStates:
    """``run.seconds_exempt`` has a seam since step 9.1 of plan f2de25c6 (D-050): ``Agent`` hands the
    states of the file that the built FSM has to the run loop (``FsmInstance.arun(seconds_exempt_states=)``)."""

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

    def test_the_declared_states_reach_the_run_loop(self, monkeypatch):
        seen = self._spy(monkeypatch)
        result = _agent(_react_doc(seconds_exempt=["conclude"])).run("t")
        assert result.status.value == "ok"
        assert seen == [frozenset({"conclude"})]

    def test_a_state_the_fsm_does_not_have_is_left_out(self, monkeypatch):
        seen = self._spy(monkeypatch)
        _agent(_react_doc(seconds_exempt=["conclude", "no_such_state"])).run("t")
        assert seen == [frozenset({"conclude"})]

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


class TestDerivedOptionsAreHiddenFromTakes:
    def test_a_template_with_a_derived_option_shows_only_the_declared_ones(self):
        doc = _toy_doc()
        doc["variables"] = []
        doc["body"]["fsm"]["states"]["answer"]["response_instructions"] = "Answer."
        doc["body"]["variants"]["without_tools"][0]["value"] = "Answer."
        assert "tools" in doc["body"]["options"]

        (target,) = agent_bases(_Registry(_executable(doc)))

        assert target.takes == "max_replans=2"

    def test_no_derived_option_name_ever_appears_in_takes(self):
        doc = _toy_doc()
        doc["variables"] = []
        doc["body"]["fsm"]["states"]["answer"]["response_instructions"] = "Answer."
        doc["body"]["variants"]["without_tools"][0]["value"] = "Answer."
        for name in DERIVED_OPTIONS:
            doc["body"]["options_schema"]["properties"].setdefault(
                name, {"type": "array", "items": {"type": "json"}, "maxItems": 4}
            )
            doc["body"]["options"].setdefault(name, [])

        (target,) = agent_bases(_Registry(_executable(doc)))

        assert not any(f"{name}=" in target.takes for name in DERIVED_OPTIONS)
        assert "max_replans=2" in target.takes
