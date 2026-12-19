"""The react presets on ``Agent``: the verifier, the memory store, the reflection cadence and the guards.

The request bytes and outcomes of the presets are held by ``test_preset_graphs.py`` (the
``preset_agent_cases`` rows against ``pattern_graph_request_bytes.json``).
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import Agent, SemanticMemoryStore
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.results import RunResult
from tests import pattern_runs as runs

_REFLECTION = "[Reflection] Pause and assess"


def _result(answer: str = "ok", ok: bool = True) -> RunResult:
    return RunResult(
        status=Status.OK if ok else Status.FAILED,
        answer=answer,
        detail={"stop_reason": "answered" if ok else "no_result"},
    )


def _verified(verify: Any, retries: int = 1, **kw: Any) -> Agent:
    return Agent(
        "verified_react",
        runs._tools(),
        verification_fn=verify,
        max_verify_retries=retries,
        llm_interface=runs.ScriptedModel(),
        **kw,
    )


def _embed(text: str) -> list[float]:
    t = text.lower()
    return [float(t.count("python") + t.count("language") + t.count("zephyr")), 0.0]


def _store() -> SemanticMemoryStore:
    return SemanticMemoryStore(embed_fn=_embed)


def _memory_agent(store: Any = None, **kw: Any) -> Agent:
    return Agent(
        "auto_memory",
        runs._tools(),
        memory=store if store is not None else _store(),
        llm_interface=runs.ScriptedModel(),
        **kw,
    )


class TestVerifyRetryOnAgent:
    def test_a_negative_retry_count_and_a_bool_are_refused(self) -> None:
        for bad in (-1, True):
            with pytest.raises(AgentError, match="max_verify_retries"):
                _verified(None, bad)

    def test_a_bounded_retry_is_a_value_on_a_real_run(self) -> None:
        # no patched attempt: the scripted model answers, the verifier rejects twice, the last answer ships
        agent = _verified(lambda a, c: False, 1, max_iterations=5)
        result = agent.run(runs._TASK)
        assert isinstance(result, RunResult)
        assert (result.status, result.reason) == (Status.FAILED, None)
        assert result.detail["stop_reason"] == "verification_failed"
        assert result.answer


class TestTheMemoryPresetOnAgent:
    def test_a_store_is_made_when_none_is_given_and_a_file_that_takes_no_store_takes_none(
        self,
    ) -> None:
        agent = Agent("auto_memory", runs._tools(), llm_interface=runs.ScriptedModel())
        assert isinstance(agent._callables["memory"], SemanticMemoryStore)
        with pytest.raises(TypeError, match="memory"):
            Agent(
                "react",
                runs._tools(),
                memory=_store(),
                llm_interface=runs.ScriptedModel(),
            )

    def test_the_respond_tool_is_registered_on_the_callers_registry_unless_refused(
        self,
    ) -> None:
        tools = runs._tools()
        _memory_agent(enable_respond=False)
        Agent(
            "auto_memory",
            tools,
            memory=_store(),
            enable_respond=False,
            llm_interface=runs.ScriptedModel(),
        )
        assert "respond" not in tools
        Agent("auto_memory", tools, memory=_store(), llm_interface=runs.ScriptedModel())
        assert "respond" in tools
        # a react agent never gets it, and a `respond` of the caller is kept
        plain = runs._tools()
        Agent("react", plain, llm_interface=runs.ScriptedModel())
        assert "respond" not in plain
        own = runs._tools()
        own.register_function(lambda p: "mine", name="respond", description="own")
        before = own.get("respond")
        Agent("auto_memory", own, memory=_store(), llm_interface=runs.ScriptedModel())
        assert own.get("respond") is before


class TestPresetGuardsOnAgent:
    """The guards that stay (``test_preset_graphs.TestTheGuardsThatStay``, ``test_trust_boundary``) on ``Agent``."""

    @staticmethod
    def _verifier(accept_from: int) -> Any:
        seen: list[str] = []

        def verify(answer: str, context: Any) -> Any:
            seen.append(answer)
            return {"ok": len(seen) >= accept_from, "feedback": "again"}

        return verify

    def test_a_denied_tool_never_runs_on_any_attempt(self) -> None:
        ran: list[str] = []
        registry = runs.ToolRegistry()
        registry.register_function(
            lambda x="": ran.append(x) or "r",
            name="search",
            description="d",
            parameter_schema={"properties": {"x": {"type": "string"}}},
            requires_approval=True,
        )
        agent = Agent(
            "verified_react",
            registry,
            hitl=runs._denying(),
            verification_fn=self._verifier(99),
            max_iterations=3,
            llm_interface=runs.ScriptedModel(),
        )
        with runs._frozen_today():
            agent.run(runs._TASK)

        assert ran == []

    def test_a_flagged_tool_with_no_approver_is_refused_at_construction(self) -> None:
        for pattern in ("verified_react", "auto_memory"):
            with pytest.raises(AgentError, match="nobody can approve"):
                Agent(
                    pattern,
                    runs._tools(flagged=True),
                    llm_interface=runs.ScriptedModel(),
                )
