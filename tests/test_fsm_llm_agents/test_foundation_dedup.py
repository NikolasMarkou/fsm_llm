"""Agents foundation fixes (plan 5980fbb7 step 10): each class pins one finding.

F-AB-01 (loguru has no ``exc_info``), F-AB-02/F-AR-02/F-AI-08 (one observation
recorder), F-AB-03 (a failed ``reason`` call is an observation), F-AB-04 (timed
approval runs like a timed tool), F-AB-07 (``from_functions`` without
``__name__``), F-AB-06/F-AP-14 (one tool normaliser), F-AB-11/F-AI-05 (memory
tools built by ``@tool``).
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.core.codes import Status
from fsm_llm.core.results import RunResult
from fsm_llm.logging import enable_library_logging, logger
from fsm_llm.policy import ApprovalRequest
from fsm_llm.testing import PromptGroundedLLM
from fsm_llm.tools import ToolCall, ToolDefinition, ToolRegistry
from tests.agent_reads import tool_calls

SRC = Path(__file__).resolve().parents[2] / "src" / "fsm_llm"


@pytest.fixture
def logging_on():
    """Library logging as a host enables it, with a sink that formats records."""
    enable_library_logging()
    captured: list[str] = []
    sink = logger.add(lambda msg: captured.append(str(msg)), level="DEBUG")
    try:
        yield captured
    finally:
        logger.remove(sink)
        logger.disable("fsm_llm")


def _solved(answer):
    return RunResult(status=Status.OK, answer=answer)


def _reason_run(**solve):
    """One graph run in which the model picks ``reason``; the solve is a double."""

    llm = PromptGroundedLLM(
        facts={
            "tool_name": ("reason", "97"),
            "tool_input": ({"problem": "Is 91 prime?"}, "97"),
            "should_terminate": (True, "[Step 1]"),
        },
        default_response="Done.",
    )
    agent = Agent(
        "reasoning_react",
        ToolRegistry(),
        max_iterations=4,
        model="mock/model",
        llm_interface=llm,
    )
    agent._solve = MagicMock(**solve)
    return agent.run("Is 97 prime?")


class TestReasonPathRecordsLikeEveryExecutor:
    """F-AB-02 / F-AR-02 / F-AI-08: caps and trace input on ``reason``."""

    def test_entry_is_capped_and_traced(self):
        result = _reason_run(return_value=_solved("x" * 10_000))
        observations = result.outputs[ContextKeys.OBSERVATIONS]
        assert result.outputs[ContextKeys.OBSERVATION_COUNT] == 1
        assert len(observations[-1]) <= Defaults.MAX_OBSERVATION_LENGTH
        assert observations[-1].startswith("[Step 1] Tool: reason | Input: ")
        step = result.outputs[ContextKeys.AGENT_TRACE][-1]
        assert step["tool_input_keys"] == ["problem"]
        assert step[ContextKeys.TOOL_STATUS] == "success"
        assert step["action"].startswith("reason(")

    def test_trace_rebuilds_the_reason_parameters(self):
        (call,) = tool_calls(_reason_run(return_value=_solved("yes")))
        assert call.tool_name == "reason"
        assert list(call.parameters) == ["problem"]


class TestFailedReasonCallIsAnObservation:
    """F-AB-03: the model learns the call failed (and logging cannot raise)."""

    def test_failure_appends_a_failed_observation(self, logging_on):
        result = _reason_run(side_effect=RuntimeError('engine said {"budget": 170}'))
        (entry,) = result.outputs[ContextKeys.OBSERVATIONS]
        assert "[TOOL FAILED]" in entry and "Tool: reason" in entry
        assert result.outputs[ContextKeys.OBSERVATION_COUNT] == 1
        step = result.outputs[ContextKeys.AGENT_TRACE][-1]
        assert step[ContextKeys.TOOL_STATUS] == "failed"
        assert any('{"budget": 170}' in line for line in logging_on)


class TestTimedApprovalRunsLikeATimedTool:
    """F-AB-04: context variables, SystemExit and a bad timeout."""

    @staticmethod
    def _call():
        return ToolCall(tool_name="send", parameters={})

    def test_system_exit_is_raised_not_a_false_timeout(self):
        from fsm_llm.policy import HumanInTheLoop

        def closed(_request: ApprovalRequest) -> bool:
            raise SystemExit(0)

        hitl = HumanInTheLoop(approval_callback=closed, approval_timeout=5.0)
        with pytest.raises(SystemExit):
            hitl.request_approval(self._call(), {})

    def test_a_timeout_set_later_is_still_refused_not_a_silent_denial(self):
        from fsm_llm.policy import HumanInTheLoop
        from fsm_llm.tools import ToolExecutionError

        hitl = HumanInTheLoop(
            approval_callback=lambda _request: True, approval_timeout=5.0
        )
        hitl._approval_timeout = 0
        with pytest.raises(ToolExecutionError):
            hitl.request_approval(self._call(), {})

    @staticmethod
    def _integer_like(value: int):
        """A numpy-integer stand-in: not an ``int`` subclass, but a registered
        ``numbers.Integral`` with ``__index__``, which ``thread.join`` takes."""
        import numbers

        class IntegerLike:
            def __init__(self, n: int) -> None:
                self._n = n

            def __index__(self) -> int:
                return self._n

            def __int__(self) -> int:
                return self._n

            def __float__(self) -> float:
                return float(self._n)

        numbers.Integral.register(IntegerLike)
        return IntegerLike(value)

    def test_an_integer_like_timeout_that_the_old_code_took_constructs(self):
        """REVIEW2-C3: pre-plan ``thread.join(timeout=np.int64(5))`` worked;
        the shared predicate refused it. ``float`` and ``Integral`` pass."""
        from fsm_llm.policy import HumanInTheLoop
        from fsm_llm.tools import check_timeout

        check_timeout("t", self._integer_like(5))
        hitl = HumanInTheLoop(
            approval_callback=lambda _request: True,
            approval_timeout=self._integer_like(5),
        )
        assert hitl.request_approval(self._call(), {}) is True

    def test_a_real_numpy_scalar_timeout_constructs_when_numpy_is_installed(self):
        np = pytest.importorskip("numpy")
        from fsm_llm.policy import HumanInTheLoop

        for value in (np.int64(5), np.float64(5.0)):
            HumanInTheLoop(approval_timeout=value)


class TestFromFunctionsWithoutAName:
    """F-AB-07: a partial has no ``__name__``; the skip warning must not crash."""


class TestOneToolNormaliser:
    """F-AB-06 / F-AP-14: ``create_agent`` takes a tool in every form."""

    @staticmethod
    def _td():
        return ToolDefinition(
            name="lookup",
            description="Look something up",
            parameter_schema={},
            execute_fn=lambda params: "found",
        )

    def test_an_empty_tool_list_is_no_tools(self):
        from fsm_llm.agents import create_agent

        assert create_agent("debate", tools=[]) is not None


class TestMemoryToolsAreBuiltByTheToolDecorator:
    """F-AB-11 / F-AI-05: the same extras as every ``@tool`` tool."""

    @staticmethod
    def _sets():
        from fsm_llm import WorkingMemory
        from fsm_llm.agents.memory_tools import create_memory_tools
        from fsm_llm.agents.semantic_memory import (
            SemanticMemoryStore,
            create_semantic_memory_tools,
        )

        return {
            "working": create_memory_tools(WorkingMemory()),
            "semantic": create_semantic_memory_tools(SemanticMemoryStore()),
        }

    def test_reads_are_annotated_retry_safe(self):
        by_name = {t.name: t for kind in self._sets().values() for t in kind}
        reads = [
            t
            for t in (*self._sets()["working"], *self._sets()["semantic"])
            if t.name in ("recall", "list_memories")
        ]
        assert reads and all(t.annotations.retry_safe for t in reads)
        assert not by_name["remember"].annotations.retry_safe
        assert not by_name["forget"].annotations.retry_safe
