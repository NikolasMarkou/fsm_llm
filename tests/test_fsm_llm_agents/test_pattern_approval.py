"""Every pattern that takes tools asks an approval for each call, where the graph applies it."""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm.agents import Agent, HumanInTheLoop, create_agent
from fsm_llm.agents.pattern_files import PATTERN_ORDER, load_envelope
from fsm_llm.agents.pattern_primitives import applies_tools
from fsm_llm.core.codes import Status
from fsm_llm.core.definitions import AgentError, FieldExtractionResponse
from fsm_llm.engine.context import CancelToken, RunContext
from fsm_llm.runtime import EventLog
from fsm_llm.testing import final_reply, tool_call_reply
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs

PATTERNS = ["react", "parallel_react", "rewoo", "plan_execute", "native_fc"]
_CALLS = [("look", {"x": "a"}), ("pay", {"x": "9"})]


class _Model(runs.ScriptedModel):
    """Asks for ``look``, then for ``pay``, in the way of every pattern, then answers."""

    def __init__(self) -> None:
        super().__init__(terminate_at=3)
        self.picked = 0
        self.turns = 0

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        name = request.field_name
        if name == "tool_name":
            self.picked += 1
            self.tool = "pay" if self.picked == 2 else "look"
        answer = super().extract_field(request)
        given = [{"tool_name": n, "tool_input": i} for n, i in _CALLS]
        value = {
            "tool_calls": given if self.counts.get("tool_calls") == 1 else [],
            "plan_blueprint": given,
            "should_terminate": self.picked >= 3 or self.counts.get(name, 0) >= 3,
        }.get(name, answer.value)
        return answer.model_copy(update={"value": value})

    def complete(self, request: Any) -> Any:
        self._note("complete", request)
        self.turns += 1
        return tool_call_reply(*_CALLS) if self.turns == 1 else final_reply("done")


class _Run:
    """One run of *pattern* with a free ``look`` and a flagged ``pay``."""

    def __init__(self, pattern: str, hitl: Any, **kwargs: Any) -> None:
        self.ran: list[str] = []
        self.model = _Model()
        tools = ToolRegistry()
        text = {"properties": {"x": {"type": "string"}}, "required": ["x"]}
        for name in ("look", "pay"):
            tools.register_function(
                self._body(name),
                name=name,
                description=f"Tool {name}",
                parameter_schema=text,
                requires_approval=name == "pay",
            )
        self.agent = Agent(
            pattern,
            tools,
            hitl=hitl,
            llm_interface=self.model,
            max_iterations=6,
            **kwargs,
        )

    def _body(self, name: str) -> Any:
        def body(x: str) -> str:
            self.ran.append(name)
            return f"{name} did {x}"

        return body

    def go(self) -> Any:
        return self.agent.run("look, then pay")


def _asker(answer: bool, asked: list[str], *, policy: bool = False) -> HumanInTheLoop:
    def ask(request: Any) -> bool:
        asked.append(request.tool_name)
        return answer

    more = {"approval_policy": lambda call, context: True} if policy else {}
    return HumanInTheLoop(approval_callback=ask, **more)


def test_the_table_names_every_pattern_whose_graph_applies_tools() -> None:
    shipped = [
        name
        for name in PATTERN_ORDER
        if applies_tools(load_envelope(name)) and not load_envelope(name).body.extends
    ]
    assert set(PATTERNS) <= set(shipped)
    base = {"react", "swarm"} | set(PATTERNS)
    assert {n for n in shipped if "approval" not in load_envelope(n).body.variants} == (
        set()
    )
    assert {n for n in shipped if not _is_preset(n)} <= base


def _is_preset(name: str) -> bool:
    from fsm_llm.agents.pattern_files import load_document

    return "extends" in load_document(name)["body"]


@pytest.mark.parametrize("pattern", PATTERNS)
class TestEveryPatternThatTakesTools:
    def test_a_refused_call_does_not_run_and_the_model_is_told(
        self, pattern: str
    ) -> None:
        asked: list[str] = []
        run = _Run(pattern, _asker(False, asked))

        run.go()

        assert asked and set(asked) == {"pay"}  # a callback gates the flagged tool only
        assert "look" in run.ran and "pay" not in run.ran
        assert "refused" in json.dumps(run.model.log)

    def test_a_no_is_not_asked_again_by_the_pattern_itself(self, pattern: str) -> None:
        """The model may ask for the tool again; no pattern does so on its own."""
        asked: list[str] = []

        _Run(pattern, _asker(False, asked)).go()

        assert asked == ["pay"]

    def test_an_approved_call_runs_once_for_each_ask(self, pattern: str) -> None:
        asked: list[str] = []
        run = _Run(pattern, _asker(True, asked))

        run.go()

        assert asked == ["pay"] and run.ran.count("pay") == 1

    def test_a_policy_sees_every_call_and_no_step_of_the_pattern(
        self, pattern: str
    ) -> None:
        asked: list[str] = []
        run = _Run(pattern, _asker(True, asked, policy=True))

        run.go()

        assert asked == run.ran and set(asked) == {"look", "pay"}

    def test_each_call_is_one_line_of_the_log(self, pattern: str) -> None:
        log = EventLog()
        run = _Run(pattern, _asker(True, []), event_log=log)
        seen: list[str] = []
        write = log.append

        def spy(*args: Any, **kwargs: Any) -> Any:
            seen.append(json.dumps([args, kwargs], default=str))
            return write(*args, **kwargs)

        log.append = spy  # type: ignore[method-assign]
        run.go()

        for name in ("look", "pay"):
            lines = [x for x in seen if f'"name": "{name}", "call_id"' in x]
            assert sum("tool/call" in x for x in lines) == run.ran.count(name)
        steps = [x for x in seen if '"tool/call"' in x and '"name": "plan_exec' in x]
        # the record of a tool is redacted where a step of the pattern is handed it
        assert not [x for x in steps if '"value": "look did' in x]

    def test_nobody_to_ask_is_refused_when_it_is_built_and_when_it_starts(
        self, pattern: str
    ) -> None:
        with pytest.raises(AgentError, match="nobody can approve"):
            _Run(pattern, None)
        run = _Run(pattern, _asker(True, []))
        run.agent.hitl = None
        with pytest.raises(AgentError, match="nobody can approve"):
            run.go()
        assert run.ran == [] and run.model.log == []

    def test_a_cancel_during_the_ask_runs_nothing(self, pattern: str) -> None:
        token = CancelToken()

        def ask(request: Any) -> bool:
            token.cancel()
            return True

        run = _Run(
            pattern,
            HumanInTheLoop(approval_callback=ask),
            context=RunContext(cancel=token),
        )

        result = run.go()

        assert result.status is Status.ABORTED and "pay" not in run.ran


def test_a_pattern_run_by_id_takes_the_approver_of_the_host() -> None:
    from fsm_llm.engine.executables import ExecutableRegistry

    registry = ExecutableRegistry()
    registry.load_sources()
    for name in PATTERNS:
        assert "hitl" in registry.get(name).optional_callables, name


def test_a_pattern_with_no_tool_state_takes_no_approver() -> None:
    for name in ("debate", "orchestrator", "adapt", "self_consistency"):
        with pytest.raises((TypeError, AgentError), match="approval"):
            create_agent(name, hitl=_asker(True, []), llm_interface=_Model())
