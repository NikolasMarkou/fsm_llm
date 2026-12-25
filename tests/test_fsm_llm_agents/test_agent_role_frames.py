"""A role on a ``call`` whose target is a configured ``Agent`` frame.

The role's ``tools`` bound the HOST tools of the frame and never the agent's own private steps,
and the role's approver is asked inside the frame whether or not the agent has an approver of
its own. A step that runs the agent's tools by itself is refused under a role policy, which
could not be shown those calls. Scripted models and real registries; no model, no network.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.agents import Agent
from fsm_llm.engine.api.frames import approvers_of, ungrantable
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.test_fsm_llm_agents.test_agent_frames import (
    _TARGET,
    _Native,
    _parent,
    _record,
)


class _Host:
    """Two unflagged host tools and an approver that records every ask."""

    def __init__(self, answer: bool = True, *, policy: bool = True) -> None:
        self.ran: list[str] = []
        self.asked: list[str] = []
        self.tools = ToolRegistry()
        for name in ("search", "calc"):
            self.tools.register_function(
                self._body(name),
                name=name,
                description=f"Tool {name} {{x}}",
                parameter_schema={"properties": {"x": {"type": "string"}}},
            )

        def callback(request: Any) -> bool:
            self.asked.append(request.tool_name)
            return answer

        self.approver = (
            HumanInTheLoop(
                approval_policy=lambda call, ctx: True, approval_callback=callback
            )
            if policy
            else HumanInTheLoop(approval_callback=callback)
        )

    def _body(self, name: str) -> Any:
        def run(params: Any) -> str:
            self.ran.append(name)
            return "result"

        return run

    def call(
        self,
        agent: Agent,
        model: Any,
        role_tools: list[str] | None,
    ) -> tuple[str, str | None]:
        """Run the host of one call over *agent*, the call wearing a role that names the
        approver (``None``: no role); the status and reason of the call."""
        registry = ExecutableRegistry()
        registry.register(agent.as_executable(_TARGET))
        definition = _parent()
        if role_tools is not None:
            definition["roles"] = {"r": {"approval": "human", "tools": role_tools}}
            definition["states"]["ask"]["role"] = "r"
        api = API.from_definition(
            definition,
            llm_interface=model,
            targets=registry,
            roles=RoleCatalog({}, tools=self.tools, approvals={"human": self.approver}),
        )
        conversation_id, _ = api.start_conversation({"task": "find it"})
        api.run_until_terminal(conversation_id, max_steps=500, dwell_steps=None)
        return _record(api.get_data(conversation_id))


def _react(host: _Host, model: Any, **kwargs: Any) -> Agent:
    return Agent("react", host.tools, llm_interface=model, max_iterations=4, **kwargs)


# -- the role's approver is asked ---------------------------------------------------------


def test_a_roles_policy_is_asked_in_a_frame_whose_agent_has_no_approver() -> None:
    host, model = _Host(answer=False), runs.ScriptedModel()
    host.call(_react(host, model), model, ["search", "calc"])
    assert host.asked and set(host.asked) == {"search"}
    assert host.ran == []


def test_a_role_with_approval_and_tools_runs_a_react_frame_end_to_end() -> None:
    host, model = _Host(answer=True), runs.ScriptedModel()
    status, reason = host.call(_react(host, model), model, ["search"])
    assert (status, reason) == ("ok", None)
    assert host.ran and host.asked == host.ran  # every run of the tool was asked about


# -- the agent's own private steps --------------------------------------------------------


@pytest.mark.parametrize("answer", [True, False])
def test_a_role_policy_is_asked_for_each_call_of_a_native_turn(answer: bool) -> None:
    host, model = _Host(answer=answer), _Native()
    agent = Agent("native_fc", host.tools, max_iterations=3)
    host.call(agent, model, ["search", "calc"])
    assert host.asked and set(host.asked) == {"search"}
    assert host.ran == (host.asked if answer else [])


def test_the_branches_of_a_parallel_state_that_are_own_steps_need_no_approval() -> None:
    host, model = _Host(answer=False), runs.ScriptedModel()
    agent = Agent("self_consistency", llm_interface=model)
    assert host.call(agent, model, ["search"]) == ("ok", None)
    assert host.asked == []


# -- a flagged tool of a program with no approver ------------------------------------------


class _Program:
    def __init__(self, approver: Any) -> None:
        self.approver = approver
        self.private_steps = {"own": frozenset(), "turn": frozenset({"search"})}


class _Manager:
    def __init__(self, program: _Program, approvers: tuple[Any, ...]) -> None:
        from fsm_llm.engine.kinds.bindings import FrameBindings
        from fsm_llm.engine.roles import AmbientRole

        self._bindings = FrameBindings()
        self._bindings.bind(
            "f", frame=program, ambient=AmbientRole(name="r", approvers=approvers)
        )


class _Api:
    _approver = None

    def __init__(self, program: _Program, approvers: tuple[Any, ...]) -> None:
        self.fsm_manager = _Manager(program, approvers)


def test_a_roles_approver_is_not_lent_to_a_flagged_tool() -> None:
    host = _Host()
    api: Any = _Api(_Program(None), (host.approver,))
    assert ungrantable(api, "f", "search", True)
    assert not ungrantable(api, "f", "search", False)
    assert approvers_of(api, "f", "search") == (host.approver,)
    own = _Host()
    api = _Api(_Program(own.approver), (host.approver,))
    assert not ungrantable(api, "f", "search", True)
    assert approvers_of(api, "f", "search") == (own.approver, host.approver)
    assert approvers_of(api, "f", "own") == (own.approver,)
    assert ungrantable(api, "f", "turn", False)
