"""A role on a ``call`` whose target is a configured ``Agent`` frame (plan b437dce8 step 26).

The role's ``tools`` bound the HOST tools of the frame and never the agent's own private steps,
and the role's approver is asked inside the frame whether or not the agent has an approver of
its own. A step that runs the agent's tools by itself is refused under a role policy, which
could not be shown those calls. Scripted models and real registries; no model, no network.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from fsm_llm.agents import Agent, SemanticMemoryStore
from fsm_llm.agents.pattern_primitives import _PRIMITIVES, DISPATCHING_STEPS
from fsm_llm.engine.api.frames import approvers_of, ungrantable
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import hash_embed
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


def test_without_the_role_the_same_frame_asks_nobody() -> None:
    host, model = _Host(answer=False), runs.ScriptedModel()
    assert host.call(_react(host, model), model, None) == ("ok", None)
    assert host.ran and host.asked == []


def test_a_roles_callback_alone_does_not_gate_an_unflagged_tool() -> None:
    host, model = _Host(answer=False, policy=False), runs.ScriptedModel()
    assert host.call(_react(host, model), model, ["search"]) == ("ok", None)
    assert host.ran and host.asked == []


def test_a_host_tool_outside_the_role_is_still_cut() -> None:
    host, model = _Host(answer=True), runs.ScriptedModel()
    host.call(_react(host, model), model, ["calc"])
    assert "search" not in host.ran


# -- the agent's own private steps --------------------------------------------------------


@pytest.mark.parametrize("variant", ["memory", "verify"])
def test_a_roles_tools_leave_the_private_steps_of_the_agent(variant: str) -> None:
    host, model = _Host(answer=True), runs.ScriptedModel()
    if variant == "memory":
        agent = Agent(
            "auto_memory",
            host.tools,
            llm_interface=model,
            max_iterations=4,
            memory=SemanticMemoryStore(embed_fn=hash_embed(8)),
        )
    else:
        agent = _react(host, model, verification_fn=runs._rejecting(2))
    status, reason = host.call(agent, model, ["search"])
    assert (status, reason) == ("ok", None)
    # the private steps ran unasked; the host tool was asked about
    assert host.ran and set(host.asked) == {"search"}


def test_a_step_that_runs_the_tools_itself_works_under_tools_that_cover_them() -> None:
    host, model = _Host(answer=True, policy=False), _Native()
    agent = Agent("native_fc", host.tools, max_iterations=3)
    assert host.call(agent, model, ["search", "calc"]) == ("ok", None)
    assert host.ran == ["search"]


def test_a_step_that_runs_the_tools_itself_is_cut_by_tools_that_do_not() -> None:
    host, model = _Host(answer=True, policy=False), _Native()
    agent = Agent("native_fc", host.tools, max_iterations=3)
    status, _ = host.call(agent, model, ["calc"])
    assert status != "ok" and host.ran == []


def test_a_step_that_runs_the_tools_itself_is_refused_under_a_role_policy() -> None:
    host, model = _Host(answer=True), _Native()
    agent = Agent("native_fc", host.tools, max_iterations=3)
    status, _ = host.call(agent, model, ["search", "calc"])
    assert status != "ok"
    assert host.ran == [] and host.asked == []


def test_the_branches_of_a_parallel_state_that_are_own_steps_need_no_approval() -> None:
    host, model = _Host(answer=False), runs.ScriptedModel()
    agent = Agent("self_consistency", llm_interface=model)
    assert host.call(agent, model, ["search"]) == ("ok", None)
    assert host.asked == []


def test_every_private_primitive_is_classified() -> None:
    """A new primitive is a decision: a body that runs the agent's tools or workers belongs in
    ``DISPATCHING_STEPS``, or a role's ``tools`` and policy would not bound it."""
    assert set(_PRIMITIVES) - DISPATCHING_STEPS == {
        "adapt_subtasks",
        "memory_recall",
        "memory_remember",
        "parallel_react_record",
        "native_fc_repair",
        "plan_execute_describe",
        "self_consistency_sample",
        "self_consistency_vote",
        "verify_answer",
    }
    # a security bound, derived from the table: a name that joins or leaves it is a decision
    assert DISPATCHING_STEPS == {
        "native_fc_forced",
        "native_fc_turn",
        "orchestrator_delegate",
        "plan_execute_check",
        "rewoo_execute",
    }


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
