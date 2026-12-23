"""``call.preserve_history`` (plan b437dce8 step 9): the call form hands the caller's history over.

``preserve_history`` (default false) makes the pushed child frame what ``push_fsm(preserve_history=
True)`` makes it: the child STARTS with the caller's exchanges as its conversation history (its
prompts render them in the normal history section, under the history cap; no internal key holds
them) and the pop adds ``_sub_conversation_summary`` to the caller. A frame target takes it (a ``choose`` target
too); a tool has no history to receive, so a call that resolves to one ends ``failed/push_failed``
and the tool never runs (the loader cannot know, resolution is at run time). A restart rebuilds
the frame from what its push logged, flag included. A model never writes it (V7 and G5).

Offline: a scripted model, a one-class resolver, a counting tool, no sleep.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fsm_llm import API, create_handler
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_call_settle import (
    _TARGET,
    _child_definition,
    _flow,
    _initial_call,
    _Resolver,
)
from tests.test_fsm_llm.test_call_state import _call, _parent
from tests.test_fsm_llm.test_one_graph_call_revisit import _definition as _loop

_HISTORY = "_inherited_history"
_SUMMARY = "_sub_conversation_summary"


async def _pushed(**config: Any):
    """A parent that greets, takes one user message and enters the call state: the child is
    pushed and has not run yet (it is c1 of three states)."""
    flow = await _flow(
        arrive=True, config=_call(**config), steps=2, speaks="child says"
    )
    await flow.api.aconverse("hello there", flow.cid)
    assert flow.depth() == 2
    return flow


def _child_data(flow: Any) -> dict[str, Any]:
    return flow.api.fsm_manager.copy_raw_context_data(flow.child_frame())


def _child_history(flow: Any) -> list[dict[str, str]]:
    return flow.api.fsm_manager.get_conversation_history(flow.child_frame())


def _speaking(name: str) -> dict[str, Any]:
    """A conversation that answers every message and never ends (its one edge is gated on a
    key nothing writes)."""
    never = {"description": "never", "logic": {"==": [{"var": "stop"}, True]}}
    edge = {"target_state": "end", "description": "end", "conditions": [never]}
    return {
        "name": name,
        "description": name,
        "initial_state": "talk",
        "states": {
            "talk": {
                "id": "talk",
                "description": "talk",
                "purpose": "talk",
                "response_instructions": "Answer the user.",
                "transitions": [edge],
            },
            "end": {"id": "end", "description": "end", "purpose": "end"},
        },
    }


class TestPushFsmPreservesTheHistory:
    """``push_fsm(preserve_history=True)`` is the same push body."""

    def _run(self, **push: Any):
        llm = ScriptedLLM(default_response="noted")
        api = API.from_definition(_speaking("Root"), llm_interface=llm)
        cid, _ = api.start_conversation({})
        root = api.conversation_stacks[cid][0].conversation_id
        conversation = api.fsm_manager.instances[root].context.conversation
        conversation.add_user_message("my order is 4711")
        conversation.add_system_message("I will look at order 4711")
        llm.call_history.clear()
        api.push_fsm(cid, _speaking("Sub"), inherit_context=False, **push)
        child = api.conversation_stacks[cid][1].conversation_id
        return api, cid, llm, child

    def test_without_the_flag_the_child_sees_none_of_it(self):
        api, _, llm, child = self._run()
        assert "4711" not in repr(llm.call_history)
        assert api.fsm_manager.get_conversation_history(child) == [{"system": "noted"}]

    def test_a_resume_keeps_it(self, tmp_path: Path):
        """The push logs the child's state after its greeting, history included."""

        def api_on(log: EventLog) -> API:
            return API.from_definition(
                _speaking("Root"),
                llm_interface=ScriptedLLM(default_response="noted"),
                event_log=log,
            )

        with EventLog(tmp_path) as log:
            api = api_on(log)
            cid, _ = api.start_conversation({})
            api.converse("my order is 4711", cid)
            api.push_fsm(cid, _speaking("Sub"), preserve_history=True)
            before = api.fsm_manager.get_conversation_history(
                api.conversation_stacks[cid][1].conversation_id
            )
            assert {"user": "my order is 4711"} in before
            api.detach(cid)
            api.close()
        with EventLog(tmp_path) as log:
            api = api_on(log)
            api.resume(cid)
            child = api.conversation_stacks[cid][1].conversation_id
            assert api.fsm_manager.get_conversation_history(child) == before
            api.close()


class _Counting(ToolRegistry):
    def __init__(self) -> None:
        super().__init__()
        self.ran = 0

        def tick() -> str:
            """Count a run."""
            self.ran += 1
            return "v"

        self.register_function(tick, name="tick", description="tick")


class TestAToolHasNoHistory:
    async def test_a_tool_target_ends_push_failed_and_never_runs(self):
        """The loader cannot tell a tool from a frame, so the call ends ``failed/push_failed``
        (final record, failure edge) and the tool does not run. Kills: a flag dropped silently
        for a tool, or a tool that runs and ignores it."""
        document = _loop(loops=1)
        document["states"]["work"]["call"]["preserve_history"] = True
        tools = _Counting()
        api = API.from_definition(
            document, llm_interface=ScriptedLLM(default_response="r"), tools=tools
        )
        cid, _ = await api.astart_conversation({})
        frame = api.conversation_stacks[cid][0].conversation_id
        await api.aadvance(cid)
        record = api.fsm_manager.copy_raw_context_data(frame)["call_result"]
        assert record["status"] == "failed" and record["reason"] == "push_failed"
        assert tools.ran == 0


def _api(log: EventLog) -> API:
    """A parent that begins in the call state; a fresh one is the 'other process' of a resume."""
    answer = (
        create_handler("answer")
        .on_state_entry("c3")
        .do(lambda ctx: {"solution": f"solved {ctx.get('topic')}"})
    )
    return API.from_definition(
        _initial_call(_parent(_call(preserve_history=True), response_instructions="")),
        llm_interface=ScriptedLLM(default_response="r"),
        targets=_Resolver({_TARGET: _child_definition(2, None, "c-speaks")}),
        handlers=[answer],
        event_log=log,
    )


class TestARestartKeepsTheFlag:
    def test_resume_and_fork_rebuild_the_frame_with_the_flag_and_the_pop_summarises(
        self, tmp_path: Path
    ):
        """The push logs ``preserve_history`` and ``resume`` and ``fork`` read it back, so a
        restored frame still summarises into its parent at the pop. Kills: a restore that
        rebuilds the frame with the default."""
        root = tmp_path / "log"
        with EventLog(root) as log:
            api = _api(log)
            cid, _ = api.start_conversation({"topic": "why"})
            api.advance(cid)  # the request, then the push at the end of the step
            assert api.conversation_stacks[cid][1].preserve_history is True
            pushes = [e for e in log.read(cid) if e["type"] == "stack/push"]
            assert [p.get("preserve_history") for p in pushes] == [True]
            api.advance(
                cid
            )  # the child's first turn: a fork at this turn has the child alive
            turns = sum(1 for e in log.read(cid) if e["type"] == "turn/end")
        with EventLog(root) as log:
            resumed = _api(log)
            resumed.resume(cid)
            assert resumed.get_stack_depth(cid) == 2
            assert resumed.conversation_stacks[cid][1].preserve_history is True
            forked, _ = resumed.fork(cid, at_turn=turns)
            assert resumed.get_stack_depth(forked) == 2
            assert resumed.conversation_stacks[forked][1].preserve_history is True
            for conversation in (cid, forked):
                resumed.run_until_terminal(conversation, max_steps=10)
                frame = resumed.conversation_stacks[conversation][0].conversation_id
                raw = resumed.fsm_manager.copy_raw_context_data(frame)
                assert raw[_SUMMARY]["fsm_type"] == "Child"
