"""``call.spawn``, ``inbox``, ``as`` and ``handle_key``.

- ``TestTheForm``: the loader rules of the four fields, the alias ``as`` surviving a dump, the
  definition identity of a call that omits them.
- ``TestTheDecision``: Pass 1 writes the ``running`` record of ``mode: spawn``, with no handle.
- ``TestSettleAsksTheRunner``: ``settle_spawn`` against a duck-typed Runner (no thread, no log): the
  exact call it makes, the handle MARKER that makes a retry ask for the same id, the final record,
  every refusal as a record, and what it never takes from the record.
- ``TestWithoutARunner``: a run no Runner holds ends the call ``failed/push_failed``.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import (
    CallStateConfig,
    FSMDefinition,
)
from fsm_llm.engine.context import RunContext
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.spawn_support import (
    CALL_STATUS,
    boss,
    registry,
    worker,
)
from tests.test_fsm_llm.support import (
    apush_frame,
    pop_frame,
)


def _spawn(**extra: Any) -> dict[str, Any]:
    return {"target": "worker", "on_failure": "apology", "spawn": True, **extra}


def _api(
    runner: Any = None,
    *,
    document: dict[str, Any] | None = None,
    llm: ScriptedLLM | None = None,
    **api_kwargs: Any,
) -> API:
    """A parent API over the ``boss`` body (``worker`` is served), with *runner* in its context."""
    reg = registry(worker(), boss())
    body = (document or boss())["body"]["fsm"]
    return API.from_definition(
        copy.deepcopy(body),
        llm_interface=llm or ScriptedLLM(default_response="r"),
        targets=reg,
        context=None if runner is None else RunContext(runner=runner),
        **api_kwargs,
    )


def _record(api: API, cid: str) -> dict[str, Any]:
    frame = api.conversation_stacks[cid][-1].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame)["call_result"]


class TestTheForm:
    @pytest.mark.parametrize(
        "extra, text",
        [
            # belongs to a pushed frame, and nothing is left to merge it into
            ({"returns": {"a": "b"}}, "a spawning call takes no"),
            ({"max_steps": 3}, "a spawning call takes no"),
            ({"max_seconds": 2.0}, "a spawning call takes no"),
            ({"preserve_history": True}, "a spawning call takes no"),
            ({"as": "parent"}, "cannot be 'parent'"),
            ({"as": "has space"}, "String should match"),
            ({"as": ""}, "at least 1"),
            ({"member": "w1"}, "Extra inputs"),  # the JSON key is `as`, never `member`
            ({"inbox": [{"notice": "go"}] * 9}, "at most 8"),
            ({"inbox": [{"notice": "go", "payload": {"x": object()}}]}, "JSON data"),
            ({"inbox": [{"notice": "go", "payload": "x" * 10_001}]}, "at most 10000"),
            ({"inbox": [{"notice": "not a name"}]}, "String should match"),
            ({"inbox": [{"notice": "go", "extra": 1}]}, "Extra inputs"),
            ({"handle_key": "_internal"}, "call handle_key"),
            ({"handle_key": "api_key"}, "call handle_key"),
            ({"handle_key": "call_result"}, "handle_key cannot be"),
            ({"inputs": ["k"], "handle_key": "k"}, "handle_key cannot be"),
        ],
    )
    def test_a_spawn_field_out_of_bounds_is_refused(self, extra, text):
        with pytest.raises(ValidationError, match=text):
            CallStateConfig(**_spawn(**extra))

    def test_an_inbox_entry_is_data_and_a_member_is_kept(self):
        inbox = [{"notice": "go", "payload": {"v": [1, 2.5, None, "t"]}}]
        config = CallStateConfig(
            **_spawn(inbox=inbox, handle_key="child", **{"as": "w1"})
        )
        assert (config.member, config.handle_key) == ("w1", "child")
        assert [e.model_dump() for e in config.inbox] == inbox


class _Dead(Exception):
    """The host died after the child started (a stand-in for a crash between two writes)."""


class _FakeRunner:
    """The duck type the engine calls: ``aspawn_all``; records what it was asked."""

    def __init__(
        self,
        reason: Reason | None = None,
        *,
        hold: bool = False,
        raises: int = 0,
    ) -> None:
        self.reason = reason
        self.raises = raises
        self.calls: list[dict[str, Any]] = []
        self.hold = hold  # a row that only reads the Pass-1 record never settles

    async def aspawn_all(self, parent_handle, requests, **kwargs):
        (request,) = requests
        self.calls.append(
            {
                "parent": parent_handle,
                **request,
                "inputs": dict(request["inputs"]),
                **kwargs,
            }
        )
        if self.raises:
            self.raises -= 1
            raise _Dead
        return [self.reason]


class TestSettleAsksTheRunner:
    def test_a_retry_asks_for_the_same_handle(self):
        """The marker: the settle that died after minting the handle (the host crashed, the call
        was cancelled) is asked again with the SAME id, so the runner accepts the child it already
        started and never starts a second. Kills: a fresh uuid on every settle, a marker written
        after the ask instead of before it."""
        runner = _FakeRunner(raises=1)
        api = _api(runner)
        cid, _ = api.start_conversation()
        api.advance(cid)  # the ask dies: the END settle is guarded and only logs it
        assert _record(api, cid)["status"] == "running"
        marked = _record(api, cid)["handle"]  # the marker is in the record already
        api.advance(cid)  # the next entry settles again
        first, second = runner.calls
        assert first["handle"] == second["handle"] == marked
        assert (
            _record(api, cid)["handle"] == marked
            and _record(api, cid)["status"] == "ok"
        )
        assert api.get_data(cid)["child"] == marked

    def test_a_forged_handle_in_the_record_is_only_ever_asked_not_trusted(self):
        """The record is evidence, never an instruction: a handle a handler wrote is passed to the
        runner (which accepts only a child of THIS parent and target), and the target and inputs
        are the state's own. Kills: a settle that merges the forged handle without asking."""
        runner = _FakeRunner(Reason.PUSH_FAILED)
        api = _api(runner)
        cid, _ = api.start_conversation()
        frame = api.conversation_stacks[cid][-1].conversation_id
        forged = {"status": "running", "state": "launch", "mode": "spawn",
                  "target": "not-the-target", "handle": "someone-elses"}  # fmt: skip
        api.update_context(cid, {"call_result": forged})
        api.advance(cid)
        (call,) = runner.calls
        assert call["target"] == "worker" and call["handle"] == "someone-elses"
        assert _record(api, cid)["reason"] == "push_failed"
        assert "handle" not in _record(api, cid)
        assert "child" not in api.fsm_manager.copy_raw_context_data(frame)

    def test_the_ledger_refusal_says_which_budget_in_the_record(self):
        """Kills: a ``budget_spent`` that does not say it is the ledger's ``runs`` budget."""
        api = _api(_FakeRunner(Reason.BUDGET_SPENT))
        cid, _ = api.start_conversation()
        api.advance(cid)
        assert _record(api, cid)["shared_budget"] == "runs"
        other = _api(_FakeRunner(Reason.PUSH_FAILED))
        cid2, _ = other.start_conversation()
        other.advance(cid2)
        assert "shared_budget" not in _record(other, cid2)

    def test_a_refusal_that_comes_after_the_stack_moved_on_is_not_written(self):
        """A frame pushed while the runner was asked is the top when the refusal comes back, and
        ``update_context`` writes to the top. Kills: a ``failed`` record written without looking
        again (it landed in the new frame and the parent kept waiting)."""
        side = kc._fsm("Side", "s", kc._state("s", response_instructions=""))
        runner = _FakeRunner(Reason.PUSH_FAILED)
        api = _api(runner)
        cid, _ = api.start_conversation()
        ask = runner.aspawn_all

        async def moved(*args: Any, **kwargs: Any) -> list[Reason | None]:
            await apush_frame(api, cid, side)
            return await ask(*args, **kwargs)

        runner.aspawn_all = moved  # type: ignore[method-assign]
        api.advance(cid)
        parent, child = (f.conversation_id for f in api.conversation_stacks[cid])
        manager = api.fsm_manager
        assert "call_result" not in manager.copy_raw_context_data(child)
        record = manager.copy_raw_context_data(parent)["call_result"]
        assert (record["status"], record["handle"]) == (
            "running",
            runner.calls[0]["handle"],
        )
        runner.aspawn_all = ask  # type: ignore[method-assign]
        pop_frame(api, cid)
        api.advance(cid)  # the parent is the top again: asked with the same id
        first, second = runner.calls
        assert first["handle"] == second["handle"]
        assert _record(api, cid)["reason"] == "push_failed"


class TestWithoutARunner:
    def test_a_tool_target_with_spawn_ends_push_failed_in_pass_one(self):
        """A tool is applied in place and is no run to host: refused when it is decided, the tool
        never runs. Kills: a spawn that falls through to the primitive path and runs the tool."""
        from fsm_llm.tools import ToolRegistry

        ran: list[str] = []

        def echo(text: str = "x") -> str:
            """Echo."""
            ran.append(text)
            return text

        tools = ToolRegistry()
        tools.register_function(echo, name="echo", description="echo")
        fsm = boss(target="echo", inputs=[])
        api = API.from_definition(
            fsm["body"]["fsm"],
            llm_interface=ScriptedLLM(default_response="r"),
            targets=registry(worker()),
            tools=tools,
            context=RunContext(runner=_FakeRunner()),
        )
        cid, _ = api.start_conversation()
        api.advance(cid)
        assert (_record(api, cid)["status"], _record(api, cid)["reason"]) == (
            "failed",
            "push_failed",
        )
        assert ran == []


def test_an_edge_that_passes_while_the_spawn_is_still_running_is_refused():
    """The loader's result-edge rule is unchanged by ``spawn``: the parent moves on because settle
    makes the record final, never because an edge may read a ``running`` record. Kills: a loader
    that exempts a spawning call from the rule."""
    fsm = boss()["body"]["fsm"]
    fsm["states"]["launch"]["transitions"][0]["conditions"][0]["logic"] = {
        "!=": [CALL_STATUS, "failed"]
    }
    with pytest.raises(ValidationError):
        FSMDefinition(**fsm)
