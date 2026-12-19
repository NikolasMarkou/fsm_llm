"""Role frames: a role on a ``call`` state runs as the ambient role of the frame it pushes
(plan b437dce8 step 12, D-004; design record ``docs/agents_in_fsm.md``, roadmap row E4.9).

A ``call`` state that wears a role and whose target is a FRAME pushes it under that role: the
persona and instructions are a ``<role>`` section of the Pass-2 prompt of the conversation states
of the frame that have no role of their own, ``model`` is the default connection of the frame,
``tools`` narrow the tool names it can resolve, ``approval`` names the host approver of its flagged
tools and ``max_seconds`` narrows its budget. The role is read from the PARENT's own call state at
every site (push, restore, settle) and never from a record. Offline: scripted connections and a
real ``ToolRegistry``; no model, no network.

Where each pinned row of the removed Tier B went: a role on a frame target was refused at
construction (``test_role_wiring.TestARoleOnACallState``) and in Pass 1 and in ``settle``
(``test_call_delegated_removed``); those rows now say the frame runs. What still refuses: a role on a
``pattern`` target (construction), on a tool (``failed/push_failed``).
"""

from __future__ import annotations

import asyncio
import json
import threading
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, HandlerTiming, RoleCatalog, create_handler
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import FSMDefinition, MissingExecutorError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.policy import ApprovalRequest, HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_call_settle import _initial_call, _Resolver
from tests.test_fsm_llm.test_call_state import _call, _parent

CALLS: list[tuple[str, Any]] = []


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def _ping(topic: str) -> str:
    """Ping (not flagged)."""
    CALLS.append(("ping", topic))
    return "pong"


def _note(topic: str) -> str:
    """Note (not flagged)."""
    CALLS.append(("note", topic))
    return "noted"


def _lookup(topic: str) -> str:
    """Look up (not flagged)."""
    CALLS.append(("lookup", topic))
    return "found"


def _mail(topic: str) -> str:
    """Send mail (flagged)."""
    CALLS.append(("mail", topic))
    return "sent"


def _tools() -> ToolRegistry:
    tools = ToolRegistry()
    tools.register_function(_ping, name="ping", description="ping")
    tools.register_function(_note, name="note", description="note")
    tools.register_function(_lookup, name="lookup", description="lookup")
    tools.register_function(
        _mail, name="mail", description="mail", requires_approval=True
    )
    return tools


class _Ask:
    """A scripted approver: records each request and answers ``answer``."""

    def __init__(self, answer: Any = True, *, during: Any = None) -> None:
        self.asks: list[ApprovalRequest] = []

        def callback(request: ApprovalRequest) -> Any:
            self.asks.append(request)
            if during is not None:
                during(request)
            return answer

        self.hitl = HumanInTheLoop(approval_callback=callback)


# --------------------------------------------------------------------------------------
# definitions
# --------------------------------------------------------------------------------------
def _speaking_child(**extra: Any) -> dict[str, Any]:
    """A child that greets in ``c1`` and waits for a user message in ``c2``."""
    return kc._fsm(
        "Child",
        "c1",
        kc._state("c1", response_instructions="Greet", transitions=[kc._go("c2")]),
        kc._state(
            "c2",
            response_instructions="Answer the user",
            # a gate that never passes: the child waits for the user and never ends by itself
            transitions=[
                kc._go(
                    "c3", conditions=kc._when("never", {"==": [{"var": "never"}, 1]})
                )
            ],
        ),
        kc._state("c3", response_instructions=""),
        **extra,
    )


def _tool_child(target: str, **state: Any) -> dict[str, Any]:
    """A child that begins in a ``call`` state applying the tool *target* (silent)."""
    config = _call(target=target, inputs=["topic"], returns={"value": "value"})
    child = _initial_call(_parent(config, response_instructions="", **state))
    # `done` and `apology` hold (a gate that never passes) so a test can read the child's record
    # before the frame ends and pops
    for held in ("done", "apology"):
        child["states"][held]["transitions"] = [
            kc._go(
                "end",
                conditions=kc._when("never", {"==": [{"var": "never"}, 1]}),
            )
        ]
    child["states"]["end"] = kc._state("end", response_instructions="")
    return child


def _middle() -> dict[str, Any]:
    """A frame whose call state pushes ``grandkid``; it holds (never ends by itself)."""
    middle = _initial_call(
        _parent(
            _call(target="grandkid", inputs=["topic"], returns={"value": "value"}),
            response_instructions="",
        )
    )
    for held in ("done", "apology"):
        middle["states"][held]["transitions"] = [
            kc._go("end", conditions=kc._when("never", {"==": [{"var": "never"}, 1]}))
        ]
    middle["states"]["end"] = kc._state("end", response_instructions="")
    return middle


def _role_parent(
    child: str = "kid",
    role: dict[str, Any] | None = None,
    **config: Any,
) -> dict[str, Any]:
    """A parent that begins in a ``call`` state wearing the role ``r``."""
    cfg = _call(target=child, inputs=["topic"], returns={"answer": "value"})
    cfg.update(config)
    definition = _parent(cfg, response_instructions="")
    definition["roles"] = {"r": role if role is not None else {"persona": "A PIRATE"}}
    definition["states"]["work"]["role"] = "r"
    return _initial_call(definition)


def _api(
    definition: dict[str, Any],
    known: dict[str, dict[str, Any]],
    *,
    base: ScriptedLLM | None = None,
    connections: dict[str, ScriptedLLM] | None = None,
    approvals: dict[str, HumanInTheLoop] | None = None,
    tools: ToolRegistry | None = None,
    **kwargs: Any,
) -> tuple[API, ToolRegistry]:
    registry = tools if tools is not None else _tools()
    catalog = RoleCatalog(connections or {}, tools=registry, approvals=approvals)
    api = API.from_definition(
        definition,
        llm_interface=base or ScriptedLLM(default_response="base"),
        targets=_Resolver(known),
        roles=catalog,
        tools=registry,
        **kwargs,
    )
    return api, registry


def _texts(llm: ScriptedLLM, method: str = "generate_response") -> list[str]:
    """The request bodies of one method (the REPLY calls by default: the role text is Pass 2)."""
    return [
        json.dumps(req.model_dump(mode="json"))
        for name, req in llm.call_history
        if name == method
    ]


def _child_frame(api: API, cid: str) -> str:
    return api.conversation_stacks[cid][1].conversation_id


def _child_record(api: API, cid: str) -> dict[str, Any]:
    raw = api.fsm_manager.copy_raw_context_data(_child_frame(api, cid))
    assert raw is not None
    return raw["call_result"]


# --------------------------------------------------------------------------------------
class TestTheRoleServesTheFrame:
    def _run(self, **kw: Any):
        conn = ScriptedLLM(default_response="from conn")
        base = ScriptedLLM(default_response="from base")
        role = {
            "persona": "A PIRATE",
            "instructions": "Say arr",
            "model": "conn",
        }
        known = {"kid": _speaking_child()}
        api, _ = _api(
            _role_parent(role=role),
            known,
            base=base,
            connections={"conn": conn},
            **kw,
        )
        cid, _greeting = api.start_conversation({"topic": "why"})
        api.advance(cid)  # the request, the push, the greeting of the child
        return api, cid, base, conn

    def test_a_push_that_fails_in_the_greeting_leaves_no_ambient_role(self) -> None:
        """The role is kept BEFORE the child starts (its greeting speaks under it) and removed when
        the push fails: no child, no table entry, and the call ends with a final record."""
        dead = ScriptedLLM()  # nothing scripted: the greeting of the child raises
        api, _ = _api(
            _role_parent(role={"persona": "p", "model": "dead"}),
            {"kid": _speaking_child()},
            connections={"dead": dead},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 1
        assert api.fsm_manager._bindings.ambient == {}
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][0].conversation_id
        )["call_result"]
        assert record["status"] == "failed"
        assert dead.unexpected  # the child's greeting did go to the role's connection

    def test_a_push_the_host_refuses_before_the_child_starts_leaves_no_ambient_role(
        self,
    ) -> None:
        """The child holds a role the catalog cannot serve: ``apush`` refuses it before any
        conversation exists, so only the push's own cleanup can drop the table entry."""
        child = _speaking_child(roles={"own": {"model": "ghost"}})
        child["states"]["c1"]["role"] = "own"
        api, _ = _api(
            _role_parent(role={"persona": "p"}),
            {"kid": child},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 1
        assert api.fsm_manager._bindings.ambient == {}
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][0].conversation_id
        )["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "push_failed")


# --------------------------------------------------------------------------------------
class TestAnLlmStateOfTheFrameTakesTheConnection:
    """The model turns of a graph agent (``react`` and the like) are ``llm`` states, which wear no
    role of their own: the ambient role is what gives them the connection and the label."""

    @staticmethod
    def _llm_child() -> dict[str, Any]:
        final = kc._when("turn", {"==": [{"var": "turn.kind"}, "final"]})
        return kc._fsm(
            "LlmKid",
            "ask",
            kc._state(
                "ask",
                llm={"tools": kc._CompletionTools, "result_key": "turn"},
                transitions=[kc._go("end", conditions=final)],
            ),
            kc._state("end", response_instructions=""),
        )

    def _run(self, role: dict[str, Any] | None, **kw: Any):
        conn = ScriptedLLM(replies=["from conn"], default_response="spoken")
        base = ScriptedLLM(replies=["from base"], default_response="spoken")
        definition = _role_parent(role=role or {"persona": "p"})
        if role is None:
            del definition["states"]["work"]["role"], definition["roles"]
        api, _ = _api(
            definition,
            {"kid": self._llm_child()},
            base=base,
            connections={"conn": conn},
            handlers=[
                # the transcript of a model turn is an internal key: a handler seeds it
                create_handler("seed")
                .at(HandlerTiming.START_CONVERSATION)
                .do(
                    lambda ctx: {
                        "_completion_messages": [{"role": "user", "content": "hi"}]
                    }
                )
            ],
            **kw,
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)  # push
        api.advance(cid)  # the child's model turn
        return api, cid, base, conn


# --------------------------------------------------------------------------------------
class TestToolsNarrowAndNeverWiden:
    def _outcome(self, role: dict[str, Any], target: str, **kw: Any) -> tuple[Any, Any]:
        api, _ = _api(
            _role_parent(role=role),
            {"kid": _tool_child(target)},
            **kw,
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)  # push
        api.advance(cid)  # the child's call state decides and settle applies it
        record = _child_record(api, cid)
        return record["status"], record["reason"] if "reason" in record else None

    def test_an_empty_list_gives_the_frame_no_tool(self) -> None:
        status, reason = self._outcome({"tools": []}, "note")
        assert (status, reason) == ("failed", Reason.UNKNOWN_TARGET.value)
        assert CALLS == []


# --------------------------------------------------------------------------------------
class TestApprovalInsideTheFrame:
    def _flagged(self, ask: _Ask | None, **role: Any):
        role = {"tools": ["mail"], **role}
        approvals = {} if ask is None else {"human": ask.hitl}
        if ask is not None:
            role["approval"] = "human"
        return _api(
            _role_parent(role=role),
            {"kid": _tool_child("mail")},
            approvals=approvals,
        )

    def test_the_roles_approver_gates_a_flagged_tool_inside_the_frame(self) -> None:
        ask = _Ask(True)
        api, _registry = self._flagged(ask)
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        api.advance(cid)
        assert len(ask.asks) == 1 and CALLS == [("mail", "why")]
        assert _child_record(api, cid)["status"] == "ok"

    def test_a_denial_runs_nothing(self) -> None:
        ask = _Ask(False)
        api, _ = self._flagged(ask)
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        api.advance(cid)
        record = _child_record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "approval_denied")
        assert CALLS == []

    def test_with_no_approver_anywhere_a_flagged_tool_fails_closed(self) -> None:
        with pytest.raises(MissingExecutorError):
            # a role that names a flagged tool with no approval is refused by the catalog rules
            self._flagged(None)
        api, _ = _api(
            _role_parent(role={"persona": "p"}),  # no `tools`: the host binding
            {"kid": _tool_child("mail")},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        api.advance(cid)
        assert _child_record(api, cid)["reason"] == "approval_required"
        assert CALLS == []

    def test_the_approval_of_the_role_does_not_leak_to_the_root_frame(self) -> None:
        ask = _Ask(True)
        api, _ = self._flagged(ask)
        cid, _ = api.start_conversation({"topic": "why"})
        root = api.conversation_stacks[cid][0].conversation_id
        from fsm_llm.engine.api.frames import approver_of

        assert approver_of(api, root) is None  # the API's own approver: none given

    def test_an_inner_role_cannot_loosen_the_approval_of_the_role_around_it(
        self,
    ) -> None:
        """The outer role asks a human that says no; the role of the call inside the frame names
        an approver that says yes: the enclosing approver stays, the tool does not run."""
        strict, lenient = _Ask(False), _Ask(True)
        middle = _middle()
        middle["roles"] = {"inner": {"tools": ["mail"], "approval": "lenient"}}
        middle["states"]["work"]["role"] = "inner"
        api, _ = _api(
            _role_parent(role={"tools": ["mail"], "approval": "strict"}),
            {"kid": middle, "grandkid": _tool_child("mail")},
            approvals={"strict": strict.hitl, "lenient": lenient.hitl},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        for _step in range(3):
            api.advance(cid)  # push kid, push grandkid, the grandchild asks
        assert api.get_stack_depth(cid) == 3
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][2].conversation_id
        )["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "approval_denied")
        assert len(strict.asks) == 1 and lenient.asks == [] and CALLS == []

    def test_one_approver_behind_the_api_and_the_role_is_asked_once(self) -> None:
        ask = _Ask(True)
        api, _ = _api(
            _role_parent(role={"tools": ["mail"], "approval": "human"}),
            {"kid": _tool_child("mail")},
            approvals={"human": ask.hitl},
            approver=ask.hitl,
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        api.advance(cid)
        assert len(ask.asks) == 1 and CALLS == [("mail", "why")]

    def test_inputs_that_change_while_the_second_approver_is_asked_run_nothing(
        self,
    ) -> None:
        """Both grants are for ONE call: a context that changed during the second ask is a call
        nobody granted."""
        holder: dict[str, Any] = {}

        def change(request: ApprovalRequest) -> None:
            api, cid = holder["api"], holder["cid"]
            api.update_context(cid, {"topic": "something else"})

        first, second = _Ask(True), _Ask(True, during=change)
        api, _ = _api(
            _role_parent(role={"tools": ["mail"], "approval": "human"}),
            {"kid": _tool_child("mail")},
            approvals={"human": second.hitl},
            approver=first.hitl,
        )
        cid, _ = api.start_conversation({"topic": "why"})
        holder.update(api=api, cid=cid)
        api.advance(cid)
        api.advance(cid)
        assert len(first.asks) >= 1 and len(second.asks) >= 1
        assert ("mail", "why") not in CALLS

    async def test_a_cancel_during_the_ask_leaves_the_child_pushed_and_the_next_entry_resumes(
        self,
    ) -> None:
        """The Tier B limit that closes: a cancel of the turn while the human is asked leaves the
        frame pushed and its record ``running`` with no marker, the tool does not run, and the
        next entry asks again and finishes the call."""
        entered = threading.Event()
        release = threading.Event()

        def during(request: ApprovalRequest) -> None:
            entered.set()
            release.wait(timeout=10)

        ask = _Ask(True, during=during)  # a yes once released
        api, _ = self._flagged(ask)
        cid, _ = await api.astart_conversation({"topic": "why"})
        await api.aadvance(cid)  # push the child
        task = asyncio.ensure_future(api.aadvance(cid))
        await asyncio.get_running_loop().run_in_executor(None, entered.wait, 10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.05)
        assert api.get_stack_depth(cid) == 2  # the child is still pushed
        record = _child_record(api, cid)
        assert record["status"] == "running" and "started" not in record
        assert CALLS == []
        ask.asks.clear()
        await api.aadvance(cid)  # the next entry asks again and applies the tool
        assert len(ask.asks) == 1 and CALLS == [("mail", "why")]
        assert _child_record(api, cid)["status"] == "ok"


# --------------------------------------------------------------------------------------
class TestTheBudgetOnlyNarrows:
    def _budget(self, role: float | None, config: float | None) -> Any:
        roles: dict[str, Any] = {} if role is None else {"max_seconds": role}
        roles.setdefault("persona", "p")
        extra = {} if config is None else {"max_seconds": config}
        api, _ = _api(_role_parent(role=roles, **extra), {"kid": _speaking_child()})
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        budget = api.fsm_manager._turn_budgets.get(_child_frame(api, cid))
        return None if budget is None else budget.max_seconds

    def test_a_role_budget_alone_applies(self) -> None:
        assert self._budget(7, None) == 7

    def test_no_budget_stays_none(self) -> None:
        assert self._budget(None, None) is None


# --------------------------------------------------------------------------------------
class TestRestoreReadsTheRoleAgain:
    def _api(self, log: EventLog, conn: ScriptedLLM) -> API:
        api, _ = _api(
            _role_parent(role={"persona": "A PIRATE", "model": "conn"}),
            {"kid": _speaking_child()},
            connections={"conn": conn},
            event_log=log,
        )
        return api

    def test_resume_rebuilds_the_frame_under_the_same_role(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "log"
        with EventLog(root) as log:
            api = self._api(log, ScriptedLLM(default_response="a"))
            cid, _ = api.start_conversation({"topic": "why"})
            api.advance(cid)  # the child is pushed and greeted
            assert api.get_stack_depth(cid) == 2
            api.detach(cid)
        conn = ScriptedLLM(default_response="b")
        with EventLog(root) as log:
            api = self._api(log, conn)
            api.resume(cid)
            assert api.get_stack_depth(cid) == 2
            assert conn.call_history == []  # resuming asks no model
            api.converse("hello", cid)
            (request,) = _texts(
                conn
            )  # the reply of the turn (the greeting was not repeated)
            assert (
                "A PIRATE" in request
            )  # the role was derived again, not read from the log
            api.end_conversation(cid)


# --------------------------------------------------------------------------------------
class TestWhatStaysRefused:
    def test_the_approval_of_a_role_is_asked_about_a_call_to_a_tool(self) -> None:
        ask = _Ask(True)
        api, _ = _api(
            _role_parent(child="mail", role={"tools": ["mail"], "approval": "human"}),
            {},
            approvals={"human": ask.hitl},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][0].conversation_id
        )["call_result"]
        assert record["status"] == "ok" and CALLS == [("mail", "why")]
        assert [a.tool_name for a in ask.asks] == ["mail"]

    def test_a_denial_by_the_approval_of_a_role_runs_no_tool(self) -> None:
        ask = _Ask(False)
        api, _ = _api(
            _role_parent(child="mail", role={"tools": ["mail"], "approval": "human"}),
            {},
            approvals={"human": ask.hitl},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][0].conversation_id
        )["call_result"]
        assert (record["status"], record["reason"]) == (
            "failed",
            Reason.APPROVAL_DENIED.value,
        )
        assert CALLS == []

    def test_a_spawn_from_inside_a_role_frame_ends_push_failed(self) -> None:
        """A spawned run is a root of its own and would shed the narrowing and the approvers of
        the frame: the Runner is never asked."""
        asked: list[Any] = []

        class _Host:
            async def aspawn(self, *args: Any, **kwargs: Any) -> None:
                asked.append(args)

        child = _tool_child("ping")
        child["states"]["work"]["call"] = {
            "target": "grandkid",
            "spawn": True,
            "on_failure": child["states"]["work"]["call"]["on_failure"],
        }
        api, _ = _api(
            _role_parent(role={"tools": []}),
            {"kid": child, "grandkid": _tool_child("ping")},
            context=RunContext(runner=_Host()),
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        api.advance(cid)
        record = _child_record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert asked == []

    def test_a_role_on_a_pattern_target_is_refused_at_construction(self) -> None:
        import fsm_llm.agents  # noqa: F401  (registers the built-in agent patterns)

        registry = ExecutableRegistry()
        registry.load_sources()
        with pytest.raises(MissingExecutorError) as raised:
            API.from_definition(
                _role_parent(child="react", role={"persona": "p"}),
                llm_interface=ScriptedLLM(default_response="r"),
                targets=registry,
            )
        assert raised.value.details["missing"] == "role_target"
        assert raised.value.details["resolves_as"] == "pattern"

    def test_a_context_scope_on_a_call_role_is_still_refused_by_the_loader(
        self,
    ) -> None:
        with pytest.raises(ValueError):
            FSMDefinition(
                **_role_parent(role={"context_scope": {"read_keys": ["topic"]}})
            )
