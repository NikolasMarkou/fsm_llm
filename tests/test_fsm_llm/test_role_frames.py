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
import copy
import json
import re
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
from tests.test_fsm_llm.test_executable_adapters import _doc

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

    def test_a_role_on_a_frame_call_pushes_the_frame(self) -> None:
        api, cid, _base, _conn = self._run()
        assert api.get_stack_depth(cid) == 2

    def test_the_roles_text_is_a_role_section_of_the_childs_reply_prompt(self) -> None:
        api, cid, _base, conn = self._run()
        (greeting,) = _texts(conn)
        assert "<role_persona>" in greeting and "A PIRATE" in greeting
        assert "<role_instructions>" in greeting and "Say arr" in greeting
        api.converse("hello", cid)  # a turn of the child speaks under the role too
        assert len(_texts(conn)) == 2 and all("A PIRATE" in t for t in _texts(conn))

    def test_the_role_text_never_reaches_the_parents_own_calls(self) -> None:
        _unused_api, _cid, base, _conn = self._run()
        assert not any("A PIRATE" in text for text in _texts(base))

    def test_the_connection_serves_every_model_call_of_the_frame(self) -> None:
        api, cid, base, conn = self._run()
        before = len(base.call_history)
        api.converse("hello", cid)
        # one request per scripted connection: the child's turn went to `conn`, none to the base
        assert len(base.call_history) == before
        assert len(_texts(conn)) == 2  # the greeting and the reply of the turn
        assert (
            len(conn.call_history) > 2
        )  # its extraction call is on the connection too

    def test_a_definition_with_no_role_moves_no_byte_of_the_childs_prompt(self) -> None:
        """The same call with and without the role: the child's prompt differs by the ``<role>``
        section and nothing else, and the parent's own requests are the same bytes."""
        plain_conn = ScriptedLLM(default_response="from conn")
        plain_base = ScriptedLLM(default_response="from base")
        plain, _ = _api(
            _role_parent(role={"model": "conn"}),
            {"kid": _speaking_child()},
            base=plain_base,
            connections={"conn": plain_conn},
        )
        pid, _ = plain.start_conversation({"topic": "why"})
        plain.advance(pid)
        _unused_api, _cid, base, conn = self._run()
        assert _texts(base) == _texts(plain_base)
        (with_role,) = _texts(conn)
        (without,) = _texts(plain_conn)
        section = re.search(r"<role>.*?</role>(\\n)*", with_role)
        assert section is not None
        # the section is the only addition: take it out and the bytes are the plain ones
        assert with_role.replace(section.group(0), "", 1) == without
        assert "<role>" not in without

    def test_a_call_without_a_role_pushes_a_frame_with_no_ambient_role(self) -> None:
        definition = _role_parent()
        del definition["states"]["work"]["role"], definition["roles"]
        api, _ = _api(definition, {"kid": _speaking_child()})
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 2
        assert api.fsm_manager._bindings.ambient == {}

    def test_the_frames_own_role_wins_for_persona_and_connection(self) -> None:
        conn = ScriptedLLM(default_response="from conn")
        other = ScriptedLLM(default_response="from other")
        child = _speaking_child(roles={"own": {"persona": "A POET", "model": "other"}})
        child["states"]["c1"]["role"] = "own"
        api, _ = _api(
            _role_parent(
                role={"persona": "A PIRATE", "instructions": "Say arr", "model": "conn"}
            ),
            {"kid": child},
            connections={"conn": conn, "other": other},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)  # the greeting is c1: it wears the child's own role
        (greeting,) = _texts(other)
        assert "A POET" in greeting and "A PIRATE" not in greeting
        # an unset field of the own role is filled from the ambient role
        assert "Say arr" in greeting
        assert conn.call_history == []
        api.converse("hello", cid)  # c2 has no role of its own: the ambient one
        assert any("A PIRATE" in text for text in _texts(conn))

    def test_the_child_never_reads_the_parents_roles_table(self) -> None:
        """The child names a role the PARENT's table holds and its own lacks: it does not load."""
        child = _speaking_child()
        child["states"]["c1"]["role"] = "r"  # `r` is the parent's role
        with pytest.raises(ValueError):
            FSMDefinition(**child)

    def test_the_log_labels_the_frames_calls_with_the_ambient_role_name(
        self, tmp_path: Path
    ) -> None:
        conn = ScriptedLLM(default_response="from conn")
        with EventLog(tmp_path / "log") as log:
            api, _ = _api(
                _role_parent(role={"persona": "p", "model": "conn"}),
                {"kid": _speaking_child()},
                connections={"conn": conn},
                event_log=log,
            )
            cid, _ = api.start_conversation({"topic": "why"})
            api.advance(cid)
            api.converse("hello", cid)
            requests = [e for e in log.read(cid) if e["type"] == "llm/request"]
            api.end_conversation(cid)
        labelled = [r for r in requests if r.get("role") == "r"]
        assert {r["call_type"] for r in labelled} >= {
            "greeting",
            "response_generation",
        }
        assert len(requests) == len(labelled)  # the parent's call states ask no model

    def test_the_ambient_role_goes_with_its_frame(self) -> None:
        """The table holds the role of a frame only while the frame is open: a frame that ended and
        popped (or any end of the conversation) leaves nothing behind."""
        api, _ = _api(_role_parent(role={"persona": "p"}), {"kid": _tool_child("note")})
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        assert len(api.fsm_manager._bindings.ambient) == 1
        api.end_conversation(cid)
        assert api.fsm_manager._bindings.ambient == {}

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

    def test_a_popped_frame_leaves_no_ambient_role(self) -> None:
        child = _speaking_child()
        child["states"]["c2"]["transitions"] = [
            kc._go("c3")
        ]  # the child ends by itself
        api, _ = _api(_role_parent(role={"persona": "p"}), {"kid": child})
        cid, _ = api.start_conversation({"topic": "why"})
        api.run_until_terminal(cid, max_steps=10)
        assert api.get_stack_depth(cid) == 1
        assert api.fsm_manager._bindings.ambient == {}

    def test_the_record_never_holds_the_role(self) -> None:
        api, cid, _base, _conn = self._run()
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][0].conversation_id
        )["call_result"]
        text = json.dumps(record)
        assert "PIRATE" not in text and "conn" not in text and "Say arr" not in text

    def test_a_forged_request_cannot_choose_the_role(self) -> None:
        """A forged ``call_result`` names another target and role fields: the push derives the
        target and the role from the parent's own state, so the record selects nothing."""
        conn = ScriptedLLM(default_response="from conn")
        forged = {
            "status": "running",
            "state": "work",
            "mode": "frame",
            "target": "kid",
            "request": {"target": "kid", "role": "evil", "tools": ["mail"]},
        }
        api, _ = _api(
            _role_parent(role={"persona": "A PIRATE", "model": "conn"}),
            {"kid": _speaking_child()},
            connections={"conn": conn},
        )
        cid, _ = api.start_conversation({"topic": "why", "call_result": forged})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 2
        assert "A PIRATE" in _texts(conn)[0]
        assert api.fsm_manager._bindings.ambient[_child_frame(api, cid)].tools is None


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

    def test_the_model_turn_goes_to_the_roles_connection(self) -> None:
        _unused_api, _cid, base, conn = self._run({"model": "conn"})
        assert len(conn.requests) == 1 and base.requests == []

    def test_without_a_role_the_model_turn_stays_on_the_conversations_interface(
        self,
    ) -> None:
        _unused_api, _cid, base, conn = self._run(None)
        assert len(base.requests) == 1 and conn.requests == []

    def test_a_role_that_names_no_connection_leaves_it_on_the_base(self) -> None:
        _unused_api, _cid, base, conn = self._run({"persona": "p"})
        assert len(base.requests) == 1 and conn.requests == []

    def test_the_request_is_labelled_with_the_role(self, tmp_path: Path) -> None:
        with EventLog(tmp_path / "log") as log:
            api, cid, _base, _conn = self._run({"model": "conn"}, event_log=log)
            requests = [e for e in log.read(cid) if e["type"] == "llm/request"]
            api.end_conversation(cid)
        # the greeting of the state and its model turn: both under the ambient role
        assert [(r["call_type"], r.get("role")) for r in requests] == [
            ("greeting", "r"),
            ("completion", "r"),
        ]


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

    def test_omitted_tools_keep_the_host_binding(self) -> None:
        assert self._outcome({"persona": "p"}, "note")[0] == "ok"
        assert CALLS == [("note", "why")]

    def test_a_named_tool_is_served(self) -> None:
        assert self._outcome({"tools": ["note"]}, "note")[0] == "ok"

    def test_a_tool_outside_the_role_is_not_resolvable_in_the_frame(self) -> None:
        status, reason = self._outcome({"tools": ["note"]}, "ping")
        assert (status, reason) == ("failed", Reason.UNKNOWN_TARGET.value)
        assert CALLS == []  # the host holds `ping`; the frame cannot reach it

    def test_an_empty_list_gives_the_frame_no_tool(self) -> None:
        status, reason = self._outcome({"tools": []}, "note")
        assert (status, reason) == ("failed", Reason.UNKNOWN_TARGET.value)
        assert CALLS == []

    def test_a_role_cannot_name_a_tool_the_host_lacks(self) -> None:
        with pytest.raises(MissingExecutorError) as raised:
            _api(
                _role_parent(role={"tools": ["ghost"]}),
                {"kid": _tool_child("note")},
            )
        assert raised.value.details["missing"] == "tool"

    def test_a_nested_role_intersects_and_never_widens(self) -> None:
        """The outer role allows ping and note; the call inside the frame names ping and lookup:
        only the common name survives, and a name the outer role dropped does not come back."""
        # outer frame `kid` calls `grandkid` under a role that names ping and lookup
        inner = _tool_child(
            "lookup"
        )  # the grandchild tries a tool the OUTER role dropped
        middle = _middle()
        middle["roles"] = {"inner": {"tools": ["ping", "lookup"]}}
        middle["states"]["work"]["role"] = "inner"
        api, _ = _api(
            _role_parent(role={"tools": ["ping", "note"]}),
            {"kid": middle, "grandkid": inner},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)  # push kid
        api.advance(cid)  # kid decides, settle pushes grandkid
        assert api.get_stack_depth(cid) == 3
        ambient = api.fsm_manager._bindings.ambient[
            api.conversation_stacks[cid][2].conversation_id
        ]
        assert ambient.tools == frozenset({"ping"})  # {ping, note} & {ping, lookup}
        api.advance(cid)  # grandkid asks for `lookup`, which the outer role dropped
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][2].conversation_id
        )["call_result"]
        assert (record["status"], record["reason"]) == (
            "failed",
            Reason.UNKNOWN_TARGET.value,
        )
        assert CALLS == []

    def test_a_call_with_no_role_inside_a_role_frame_hands_the_role_on(self) -> None:
        middle = _middle()
        api, _ = _api(
            _role_parent(role={"tools": ["note"]}),
            {"kid": middle, "grandkid": _tool_child("ping")},
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        api.advance(cid)
        assert api.get_stack_depth(cid) == 3
        api.advance(cid)  # the grandchild may not use `ping` either
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][2].conversation_id
        )["call_result"]
        assert record["reason"] == Reason.UNKNOWN_TARGET.value and CALLS == []

    def test_the_narrowing_is_the_frames_and_never_the_parents(self) -> None:
        api, _ = _api(_role_parent(role={"tools": []}), {"kid": _speaking_child()})
        cid, _ = api.start_conversation({"topic": "t"})
        api.advance(cid)
        root, child = (f.conversation_id for f in api.conversation_stacks[cid])
        assert "note" in api.fsm_manager._scope_for(root)[1]
        assert "note" not in api.fsm_manager._scope_for(child)[1]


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

    @pytest.mark.parametrize(
        ("target", "policy", "api_says", "role_says", "reason", "asked"),
        [
            # an API policy gates an unflagged tool: a callback-only role approver, which never
            # asks about an unflagged tool, must not let it through
            ("ping", True, False, True, "approval_denied", (1, 0)),
            ("ping", True, True, False, None, (1, 0)),
            ("mail", True, False, True, "approval_denied", (1, 0)),
            ("mail", False, True, False, "approval_denied", (1, 1)),
            ("mail", False, False, True, "approval_denied", (1, 0)),
            ("mail", False, True, True, None, (1, 1)),
            # the API's policy gates nothing: the role's approver still decides the flagged tool
            ("mail", None, False, False, "approval_denied", (0, 1)),
            ("mail", None, False, True, None, (0, 1)),
        ],
    )
    def test_a_call_in_the_frame_needs_the_apis_approver_and_the_roles(
        self,
        target: str,
        policy: bool | None,
        api_says: bool,
        role_says: bool,
        reason: str | None,
        asked: tuple[int, int],
    ) -> None:
        """The approvers compose: the tool runs only when the API's approver AND the role's let it
        (``policy``: ``True`` gates every call, ``False`` is a callback with no policy, ``None`` a
        policy that gates nothing). Kills: a role approver that replaces the API's, and an API
        approver that replaces the role's."""
        api_asks: list[ApprovalRequest] = []

        def decide(request: ApprovalRequest) -> bool:
            api_asks.append(request)
            return api_says

        rule: dict[str, Any] = {}
        if policy is not False:
            rule["approval_policy"] = lambda call, context: policy is True
        host = HumanInTheLoop(approval_callback=decide, **rule)
        role_ask = _Ask(role_says)
        api, _ = _api(
            _role_parent(role={"tools": [target], "approval": "human"}),
            {"kid": _tool_child(target)},
            approvals={"human": role_ask.hitl},
            approver=host,
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        api.advance(cid)
        record = _child_record(api, cid)
        assert (len(api_asks), len(role_ask.asks)) == asked
        if reason is None:
            assert record["status"] == "ok" and CALLS == [(target, "why")]
        else:
            assert (record["status"], record["reason"]) == ("failed", reason)
            assert CALLS == []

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

    def test_the_role_narrows_the_call(self) -> None:
        assert self._budget(5, 20) == 5

    def test_the_role_never_widens_the_call(self) -> None:
        assert self._budget(50, 20) == 20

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

    def test_fork_rebuilds_the_frame_under_the_same_role(self, tmp_path: Path) -> None:
        with EventLog(tmp_path / "log") as log:
            api = self._api(log, ScriptedLLM(default_response="a"))
            cid, _ = api.start_conversation({"topic": "why"})
            api.advance(cid)
            api.converse("hello", cid)
            conn = ScriptedLLM(default_response="b")
            forked_api = self._api(log, conn)
            new_id, _state = forked_api.fork(cid, at_turn=2)
            assert forked_api.get_stack_depth(new_id) == 2
            forked_api.converse("again", new_id)
            assert "A PIRATE" in _texts(conn)[0]
            assert (
                conn.call_history
            )  # the connection of the role served the forked frame

    def test_a_frame_with_no_call_state_below_it_gets_no_ambient_role(
        self, tmp_path: Path
    ) -> None:
        """A frame pushed by the host (``push_fsm``) is no call: restoring it gives no role."""
        root = tmp_path / "log"
        plain = _speaking_child()
        with EventLog(root) as log:
            api = API.from_definition(
                kc._fsm(
                    "Root",
                    "a",
                    kc._state("a", response_instructions="Say a"),
                ),
                llm_interface=ScriptedLLM(default_response="r"),
                event_log=log,
            )
            cid, _ = api.start_conversation()
            api.push_fsm(cid, FSMDefinition(**plain))
            api.detach(cid)
        with EventLog(root) as log:
            api = API.from_definition(
                kc._fsm("Root", "a", kc._state("a", response_instructions="Say a")),
                llm_interface=ScriptedLLM(default_response="r"),
                event_log=log,
            )
            api.resume(cid)
            assert api.get_stack_depth(cid) == 2
            assert api.fsm_manager._bindings.ambient == {}
            api.end_conversation(cid)


# --------------------------------------------------------------------------------------
class TestWhatStaysRefused:
    def test_a_role_on_a_call_to_a_tool_applies_it_and_narrows_nothing_by_default(
        self,
    ) -> None:
        api, _ = _api(_role_parent(child="note", role={"persona": "p"}), {})
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][0].conversation_id
        )["call_result"]
        assert (record["status"], record["reason"]) == ("ok", None)
        assert CALLS == [("note", "why")] and api.get_stack_depth(cid) == 1

    def test_the_tools_of_a_role_bound_a_call_to_a_tool(self) -> None:
        api, _ = _api(_role_parent(child="note", role={"tools": ["ping"]}), {})
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        record = api.fsm_manager.copy_raw_context_data(
            api.conversation_stacks[cid][0].conversation_id
        )["call_result"]
        assert (record["status"], record["reason"]) == (
            "failed",
            Reason.UNKNOWN_TARGET.value,
        )
        assert CALLS == []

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

    def test_a_model_graph_carries_no_roles_table(self) -> None:
        """The graph a model writes (an ``eval`` target, a design draft) runs INSIDE the ambient
        role of the call that runs it and carries none of its own: G5 and V7 refuse both fields."""
        from fsm_llm.core.verify.check import check_executable

        document = _doc("fsm", "kid", fsm=_speaking_child())
        document["body"]["fsm"]["roles"] = {"r": {"persona": "p"}}
        document["body"]["fsm"]["states"]["c1"]["role"] = "r"
        report = check_executable(document, allow={}, origin="model")
        assert not report.is_valid
        assert any("role" in message for message in report.errors)

    def test_a_graph_target_through_a_registry_runs_under_the_role(self) -> None:
        conn = ScriptedLLM(default_response="from conn")
        registry = ExecutableRegistry()
        registry.add_document(_doc("fsm", "kid", fsm=_speaking_child()))
        api = API.from_definition(
            _role_parent(role={"persona": "A PIRATE", "model": "conn"}),
            llm_interface=ScriptedLLM(default_response="base"),
            targets=registry,
            roles=RoleCatalog({"conn": conn}),
        )
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 2
        assert "A PIRATE" in _texts(conn)[0]


class TestAConfiguredAgentFrame:
    def test_an_agent_frame_runs_under_the_role_on_its_connection(self) -> None:
        """A ``native_fc`` agent registered as a frame target takes the ambient connection for its
        model turns (``llm`` states): the role's connection serves every ``complete`` call and the
        conversation's own interface none."""
        from fsm_llm.agents import Agent
        from tests import pattern_runs as runs
        from tests.test_fsm_llm_agents import test_agent_frames as frames

        base, conn = frames._Native(), frames._Native()
        agent = Agent(
            "native_fc", runs._tools(many=True), max_iterations=3
        )  # speaks on the caller's
        registry = ExecutableRegistry()
        registry.register(agent.as_executable(frames._TARGET))
        definition = frames._parent()
        definition["roles"] = {"r": {"persona": "A PIRATE", "model": "conn"}}
        definition["states"]["ask"]["role"] = "r"
        api = API.from_definition(
            definition,
            llm_interface=base,
            targets=registry,
            roles=RoleCatalog({"conn": conn}),
        )
        cid, _ = api.start_conversation({"task": "find it"})
        api.run_until_terminal(cid, max_steps=500, dwell_steps=None)
        record = api.get_data(cid)["call_result"]
        assert (
            record["status"] in {"ok", "failed"} and record["reason"] != "push_failed"
        )
        assert [c for c, _ in conn.log if c == "complete"]
        assert not [c for c, _ in base.log if c == "complete"]


def test_the_definition_helpers_do_not_alias() -> None:
    base = _role_parent()
    other = copy.deepcopy(base)
    other["roles"]["r"]["persona"] = "changed"
    assert base["roles"]["r"]["persona"] == "A PIRATE"
