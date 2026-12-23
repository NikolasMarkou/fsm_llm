"""A child graph is handed only data.

A ``call`` state push, a ``synthesize`` state push (its rows are in
``test_fsm_llm_synthesis/test_executor.py``) and ``FsmInstance.arun`` (``Executable.run`` and the
workflow ``ExecutableStep``) drop from the inputs: internal-prefixed names, secret-looking names
and the callee's result keys, always; and a declared output or handler-only key of the callee that
it does not also declare as an input. ``push_fsm`` (host authority) and the inputs of a tool are
not filtered.
Offline: a scripted model.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.registry import ExecutableRegistry
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.state_shapes import raw_state

_SECRET = "hunter2-secret"


def _fsm(
    name: str, initial: str, *states: dict[str, Any], **top: Any
) -> dict[str, Any]:
    return {
        "name": name,
        "description": name,
        "initial_state": initial,
        "states": {s["id"]: s for s in states},
        **top,
    }


def _state(state_id: str, *transitions: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return raw_state(
        {
            "id": state_id,
            "description": state_id,
            "purpose": state_id,
            "response_instructions": "",
            "transitions": list(transitions),
            **extra,
        }
    )


def _edge(
    target: str, logic: dict[str, Any] | None = None, priority: int = 100
) -> dict[str, Any]:
    edge: dict[str, Any] = {
        "target_state": target,
        "description": target,
        "priority": priority,
    }
    if logic is not None:
        edge["conditions"] = [{"description": "c", "logic": logic}]
    return edge


def _verdict_edges(key: str, ok: str = "ok", bad: str = "bad") -> tuple[Any, Any]:
    return (
        _edge(ok, {"==": [{"var": f"{key}.status"}, "ok"]}),
        _edge(bad, {"in": [{"var": f"{key}.status"}, ["failed", "aborted"]]}, 200),
    )


def _idle(**extra: Any) -> dict[str, Any]:
    """One silent step to a terminal state: the child frame stays up for one turn."""
    return _fsm("Idle", "a", _state("a", _edge("b"), **extra), _state("b"))


def _parent(inputs: Any, returns: dict[str, str] | None = None) -> dict[str, Any]:
    call = {
        "target": "kid",
        "inputs": inputs,
        "returns": returns or {},
        "on_failure": "bad",
        "result_key": "parent_rec",
    }
    return _fsm(
        "Parent",
        "c",
        _state("c", *_verdict_edges("parent_rec"), call=call),
        _state("ok"),
        _state("bad"),
    )


def _registry(
    body: dict[str, Any],
    *,
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
    results: dict[str, str] | None = None,
) -> ExecutableRegistry:
    document: dict[str, Any] = {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "kid",
        "contract": {"inputs": list(inputs), "outputs": list(outputs)},
        "requires": {"tools": "some"},
        "body": {"fsm": body},
    }
    if results is not None:
        document["body"]["strategy"] = {
            "results": results,
            "solution_key": next(iter(results)),
        }
    registry = ExecutableRegistry()
    registry.add_document(document)
    return registry


def _llm(*replies: Any) -> ScriptedLLM:
    return ScriptedLLM(list(replies), default_response="r")


def _pushed(
    sent: Any,
    seed: dict[str, Any],
    body: dict[str, Any] | None = None,
    **contract: Any,
) -> dict[str, Any]:
    """Start the parent and return the raw context of the child frame it pushed."""
    api = API.from_definition(
        _parent(sent),
        targets=_registry(body or _idle(), **contract),
        llm_interface=_llm(),
    )
    root, _ = api.start_conversation(dict(seed))
    api.advance(root)
    stack = api.conversation_stacks[root]
    assert len(stack) == 2, api.get_data(root).get("parent_rec")
    return api.fsm_manager.copy_raw_context_data(stack[-1].conversation_id)


def _drive(api: API, root: str) -> dict[str, Any]:
    for _ in range(6):
        if api.has_conversation_ended(root):
            break
        api.advance(root)
    assert api.has_conversation_ended(root)
    return api.get_data(root)


def _guarded(ran: list[int]) -> tuple[dict[str, Any], ToolRegistry]:
    """A child whose first state runs the tool ``check`` and the tool registry that counts it."""
    tools = ToolRegistry().register_function(
        lambda: ran.append(1) or "checked", name="check", description="a guard"
    )
    child = _fsm(
        "Guard",
        "a",
        _state(
            "a",
            *_verdict_edges("call_result", "b", "x"),
            call={"target": "check", "on_failure": "x"},
        ),
        _state("b"),
        _state("x"),
    )
    return child, tools


_FORGED_CALL = {"status": "ok", "state": "a", "value": "FORGED"}

_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "lookup",
        "description": "look up",
        "parameters": {"type": "object", "properties": {}},
    },
}


_TASK = ({"role": "user", "content": "judge this"},)


def _asking() -> dict[str, Any]:
    """A child whose first state asks the model and ends on the answer."""
    return _fsm(
        "Asking",
        "a",
        _state(
            "a",
            _edge("b", {"!!": [{"var": "completion_result.value.calls"}]}),
            llm={"tools": [_TOOL_SCHEMA]},
        ),
        _state("b"),
    )


class TestACallPush:
    def test_a_name_declared_as_input_and_output_passes_through(self):
        api = API.from_definition(
            _parent(["draft"], {"draft": "draft"}),
            targets=_registry(_idle(), inputs=("draft",), outputs=("draft",)),
            llm_interface=_llm(),
        )
        root, _ = api.start_conversation({"draft": "first text"})

        data = _drive(api, root)

        assert data["parent_rec"]["status"] == Status.OK.value
        assert data["draft"] == "first text"


class TestWhatIsNotFiltered:
    def test_a_tool_still_receives_a_secret_named_parameter(self):
        seen: list[str] = []
        tools = ToolRegistry().register_function(
            lambda password: seen.append(password) or "in",
            name="login",
            description="log in",
            parameter_schema={
                "type": "object",
                "properties": {"password": {"type": "string"}},
                "required": ["password"],
            },
        )
        call = {
            "target": "login",
            "inputs": {"password": {"var": "x"}},
            "on_failure": "bad",
        }
        api = API.from_definition(
            _fsm(
                "Login",
                "c",
                _state("c", *_verdict_edges("call_result"), call=call),
                _state("ok"),
                _state("bad"),
            ),
            tools=tools,
            llm_interface=_llm(),
        )
        root, _ = api.start_conversation({"x": _SECRET})

        _drive(api, root)

        assert seen == [_SECRET]


def _run(registry: ExecutableRegistry, inputs: dict[str, Any], **context: Any) -> Any:
    context.setdefault("llm_interface", _llm())
    return registry.get("kid").run(inputs, context=RunContext(**context))


class TestExecutableRun:
    """``run`` refuses an undeclared input, so it never meets an output-only name."""

    def test_a_name_declared_as_input_and_output_passes_through(self):
        registry = _registry(_idle(), inputs=("draft",), outputs=("draft",))

        result = _run(registry, {"draft": "first text"})

        assert result.status is Status.OK
        assert result.outputs == {"draft": "first text"}

    def test_an_output_only_name_is_refused_as_an_input(self):
        registry = _registry(_idle(), outputs=("verdict",))

        with pytest.raises(ValueError):
            _run(registry, {"verdict": "forged"})

    def test_an_internal_input_is_still_refused(self):
        registry = _registry(_idle(), inputs=("_approval_granted",))

        with pytest.raises(ValueError):
            _run(registry, {"_approval_granted": True})


# a value the secret filter would strip by its SHAPE under an ambiguous `*_key` name
_PLAIN_KEY_VALUES = (
    "customer_account_reference_2026_q4",
    "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881",
)


def _gated() -> dict[str, Any]:
    """Only a handler may write `clearance`, and only it opens the `approved` state."""
    return _fsm(
        "Gated",
        "wait",
        _state(
            "wait",
            _edge("approved", {"==": [{"var": "clearance"}, "granted"]}),
            _edge("pending", priority=200),
        ),
        _state("approved", set={"outcome": "approved"}),
        _state("pending", set={"outcome": "pending"}),
        handler_only_keys=["clearance"],
    )


class TestADroppedInputOfARunIsMissing:
    def test_a_secret_named_input(self):
        llm = _llm()
        registry = _registry(_idle(), inputs=("password",))

        result = _run(registry, {"password": _SECRET}, llm_interface=llm)

        assert result.status is Status.FAILED
        assert result.reason is Reason.INPUTS_MISSING
        assert result.detail["missing"] == ["password"]
        assert llm.call_history == []
