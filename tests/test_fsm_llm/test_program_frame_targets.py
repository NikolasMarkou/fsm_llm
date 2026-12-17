"""The states of a program frame resolve no target of the host, at Pass 1 and at settle.

Pass 1 resolves a call through the frame's bindings and refuses a host target. ``settle`` must
ask the same resolver when it applies a ``running`` record: a record a handler or
``update_context`` wrote selects nothing the frame could not resolve itself.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.kinds.frames import FrameResult
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.testing import ScriptedLLM


def _state(name: str, **fields: Any) -> dict[str, Any]:
    return {
        "id": name,
        "description": name,
        "purpose": name,
        "response_instructions": "",
        **fields,
    }


def _edge(to: str, priority: int, logic: dict[str, Any]) -> dict[str, Any]:
    return {
        "target_state": to,
        "description": to,
        "priority": priority,
        "conditions": [{"description": to, "logic": logic}],
    }


_NEVER = {"==": [{"var": "never_set"}, "yes"]}


def _calling(name: str, call: dict[str, Any]) -> dict[str, Any]:
    """A definition whose first state is the call and whose other states hold their turn."""
    return {
        "name": name,
        "description": name,
        "initial_state": "ask",
        "version": "5.0",
        "states": {
            "ask": _state(
                "ask",
                call={**call, "on_failure": "failed"},
                transitions=[
                    _edge("done", 100, {"==": [{"var": "call_result.status"}, "ok"]}),
                    _edge(
                        "failed",
                        200,
                        {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]},
                    ),
                ],
            ),
            "done": _state("done", transitions=[_edge("end", 100, _NEVER)]),
            "failed": _state("failed", transitions=[_edge("end", 100, _NEVER)]),
            "end": _state("end"),
        },
    }


_OTHER = {
    "name": "other",
    "description": "a target of the host",
    "initial_state": "idle",
    "version": "5.0",
    "states": {
        "idle": _state("idle", transitions=[_edge("end", 100, _NEVER)]),
        "end": _state("end"),
    },
}


class _Run:
    """One run of a program with no tools, no upkeep and no budget."""

    instance_identity = None
    tools = None
    approver = None
    seed: Mapping[str, Any] = {}
    max_steps = None
    max_seconds = None
    seconds_exempt: frozenset[str] = frozenset()
    transient_keys: tuple[str, ...] = ()
    failed = None

    def __init__(self, definition: dict[str, Any]) -> None:
        self.definition = FSMDefinition.model_validate(definition)

    def before_step(self, view: Any, step: int) -> None:
        pass

    def failure(self, error: Exception) -> FrameResult:
        return FrameResult(Status.FAILED, Reason.PUSH_FAILED)

    def finish(self, view: Any, end: Any) -> FrameResult:
        return FrameResult(Status.OK)


class _Targets:
    """``prog`` is a program frame holding one call; ``other`` is a plain frame of the host."""

    def __init__(self, inner_call: dict[str, Any]) -> None:
        program_body = _calling("prog", inner_call)
        self._known = {
            "prog": ResolvedTarget(
                FSMDefinition.model_validate(program_body),
                None,
                None,
                program=SimpleNamespace(build=lambda inputs, **_: _Run(program_body)),
            ),
            "other": ResolvedTarget(FSMDefinition.model_validate(_OTHER), None, None),
        }

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        return self._known.get(target_id)


class _Runner:
    def __init__(self) -> None:
        self.spawned: list[str] = []

    async def aspawn(self, parent: str, target: str, inputs: Any, **_: Any) -> None:
        self.spawned.append(target)


def _in_program_frame(inner_call: dict[str, Any], **api_kwargs: Any) -> tuple[API, str]:
    api = API.from_definition(
        _calling("host", {"target": "prog"}),
        llm_interface=ScriptedLLM(),
        targets=_Targets(inner_call),
        **api_kwargs,
    )
    conversation_id, _ = api.start_conversation()
    if api.get_stack_depth(conversation_id) == 1:
        api.advance(conversation_id)
    assert api.get_stack_depth(conversation_id) == 2
    assert api.get_current_state(conversation_id) == "ask"
    return api, conversation_id


def _outcome_after(api: API, conversation_id: str) -> Any:
    record = api.get_data(conversation_id).get("call_result") or {}
    return record.get("status"), record.get("reason")


@pytest.mark.parametrize(
    "written", [None, "frame"], ids=["decided-in-pass-1", "written-running"]
)
def test_a_host_frame_is_not_pushed_from_inside_a_program_frame(
    written: str | None,
) -> None:
    api, conversation_id = _in_program_frame({"target": "other"})
    if written is not None:
        api.update_context(
            conversation_id,
            {"call_result": {"status": "running", "state": "ask", "mode": written}},
        )
    api.advance(conversation_id)
    assert api.get_stack_depth(conversation_id) == 2
    assert api.get_current_state(conversation_id) == "failed"
    assert _outcome_after(api, conversation_id) == ("failed", "unknown_target")


@pytest.mark.parametrize(
    "written", [None, "spawn"], ids=["decided-in-pass-1", "written-running"]
)
def test_a_host_target_is_not_spawned_from_inside_a_program_frame(
    written: str | None,
) -> None:
    runner = _Runner()
    api, conversation_id = _in_program_frame(
        {"target": "other", "spawn": True}, context=RunContext(runner=runner)
    )
    if written is not None:
        api.update_context(
            conversation_id,
            {"call_result": {"status": "running", "state": "ask", "mode": written}},
        )
    api.advance(conversation_id)
    assert runner.spawned == []
    assert api.get_current_state(conversation_id) == "failed"
    assert _outcome_after(api, conversation_id) == ("failed", "unknown_target")
