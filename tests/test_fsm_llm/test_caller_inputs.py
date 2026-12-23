"""The one caller-input filter, rule by rule.

``filter_caller_inputs`` is the single place that decides which caller entries a run or a child
graph takes. Each row below is one refusal (or one deliberate pass) of one side. The rows through
the real call and run paths are in ``test_frame_inputs.py``; the rows through the agents are in
``test_fsm_llm_agents/test_trust_boundary.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.logging import logger
from tests.state_shapes import raw_state

_SIDES = (InputSide.FRAME, InputSide.IN_PROCESS, InputSide.REMOTE)
_INTERNAL = ("_x", "system_x", "internal_x", "__x", "SYSTEM_x", "Internal_x")
_SECRET_NAMES = ("password", "api_key", "newPassword", "client_secret", "auth_token")


def _definition(**top: Any) -> FSMDefinition:
    """A callee with a plain result key, a dotted one and a handler-only key."""
    schema = {
        "type": "function",
        "function": {
            "name": "f",
            "description": "f",
            "parameters": {"type": "object", "properties": {}},
        },
    }

    def state(state_id: str, target: str | None, **extra: Any) -> dict[str, Any]:
        edges = [{"target_state": target, "description": target}] if target else []
        return raw_state(
            {
                "id": state_id,
                "description": state_id,
                "purpose": state_id,
                "transitions": edges,
                **extra,
            }
        )

    return FSMDefinition.model_validate(
        {
            "name": "Callee",
            "description": "callee",
            "initial_state": "a",
            "states": {
                "a": state("a", "b", llm={"tools": [schema], "result_key": "verdict"}),
                "b": state(
                    "b", "c", llm={"tools": [schema], "result_key": "judge.out"}
                ),
                "c": state("c", None),
            },
            "handler_only_keys": ["clearance"],
            **top,
        }
    )


# built once: loading a definition logs, and the log rows below count lines
_CALLEE = _definition()


def _filter(inputs: Any, side: InputSide, **extra: Any) -> dict[Any, Any]:
    if side is InputSide.FRAME:
        extra.setdefault("definition", _CALLEE)
    return filter_caller_inputs(inputs, side=side, source="test", **extra)


def _warnings(call: Any, level: str = "WARNING") -> list[str]:
    lines: list[str] = []
    logger.enable("fsm_llm")
    sink = logger.add(lines.append, level=level, format="{level}|{message}")
    try:
        call()
    finally:
        logger.remove(sink)
        logger.disable("fsm_llm")
    return lines


class TestInProcessCaller:
    """A host's seed of its own run: only what the run owns is refused."""

    def test_a_non_str_key_passes(self):
        assert _filter({7: "x"}, InputSide.IN_PROCESS) == {7: "x"}


class TestRemoteCaller:
    def test_a_non_str_key_passes(self):
        assert _filter({7: "x"}, InputSide.REMOTE) == {7: "x"}


class TestTheArgumentsFailClosed:
    def test_an_unknown_side_is_refused(self):
        with pytest.raises(ValueError):
            filter_caller_inputs({}, side="host", source="t")  # type: ignore[arg-type]
