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
        return {
            "id": state_id,
            "description": state_id,
            "purpose": state_id,
            "transitions": edges,
            **extra,
        }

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


class TestEverySide:
    @pytest.mark.parametrize("side", _SIDES)
    @pytest.mark.parametrize("name", ["final_answer", "approval_granted", "_grant"])
    def test_a_name_the_receiver_owns_is_dropped(self, side, name):
        kept = _filter(
            {name: True, "topic": "a"},
            side,
            owned={"final_answer", "approval_granted", "_grant"},
        )

        assert kept == {"topic": "a"}

    @pytest.mark.parametrize("side", _SIDES)
    def test_the_input_is_copied_and_never_mutated(self, side):
        inputs = {"topic": "a", "mine": 1}

        kept = _filter(inputs, side, owned={"mine"})

        assert inputs == {"topic": "a", "mine": 1}
        assert kept == {"topic": "a"}
        assert kept is not inputs

    @pytest.mark.parametrize("side", _SIDES)
    def test_no_inputs_is_an_empty_dict(self, side):
        assert _filter(None, side) == {}

    @pytest.mark.parametrize("side", _SIDES)
    def test_one_warning_names_the_source_and_the_keys_and_no_value(self, side):
        lines = _warnings(
            lambda: _filter({"mine": "VALUE-123", "topic": "a"}, side, owned={"mine"})
        )

        assert len(lines) == 1
        assert lines[0].startswith("WARNING|test: ")
        assert "mine" in lines[0]
        assert "VALUE-123" not in lines[0]

    @pytest.mark.parametrize("side", _SIDES)
    def test_an_expected_drop_is_logged_at_debug(self, side):
        lines = _warnings(
            lambda: _filter({"mine": 1}, side, owned={"mine"}, warn=False), "DEBUG"
        )

        assert [line.split("|")[0] for line in lines] == ["DEBUG"]

    @pytest.mark.parametrize("side", _SIDES)
    def test_nothing_dropped_logs_nothing(self, side):
        assert _warnings(lambda: _filter({"topic": "a"}, side), "DEBUG") == []


class TestInProcessCaller:
    """A host's seed of its own run: only what the run owns is refused."""

    @pytest.mark.parametrize("name", [*_INTERNAL, *_SECRET_NAMES, "_sensitive"])
    def test_a_policy_input_passes(self, name):
        assert _filter({name: True}, InputSide.IN_PROCESS) == {name: True}

    def test_a_non_str_key_passes(self):
        assert _filter({7: "x"}, InputSide.IN_PROCESS) == {7: "x"}


class TestRemoteCaller:
    @pytest.mark.parametrize("name", [*_INTERNAL, "_sensitive", "_approval_granted"])
    def test_an_internal_name_is_dropped(self, name):
        assert _filter({name: True, "topic": "a"}, InputSide.REMOTE) == {"topic": "a"}

    def test_a_non_str_key_passes(self):
        assert _filter({7: "x"}, InputSide.REMOTE) == {7: "x"}

    @pytest.mark.parametrize("name", _SECRET_NAMES)
    def test_a_secret_named_entry_passes(self, name):
        assert _filter({name: "v"}, InputSide.REMOTE) == {name: "v"}


class TestChildFrame:
    @pytest.mark.parametrize("name", [*_INTERNAL, *_SECRET_NAMES])
    def test_internal_and_secret_names_are_dropped_even_when_declared(self, name):
        kept = _filter(
            {name: "v", "topic": "a"}, InputSide.FRAME, declared_inputs=(name,)
        )

        assert kept == {"topic": "a"}

    def test_secrecy_is_judged_by_the_name_not_the_value(self):
        digest = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"

        kept = _filter({"sort_key": digest}, InputSide.FRAME)

        assert kept == {"sort_key": digest}

    @pytest.mark.parametrize("declared", [(), ("verdict",)])
    def test_a_result_key_of_the_callee_is_dropped(self, declared):
        kept = _filter(
            {"verdict": 1, "topic": "a"}, InputSide.FRAME, declared_inputs=declared
        )

        assert kept == {"topic": "a"}

    @pytest.mark.parametrize("name", ["judge", "judge.out"])
    def test_a_dotted_result_key_and_its_first_segment_are_dropped(self, name):
        kept = _filter(
            {name: 1, "topic": "a"}, InputSide.FRAME, declared_inputs=(name,)
        )

        assert kept == {"topic": "a"}

    def test_an_undeclared_output_is_dropped(self):
        kept = _filter({"draft": 1, "topic": "a"}, InputSide.FRAME, outputs=("draft",))

        assert kept == {"topic": "a"}

    def test_a_declared_input_that_is_also_an_output_passes(self):
        kept = _filter(
            {"draft": 1},
            InputSide.FRAME,
            outputs=("draft",),
            declared_inputs=("draft",),
        )

        assert kept == {"draft": 1}

    def test_an_undeclared_handler_only_key_is_dropped(self):
        assert _filter({"clearance": "g"}, InputSide.FRAME) == {}

    def test_a_declared_handler_only_key_passes(self):
        kept = _filter(
            {"clearance": "g"}, InputSide.FRAME, declared_inputs=("clearance",)
        )

        assert kept == {"clearance": "g"}

    def test_declaring_a_name_does_not_exempt_it_from_the_owned_set(self):
        kept = _filter(
            {"mine": 1}, InputSide.FRAME, owned={"mine"}, declared_inputs=("mine",)
        )

        assert kept == {}


class TestTheArgumentsFailClosed:
    def test_the_side_is_required(self):
        with pytest.raises(TypeError):
            filter_caller_inputs({}, source="t")  # type: ignore[call-arg]

    def test_an_unknown_side_is_refused(self):
        with pytest.raises(ValueError):
            filter_caller_inputs({}, side="host", source="t")  # type: ignore[arg-type]

    def test_a_frame_needs_the_callee(self):
        with pytest.raises(ValueError):
            filter_caller_inputs({}, side=InputSide.FRAME, source="t")

    @pytest.mark.parametrize("side", [InputSide.IN_PROCESS, InputSide.REMOTE])
    @pytest.mark.parametrize(
        "extra",
        [
            {"definition": _CALLEE},
            {"outputs": ("a",)},
            {"declared_inputs": ("a",)},
        ],
        ids=["definition", "outputs", "declared_inputs"],
    )
    def test_a_frame_argument_on_another_side_is_refused(self, side, extra):
        with pytest.raises(ValueError):
            filter_caller_inputs({}, side=side, source="t", **extra)
