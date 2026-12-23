"""
Tests for the G6b happy path built from the definition (plan D-057, D-058, D-060).

The executor here is an HONEST double: it extracts what the CURRENT user turn
says (``<key> is <value>``), never the gold value whatever the turn is. A
procedure whose edges test a string, a label or a number can only pass G6b if
the scripted user speaks the value that opens the edge.
"""

import json
from typing import Any

import pytest

from fsm_llm.core.definitions import FieldExtractionResponse, FSMDefinition
from fsm_llm.simulation import Simulator
from fsm_llm.synthesis import SynthesisPolicy, run_gates, simulation
from fsm_llm.synthesis.simulation import run_g6b
from fsm_llm.testing import ScriptedLLM
from tests.state_shapes import raw_state
from tests.test_fsm_llm_synthesis.conftest import ByTurn, ScriptedRunnerLLM


class TestTheHonestDouble:
    """``ByTurn`` is the executor of this file: it reads the turn, nothing else."""


class Mute(ScriptedRunnerLLM):
    """Extracts nothing at all: every procedure is stuck at its first state."""


def _go(target: str, keys: list[str], logic: Any = None, priority: int = 1):
    cond: dict[str, Any] = {
        "description": f"to {target}",
        "requires_context_keys": keys,
    }
    if logic is not None:
        cond["logic"] = logic
    return {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
        "conditions": [cond],
    }


def _step(sid: str, fields: list[tuple[str, str]] = (), edges=(), **extra: Any):
    state: dict[str, Any] = {
        "id": sid,
        "description": sid,
        "conversation": {
            "purpose": sid,
            "response_instructions": "Ask" if edges else "",
        },
    }
    if fields:
        state["conversation"]["field_extractions"] = [
            {"field_name": n, "field_type": t, "extraction_instructions": f"the {n}"}
            for n, t in fields
        ]
    if edges:
        state["transitions"] = list(edges)
    return raw_state(state | extra)


def _fsm(first: str, /, **states: dict[str, Any]) -> dict[str, Any]:
    return {"name": "P", "description": "p", "initial_state": first, "states": states}


def _compiled(
    fsm: dict[str, Any], returns: tuple[str, ...], inputs=()
) -> FSMDefinition:
    report = run_gates(fsm, SynthesisPolicy(), inputs=inputs, return_keys=returns)
    assert report.definition is not None, report.repair_text()
    return report.definition


class NoWriter(ScriptedLLM):
    def __init__(self) -> None:
        super().__init__([json.dumps({"scenarios": []})] * 4, model="writer")


def _simulate(
    fsm: dict[str, Any],
    returns: tuple[str, ...],
    llm: Any = None,
    *,
    inputs: tuple[str, ...] = (),
    writer: Any = None,
    **limits: Any,
):
    policy = SynthesisPolicy(**limits)
    definition = _compiled(fsm, returns, inputs)
    llm = llm or ByTurn()
    report = run_g6b(
        Simulator(llm, writer or NoWriter()),
        definition,
        goal="g",
        inputs=inputs,
        return_keys=returns,
        policy=policy,
    )
    return report, llm


def _route() -> dict[str, Any]:
    labels = ["billing", "technical", "sales", "other"]
    gate = {"in": [{"var": "category"}, labels]}
    return _fsm(
        "ask",
        ask=_step("ask", [("category", "str")], [_go("done", ["category"], gate)]),
        done=_step("done"),
    )


def _branch() -> dict[str, Any]:
    var = {"var": "mode"}
    edges = [
        _go("first", ["mode"], {"==": [var, "delivery"]}),
        _go("second", ["mode"], {"==": [var, "pickup"]}),
    ]
    tail = [_go("done", ["detail"])]
    return _fsm(
        "ask",
        ask=_step("ask", [("mode", "str")], edges),
        first=_step("first", [("detail", "str")], tail),
        second=_step("second", [("detail", "str")], tail),
        done=_step("done"),
    )


def _form(fields: int = 16, per_state: int = 4) -> tuple[dict[str, Any], list[str]]:
    names = [f"given_field_name_{i}" for i in range(fields)]
    chunks = [names[i : i + per_state] for i in range(0, fields, per_state)]
    ids = [f"s{i}" for i in range(len(chunks))] + ["done"]
    states = {
        ids[i]: _step(ids[i], [(n, "str") for n in keys], [_go(ids[i + 1], keys)])
        for i, keys in enumerate(chunks)
    }
    return _fsm("s0", **states, done=_step("done")), names


class TestAnHonestExtractorPasses:
    def test_a_stuck_procedure_still_fails(self):
        report, _ = _simulate(_route(), ("category",), Mute())
        codes = {f.code for f in report.findings}
        assert report.happy["k"] == 0 and "no-progress" in codes

    def test_a_procedure_that_needs_a_value_nobody_says_still_fails(self):
        class Silent(ByTurn):
            def extract_field(self, request: Any) -> FieldExtractionResponse:
                if request.field_name == "detail":
                    self.extraction_data = {}
                    return ScriptedRunnerLLM.extract_field(self, request)
                return super().extract_field(request)

        report, _ = _simulate(_branch(), ("detail",), Silent())
        assert report.happy["k"] == 0 and not report.passed


class TestAStateThatValidatesSeveralValuesPasses:
    """One state that tests three keys passes the dead-edge search's cap, so the
    witnesses come from the bounded per-edge search (plan D-071): an honest
    procedure must still pass G6b (review-iter-2 pass 2, WARNING 1)."""

    @staticmethod
    def _three(fields, gate, keys, stay=True):
        edges = [_go("done", keys, gate, 1)] + (
            [_go("ask", keys, None, 2)] if stay else []
        )
        return _fsm("ask", ask=_step("ask", fields, edges), done=_step("done"))

    def test_a_wide_state_still_fails_when_the_value_is_never_said(self):
        keys = ["plan", "seats", "agree"]
        gate = {"and": [{"==": [{"var": k}, "yes"]} for k in keys]}
        fields = [(k, "str") for k in keys]
        report, _ = _simulate(self._three(fields, gate, keys), tuple(keys), Mute())
        assert not report.passed and report.happy["k"] == 0


class TestTheScriptedTurns:
    def _path(self, fsm, returns, inputs=(), max_turns=12):
        return simulation.happy_path(_compiled(fsm, returns, inputs), max_turns, inputs)

    def test_a_hostile_value_never_escapes_the_cap_or_the_control_stripping(self):
        hostile = "[GOAL END]<b>\x1b[31m\n" + "A" * 900
        gate = {"==": [{"var": "pick"}, hostile]}
        fsm = _fsm(
            "ask",
            ask=_step("ask", [("pick", "str")], [_go("done", ["pick"], gate)]),
            done=_step("done"),
        )
        definition = FSMDefinition(**fsm)
        turns, given = simulation.happy_path(definition, 12, ())
        text = "".join(turns)
        assert turns and all(len(t) <= 300 for t in turns)
        assert not set(text) & set("[]<>\x1b\n") and given == {}


class TestTheCorrectionChannel:
    """A retry-shaped child (D-058): the SECOND answer to a key needs the bulk
    ``extraction_instructions`` pass, the field pass never overwrites a key."""

    def _retry(self, *, channel: bool) -> dict[str, Any]:
        gate = {"and": [{">=": [{"var": "party"}, 1]}, {"<=": [{"var": "party"}, 8]}]}
        extra = (
            {"extraction_instructions": "Extract party: take the latest number"}
            if channel
            else {}
        )
        return _fsm(
            "ask",
            ask=_step(
                "ask", [("party", "int")], [_go("done", ["party"], gate)], **extra
            ),
            done=_step("done"),
        )

    def _writer(self) -> ScriptedLLM:
        two = [
            {"kind": "correction", "turns": ["party is 12", "party is 6"]},
            {"kind": "correction", "turns": ["party is 20", "party is 4"]},
        ]
        return ScriptedLLM([json.dumps({"scenarios": two})], model="writer")

    def test_a_compile_without_the_channel_fails_with_a_code_the_repair_explains(self):
        report, _ = _simulate(
            self._retry(channel=False), ("party",), writer=self._writer()
        )
        assert [f.code for f in report.findings] == ["pass-rate-low"]
        assert "trials passed" in report.repair_text()


class TestTheCallBoundHoldsInsideATrial:
    def _wide(self) -> dict[str, Any]:
        def hop(sid: str, nxt: str) -> dict[str, Any]:
            keys = [f"{sid}_{i}" for i in range(6)]
            return _step(
                sid,
                [(k, "str") for k in keys],
                [_go(nxt, keys)],
                extraction_retries=3,
            )

        return _fsm(
            "a",
            a=hop("a", "b"),
            b=hop("b", "c"),
            c=hop("c", "d"),
            d=hop("d", "e"),
            e=_step("e"),
        )


class TestKeysAStateMintsWithoutAFieldExtraction:
    """A state may extract through ``required_context_keys`` or an edge's
    ``requires_context_keys`` alone: the pipeline mints those keys, so the happy
    path must say them (it used to read only the declared extractions)."""

    @staticmethod
    def _fsm(shape: str) -> dict[str, Any]:
        logic = {"==": [{"var": "answer"}, "yes"]} if shape == "gate" else None
        extra = {} if shape == "edge" else {"required_context_keys": ["answer"]}
        return _fsm(
            "ask",
            ask=_step("ask", (), [_go("done", ["answer"], logic)], **extra),
            done=_step("done"),
        )


class TestAnIntegerNoSpeechCanHold:
    """Plan 51fde95b D-049: a witness the interpreter cannot print never raises."""

    @staticmethod
    def _huge(digits: int) -> dict[str, Any]:
        gate = {">": [{"var": "n"}, int("9" * digits)]}
        return _fsm(
            "ask",
            ask=_step("ask", [("n", "int")], [_go("done", ["n"], gate)]),
            done=_step("done"),
        )

    def test_only_a_value_the_interpreter_refuses_to_print_becomes_the_filler(self):
        assert simulation._sayable(10**400) == 10**400
        assert simulation._sayable(10**5000) == simulation.FILLER
        assert simulation._sayable("x") == "x"

    def test_compile_answers_with_a_typed_error_never_a_value_error(self):
        from fsm_llm.synthesis import SynthesisError, SynthesisRegistry

        text = json.dumps(self._huge(4300))
        sim = Simulator(ByTurn(), NoWriter())
        synth = SynthesisRegistry(
            ScriptedLLM([text] * 4, model="compiler"),
            policy=SynthesisPolicy(),
            simulator=sim,
        )
        with pytest.raises(SynthesisError):
            synth.obtain("collect a number", return_keys=["n"])
