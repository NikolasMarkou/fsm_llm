"""The roles of a simulated compile: where they appear, where the refusal is raised.

Plan c720601d, step 6 (D-009). Everything runs on scripted doubles.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from fsm_llm.simulation import (
    CODE_JUDGE_NOT_DISTINCT,
    Roles,
    SimulationError,
    Simulator,
)
from fsm_llm.synthesis import (
    FSMLibrary,
    SynthesisPolicy,
    SynthesisRefusedError,
    SynthesisRegistry,
    run_gates,
)
from fsm_llm.synthesis.constants import CODE_JUDGE_NOT_DISTINCT as SYNTHESIS_CODE
from fsm_llm.synthesis.simulation import run_g6b
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_synthesis.conftest import ScriptedRunnerLLM, good_fsm

GOAL = "Collect one answer"
SCENARIOS = json.dumps({"scenarios": [{"kind": "off_topic", "turns": ["hello there"]}]})


def _writer(model: str | None = "judge") -> ScriptedLLM:
    return ScriptedLLM([SCENARIOS] * 4, model=model)


def _synth(valid_fsm: dict[str, Any], tmp_path: Any, **kw: Any) -> SynthesisRegistry:
    compiler = ScriptedLLM([json.dumps(valid_fsm)] * 2, model="compiler")
    sim = Simulator(ScriptedRunnerLLM({"answer": "42"}), _writer())
    return SynthesisRegistry(
        compiler, library=FSMLibrary(tmp_path / "lib"), simulator=sim, **kw
    )


class TestTheCode:
    def test_the_synthesis_code_is_the_simulation_code(self):
        assert SYNTHESIS_CODE == CODE_JUDGE_NOT_DISTINCT == "judge_not_distinct"

    def test_it_is_a_gate_code_and_not_a_reason(self):
        from fsm_llm.core.codes import Reason

        assert CODE_JUDGE_NOT_DISTINCT not in {reason.value for reason in Reason}


class TestWhereTheRolesAppear:
    def test_the_report_names_the_models(self):
        sim = Simulator(ScriptedRunnerLLM({"answer": "42"}), _writer())
        report = run_gates(good_fsm(), SynthesisPolicy(), return_keys=("answer",))
        result = run_g6b(
            sim,
            report.definition,
            goal=GOAL,
            inputs=(),
            return_keys=("answer",),
            policy=SynthesisPolicy(),
        )
        assert result.roles == Roles(None, "runner", "judge", False)

    def test_the_flag_is_in_the_report(self):
        sim = Simulator(
            ScriptedRunnerLLM({"answer": "42"}), _writer(None), allow_same_model=True
        )
        report = run_gates(good_fsm(), SynthesisPolicy(), return_keys=("answer",))
        result = run_g6b(
            sim,
            report.definition,
            goal=GOAL,
            inputs=(),
            return_keys=("answer",),
            policy=SynthesisPolicy(),
        )
        assert result.roles == Roles(None, "runner", None, True)

    def test_the_library_record_never_holds_a_role(self, valid_fsm, tmp_path):
        synth = _synth(valid_fsm, tmp_path)
        proc = synth.obtain(GOAL, return_keys=["answer"])
        assert synth.library is not None
        raw = (synth.library.root / "records" / f"{proc.digest}.json").read_text(
            encoding="utf-8"
        )
        assert "G6b" in raw
        assert "judge" not in raw and "runner" not in raw


class TestTheRefusal:
    def test_the_registry_refuses_a_judge_that_is_the_compiler(self, tmp_path):
        judge = ScriptedLLM([], model="same")
        sim = Simulator(ScriptedRunnerLLM(), judge)
        with pytest.raises(SynthesisRefusedError) as info:
            SynthesisRegistry(judge, simulator=sim)
        assert info.value.code == CODE_JUDGE_NOT_DISTINCT
        assert judge.requests == []

    def test_an_unnamed_compiler_fails_closed(self):
        sim = Simulator(ScriptedRunnerLLM(), _writer())
        with pytest.raises(SynthesisRefusedError):
            SynthesisRegistry(ScriptedLLM([]), simulator=sim)

    def test_the_flag_lets_the_registry_through(self):
        judge = ScriptedLLM([], model="same")
        sim = Simulator(ScriptedRunnerLLM(), judge, allow_same_model=True)
        SynthesisRegistry(judge, simulator=sim)

    def test_no_simulator_no_check(self):
        SynthesisRegistry(ScriptedLLM([]))

    def test_the_refusal_is_the_same_in_async_code(self):
        judge = ScriptedLLM([], model="same")
        sim = Simulator(ScriptedRunnerLLM(), judge)

        async def build() -> None:
            SynthesisRegistry(judge, simulator=sim)

        with pytest.raises(SynthesisRefusedError) as info:
            asyncio.run(build())
        assert info.value.code == CODE_JUDGE_NOT_DISTINCT


class TestAJudgeChangedAfterConstructionIsRefusedBeforeAnyCall:
    """Review concern 8 (probe p7): ``Simulator.executor`` and ``judge`` and ``SynthesisRegistry.llm``
    are plain attributes. A refusal that waited for the report came after every model call."""

    @staticmethod
    def _armed() -> tuple[Simulator, ScriptedRunnerLLM, ScriptedLLM]:
        runner, judge = ScriptedRunnerLLM({"answer": "42"}), _writer()
        sim = Simulator(runner, judge)
        sim.judge = runner  # the default the check exists against, set late
        return sim, runner, judge

    @staticmethod
    def _definition() -> Any:
        report = run_gates(
            good_fsm(), SynthesisPolicy(), inputs=("topic",), return_keys=("answer",)
        )
        return report.data

    def test_run_g6b_refuses_before_the_writer_and_before_any_trial(self):
        sim, runner, judge = self._armed()
        with pytest.raises(SimulationError) as info:
            run_g6b(
                sim,
                self._definition(),
                goal=GOAL,
                inputs=("topic",),
                return_keys=("answer",),
                policy=SynthesisPolicy(),
            )
        assert info.value.code == CODE_JUDGE_NOT_DISTINCT
        assert judge.requests == [] and runner.call_history == []

    @pytest.mark.parametrize("use_async", [False, True])
    def test_a_compile_refuses_before_the_strong_model_is_called(
        self, valid_fsm, tmp_path, use_async: bool
    ):
        compiler = ScriptedLLM([json.dumps(valid_fsm)] * 2, model="compiler")
        runner = ScriptedRunnerLLM({"answer": "42"})
        sim = Simulator(runner, _writer())
        synth = SynthesisRegistry(compiler, simulator=sim)
        sim.judge = (
            compiler  # the judge is the compiler, set after the construction check
        )

        def go() -> Any:
            if use_async:
                return asyncio.run(
                    synth.aobtain(GOAL, inputs=("topic",), return_keys=("answer",))
                )
            return synth.obtain(GOAL, inputs=("topic",), return_keys=("answer",))

        with pytest.raises(SynthesisRefusedError) as info:
            go()
        assert info.value.code == CODE_JUDGE_NOT_DISTINCT
        assert compiler.requests == [] and runner.call_history == []
