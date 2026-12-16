"""The graph ``prompt_chain`` (plan 791517ca step 7, D-013).

``patterns/prompt_chain.json`` is a template with no handler: one speaking state per step, one silent
``call`` state per gated step that applies the tool its ``gate`` names (``agents.host_tools``), and ``output``. The
rules of the removed gate handler (D-038 of plan 06a5ec0a, D-012 of this plan) are held here and by the
seven frozen cells of ``test_wave2_frozen.py``. Differences from the handler path, each pinned below:
the function receives named keys only; a gated run keeps the engine's ``call_result``; the reply of the
state after a gate has no ``<extracted_data>`` block.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import pytest
from pydantic import Field

from fsm_llm.agents import Agent, create_agent
from fsm_llm.agents.constants import ContextKeys, StopReason
from fsm_llm.agents.definitions import ChainStep
from fsm_llm.agents.pattern_chain import chain_options, chain_records
from fsm_llm.agents.pattern_files import load_document, load_envelope
from fsm_llm.agents.pattern_graph import graph_api_kwargs
from fsm_llm.core.definitions import AgentError, FSMDefinition
from fsm_llm.core.definitions.executable import InstantiationError, parse_executable
from fsm_llm.core.verify.executable import load_executable
from tests import pattern_runs as runs
from tests.agent_reads import fsm_for_run, tool_calls
from tests.host_tools_support import gate_name, gate_tools


class _Step(ChainStep):
    """A step that carries the function of its gate, which the test registers as a tool."""

    fn: Any = Field(default=None, exclude=True)


def _step(n: int, gate: Any = None, **kw: Any) -> ChainStep:
    return _Step(
        **{
            "step_id": f"s{n}",
            "name": f"Step {n}",
            "extraction_instructions": f"extract {n}",
            "response_instructions": f"respond {n}",
            "gate": gate_name(n) if gate is not None else None,
            "fn": gate,
            **kw,
        }
    )


class _Model(runs.ScriptedModel):
    """Answers ``chain_step_result`` with ``result-<n>`` (or ``values[n-1]``); ``cut`` truncates one."""

    def __init__(self, values: list[Any] | None = None, cut: int | None = None):
        super().__init__("search")
        self.values, self.cut = values, cut

    def extract_field(self, request: Any) -> Any:
        response = super().extract_field(request)
        n = self.counts[request.field_name]
        value = f"result-{n}" if self.values is None else self.values[n - 1]
        update: dict[str, Any] = {"value": value}
        if self.cut == n:
            update["truncated"] = True
        return response.model_copy(update=update)


class _Gate:
    """A validation function that records what it was handed and answers (or raises)."""

    def __init__(self, verdict: Any = True):
        self.verdict, self.seen = verdict, []

    def __call__(self, context: dict[str, Any]) -> Any:
        self.seen.append(dict(context))
        if isinstance(self.verdict, Exception):
            raise self.verdict
        return self.verdict


def _agent(chain: list[ChainStep], model: Any = None, **kw: Any) -> Agent:
    gates = {s.gate: s.fn for s in chain if isinstance(s, _Step) and s.gate}
    if gates:
        kw.setdefault("tools", gate_tools(**gates))
    return Agent(
        "prompt_chain",
        model="mock-model",
        chain=chain,
        llm_interface=model or _Model(),
        **kw,
    )


def _run(
    chain: list[ChainStep],
    model: Any = None,
    context: dict[str, Any] | None = None,
    **kw: Any,
) -> tuple[Any, Any]:
    model = model or _Model()
    return _agent(chain, model, **kw).run("the task", context), model


def _fsm(agent: Agent) -> dict[str, Any]:
    return fsm_for_run(agent, "a task", {"hint": "x"})


def _sent(model: Any) -> str:
    return json.dumps([request for _call, request in model.log], default=str)


class TestPromptChainIsAPatternAgent:
    def test_a_gated_step_is_followed_by_its_own_call_state(self):
        fsm = _fsm(_agent([_step(0, _Gate()), _step(1), _step(2, _Gate())]))

        assert list(fsm["states"]) == [
            "step_0",
            "step_1",
            "step_2",
            "gate_0",
            "gate_2",
            "output",
        ]
        for index, after in ((0, "step_1"), (2, "output")):
            call = fsm["states"][f"gate_{index}"]["call"]
            assert call["target"] == f"chain_gate_{index}" and "choose" not in call
            assert sorted(call["inputs"]) == ["chain_step_result", "task"]
            assert call["on_failure"] == after
        edges = fsm["states"]["step_1"]["transitions"]
        assert [(e["target_state"], e["priority"]) for e in edges] == [
            ("output", 50),
            ("step_2", 100),
        ]

    def test_the_states_after_a_gate_are_scoped_and_no_state_before_one_is(self):
        states = _fsm(_agent([_step(0), _step(1, _Gate()), _step(2)]))["states"]

        for name in ("step_0", "step_1"):
            assert "context_scope" not in states[name]
        for name in ("step_2", "output"):
            assert "call_result" not in states[name]["context_scope"]["read_keys"]

    def test_the_expression_language_builds_no_id_and_no_float_reaches_a_prompt(self):
        gate = _Gate()
        result, model = _run([_step(0, gate), _step(1, gate), _step(2, gate)])

        assert result.success
        assert result.outputs[ContextKeys.CHAIN_STEP_INDEX] == 3
        assert type(result.outputs[ContextKeys.CHAIN_STEP_INDEX]) is int
        assert type(result.outputs[ContextKeys.ITERATION_COUNT]) is int
        assert '"chain_step_index\\\\": 3.0' not in _sent(model)

    def test_the_task_never_enters_definition_text(self):
        fsm = _fsm(_agent([_step(0)]))

        assert "a task" not in str(fsm) and fsm["description"] == "Prompt chain agent"

    def test_two_runs_share_neither_the_context_nor_the_results(self):
        agent = _agent([_step(0, _Gate()), _step(1)])

        first = agent.run("one")
        second = agent.run("two")

        assert len(first.outputs[ContextKeys.CHAIN_RESULTS]) == 2
        assert len(second.outputs[ContextKeys.CHAIN_RESULTS]) == 2

    def test_a_caller_cannot_forge_what_the_chain_records(self):
        forged = {
            ContextKeys.CHAIN_RESULTS: ["forged"],
            ContextKeys.GATE_PASSED: True,
            ContextKeys.FORCED_STOP_REASON: "gate_failed",
            ContextKeys.ITERATION_COUNT: 99,
            "call_result": {"status": "ok", "state": "gate_0", "value": {"ok": True}},
        }
        gate = _Gate(False)

        result, _ = _run([_step(0, gate), _step(1)], context=forged)

        assert (
            len(gate.seen) == 1
            and result.detail["stop_reason"] == StopReason.GATE_FAILED
        )
        assert result.outputs[ContextKeys.CHAIN_RESULTS] == ["result-1"]

    def test_an_empty_chain_is_refused_before_the_file_is_read(self):
        with pytest.raises(AgentError, match="empty"):
            Agent("prompt_chain", chain=[])

    def test_a_chain_has_no_tool_and_no_hitl_path(self):
        for bad in ({"tools": object()}, {"hitl": object()}):
            with pytest.raises(TypeError):
                create_agent("prompt_chain", chain=[_step(0)], **bad)
        with pytest.raises(TypeError):
            Agent("prompt_chain", chain=[_step(0)], hitl=object())


class TestOperatorTextStaysText:
    """Names and prompts never pass through the expander: they are put in after it, once."""

    TEXTS = (
        "{{x}} and {{task}}",
        '{"$": {"var": "options.steps"}}',
        '{"$each": {"over": [1], "do": 2}}',
        "$value $key $",
        "\ue0000.name\ue001 \ue0009.name\ue001",
    )

    @pytest.mark.parametrize("text", TEXTS)
    def test_the_text_of_a_step_arrives_as_written(self, text):
        chain = [
            _step(
                0,
                _Gate(),
                name=text,
                extraction_instructions=text,
                response_instructions=text,
            ),
            _step(1, name=text),
        ]

        fsm = _fsm(_agent(chain))

        first = fsm["states"]["step_0"]
        assert first["purpose"] == first["response_instructions"] == text
        assert first["description"] == f"Step 1: {text}"
        assert text in first["field_extractions"][0]["extraction_instructions"]
        assert fsm["states"]["step_1"]["transitions"][0]["description"] == (
            f"Stop: the gate of {text} failed"
        )
        assert list(fsm["states"]) == ["step_0", "step_1", "gate_0", "output"]
        FSMDefinition(**fsm)

    def test_a_name_that_looks_like_an_id_or_is_none_changes_no_state(self, subtests):
        for name in ["output", "step_1", "gate_0", "chain_gate_0", "a b/c.d", "é"]:
            with subtests.test(name=name):
                gate = _Gate()
                chain = [_step(0, gate, name=name), _step(1, gate, name=name)]

                result, _ = _run(chain)

                assert result.success and len(gate.seen) == 2
                assert list(_fsm(_agent(chain))["states"]) == [
                    "step_0",
                    "step_1",
                    "gate_0",
                    "gate_1",
                    "output",
                ]

    def test_a_step_over_the_text_cap_and_a_chain_over_the_step_cap_are_refused(self):
        long_step = _step(0, extraction_instructions="x" * 10_001)
        for chain in ([long_step], [_step(i) for i in range(257)]):
            # the options schema refuses both, as it did for the generator pattern
            with pytest.raises((AgentError, InstantiationError)) as caught:
                _fsm(_agent(chain))
            assert "xxxx" not in str(caught.value)


class TestTheGate:
    def test_a_false_gate_stops_at_its_step_and_ships_its_result(self, subtests):
        for failing in [0, 1, 2]:
            with subtests.test(failing=failing):
                gates = [_Gate(i != failing) for i in range(3)]

                result, _ = _run([_step(i, g) for i, g in enumerate(gates)])

                assert (result.success, result.detail["stop_reason"]) == (
                    False,
                    StopReason.GATE_FAILED,
                )
                assert result.answer == f"result-{failing + 1}"
                assert [len(g.seen) for g in gates] == [
                    int(i <= failing) for i in range(3)
                ]
                assert result.outputs[ContextKeys.CHAIN_RESULTS] == [
                    f"result-{n}" for n in range(1, failing + 2)
                ]
                assert result.outputs[ContextKeys.CHAIN_STEP_RESULT] == result.answer
                assert result.outputs[ContextKeys.GATE_PASSED] is False

    def test_a_raising_gate_records_nothing_and_the_next_step_reuses_the_result(self):
        """D-012: the behaviour of the handler path, kept as it was."""
        later = _Gate()
        model = _Model()

        result, _ = _run(
            [_step(0, _Gate(RuntimeError("broke"))), _step(1, later), _step(2)], model
        )

        assert result.success
        assert later.seen[0]["chain_step_result"] == "result-1"
        assert model.counts["chain_step_result"] == 2
        assert result.outputs[ContextKeys.CHAIN_RESULTS] == [
            "result-1",
            "result-2",
        ]

    def test_a_gate_slower_than_the_handler_timeout_records_nothing(self):
        def slow(context: dict[str, Any]) -> bool:
            import time

            time.sleep(0.3)
            return False

        result, _ = _run([_step(0, slow), _step(1)], handler_timeout=0.05)

        assert result.success
        assert ContextKeys.GATE_PASSED not in result.outputs

    def test_the_verdict_is_recorded_as_returned_when_it_is_small_json(self, subtests):
        for case_id, (verdict, recorded) in zip(
            ["true", "text", "long", "list", "int", "object", "inf"],
            [
                (True, True),
                ("yes", "yes"),
                ("x" * 5000, "x" * 1000),
                ([1], [1]),
                (1, 1),
                (object(), True),
                (float("inf"), True),
            ],
            strict=True,
        ):
            with subtests.test(msg=case_id, verdict=verdict, recorded=recorded):
                result, _ = _run([_step(0, _Gate(verdict))])

                assert result.success
                assert result.outputs[ContextKeys.GATE_PASSED] == recorded

    def test_every_step_gated_runs_every_gate_once_within_the_ceiling(self, subtests):
        for n in [1, 2, 20]:
            with subtests.test(n=n):
                gate = _Gate()

                result, model = _run([_step(i, gate) for i in range(n)])

                assert result.success and len(gate.seen) == n
                assert model.counts["chain_step_result"] == n
                assert load_envelope("prompt_chain").body.agent_block.step_budget == 2
                # three core steps per gated chain step (the step, then the gate decides and leaves)
                assert (
                    _agent([_step(i) for i in range(n)])._step_ceiling(3 * n) >= 3 * n
                )


class TestTheAnswerOfAGatedLastStepThatWasCut:
    @pytest.mark.parametrize("verdict", [True, False])
    def test_a_cut_result_of_the_gated_last_step_fails_the_run(self, verdict):
        result, _ = _run([_step(0), _step(1, _Gate(verdict))], _Model(cut=2))

        assert result.detail["stop_reason"] in (
            StopReason.TRUNCATED,
            StopReason.GATE_FAILED,
        )
        assert not result.success
        if verdict:
            assert result.detail["stop_reason"] == StopReason.TRUNCATED

    def test_a_cut_result_of_an_earlier_gated_step_does_not(self):
        result, _ = _run([_step(0, _Gate()), _step(1)], _Model(cut=1))

        assert result.success


class TestWhatAGateIsHanded:
    def test_the_step_result_and_the_task_and_nothing_else(self):
        gate = _Gate()

        _run([_step(0, gate)], context={"topic": "t"})

        assert gate.seen == [{"task": "the task", "chain_step_result": "result-1"}]

    def test_a_step_that_produced_nothing_hands_no_result_key(self):
        gate = _Gate()

        _run([_step(0, gate)], _Model([None]))

        assert gate.seen == [{"task": "the task"}]

    def test_the_named_keys_that_have_a_value(self):
        gate = _Gate()

        _run(
            [_step(0, gate)],
            context={"topic": "t", "limits": {"password": "p", "max": 3}},
            validation_context_keys=["topic", "limits", "absent"],
        )

        assert gate.seen[0]["topic"] == "t" and gate.seen[0]["limits"] == {"max": 3}
        assert "absent" not in gate.seen[0]

    def test_a_gate_that_writes_into_its_dict_changes_nothing(self):
        def mutate(context: dict[str, Any]) -> bool:
            context["chain_step_result"].append("planted")
            context["limits"]["max"] = 0
            context["chain_results"] = ["planted"]
            return True

        result, _ = _run(
            [_step(0, mutate)],
            _Model([["a"]]),
            context={"limits": {"max": 3}},
            validation_context_keys=["limits"],
        )

        assert result.outputs[ContextKeys.CHAIN_RESULTS] == [["a"]]
        assert result.outputs["limits"] == {"max": 3}

    @pytest.mark.parametrize(
        "bad",
        [
            ["task"],
            ["chain_step_result"],
            ["call_result"],
            ["_conversation_id"],
            ["api_key"],
            ["a.b"],
            ["$"],
            "topic",
        ],
    )
    def test_a_key_that_may_not_be_passed_is_refused_at_construction(self, bad):
        with pytest.raises(AgentError):
            _agent([_step(0, _Gate())], validation_context_keys=bad)

    def test_a_key_shaped_like_a_variable_is_a_plain_key_name(self):
        gate = _Gate()

        result, _ = _run(
            [_step(0, gate)],
            context={"{{x}}": "VALUE"},
            validation_context_keys=["{{x}}"],
        )

        assert result.success
        assert gate.seen[0]["{{x}}"] == "VALUE"


class TestHandlerTimeoutOfAGate:
    def test_no_limit_and_a_limit_past_what_a_wait_takes_apply_the_verdict(
        self, subtests
    ):
        for limit in [None, float("inf"), 1e20, 10**400, 30]:
            with subtests.test(limit=limit):
                result, _ = _run([_step(0, _Gate(False))], handler_timeout=limit)

                assert result.detail["stop_reason"] == StopReason.GATE_FAILED

    def test_a_limit_that_is_no_positive_number_is_refused_at_construction(
        self, subtests
    ):
        for limit in [0, -1, float("nan"), True, "5"]:
            with subtests.test(limit=limit):
                with pytest.raises(AgentError, match="handler_timeout"):
                    _agent([_step(0, _Gate())], handler_timeout=limit)


class TestAGateIsANamedTool:
    """Plan 156336e1 step 5: a gate is a tool of the agent's registry that ``ChainStep.gate`` names."""

    def test_the_removed_validation_fn_is_refused_by_name(self):
        with pytest.raises(ValueError, match="validation_fn"):
            ChainStep(
                step_id="s",
                name="s",
                extraction_instructions="e",
                response_instructions="r",
                validation_fn=lambda ctx: True,  # type: ignore[call-arg]
            )

    def test_the_gate_the_step_names_must_be_in_the_registry(self):
        step = _step(0, _Gate())
        with pytest.raises(AgentError, match=r"applies the tools \['chain_gate_0'\]"):
            Agent(
                "prompt_chain",
                chain=[step],
                tools=gate_tools(other=lambda ctx: True),
                llm_interface=_Model(),
            )
        with pytest.raises(AgentError, match="registry lacks"):
            Agent("prompt_chain", chain=[step], llm_interface=_Model())

    def test_only_the_named_gates_are_reachable_from_the_run(self):
        gate = _Gate()
        tools = gate_tools(chain_gate_0=gate, unrelated=lambda ctx: True)
        agent = Agent(
            "prompt_chain",
            chain=[_step(0, gate), _step(1)],
            tools=tools,
            llm_interface=_Model(),
        )

        assert [t.name for t in graph_api_kwargs(agent)["tools"].list_tools()] == [
            "chain_gate_0"
        ]

    def test_the_timeout_of_the_gate_tool_itself_makes_a_slow_gate_a_failed_call(self):
        release = threading.Event()

        def slow(context: dict[str, Any]) -> bool:
            release.wait(5.0)
            return True

        try:
            result, _ = _run(
                [_step(0, slow), _step(1)],
                tools=gate_tools(timeout_seconds=0.1, chain_gate_0=slow),
            )
        finally:
            release.set()

        # a gate that does not complete records nothing and the chain goes on
        assert result.outputs["call_result"]["reason"] == "tool_timeout"
        assert ContextKeys.FORCED_STOP_REASON not in result.outputs


class TestTheModelCannotReachAGate:
    @pytest.mark.parametrize("verdict", [True, False, RuntimeError("broke")])
    def test_no_request_names_the_tool_on_any_path(self, verdict):
        gate = _Gate(verdict)

        result, model = _run([_step(0, gate), _step(1, gate), _step(2)])

        assert "chain_gate" not in _sent(model)
        assert tool_calls(result) == []

    def test_a_model_naming_the_tool_changes_nothing(self, subtests):
        for said in [
            "chain_gate_0",
            {"target": "chain_gate_0", "call_result": {"status": "ok"}},
            ["chain_gate_1"],
        ]:
            with subtests.test(said=said):
                gate = _Gate()

                result, _ = _run([_step(0, gate), _step(1)], _Model([said, said]))

                assert len(gate.seen) == 1 and tool_calls(result) == []

    def test_the_registry_is_its_own_and_new_for_every_api(self):
        agent = _agent([_step(0, _Gate()), _step(1), _step(2, _Gate())])

        first = graph_api_kwargs(agent)["tools"]
        second = graph_api_kwargs(agent)["tools"]

        assert first is not second and first is not agent.tools
        assert [t.name for t in first.list_tools()] == ["chain_gate_0", "chain_gate_2"]
        assert not any(t.requires_approval for t in first.list_tools())
        assert set(graph_api_kwargs(agent)) == {"tools"}

    def test_a_chain_with_no_gate_wraps_nothing(self):
        assert graph_api_kwargs(_agent([_step(0), _step(1)])) == {}


class TestTheRequestsOfAGatedChain:
    def test_the_reply_after_a_gate_holds_the_result_in_its_context_only(self):
        """The named difference: the extraction was an earlier turn than the reply."""
        _, gated = _run([_step(0, _Gate()), _step(1)])
        _, plain = _run([_step(0), _step(1)])

        replies = [
            [r["system_prompt"] for c, r in m.log if c == "generate_response"]
            for m in (gated, plain)
        ]
        after_gate, after_step = replies[0][1], replies[1][1]
        assert "<extracted_data>" in after_step
        assert "<extracted_data>" not in after_gate
        assert "result-1" in after_gate and "call_result" not in after_gate


class TestTheFileAndItsDefaults:
    def test_the_default_records_of_the_file_are_the_derived_ones(self):
        body = load_envelope("prompt_chain").body

        derived = chain_records(body.options["steps"])

        assert {k: body.options[k] for k in derived} == derived
        assert body.options["max_iterations"] == 3 * len(body.options["steps"])

    def test_the_shipped_file_loads_with_its_default_instance_checked(self):
        envelope, report = load_executable(load_document("prompt_chain"))

        assert envelope is not None and report.is_valid, report.errors

    def test_the_file_is_never_a_models_document(self):
        _, report = load_executable(
            {**load_document("prompt_chain"), "lifecycle": "draft"},
            origin="model",
        )

        assert not report.is_valid

    def test_the_executable_row_keeps_its_id_its_objects_and_its_class(self):
        from fsm_llm.agents.executables import builtin_executables

        row = next(e for e in builtin_executables() if e.id == "prompt_chain")

        assert row.requires.callables == ["chain"]
        assert row.impl == "fsm_llm.agents.agent.Agent"
        assert list(row.preview_definition()["states"]) == [
            "step_0",
            "step_1",
            "output",
        ]

    def test_a_preset_with_its_own_steps_is_drawn_and_run_with_them(self):
        from fsm_llm.agents.executables import pattern_adapter

        steps = chain_options([_step(i) for i in range(3)])["steps"]
        base = load_document("prompt_chain")
        body = {**base["body"], "options": {**base["body"]["options"], "steps": steps}}
        envelope = parse_executable({**base, "id": "user.chain3", "body": body})

        drawn = pattern_adapter(envelope).preview_definition()
        result = Agent(envelope, model="mock-model", llm_interface=_Model()).run(
            "the task"
        )

        assert list(drawn["states"]) == ["step_0", "step_1", "step_2", "output"]
        assert result.success
        assert result.outputs[ContextKeys.CHAIN_STEP_INDEX] == 3
