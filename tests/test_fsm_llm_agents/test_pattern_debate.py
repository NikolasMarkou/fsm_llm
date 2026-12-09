"""The file-backed ``debate``.

``DebateAgent`` is thin on ``PatternAgent``: the machine is the graph template ``patterns/debate.json``
(the round cap is the integer hole ``max_rounds`` of the judge edge, the persona and the five field
prompts around the three personas are text variables the class supplies). It binds no handler: the
round record, the cleared round keys, the round number and the forced pass are ``set`` fields of its
states, the position a blank round must not erase comes from one private pure primitive, and
``TestTheRulesOfTheGraph`` and ``TestABlankRoundKeepsThePosition`` pin them on real runs. Census rows: D1 (the pattern has no HITL path: ``tools=`` and ``hitl=`` are refused at construction and
the approval variant is not an option), D4 (the seed and the handler context are per run), D5 (the FSM
and the request bytes are the file's: the graph golden holds the bytes).
"""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from fsm_llm.agents import Agent, DebateAgent, create_agent
from fsm_llm.agents import pattern_callables as pc
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents import pattern_graph as pg
from fsm_llm.agents.base import BaseAgent, accepts_tools
from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.fsm_definitions.debate import debate_texts
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_graph import graph_step_ceiling
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.prompts import build_debate_field_instructions
from fsm_llm.core.definitions import AgentError, FieldExtractionResponse
from fsm_llm.core.definitions.executable_instance import InstantiationError
from fsm_llm.core.verify.check import check_executable
from fsm_llm.engine.context import RunBudget, RunContext
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.engine.roles import RoleCatalog
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.tools import ToolDefinition, ToolRegistry
from tests import pattern_runs as runs
from tests.pattern_fsms import build_debate_fsm
from tests.pattern_runs import DebateOnAgent
from tests.wave2_frozen import WaveModel

#: The class the run rows build: the fixture ``debate_class`` sets it to the class and then to ``Agent``
#: through its adapter (plan f2de25c6 step 3.2), so every row that uses it runs on both.
_DEBATE: Any = DebateAgent


@pytest.fixture(params=[DebateAgent, DebateOnAgent], ids=["class", "on_agent"])
def debate_class(request: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(f"{__name__}._DEBATE", request.param)
    return request.param


def _agent(**kw: Any) -> DebateAgent:
    return DebateAgent(
        config=kw.pop("config", runs._config()),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


def _cap(fsm: dict[str, Any]) -> Any:
    edge = fsm["states"]["judge"]["transitions"][0]
    return edge["conditions"][0]["logic"]["or"][1]


def _prompts(fsm: dict[str, Any]) -> dict[str, str]:
    """The extraction prompt of each debate field, by field name."""
    found: dict[str, str] = {}
    for state in fsm["states"].values():
        for field in state.get("field_extractions", []):
            found[field["field_name"]] = field["extraction_instructions"]
    return found


class TestDebateIsAPatternAgent:
    def test_the_hierarchy_the_names_and_the_attributes_callers_read(self):
        assert DebateAgent.__mro__[:3] == (DebateAgent, PatternAgent, BaseAgent)
        for name in ("run", "run_stream"):
            assert name not in vars(DebateAgent), name
        agent = _agent(num_rounds=2, proposer_persona="p", critic_persona="c")
        assert (agent.num_rounds, agent.proposer_persona) == (2, "p")
        assert agent.critic_persona == "c" and agent.judge_persona
        assert agent.tools is None and agent._agent_type == "debate"
        assert not accepts_tools(DebateAgent)
        assert type(create_agent("debate")) is Agent

    @pytest.mark.parametrize("bad", [0, -3, True, "3", 1.5, None])
    def test_a_round_cap_below_one_or_not_an_int_is_refused(self, bad):
        with pytest.raises(Exception, match="num_rounds"):
            DebateAgent(num_rounds=bad)

    @pytest.mark.parametrize("name", ["tools", "hitl"])
    def test_tools_and_hitl_are_refused_the_pattern_has_no_hitl_path(self, name):
        with pytest.raises(TypeError, match="DebateAgent does not accept"):
            DebateAgent(**{name: runs._hitl()})

    def test_the_default_options_of_the_file_are_the_defaults_of_the_package(self):
        options = pf.load_envelope("debate").body.options

        assert options == {"max_rounds": Defaults.MAX_DEBATE_ROUNDS, "context_keys": []}

    def test_the_default_personas_are_the_agents_and_fill_the_fsm(self):
        agent = _agent()

        fsm = agent._fsm_for_run("t", None)

        assert fsm == build_debate_fsm(
            agent.proposer_persona,
            agent.critic_persona,
            agent.judge_persona,
            Defaults.MAX_DEBATE_ROUNDS,
        )
        assert fsm["persona"] == agent.proposer_persona

    def test_a_builder_with_no_proposer_persona_has_the_default_fsm_persona(self):
        assert build_debate_fsm()["persona"].startswith("You are a thoughtful AI")
        assert build_debate_fsm("Pro")["persona"] == "Pro"

    @pytest.mark.parametrize("rounds", [1, 2, 5, 100])
    def test_the_round_cap_is_the_option_in_the_judge_edge(self, rounds):
        fsm = _agent(num_rounds=rounds)._fsm_for_run("t", {"hint": "x"})

        assert _cap(fsm) == {">=": [{"var": "current_round"}, rounds]}
        assert f"at most {rounds} in total" in _prompts(fsm)["consensus_reached"]

    @pytest.mark.parametrize("rounds", [1, 5, 100])
    def test_the_builder_wrapper_carries_its_round_cap(self, rounds):
        fsm = build_debate_fsm("P", "C", "J", rounds)

        assert _cap(fsm) == {">=": [{"var": "current_round"}, rounds]}
        assert f"at most {rounds} in total" in _prompts(fsm)["consensus_reached"]
        assert _cap(build_debate_fsm()) == {">=": [{"var": "current_round"}, 3]}

    def test_the_judge_edge_keeps_the_round_disjunct_and_the_fallback(self):
        # D-009 of plan c1d5bfbc: the cap reads current_round, never an extracted value
        edges = _agent()._fsm_for_run("t", None)["states"]["judge"]["transitions"]

        assert [(e["target_state"], e["priority"]) for e in edges] == [
            ("conclude", 10),
            ("record", 300),
        ]
        assert edges[0]["conditions"][0]["logic"]["or"][0] == {
            "==": [{"var": "consensus_reached"}, True]
        }
        assert "conditions" not in edges[1] or not edges[1]["conditions"]

    def test_the_consensus_prompt_lists_the_history_and_not_the_trace(self):
        # D-054 of plan 06a5ec0a: without debate_rounds the judge declined consensus every round
        fsm = _agent()._fsm_for_run("t", None)
        field = next(
            f
            for f in fsm["states"]["judge"]["field_extractions"]
            if f["field_name"] == "consensus_reached"
        )

        assert field["context_keys"][-3:] == [
            "counter_argument",
            "current_round",
            "debate_rounds",
        ]
        assert "agent_trace" not in field["context_keys"]
        assert field["required"] is True
        verdict = fsm["states"]["judge"]["field_extractions"][0]
        assert verdict["field_name"] == "judge_verdict" and verdict["required"] is False

    def test_each_persona_reaches_only_the_prompts_that_name_it(self):
        fsm = _agent(
            proposer_persona="PROPTEXT",
            critic_persona="CRITTEXT",
            judge_persona="JUDGETEXT",
        )._fsm_for_run("t", None)
        prompts = _prompts(fsm)

        def holders(text: str) -> set[str]:
            return {name for name, value in prompts.items() if text in value}

        assert holders("PROPTEXT") == {"proposition", "counter_argument"}
        assert holders("CRITTEXT") == {"critique"}
        assert holders("JUDGETEXT") == {"judge_verdict", "consensus_reached"}
        assert fsm["persona"] == "PROPTEXT"

    def test_a_persona_stays_data_and_is_read_at_run_time(self):
        agent = _agent(proposer_persona="a {{debate_persona}} {{x}}")
        agent.critic_persona = "changed {{critique_instructions}}"

        fsm = agent._fsm_for_run("t", None)

        assert fsm["persona"] == "a {{debate_persona}} {{x}}"
        assert "Role: changed {{critique_instructions}}" in _prompts(fsm)["critique"]

    def test_each_prompt_is_the_one_of_its_state_and_field(self):
        texts = build_debate_field_instructions("P", "C", "J", 3)
        fsm = build_debate_fsm("P", "C", "J", 3)

        for key, value in texts.items():
            assert _prompts(fsm)[key].endswith(value), key
        assert set(debate_texts("P", "C", "J", 3)) == {
            "debate_persona",
            "proposition_instructions",
            "critique_instructions",
            "counter_instructions",
            "verdict_instructions",
            "consensus_instructions",
        }

    def test_the_run_block_answers_from_the_reply_and_succeeds_on_the_proposition(self):
        # D-036 of plan 06a5ec0a: no round key is an answer key
        assert _agent()._run_kwargs() == {
            "extra_answer_keys": None,
            "execution_evidence_keys": None,
            "judged": False,
            "success_keys": [ContextKeys.PROPOSITION],
        }

    def test_the_shipped_file_alone_is_not_launchable_without_the_texts(self):
        with pytest.raises(InstantiationError):
            pattern_fsm(pf.load_envelope("debate"), tools=None)

    def test_a_bad_round_option_is_refused_at_instantiation(self):
        texts = debate_texts("", "", "", 3)
        for bad in (0, -1, True, "2", 1.5):
            with pytest.raises(InstantiationError):
                pattern_fsm(
                    pf.load_envelope("debate"),
                    tools=None,
                    options={"max_rounds": bad},
                    variables=texts,
                )

    def test_no_option_selects_the_approval_variant(self):
        envelope = pf.load_envelope("debate")

        assert set(envelope.body.variants) == set()
        assert "approval" not in envelope.body.options_schema.properties
        with pytest.raises(AgentError, match="approval"):
            PatternAgent(envelope, options={"approval": True})


class TestTheFileBindsNoHandler:
    def test_the_template_has_no_handler_and_requires_none(self):
        envelope = pf.load_envelope("debate")

        assert not envelope.requires.handlers
        assert envelope.body.fsm["template"] == {"id": "debate_graph"}

    @pytest.mark.parametrize("rounds", [1, 4])
    def test_the_run_budget_is_the_rounds_whatever_the_config_says(self, rounds):
        agent = _agent(num_rounds=rounds, config=AgentConfig(max_iterations=99))

        assert agent._budget_kwargs() == {"max_iterations": rounds}
        assert agent._step_ceiling(rounds) == graph_step_ceiling(rounds, 7)

    def test_a_run_spends_six_turns_a_round_and_one_to_record_it(self):
        # four model turns, and two for the primitive: one applies it, one reads its record
        steps: list[int] = []
        agent = _agent(num_rounds=3, llm=_model(_rejecting()))
        agent._on_loop_iteration = lambda *a, **k: steps.append(1)  # type: ignore[method-assign]

        agent.run("Find the thing")

        assert len(steps) == 3 * 6 + 2


class TestTheSeedIsCallLocal:
    def test_the_context_leads_with_the_rounds(self):
        _, context, _ = _agent(num_rounds=2)._run_inputs("a", None)

        keys = list(context)
        assert context[ContextKeys.DEBATE_ROUNDS] == []
        assert context[ContextKeys.CURRENT_ROUND] == 1
        assert keys.index(ContextKeys.DEBATE_ROUNDS) < keys.index(
            ContextKeys.CURRENT_ROUND
        )

    def test_a_caller_cannot_forge_the_rounds_or_the_outputs(self):
        _, context, _ = _agent(num_rounds=2)._run_inputs(
            "a",
            {
                ContextKeys.DEBATE_ROUNDS: ["forged"],
                ContextKeys.CURRENT_ROUND: 99,
                ContextKeys.CONSENSUS_REACHED: True,
                ContextKeys.PROPOSITION: "forged",
                ContextKeys.ITERATION_COUNT: 99,
                ContextKeys.FORCED_STOP_REASON: "forced_pass",
            },
        )

        assert context[ContextKeys.DEBATE_ROUNDS] == []
        assert context[ContextKeys.CURRENT_ROUND] == 1
        assert context[ContextKeys.ITERATION_COUNT] == 0
        for key in (
            ContextKeys.CONSENSUS_REACHED,
            ContextKeys.PROPOSITION,
            ContextKeys.FORCED_STOP_REASON,
        ):
            assert key not in context, key

    def test_two_runs_share_neither_the_context_nor_the_handler_context(self):
        agent = _agent()
        _, first, ctx_one = agent._run_inputs("a", None)
        first[ContextKeys.DEBATE_ROUNDS].append("x")
        _, second, ctx_two = agent._run_inputs("a", None)

        assert second[ContextKeys.DEBATE_ROUNDS] == []
        assert ctx_one.scope is not ctx_two.scope
        assert pf.load_envelope("debate").body.run.context_seed == {
            ContextKeys.DEBATE_ROUNDS: [],
            ContextKeys.CURRENT_ROUND: 1,
        }


def _model(answers: dict[str, Any]) -> WaveModel:
    return WaveModel("search", answers=answers, reply=lambda n: f"reply-{n}")


def _rejecting(**override: Any) -> dict[str, Any]:
    values = {
        "proposition": lambda n: f"p-{n}",
        "critique": lambda n: f"c-{n}",
        "counter_argument": lambda n: f"a-{n}",
        "judge_verdict": lambda n: f"v-{n}",
        "consensus_reached": False,
        **override,
    }
    # a WaveModel answer is a function of the ask number
    return {
        name: value if callable(value) else (lambda n, v=value: v)
        for name, value in values.items()
    }


def _run(answers: dict[str, Any], num_rounds: int = 3, max_iterations: int = 10):
    """One real run over a scripted model: ``(result, the field names asked, in order)``."""
    model = _model(answers)
    agent = _DEBATE(
        num_rounds=num_rounds,
        config=AgentConfig(model="mock-model", max_iterations=max_iterations),
        llm_interface=model,
    )
    result = agent.run("Find the thing")
    return result, [q["field_name"] for kind, q in model.log if "field_name" in q]


def _round(n: int, **override: str) -> dict[str, Any]:
    return {
        "round_num": n,
        "proposition": f"p-{n}",
        "critique": f"c-{n}",
        "counter_argument": f"a-{n}",
        "judge_verdict": f"v-{n}",
        **override,
    }


@pytest.mark.usefixtures("debate_class")
class TestTheRulesOfTheGraph:
    """The rules the removed handlers held (plan 791517ca step 5), on real runs."""

    def test_each_round_is_recorded_once_and_asked_afresh(self):
        result, asked = _run(_rejecting(), num_rounds=3)

        context = result.final_context
        assert context[ContextKeys.DEBATE_ROUNDS] == [_round(n) for n in (1, 2, 3)]
        assert (
            asked
            == [
                "proposition",
                "critique",
                "counter_argument",
                "judge_verdict",
                "consensus_reached",
            ]
            * 3
        )
        assert context[ContextKeys.CURRENT_ROUND] == 3
        assert context[ContextKeys.ITERATION_COUNT] == 12
        assert type(context[ContextKeys.ITERATION_COUNT]) is int
        assert type(context[ContextKeys.CURRENT_ROUND]) is int
        assert type(result.trace.total_iterations) is int

    def test_the_cap_is_a_forced_pass_and_no_success(self):
        result, _ = _run(_rejecting(), num_rounds=2)

        assert result.stop_reason.value == "forced_pass" and not result.success
        assert result.final_context[ContextKeys.CONSENSUS_REACHED] is True

    @pytest.mark.parametrize("rounds,at", [(3, 1), (3, 2), (2, 2)])
    def test_a_consensus_of_the_judge_is_a_success(self, rounds, at):
        result, _ = _run(
            _rejecting(consensus_reached=lambda n: n >= at), num_rounds=rounds
        )

        assert result.success and result.stop_reason.value == "answered"
        assert len(result.final_context[ContextKeys.DEBATE_ROUNDS]) == at
        assert ContextKeys.FORCED_STOP_REASON not in result.final_context

    def test_a_judge_that_extracts_nothing_still_counts_the_round(self):
        result, _ = _run(
            _rejecting(judge_verdict=None, consensus_reached=None), num_rounds=2
        )

        assert [
            r["round_num"] for r in result.final_context[ContextKeys.DEBATE_ROUNDS]
        ] == [1, 2]
        assert result.stop_reason.value == "forced_pass"

    @pytest.mark.parametrize("empty", [None, ""])
    def test_a_round_without_a_proposition_does_not_erase_the_position(self, empty):
        # D-051 of plan 06a5ec0a: the success key must survive a round the proposer left empty
        result, _ = _run(
            _rejecting(
                proposition=lambda n: "first" if n == 1 else empty,
                consensus_reached=lambda n: n >= 3,
            )
        )

        context = result.final_context
        assert context[ContextKeys.PROPOSITION] == "first" and result.success
        assert context[ContextKeys.DEBATE_ROUNDS][0]["proposition"] == ("first")
        assert context[ContextKeys.DEBATE_ROUNDS][-1]["proposition"] == ""

    def test_the_last_non_empty_position_is_the_one_restored(self):
        # a required field is asked a second time in the turn, so both asks of round 3 are empty
        result, _ = _run(_rejecting(proposition=lambda n: None if n >= 3 else f"p-{n}"))

        assert result.final_context[ContextKeys.PROPOSITION] == "p-2"

    def test_a_debate_with_no_proposition_at_all_is_no_result(self):
        result, _ = _run(
            _rejecting(proposition=None, consensus_reached=True), num_rounds=2
        )

        assert not result.success and result.stop_reason.value == "no_result"
        assert ContextKeys.PROPOSITION not in result.final_context

    def test_a_null_critique_records_empty_text(self):
        result, _ = _run(_rejecting(critique=None, counter_argument=None), num_rounds=1)

        assert result.final_context[ContextKeys.DEBATE_ROUNDS] == [
            _round(1, critique="", counter_argument="")
        ]

    def test_non_text_fields_still_record_the_round_as_text(self):
        result, _ = _run(
            _rejecting(counter_argument={"point": "x"}, judge_verdict=7), num_rounds=1
        )

        (entry,) = result.final_context[ContextKeys.DEBATE_ROUNDS]
        # core drops an object for a ``str`` field and writes a number as text
        assert entry["counter_argument"] == ""
        assert entry["judge_verdict"] == "7"
        assert result.stop_reason.value == "forced_pass"

    @pytest.mark.parametrize("max_iterations", [1, 10])
    def test_the_config_budget_does_not_cut_a_debate(self, max_iterations):
        result, _ = _run(_rejecting(), num_rounds=5, max_iterations=max_iterations)

        assert len(result.final_context[ContextKeys.DEBATE_ROUNDS]) == 5
        assert result.stop_reason.value == "forced_pass"

    def test_a_persona_with_template_marks_stays_text(self):
        model = _model(_rejecting())
        persona = 'a {{x}} $y {"$hole": "max_rounds"}'
        agent = DebateAgent(
            num_rounds=1,
            proposer_persona=persona,
            config=AgentConfig(model="mock-model"),
            llm_interface=model,
        )

        assert agent._fsm_for_run("t", None)["persona"] == persona
        assert agent.run("Find the thing").stop_reason.value == "forced_pass"


BLANK = " \n\t "
#: texts ``str.strip()`` empties (the rule of the position), none of them a missing value
BLANKS = (BLANK, "   ", "\n", "\xa0\u2003\x1c")


def _said(*texts: Any):
    """The n-th ask of a field answers the n-th text, the last one from then on."""
    return lambda n: texts[min(n - 1, len(texts) - 1)]


def _debate(propositions: tuple[Any, ...], consensus: tuple[bool, ...], rounds: int):
    """One real run: ``(result, the system prompt of the closing reply)``."""
    model = _model(
        _rejecting(
            proposition=_said(*propositions), consensus_reached=_said(*consensus)
        )
    )
    result = _DEBATE(num_rounds=rounds, config=runs._config(), llm_interface=model).run(
        "Find the thing"
    )
    replies = [q for kind, q in model.log if kind == "generate_response"]
    return result, replies[-1]["system_prompt"] if replies else ""


def _ending(result: Any) -> tuple[str, str]:
    return result.status.value, result.stop_reason.value


def _recorded(result: Any) -> list[str]:
    return [r["proposition"] for r in result.final_context[ContextKeys.DEBATE_ROUNDS]]


@pytest.mark.usefixtures("debate_class")
class TestABlankRoundKeepsThePosition:
    """A round whose proposer said nothing (empty after ``strip()``) never erases the position."""

    def test_a_final_blank_round_with_consensus_is_answered_with_the_position(self):
        result, reply = _debate(("P1", BLANK), (False, True), rounds=2)

        assert _ending(result) == ("ok", "answered")
        assert result.final_context[ContextKeys.PROPOSITION] == "P1"
        assert _recorded(result) == ["P1", BLANK]
        assert '"proposition": "P1"' in reply

    @pytest.mark.parametrize("blank", BLANKS)
    def test_a_final_blank_round_at_the_cap_keeps_the_position(self, blank):
        result, _ = _debate(("P1", "P2", blank), (False,), rounds=3)

        assert _ending(result) == ("failed", "forced_pass")
        assert result.final_context[ContextKeys.PROPOSITION] == "P2"
        assert _recorded(result) == ["P1", "P2", blank]

    @pytest.mark.parametrize("blank", BLANKS)
    def test_a_first_blank_round_takes_the_later_position(self, blank):
        result, _ = _debate((blank, "P2"), (False, True), rounds=3)

        assert _ending(result) == ("ok", "answered")
        assert result.final_context[ContextKeys.PROPOSITION] == "P2"
        assert _recorded(result) == [blank, "P2"]

    @pytest.mark.parametrize("blank", BLANKS)
    def test_a_first_blank_round_with_no_position_at_all_is_no_result(self, blank):
        result, _ = _debate((blank,), (True,), rounds=1)

        assert _ending(result) == ("failed", "no_result")
        assert result.final_context[ContextKeys.PROPOSITION] == blank

    @pytest.mark.parametrize("blank", BLANKS)
    def test_a_middle_blank_round_does_not_stop_a_later_position(self, blank):
        result, _ = _debate(("P1", blank, "P3"), (False, False, True), rounds=3)

        assert _ending(result) == ("ok", "answered")
        assert result.final_context[ContextKeys.PROPOSITION] == "P3"
        assert _recorded(result) == ["P1", blank, "P3"]

    def test_a_middle_and_a_final_blank_round_keep_the_first_position(self):
        result, _ = _debate(("P1", BLANK, BLANK), (False, False, True), rounds=3)

        assert _ending(result) == ("ok", "answered")
        assert result.final_context[ContextKeys.PROPOSITION] == "P1"
        assert _recorded(result) == ["P1", BLANK, BLANK]

    def test_a_long_position_is_restored_whole(self):
        long = "P" * 9_000
        result, reply = _debate((long, BLANK), (False, True), rounds=2)

        assert _ending(result) == ("ok", "answered")
        assert result.final_context[ContextKeys.PROPOSITION] == long
        assert long in reply

    def test_a_long_final_position_stays_whole(self):
        long = "Q" * 12_000
        result, _ = _debate(("P1", long), (False, True), rounds=2)

        assert _ending(result) == ("ok", "answered")
        assert result.final_context[ContextKeys.PROPOSITION] == long
        assert _recorded(result) == ["P1", long]


class _CutJudge(WaveModel):
    """The ``consensus_reached`` extraction comes back flagged as cut off."""

    def extract_field(self, request: Any) -> FieldExtractionResponse:
        response = super().extract_field(request)
        if request.field_name == ContextKeys.CONSENSUS_REACHED:
            return response.model_copy(update={"truncated": True})
        return response


def test_a_cut_judge_field_on_the_closing_turn_is_truncated():
    model = _CutJudge("search", answers=_rejecting(consensus_reached=True))

    result = _agent(num_rounds=2, llm=model).run("Find the thing")

    assert _ending(result) == ("failed", "truncated")


def _broken(name: str, body: Any, **definition: Any):
    return lambda: ToolDefinition(
        name=name,
        description="broken",
        parameter_schema={"properties": {"proposition": {}, "rounds": {}}},
        execute_fn=body,
        **definition,
    )


def _raise(proposition: Any, rounds: Any) -> int:
    raise RuntimeError("boom")


def _hang(proposition: Any, rounds: Any) -> int:
    time.sleep(0.5)
    return 0


@pytest.mark.usefixtures("debate_class")
class TestAFailedPrimitiveNeverEndsOk:
    @pytest.mark.parametrize(
        "body,definition",
        [(_raise, {}), (_hang, {"timeout_seconds": 0.05})],
        ids=["raises", "times out"],
    )
    def test_the_run_ends_failed_and_the_judge_is_never_asked(
        self, monkeypatch, body, definition
    ):
        monkeypatch.setattr(
            pc, "position_tool", _broken(pc.POSITION_TOOL, body, **definition)
        )

        result, asked = _run(_rejecting(consensus_reached=True), num_rounds=2)

        assert _ending(result) == ("failed", "no_result")
        assert not result.success
        assert asked == ["proposition", "critique", "counter_argument"]


class TestThePrimitiveIsPrivate:
    def test_a_run_gets_a_new_registry_that_holds_only_the_primitive(self):
        first, second = (pg.graph_api_kwargs(_agent())["tools"] for _ in range(2))

        assert first is not second
        assert [t.name for t in first.list_tools()] == [pc.POSITION_TOOL]
        assert _agent().tools is None

    def test_no_request_names_it(self):
        model = _model(_rejecting())

        _agent(num_rounds=2, llm=model).run("Find the thing")

        assert pc.POSITION_TOOL not in json.dumps([q for _, q in model.log])

    def test_a_file_that_runs_tools_of_its_own_never_gets_it(self):
        envelope = pf.load_envelope("debate")
        requires = envelope.requires.model_copy(update={"tools": "some"})
        own = ToolRegistry()

        assert (
            pc.with_position_tool(
                envelope.model_copy(update={"requires": requires}), own
            )
            is own
            and not own.list_tools()
        )

    @pytest.mark.parametrize("name", [n for n in pf.PATTERN_ORDER if n != "debate"])
    def test_no_other_shipped_file_gets_it(self, name):
        assert pc.with_position_tool(pf.load_envelope(name), None) is None

    def test_a_given_registry_is_never_changed(self):
        own = _lookup_registry()

        got = pc.with_position_tool(pf.load_envelope("debate"), own)

        assert [t.name for t in own.list_tools()] == ["lookup"]
        assert got is not own
        assert [t.name for t in got.list_tools()] == ["lookup", pc.POSITION_TOOL]

    def test_a_model_written_document_may_not_name_it(self):
        document = pf.load_document("debate")
        document["lifecycle"] = "draft"

        report = check_executable(document, allow={}, origin="model").as_dict()

        assert not report["is_valid"]
        assert any(
            pc.POSITION_TOOL in e and "allow-list" in e for e in report["errors"]
        )

    def test_a_preset_of_the_file_run_by_the_generic_agent_gets_it_too(self):
        agent = PatternAgent(
            pf.load_envelope("debate"),
            config=runs._config(),
            llm_interface=runs.ScriptedModel(),
        )

        assert pg.graph_api_kwargs(agent)["tools"].get(pc.POSITION_TOOL)


def _lookup_registry() -> ToolRegistry:
    return ToolRegistry().register(
        ToolDefinition(
            name="lookup",
            description="d",
            parameter_schema={"type": "object", "properties": {}},
            execute_fn=lambda: 1,
        )
    )


class TestWhatADebateRefusesFromAHost:
    """The two keywords that would fight the run's own tool: one error, with what to do."""

    def _refusal(self, **kw: Any) -> str:
        model = runs.ScriptedModel()
        with pytest.raises(AgentError) as caught:
            _agent(llm=model, **kw).run("Find the thing")
        assert model.log == []
        message = str(caught.value)
        assert "hitl=" not in message and "tools=" not in message
        assert "debate runs no host tool and has no role" in message.lower()
        return message

    def test_an_approver(self):
        hitl = HumanInTheLoop(approval_callback=lambda request: True)

        assert "drop approver=" in self._refusal(approver=hitl)

    def test_a_catalog_that_holds_tools(self):
        for tools in (_lookup_registry(), ToolRegistry()):
            message = self._refusal(roles=RoleCatalog(tools=tools))

            assert "RoleCatalog without tools" in message
            assert "approver" not in message

    def test_both_are_named_in_one_error(self):
        message = self._refusal(
            approver=HumanInTheLoop(approval_callback=lambda request: True),
            roles=RoleCatalog(tools=_lookup_registry()),
        )

        assert "drop approver=" in message and "RoleCatalog without tools" in message

    def test_a_catalog_without_tools_runs(self):
        result = _agent(num_rounds=1, roles=RoleCatalog()).run("Find the thing")

        assert result.final_context[ContextKeys.DEBATE_ROUNDS]


class TestTheRoundClearIsNoExtractionMiss:
    def test_a_debate_logs_no_miss(self, tmp_path):
        log = EventLog(tmp_path)
        DebateAgent(
            num_rounds=3,
            config=AgentConfig(model="mock-model"),
            llm_interface=_model(_rejecting()),
            event_log=log,
        ).run("Find the thing")
        log.close()

        events = [
            json.loads(line)
            for path in (tmp_path / "logs").glob("*.jsonl")
            for line in path.read_text(encoding="utf-8").splitlines()
        ]

        assert any(e["type"] == "turn/start" for e in events)
        assert [e["keys"] for e in events if e["type"] == "extraction/miss"] == []


class TestTheStepBudgetOfADebate:
    """The numbers of `docs/executables.md`, "Sizing a host step budget"."""

    def _run(self, rounds: int, max_steps: int):
        context = RunContext(
            llm_interface=_model(_rejecting()), budget=RunBudget(max_steps=max_steps)
        )
        agent = DebateAgent(
            num_rounds=rounds,
            config=AgentConfig(model="mock-model"),
            context=context,
        )
        return agent.run("Find the thing")

    @pytest.mark.parametrize("rounds", [1, 2, 3, 5])
    def test_n_rounds_cost_seven_n_less_one_steps(self, rounds):
        assert self._run(rounds, 7 * rounds - 1).final_context[
            ContextKeys.DEBATE_ROUNDS
        ]
        with pytest.raises(AgentError, match="steps limit"):
            self._run(rounds, 7 * rounds - 2)

    def test_the_agents_own_ceiling(self):
        assert _agent(num_rounds=5)._step_ceiling(5)[0] == 7 * 5 + 16


class TestTheDebateExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("debate")

    def test_the_row_keeps_its_id_and_needs_no_host_object(self):
        executable = self._exe()

        assert executable.template_identity
        assert list(executable.requires.callables) == []
        assert executable.requires.tools == "none"
        assert executable.impl == "fsm_llm.agents.agent.Agent"

    def test_the_file_is_in_the_shipped_order(self):
        assert "debate" in pf.PATTERN_ORDER
