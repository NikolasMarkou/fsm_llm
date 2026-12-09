"""The file-backed ``maker_checker`` (plan a555dcfe step 16, D-027).

``MakerCheckerAgent`` is thin on ``PatternAgent``: the machine is the graph template
``patterns/maker_checker.json`` (the revision cap is its ``cap`` variant, the five prompts around the
caller's two texts are text variables the class supplies). It binds no handler (plan 791517ca step 4):
the counters, the redraft stash, the trace and the forced pass are ``set`` fields of its states, and
``TestTheRulesOfTheGraph`` pins them on real runs. Census rows: D1 (the pattern has no HITL
path: ``tools=`` and ``hitl=`` are refused at construction, and the approval variant is not an
option), D4 (the seed and the handler context are per run), D5 (the FSM and the request bytes are
the file's: the graph golden holds the bytes).
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.agents import MakerCheckerAgent, create_agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.base import BaseAgent, accepts_tools
from fsm_llm.agents.constants import ContextKeys, Defaults, MakerCheckerStates
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.fsm_definitions.maker_checker import maker_checker_texts
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_graph import graph_step_ceiling
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.prompts import build_maker_checker_field_instructions
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable_instance import InstantiationError
from fsm_llm.engine.executables import ExecutableRegistry
from tests import pattern_runs as runs
from tests.pattern_fsms import build_maker_checker_fsm
from tests.pattern_runs import MakerCheckerOnAgent
from tests.wave2_frozen import WaveModel

#: The class the run rows build: the fixture ``maker_class`` sets it to the class and then to ``Agent``
#: through its adapter (plan f2de25c6 step 3.2), so every row runs on both.
_MAKER: Any = MakerCheckerAgent


@pytest.fixture(
    params=[MakerCheckerAgent, MakerCheckerOnAgent],
    ids=["class", "on_agent"],
)
def maker_class(request: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    monkeypatch.setattr(f"{__name__}._MAKER", request.param)
    return request.param


def _agent(**kw: Any) -> MakerCheckerAgent:
    return MakerCheckerAgent(
        kw.pop("maker", "make it"),
        kw.pop("checker", "check it"),
        config=kw.pop("config", runs._config()),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


def _cap_disjuncts(fsm: dict[str, Any]) -> list[Any]:
    edge = fsm["states"]["check"]["transitions"][0]
    return edge["conditions"][0]["logic"]["or"][3:]


class TestMakerCheckerIsAPatternAgent:
    def test_the_hierarchy_the_names_and_the_attributes_callers_read(self):
        assert MakerCheckerAgent.__mro__[:3] == (
            MakerCheckerAgent,
            PatternAgent,
            BaseAgent,
        )
        for name in ("run", "run_stream"):
            assert name not in vars(MakerCheckerAgent), name
        agent = _agent(maker="m", checker="c", max_revisions=4, quality_threshold=0.9)
        assert (agent.maker_instructions, agent.checker_instructions) == ("m", "c")
        assert (agent.max_revisions, agent.quality_threshold) == (4, 0.9)
        assert agent.tools is None and agent._agent_type == "maker_checker"
        assert not accepts_tools(MakerCheckerAgent)
        made = create_agent(
            "maker_checker", maker_instructions="m", checker_instructions="c"
        )
        assert type(made) is MakerCheckerAgent

    @pytest.mark.parametrize("bad", [-1, True, "3", 1.5, None])
    def test_a_cap_below_zero_or_not_an_int_is_refused(self, bad):
        with pytest.raises(Exception, match="max_revisions"):
            MakerCheckerAgent("m", "c", max_revisions=bad)

    def test_a_cap_of_zero_is_a_cap(self):
        fsm = _agent(max_revisions=0)._fsm_for_run("t", None)

        assert _cap_disjuncts(fsm) == [{">=": [{"var": "visits.check"}, 0]}]

    @pytest.mark.parametrize("name", ["tools", "hitl"])
    def test_tools_and_hitl_are_refused_the_pattern_has_no_hitl_path(self, name):
        with pytest.raises(TypeError, match="MakerCheckerAgent does not accept"):
            MakerCheckerAgent("m", "c", **{name: runs._hitl()})

    def test_the_default_options_of_the_file_are_the_defaults_of_the_package(self):
        options = pf.load_envelope("maker_checker").body.options

        assert options["max_revisions"] == Defaults.MAX_REVISIONS
        assert options["quality_threshold"] == Defaults.QUALITY_THRESHOLD
        assert options["cap"] is False

    def test_the_cap_edge_carries_the_agents_cap_and_nothing_else_moves(self):
        agent = _agent(max_revisions=2)

        fsm = agent._fsm_for_run("t", {"hint": "x", "draft_output": "forged"})

        assert fsm == build_maker_checker_fsm(
            "make it", "check it", 2, max_iterations=agent.config.max_iterations
        )
        assert _cap_disjuncts(fsm) == [{">=": [{"var": "visits.check"}, 2]}]

    def test_the_two_texts_are_read_at_run_time_and_stay_data(self):
        agent = _agent(maker="a {{x}} {{make_instructions}}", checker="b")
        agent.maker_instructions = 'changed {{maker_instructions}} {"$": "options"}'

        fsm = agent._fsm_for_run("t", None)

        make = fsm["states"]["make"]["field_extractions"][0]["extraction_instructions"]
        assert (
            'Maker instructions: changed {{maker_instructions}} {"$": "options"}'
            in make
        )
        assert "{{x}}" not in make and "{{make_instructions}}" not in make

    def test_a_builder_with_no_cap_has_no_cap_disjunct(self):
        no_cap = build_maker_checker_fsm("m", "c")

        assert _cap_disjuncts(no_cap) == []
        assert no_cap != build_maker_checker_fsm("m", "c", 3)
        assert _cap_disjuncts(build_maker_checker_fsm("m", "c", 3)) == [
            {">=": [{"var": "visits.check"}, 3]}
        ]

    def test_each_prompt_is_the_one_of_its_state_and_field(self):
        fsm = _agent(maker="MAKERTEXT", checker="CHECKERTEXT")._fsm_for_run("t", None)
        texts = build_maker_checker_field_instructions("MAKERTEXT", "CHECKERTEXT")

        def field(state: str, name: str) -> str:
            fields = fsm["states"][state]["field_extractions"]
            return next(f for f in fields if f["field_name"] == name)[
                "extraction_instructions"
            ]

        assert field("make", "draft_output").endswith(texts[MakerCheckerStates.MAKE])
        assert field("revise", "draft_output").endswith(
            texts[MakerCheckerStates.REVISE]
        )
        for name in ("checker_feedback", "quality_score", "checker_passed"):
            assert field("check", name).endswith(texts[name])

    def test_the_run_block_judges_the_draft_and_answers_from_it(self):
        assert _agent()._run_kwargs() == {
            "extra_answer_keys": [ContextKeys.DRAFT_OUTPUT],
            "execution_evidence_keys": None,
            "judged": True,
            "success_keys": None,
        }

    def test_each_text_reaches_only_the_prompts_that_name_it(self):
        fsm = _agent(maker="MAKERTEXT", checker="CHECKERTEXT")._fsm_for_run("t", None)

        def prompts(state: str) -> str:
            fields = fsm["states"][state].get("field_extractions", [])
            return " ".join(f["extraction_instructions"] for f in fields)

        assert "MAKERTEXT" in prompts("make") and "MAKERTEXT" in prompts("revise")
        assert "CHECKERTEXT" not in prompts("make")
        assert "CHECKERTEXT" in prompts("check") and "MAKERTEXT" not in prompts("check")

    def test_the_shipped_file_alone_is_not_launchable_without_the_two_texts(self):
        with pytest.raises(InstantiationError):
            pattern_fsm(pf.load_envelope("maker_checker"), tools=None)

    def test_the_cap_variant_without_a_value_gets_the_files_default(self):
        fsm = pattern_fsm(
            pf.load_envelope("maker_checker"),
            tools=None,
            options={"cap": True},
            variables=maker_checker_texts("m", "c"),
        )

        assert _cap_disjuncts(fsm) == [
            {">=": [{"var": "visits.check"}, Defaults.MAX_REVISIONS]}
        ]

    def test_a_bad_cap_option_is_refused_at_instantiation(self):
        for bad in (-1, True, "2", 1.5):
            with pytest.raises(InstantiationError):
                pattern_fsm(
                    pf.load_envelope("maker_checker"),
                    tools=None,
                    options={"cap": True, "max_revisions": bad},
                    variables=maker_checker_texts("m", "c"),
                )

    def test_no_option_selects_the_approval_variant(self):
        envelope = pf.load_envelope("maker_checker")

        assert set(envelope.body.variants) == {"cap"}
        assert "approval" not in envelope.body.options_schema.properties
        with pytest.raises(AgentError, match="approval"):
            PatternAgent(envelope, options={"approval": True})

    def test_the_run_is_a_graph_run_with_no_handler(self):
        envelope = pf.load_envelope("maker_checker")

        assert _agent()._graph is True
        assert envelope.requires.handlers == []
        assert list(envelope.body.fsm["states"]) == [
            "make",
            "check",
            "revise",
            "output",
        ]


class TestTheSeedIsCallLocal:
    def test_the_context_seeds_the_count_and_no_limit_key(self):
        agent = _agent(max_revisions=2, quality_threshold=0.4)

        _, context, _ = agent._run_inputs("a", None)

        assert context[ContextKeys.REVISION_COUNT] == 0
        assert "_max_revisions" not in context and "_quality_threshold" not in context

    def test_a_caller_cannot_forge_the_count_the_verdict_or_the_draft(self):
        agent = _agent(max_revisions=2)

        _, context, _ = agent._run_inputs(
            "a",
            {
                ContextKeys.REVISION_COUNT: 99,
                ContextKeys.CHECKER_PASSED: True,
                ContextKeys.DRAFT_OUTPUT: "forged",
                ContextKeys.PREVIOUS_DRAFT: "forged",
                ContextKeys.FORCED_STOP_REASON: "forged",
                ContextKeys.MAX_ITERATIONS_REACHED: True,
                "unscored_draft": True,
                "hint": "kept",
            },
        )

        assert context[ContextKeys.REVISION_COUNT] == 0
        assert context["hint"] == "kept"
        for key in (
            ContextKeys.CHECKER_PASSED,
            ContextKeys.DRAFT_OUTPUT,
            ContextKeys.PREVIOUS_DRAFT,
            ContextKeys.FORCED_STOP_REASON,
            "unscored_draft",
        ):
            assert key not in context, key
        assert context[ContextKeys.MAX_ITERATIONS_REACHED] is False

    def test_two_runs_share_neither_the_context_nor_the_handler_context(self):
        agent = _agent()
        _, first, ctx_one = agent._run_inputs("a", None)
        first[ContextKeys.REVISION_COUNT] = 7
        _, second, ctx_two = agent._run_inputs("a", None)

        assert second[ContextKeys.REVISION_COUNT] == 0
        assert ctx_one.scope is not ctx_two.scope
        assert pf.load_envelope("maker_checker").body.run.context_seed == {
            ContextKeys.REVISION_COUNT: 0
        }


def _run(answers: dict[str, Any], max_iterations: int = 10, **kw: Any):
    """One real run over a scripted model: ``(result, the field names asked, in order)``."""
    model = WaveModel("search", answers=answers, reply=lambda n: f"reply-{n}")
    agent = _MAKER(
        "make it",
        "check it",
        config=AgentConfig(model="mock-model", max_iterations=max_iterations),
        llm_interface=model,
        **kw,
    )
    result = agent.run("Find the thing")
    return result, [q["field_name"] for kind, q in model.log if "field_name" in q]


def _rejecting(**override: Any) -> dict[str, Any]:
    values = {
        "draft_output": lambda n: f"d-{n}",
        "checker_feedback": lambda n: f"fix-{n}",
        "quality_score": 0.1,
        "checker_passed": False,
        **override,
    }
    # a WaveModel answer is a function of the ask number
    return {
        name: value if callable(value) else (lambda n, v=value: v)
        for name, value in values.items()
    }


@pytest.mark.usefixtures("maker_class")
class TestTheRulesOfTheGraph:
    """The rules the removed handlers held (plan 791517ca step 4), on real runs."""

    def test_the_checks_are_counted_on_entry_so_a_silent_checker_still_counts(self):
        result, _ = _run(
            _rejecting(quality_score=None, checker_passed=None, checker_feedback=None),
            max_revisions=2,
        )

        assert result.final_context[ContextKeys.REVISION_COUNT] == 2
        assert result.final_context[ContextKeys.AGENT_TRACE] == []
        assert result.stop_reason.value == "forced_pass"

    def test_each_judged_check_is_one_trace_entry(self):
        result, _ = _run(_rejecting(), max_revisions=3)

        assert result.final_context[ContextKeys.AGENT_TRACE] == [
            {"type": "check", "revision_count": n, "quality_score": 0.1}
            for n in (1, 2, 3)
        ]
        assert result.final_context[ContextKeys.ITERATION_COUNT] == 6
        assert type(result.final_context[ContextKeys.ITERATION_COUNT]) is int
        assert type(result.trace.total_iterations) is int

    @pytest.mark.parametrize("threshold,passes", [(0.5, True), (0.7, False)])
    def test_a_score_at_the_threshold_passes_without_the_verdict(
        self, threshold, passes
    ):
        result, asked = _run(
            _rejecting(quality_score=0.5), max_revisions=2, quality_threshold=threshold
        )

        assert result.success is passes
        assert asked.count("checker_passed") == (1 if passes else 2)

    def test_a_missing_score_never_passes_a_zero_threshold_alone(self):
        result, _ = _run(
            _rejecting(quality_score=None, checker_passed=None),
            max_revisions=2,
            quality_threshold=0.0,
        )

        assert result.stop_reason.value == "forced_pass"

    def test_a_budget_spent_on_a_check_ships_the_judged_draft(self):
        result, asked = _run(_rejecting(), max_iterations=2, max_revisions=99)

        assert result.answer == "d-1"
        assert asked.count("draft_output") == 1
        assert result.stop_reason.value == "forced_pass"
        assert result.final_context[ContextKeys.MAX_ITERATIONS_REACHED] is True

    def test_a_budget_spent_with_no_draft_asks_for_one_once_more(self):
        result, asked = _run(
            _rejecting(draft_output=lambda n: None if n < 3 else f"d-{n}"),
            max_iterations=2,
            max_revisions=99,
        )

        assert asked.count("draft_output") == 3 and result.answer == "d-3"
        assert result.stop_reason.value == "forced_pass"

    def test_the_second_review_of_a_forced_draft_records_a_late_score_once(self):
        result, _ = _run(
            # the first review asks twice (the retry of the turn) and gets no score
            _rejecting(quality_score=lambda n: None if n <= 2 else 0.2),
            max_iterations=2,
            max_revisions=99,
        )

        assert result.final_context[ContextKeys.AGENT_TRACE] == [
            {"type": "check", "revision_count": 1, "quality_score": 0.0},
            {"type": "check", "revision_count": 2, "quality_score": 0.2},
        ]
        assert "unscored_draft" not in result.final_context

    def test_the_budget_does_not_end_the_loop_one_check_early(self):
        _, asked = _run(_rejecting(), max_iterations=5, max_revisions=99)

        # checks at turns 2 and 4 revise; the third check (turn 6) is past the budget
        assert asked.count("draft_output") == 3

    def test_the_step_ceiling_holds_the_longest_run(self):
        result, _ = _run(_rejecting(), max_iterations=40, max_revisions=999)

        assert pf.load_envelope("maker_checker").body.run.step_budget == 1
        assert result.final_context[ContextKeys.ITERATION_COUNT] == 42
        assert graph_step_ceiling(40, 1)[0] == 56

    def test_the_by_id_run_without_the_cap_edge_still_stops_at_the_cap(self):
        model = WaveModel("search", answers=_rejecting(), reply=lambda n: "r")
        agent = _MAKER(
            "make it",
            "check it",
            config=AgentConfig(model="mock-model"),
            llm_interface=model,
            max_revisions=2,
        )
        target = getattr(agent, "agent", agent)  # the adapter holds the ``Agent``
        target._options = {**target._options, "cap": False}

        result = agent.run("Find the thing")

        assert result.final_context[ContextKeys.REVISION_COUNT] == 3
        assert result.stop_reason.value == "forced_pass"
        assert result.answer == "d-2"


class TestTheMakerCheckerExecutableIsTheFile:
    def _exe(self):
        registry = ExecutableRegistry()
        registry.load_sources()
        return registry.get("maker_checker")

    def test_the_row_keeps_its_id_and_requires_the_two_texts(self):
        executable = self._exe()

        assert executable.template_identity
        assert list(executable.requires.callables) == [
            "maker_instructions",
            "checker_instructions",
        ]
        assert executable.requires.tools == "none"
        assert set(executable.optional_callables) == {"config"}
        assert executable.impl.endswith("MakerCheckerAgent")

    def test_the_file_is_in_the_shipped_order(self):
        assert "maker_checker" in pf.PATTERN_ORDER
