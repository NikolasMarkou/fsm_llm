"""The reflection note is a form of ``react``: the ``reflect`` variant puts a ``set`` on ``think``.

``reflect_every_n`` selects the variant of ``react.json`` (so ``react`` and every preset of it, ``verified_react``
included). The ``set`` of ``think`` writes the fixed note to ``agent_feedback`` when ``visits.think`` is above 0 and a
multiple of the setting, keeps the pending feedback ahead of the note, never writes the note twice and otherwise
leaves ``agent_feedback`` as it was. No hook is bound: the period counts think visits, not engine steps.

The request hashes below were taken from the tree before the hook was removed (the hook wrote the same note at the
same place of the same request, only on other turns), so a turn that carries the note in both is byte equal.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

import pytest

from fsm_llm.agents import Agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.engine.executables.namespaces import HANDLERS
from tests import pattern_runs as runs
from tests.agent_reads import fsm_for_run

NOTE = (
    "[Reflection] Pause and assess: are recent actions making progress toward "
    "the task? If you are repeating a failed action or looping, try a different "
    "tool or conclude with your best answer."
)


def _think_set(**settings: Any) -> dict[str, Any]:
    """The ``set`` of the ``think`` state of the graph a ``react`` run with *settings* instantiates."""
    agent = Agent(
        "react", runs._tools(), llm_interface=runs.ScriptedModel(), **settings
    )
    return fsm_for_run(agent, runs._TASK)["states"]["think"]["set"]


def _decide(expr: Any, visits: int, pending: Any = None) -> Any:
    """What *expr* (the ``agent_feedback`` entry of that ``set``) writes at think visit *visits*."""
    return evaluate_logic(
        expr, {"visits": {"think": visits}, "agent_feedback": pending}
    )


def _rows(n: int) -> list[tuple[int, Any, Any]]:
    """``(visits, pending, written)``: the table every form of the rule must match."""
    fire = {v for v in range(1, 13) if v % n == 0}
    out: list[tuple[int, Any, Any]] = []
    for v in range(0, 13):
        if v in fire:
            out += [
                (v, None, NOTE),
                (v, "the tool failed", f"the tool failed\n{NOTE}"),
                (v, NOTE, NOTE),
                (v, f"the tool failed\n{NOTE}", f"the tool failed\n{NOTE}"),
            ]
        else:
            out += [(v, None, None), (v, "the tool failed", "the tool failed")]
    return out


class TestTheRule:
    @pytest.mark.parametrize("n", [1, 2, 3, 5])
    def test_the_note_is_written_at_each_multiple_of_the_period_after_the_first_visit(
        self, n: int
    ) -> None:
        expr = _think_set(reflect_every_n=n)["agent_feedback"]

        for visits, pending, written in _rows(n):
            assert _decide(expr, visits, pending) == written, (n, visits, pending)

    def test_the_second_third_and_nth_visits(self) -> None:
        # the revisit rows: visits 1 (second arrival), 2 (third) and the multiple n itself
        expr = _think_set(reflect_every_n=3)["agent_feedback"]

        assert [_decide(expr, v) for v in (0, 1, 2, 3, 4, 5, 6)] == [
            None,
            None,
            None,
            NOTE,
            None,
            None,
            NOTE,
        ]

    @pytest.mark.parametrize(
        "mutate",
        ["at_least", "no_first_visit_guard", "overwrite_pending", "write_twice"],
    )
    def test_the_table_kills_each_mutant_of_the_rule(self, mutate: str) -> None:
        expr = copy.deepcopy(_think_set(reflect_every_n=2)["agent_feedback"])
        gate = expr["if"][0]
        visits = {"var": "visits.think"}
        if mutate == "at_least":  # `>= n` instead of `% n == 0`
            gate["and"][1] = {">=": [visits, 2]}
        elif mutate == "no_first_visit_guard":
            expr["if"][0] = gate["and"][1]
        elif mutate == "overwrite_pending":
            expr["if"][1] = NOTE
        else:  # the note is appended even when it is already pending
            expr["if"][1] = {
                "if": [
                    {"var": "agent_feedback"},
                    {"cat": [{"var": "agent_feedback"}, "\n", NOTE]},
                    NOTE,
                ]
            }

        assert any(
            _decide(expr, visits_, pending) != written
            for visits_, pending, written in _rows(2)
        )

    def test_no_reflect_setting_leaves_the_instance_without_the_entry(self) -> None:
        assert set(_think_set()) == {"iteration_count", "max_iterations_reached"}
        assert "agent_feedback" in _think_set(reflect_every_n=2)


def _turn_requests(model: runs.ScriptedModel) -> list[str]:
    """The request text of the ``tool_name`` extraction of each think turn, in order."""
    return [
        json.dumps(request, sort_keys=True)
        for _call, request in model.log
        if request.get("field_name") == "tool_name"
    ]


class TestInARun:
    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_the_note_reaches_exactly_the_think_turns_that_are_multiples(
        self, n: int
    ) -> None:
        model = runs.ScriptedModel(terminate_at=None, pass_at=None)
        Agent(
            "verified_react",
            runs._tools(),
            llm_interface=model,
            max_iterations=5,
            reflect_every_n=n,
        ).run(runs._TASK)

        turns = _turn_requests(model)

        assert len(turns) == 5
        assert [NOTE in t for t in turns] == [i > 0 and i % n == 0 for i in range(5)]

    def test_no_setting_sends_no_note(self) -> None:
        model = runs.ScriptedModel(terminate_at=None, pass_at=None)
        Agent(
            "verified_react", runs._tools(), llm_interface=model, max_iterations=5
        ).run(runs._TASK)

        assert not any(NOTE in t for t in _turn_requests(model))

    def test_every_react_agent_honours_the_setting(self) -> None:
        model = runs.ScriptedModel(terminate_at=None, pass_at=None)
        Agent(
            "react",
            runs._tools(),
            llm_interface=model,
            max_iterations=3,
            reflect_every_n=1,
        ).run(runs._TASK)

        assert [NOTE in t for t in _turn_requests(model)] == [False, True, True]

    def test_a_file_without_the_variant_ignores_the_setting(self) -> None:
        model = runs.ScriptedModel(terminate_at=None, pass_at=None)
        agent = Agent(
            "reflexion",
            runs._tools(),
            llm_interface=model,
            max_iterations=3,
            reflect_every_n=1,
        )
        agent.run(runs._TASK)

        assert "reflect" not in pf.load_envelope("reflexion").body.variants
        assert not any(NOTE in json.dumps(r) for _c, r in model.log)

    def test_pending_feedback_stays_ahead_of_the_note_and_the_note_is_written_once(
        self,
    ) -> None:
        # a tool the registry lacks: the run's `warn` state leaves feedback pending when think is entered again
        model = runs.ScriptedModel("nope", terminate_at=None, pass_at=None)
        Agent(
            "react",
            runs._tools(),
            llm_interface=model,
            max_iterations=3,
            reflect_every_n=1,
        ).run(runs._TASK)

        # the first request of the second think turn
        feedback = model.log[3][1]["context"]["agent_feedback"]

        assert feedback.startswith("Unknown tool 'nope'.")
        assert feedback.endswith(NOTE)
        assert feedback.count(NOTE) == 1

    def test_the_hook_is_gone(self) -> None:
        assert "agents.periodic_reflection" not in HANDLERS
        body = pf.load_envelope("verified_react").body
        assert [h.hook for h in body.run.hooks] == ["agents.verify_retry"]


#: sha256 of the normalised request (``runs.normalise``) the hook wrote the note into, taken from the tree
#: before it was removed: the same turn of the same scripted run carries the note in both
_PARENT_SHAS = {
    ("3", 9): "4dcf13f846e7375238da8b06afb35c212292bd86e5decfbecacc99485df61506",
    ("3", 10): "f4826219690053e88ad29ae8aea103a034eb5da8d50d482b362fa45d588484be",
    ("3", 11): "8799ca13a427f5150d5c8a0610dae885a10c93815406e168df32199b31a9479a",
    ("1", 3): "bf9c8f549538138106cbf9109782f30f3fb0464473678f1c48d43735bbd963b6",
    ("2", 6): "64f4319c36af615443d71fbf779caf63cf3c32210cd060eca76d5a6ebd78e651",
}


class TestTheRequestEqualsWhatTheHookWrote:
    @pytest.mark.parametrize("n,index", sorted(_PARENT_SHAS))
    def test_a_turn_that_carries_the_note_in_both_is_byte_equal(
        self, n: str, index: int
    ) -> None:
        model = runs.ScriptedModel(terminate_at=None, pass_at=None)
        Agent(
            "verified_react",
            runs._tools(),
            llm_interface=model,
            max_iterations=5,
            reflect_every_n=int(n),
        ).run(runs._TASK)

        text = runs.normalise(json.dumps(model.log[index][1], sort_keys=True))

        assert NOTE in text
        assert hashlib.sha256(text.encode()).hexdigest() == _PARENT_SHAS[(n, index)]
