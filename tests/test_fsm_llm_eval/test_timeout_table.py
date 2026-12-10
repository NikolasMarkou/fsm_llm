"""The harness timeout table against the examples' own agent budgets (plan
0068b055 step 12.21, live finding D5).

An example whose agent runs on the default ``AgentConfig.timeout_seconds``
(300 s) used to share its 300 s harness timeout: the agent's own timeout and the
harness kill fired together, scored 4 (clean exit with an ``Error:`` line) or 1
by chance. The table now gives such an example budget + 60 s.

The scan is static (AST over ``examples/**/run*.py``, read only): every call to
``Agent(...)`` (an ``AgentConfig(...)`` before plan f2de25c6 step 7.1) is one budget, the literal
``timeout_seconds=`` keyword when there is one, else the default of an agent. A call whose ``timeout_seconds``
is not a literal is skipped (counted in ``_scan().skipped``).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

from fsm_llm.agents.constants import Defaults
from fsm_llm.eval.config import EvalConfig
from fsm_llm.eval.constants import (
    CATEGORY_TIMEOUTS,
    EXAMPLE_INPUTS,
    EXAMPLE_SCRIPT_NAMES,
    EXAMPLE_TIMEOUTS,
)
from fsm_llm.eval.examples import get_timeout

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_MARGIN = 60
_DEFAULT_TIMEOUT = EvalConfig().timeout


@dataclass(frozen=True)
class _Budget:
    example: str
    category: str
    seconds: float
    literal: bool  # False: AgentConfig's default, no timeout_seconds in the call


@dataclass(frozen=True)
class _Scan:
    budgets: list[_Budget]
    skipped: list[str]  # "<example>:<line>" of a non-literal timeout_seconds


def _scan() -> _Scan:
    budgets: dict[tuple[str, float, bool], _Budget] = {}
    skipped: list[str] = []
    for script in EXAMPLE_SCRIPT_NAMES:
        for path in sorted(_EXAMPLES.glob(f"*/*/{script}")):
            category, directory = path.parts[-3], path.parts[-2]
            example = f"{category}/{directory}" + (
                "_manual" if script == "run_manual.py" else ""
            )
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                func = node.func
                name = func.id if isinstance(func, ast.Name) else None
                if name not in ("Agent", "AgentConfig"):
                    continue
                value = next(
                    (k.value for k in node.keywords if k.arg == "timeout_seconds"),
                    None,
                )
                if value is None:
                    seconds, literal = Defaults.TIMEOUT_SECONDS, False
                elif isinstance(value, ast.Constant) and isinstance(
                    value.value, (int, float)
                ):
                    seconds, literal = float(value.value), True
                else:
                    skipped.append(f"{example}:{node.lineno}")
                    continue
                budgets[(example, seconds, literal)] = _Budget(
                    example, category, seconds, literal
                )
    return _Scan(list(budgets.values()), skipped)


def _harness(budget: _Budget) -> int:
    return get_timeout(
        budget.example,
        budget.category,
        _DEFAULT_TIMEOUT,
        EXAMPLE_TIMEOUTS,
        CATEGORY_TIMEOUTS,
    )


_SCAN = _scan()
_LITERAL = [b for b in _SCAN.budgets if b.literal]
_DEFAULTED = [b for b in _SCAN.budgets if not b.literal]


class TestScanFindsTheExamples:
    def test_examples_are_there(self):
        assert _EXAMPLES.is_dir()

    def test_scan_sees_literal_and_default_budgets(self):
        assert any(b.example == "agents/react_hitl_combined" for b in _LITERAL)
        assert len(_DEFAULTED) >= 20

    def test_default_budget_is_the_agent_config_default(self):
        assert Defaults.TIMEOUT_SECONDS == 300.0


class TestHarnessOutlastsTheAgentBudget:
    @pytest.mark.parametrize("budget", _LITERAL, ids=lambda b: b.example)
    def test_literal_budget_is_below_the_harness_timeout(self, budget):
        assert _harness(budget) > budget.seconds

    @pytest.mark.parametrize("budget", _DEFAULTED, ids=lambda b: b.example)
    def test_default_budget_never_ties_the_harness_timeout(self, budget):
        """Below the budget the harness is the hang detector and always fires
        first; at or above it the agent's timeout must fire first by a margin."""
        harness = _harness(budget)
        assert harness < budget.seconds or harness >= budget.seconds + _MARGIN

    def test_the_named_example_has_the_margin(self):
        assert EXAMPLE_TIMEOUTS["agents/supply_chain_optimizer"] == 300 + _MARGIN

    def test_no_example_ties_its_budget_exactly(self):
        ties = [b.example for b in _SCAN.budgets if _harness(b) == b.seconds]
        assert ties == []


class TestStoryTimeHasRoomForItsClassifierCalls:
    """Plan fbd481b2 steps 6.1 and 7.1 (review R6 and pass 2 concern 6, D-009):
    ``basic/story_time`` classifies every message, so its scripted run is longer than the
    120 s default allowed.

    Measured before the rework (``EVALUATE.md``): 7 scripted messages in 100.6 s solo (the
    slowest of the runs, 70.9 s the fastest), at 15 model calls (a greeting reply, then one
    extraction and one reply per message), so 6.7 s per call. The reworked story makes, per
    scripted message, one classification, one reply and up to a few field extractions: a
    count of the scripted run (pass 2 of the review, an extractor that always or never
    answers) is 26 to 36 calls for the 10 messages, the greeting reply included. The
    worst case is priced at the old per-call rate and a timeout scores 1, so the harness
    limit must exceed it with a 1.5 margin.
    """

    OLD_SECONDS, OLD_CALLS = 100.6, 15
    # extractions of the five `user_*` fields over the run, upper end of the counted 5 to 15
    WORST_EXTRACTIONS = 15

    def _messages(self) -> int:
        lines = EXAMPLE_INPUTS["basic/story_time"].split("\n")
        return len([line for line in lines if line.strip() and line != "quit"])

    def _worst_calls(self) -> int:
        # one reply per message and one for the greeting, one classification per message
        return (self._messages() + 1) + self._messages() + self.WORST_EXTRACTIONS

    def test_the_example_has_its_own_entry_above_the_default(self):
        assert EXAMPLE_TIMEOUTS["basic/story_time"] > _DEFAULT_TIMEOUT
        assert (
            get_timeout(
                "basic/story_time",
                "basic",
                _DEFAULT_TIMEOUT,
                EXAMPLE_TIMEOUTS,
                CATEGORY_TIMEOUTS,
            )
            == EXAMPLE_TIMEOUTS["basic/story_time"]
        )

    def test_the_limit_exceeds_the_worst_call_count_at_the_old_rate_with_a_margin(self):
        assert self._messages() >= 10  # the script walks the whole story
        assert self._worst_calls() == 36  # the upper end of the counted 26 to 36
        estimate = self._worst_calls() * self.OLD_SECONDS / self.OLD_CALLS
        assert EXAMPLE_TIMEOUTS["basic/story_time"] >= 1.5 * estimate
