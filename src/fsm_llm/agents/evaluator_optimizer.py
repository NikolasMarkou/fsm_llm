"""
EvaluatorOptimizerAgent: Generate-Evaluate-Refine agent implementation.

Uses an external evaluation function (NOT LLM self-evaluation) to
iteratively improve LLM-generated output until it passes or
maximum refinements are reached.

The machine is the graph template ``patterns/evaluator_optimizer.json`` run by the graph mode of
``PatternAgent`` (plan 791517ca step 6): no handler. ``evaluation_fn`` is the one tool the ``evaluate``
call state applies (``pattern_callables``); the ``judge`` state records the verdict, counts the
refinement and decides the forced pass. The rules the removed handlers held are the notes above
``EvaluatorOptimizerAgent``; the document must keep them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.tools import require_int_limit

from .definitions import AgentConfig, EvaluationResult
from .pattern_agent import PatternAgent
from .pattern_callables import checked_extra_keys


# The rules of `patterns/evaluator_optimizer.json` (a JSON file holds no comment, so they live here):
#
# DECISION plan-2026-09-29T103145-06a5ec0a/D-051: a genuine pass is never forced. Do NOT write
# `forced_stop_reason` anywhere but in `judge`, and there only when the verdict failed: a flag set
# on every transition past the budget made a real pass read as forced_pass.
#
# DECISION plan-2026-09-24T091842-c1d5bfbc/D-022: `judge` honours the turn budget itself (two turns
# a round, `2 * visits.evaluate >= max_iterations`) and forces the output it just judged. Do NOT
# move the budget onto an edge of another state: the run never stopped, or shipped an output no
# evaluation saw.
#
# DECISION plan-2026-09-24T045559-3e4eb3e5/D-013: re-draft every round. Entering `refine` moves the
# output to `previous_output` and clears it, and entering `evaluate` restores it when the refinement
# produced none. Do NOT clear the output without the stash (the refine prompt reads it).
#
# DECISION plan-2026-12-07T050529-791517ca/D-011: the evaluator tool is reached by the literal
# target of `evaluate` only. Do NOT add a tool state to this document that a model's value routes,
# do NOT give `evaluate` a whole-context input, and keep `context_scope` on `output`: without it
# the closing prompt shows the call record, which names the tool. See decisions.md D-011.
class EvaluatorOptimizerAgent(PatternAgent):
    """
    Agent that iteratively refines output using external evaluation.

    The evaluation function is NOT LLM self-evaluation -- it must be an
    external callable (e.g., running tests, checking code, validating
    against a schema, etc.).

    The loop is: generate -> evaluate -> refine -> evaluate -> ... -> output.

    Usage::

        def check_code(output: str, context: dict) -> EvaluationResult:
            passed = "def " in output and "return " in output
            return EvaluationResult(
                passed=passed,
                score=1.0 if passed else 0.0,
                feedback="Missing function definition" if not passed else "OK",
            )

        agent = EvaluatorOptimizerAgent(evaluation_fn=check_code)
        result = agent.run("Write a Python function that adds two numbers")
        print(result.answer)
    """

    # No `tools` argument: `create_agent` raises for tools given to this pattern (`accepts_tools`).
    takes_tools: ClassVar[bool] = False

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = frozenset(
        {
            ContextKeys.GENERATED_OUTPUT,
            ContextKeys.EVALUATION_PASSED,
            ContextKeys.EVALUATION_RESULT,
            ContextKeys.EVALUATION_SCORE,
            ContextKeys.EVALUATION_FEEDBACK,
            ContextKeys.REFINEMENT_FEEDBACK,
            ContextKeys.REFINEMENT_COUNT,
            ContextKeys.PREVIOUS_OUTPUT,
        }
    )

    def __init__(
        self,
        evaluation_fn: Callable[[str, dict[str, Any]], EvaluationResult],
        config: AgentConfig | None = None,
        max_refinements: int = Defaults.MAX_REFINEMENTS,
        evaluation_context_keys: Sequence[str] = (),
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize an Evaluator-Optimizer agent.

        :param evaluation_fn: External evaluation callable (output, context) -> EvaluationResult.
            ``context`` is a copy of ``task`` and of the keys named in ``evaluation_context_keys``
            that have a value, nothing else of the run's context
        :param config: Agent configuration (defaults to AgentConfig())
        :param max_refinements: Maximum number of refinement iterations
        :param evaluation_context_keys: Context keys (of ``initial_context``) handed to
            ``evaluation_fn`` beside the task; public, not secret-looking names only
        :param api_kwargs: Additional kwargs passed to fsm_llm.API
        """
        max_refinements = require_int_limit(
            "max_refinements", max_refinements, minimum=0
        )
        # checked here too: the template could not even expand some bad names
        extra_keys = checked_extra_keys(evaluation_context_keys)
        from .pattern_files import load_envelope  # lazy: reads the file

        super().__init__(
            load_envelope("evaluator_optimizer"),
            config=config,
            options={
                "max_refinements": max_refinements,
                "evaluation_context_keys": extra_keys,
            },
            callables={"evaluation_fn": evaluation_fn},
            **api_kwargs,
        )
        self.evaluation_fn = evaluation_fn
        self.max_refinements = max_refinements

    # DECISION plan-2026-11-05T134105-5ed71cf2/D-010: no `_extract_answer`
    # override and no minimum answer length here. The base chain ships the
    # judged artifact when it is non-empty ("Paris", "42", "Yes" are
    # answers); a `len(x) > 5` floor replaced it with the failure sentence
    # under success=True. Do NOT re-add a length test. See decisions.md.
