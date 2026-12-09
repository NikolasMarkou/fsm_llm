"""
SelfConsistencyAgent -- Parallel scaling via multiple generations + majority vote.

Generates multiple independent answers to the same task at varying
temperatures, then aggregates them via majority vote (or a custom
aggregation function).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, ClassVar

from fsm_llm import API
from fsm_llm.agents.constants import ContextKeys, Defaults, LogMessages, StopReason
from fsm_llm.agents.fsm_definitions.self_consistency import build_self_consistency_fsm
from fsm_llm.constants import CONTEXT_KEY_RESPONSE_TEMPERATURE
from fsm_llm.core.definitions import AgentError
from fsm_llm.engine.kinds.call_inputs import InputSide, filter_caller_inputs
from fsm_llm.logging import logger
from fsm_llm.tools import require_int_limit

from .base import (
    BaseAgent,
    pattern_run_output_keys,
    run_owned_keys,
)
from .definitions import AgentConfig, AgentResult, AgentTrace
from .exceptions import AgentTimeoutError

_ANSWER_LINE = re.compile(
    r"^[ \t*_#>-]*(?:final[ \t]+)?answer[ \t*_]*:(.*)$", re.IGNORECASE | re.MULTILINE
)


def _vote_key(sample: str) -> str:
    """The comparable form of a sample: its last ``Answer:`` line value (the
    whole text when it has none), casefolded, whitespace-collapsed, with
    surrounding markdown emphasis and trailing sentence punctuation dropped.
    Never raises; a blank sample gives ``""``."""
    lines = [m.strip() for m in _ANSWER_LINE.findall(sample or "") if m.strip()]
    text = lines[-1] if lines else (sample or "")
    return " ".join(text.casefold().split()).strip(" *_.!")


# DECISION plan-2026-09-29T103145-06a5ec0a/D-037
# Vote on the normalized final answer, but RETURN a full sample (the first of
# the winning group). Do NOT return the bare vote key: callers and the
# examples show the answer as prose, and a one-word key ("canberra") loses
# the case and the reasoning. Do NOT vote on whole-text equality (PAT-05):
# samples that agree in different prose then never agree.
def _majority_vote(samples: list[str]) -> str:
    """Default aggregation: the first sample of the most common final answer.

    Contract: samples are compared by :func:`_vote_key`; blank samples never
    vote; ties go to the answer seen first. Returns that group's first sample
    stripped, or ``""`` when no sample has text. Never raises.
    """
    groups: dict[str, list[str]] = {}
    for sample in samples:
        key = _vote_key(sample)
        if key:
            groups.setdefault(key, []).append(sample.strip())
    if not groups:
        return ""
    return max(groups.values(), key=len)[0]


class SelfConsistencyAgent(BaseAgent):
    """
    Self-consistency agent using parallel sampling and majority vote.

    Runs the same prompt N times at different temperatures, then
    selects the final answer via majority vote or a user-supplied
    aggregation function.

    Usage::

        from fsm_llm.agents import SelfConsistencyAgent

        agent = SelfConsistencyAgent(num_samples=5)
        result = agent.run("What is the capital of France?")
        print(result.answer)

        # Custom aggregation
        agent = SelfConsistencyAgent(
            num_samples=7,
            aggregation_fn=lambda samples: max(samples, key=len),
        )
    """

    takes_context: ClassVar[bool] = False  # no between-step seam

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = frozenset(
        {
            ContextKeys.SAMPLES,
            ContextKeys.AGGREGATED_ANSWER,
        }
    )

    def __init__(
        self,
        config: AgentConfig | None = None,
        num_samples: int = Defaults.NUM_SAMPLES,
        aggregation_fn: Callable[[list[str]], str] | None = None,
        max_workers: int = 1,
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize a self-consistency agent.

        :param config: Agent configuration (defaults to AgentConfig())
        :param num_samples: Number of independent generations (must be >= 1)
        :param aggregation_fn: Custom aggregation function (default: majority vote)
        :param max_workers: Concurrency for sampling. ``1`` (default) keeps the
            original serial behavior exactly. ``>1`` runs samples in a thread
            pool; results are still assembled in sample order so the aggregation
            is deterministic and identical to serial.
        :param api_kwargs: Additional kwargs passed to fsm_llm.API
        """
        num_samples = require_int_limit("num_samples", num_samples, minimum=1)
        max_workers = require_int_limit("max_workers", max_workers, minimum=1)

        super().__init__(config, **api_kwargs)
        self.num_samples = num_samples
        self.aggregation_fn = aggregation_fn or _majority_vote
        self.max_workers = max_workers

        logger.info(
            f"SelfConsistencyAgent initialized with {self.num_samples} samples, "
            f"model={self.config.model}, max_workers={self.max_workers}"
        )

    def run(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
    ) -> AgentResult:
        """
        Run the agent on a task.

        :param task: The task/question for the agent to solve
        :param initial_context: Optional initial context data
        :return: AgentResult with aggregated answer
        """
        import time

        start_time = time.monotonic()
        # Samples build their own context (no `_init_context`), so drop the
        # run-owned keys once here: a forged `final_answer` would otherwise
        # become every sample's answer (D-002 of plan 06a5ec0a).
        initial_context = filter_caller_inputs(
            initial_context,
            side=InputSide.IN_PROCESS,
            source="SelfConsistencyAgent initial_context",
            owned=run_owned_keys(pattern_run_output_keys(self)),
        )

        # Build simple single-state FSM
        fsm_def = build_self_consistency_fsm()

        # Compute temperatures spread across the sample range
        temp_low, temp_high = Defaults.SAMPLE_TEMPERATURE_RANGE
        if self.num_samples == 1:
            temperatures = [(temp_low + temp_high) / 2]
        else:
            temperatures = [
                temp_low + (temp_high - temp_low) * i / (self.num_samples - 1)
                for i in range(self.num_samples)
            ]

        log = logger.bind(package="fsm_llm.agents", agent_type="self_consistency")

        # Collect samples (serial by default; parallel when max_workers > 1).
        if self.max_workers > 1 and self.num_samples > 1:
            samples = self._collect_parallel(
                fsm_def, task, temperatures, initial_context, start_time
            )
        else:
            samples = self._collect_serial(
                fsm_def, task, temperatures, initial_context, start_time
            )

        if not samples:
            raise AgentError(
                "All samples failed",
                details={"task": task, "num_samples": self.num_samples},
            )

        # Aggregate. A failing function, or one that returns something that is
        # not text, ends the run as an AgentError like every other pattern's
        # failure; None is "no answer" (the no_result branch below).
        try:
            aggregated = self.aggregation_fn(samples)
            if aggregated is not None and not isinstance(aggregated, str):
                raise TypeError(f"returned {type(aggregated).__name__}, not str")
        except Exception as e:
            raise AgentError(
                f"SelfConsistency aggregation_fn failed: {e}", details={"task": task}
            ) from e
        aggregated = aggregated or ""

        log.info(LogMessages.AGENT_COMPLETE.format(iterations=len(samples)))

        trace = AgentTrace(
            tool_calls=[],
            total_iterations=len(samples),
        )

        structured = self._try_parse_structured_output(aggregated)

        # No sample text, or an empty aggregate, is no result (D-011).
        answered = any(s.strip() for s in samples) and bool(aggregated.strip())
        # Share of samples whose final answer matches the aggregate's.
        winner = _vote_key(aggregated)
        votes = sum(1 for s in samples if winner and _vote_key(s) == winner)
        return AgentResult(
            answer=aggregated,
            stop_reason=StopReason.ANSWERED if answered else StopReason.NO_RESULT,
            trace=trace,
            final_context={
                ContextKeys.SAMPLES: samples,
                ContextKeys.AGGREGATED_ANSWER: aggregated,
                ContextKeys.CONFIDENCE: votes / len(samples),
                ContextKeys.TASK: task,
            },
            structured_output=structured,
        )

    def _collect_serial(
        self,
        fsm_def: dict[str, Any],
        task: str,
        temperatures: list[float],
        initial_context: dict[str, Any] | None,
        start_time: float,
    ) -> list[str]:
        """Original serial sampling loop (max_workers == 1)."""
        samples: list[str] = []

        for sample_idx in range(self.num_samples):
            # Wall clock only: sampling is independent of FSM steps.
            self._check_budgets(start_time)

            temp = temperatures[sample_idx]
            logger.debug(
                f"Generating sample {sample_idx + 1}/{self.num_samples} at temperature={temp:.2f}"
            )

            try:
                samples.append(
                    self._generate_single(fsm_def, task, temp, initial_context)
                )
            except Exception as e:
                # Per-sample exception handling is intentional: unlike other
                # agents, SelfConsistency benefits from partial results.
                # If 3 of 5 samples succeed, the majority vote is still valid.
                logger.opt(exception=True).warning(
                    "Sample {} failed: {}", sample_idx + 1, e
                )
                continue

        return samples

    def _collect_parallel(
        self,
        fsm_def: dict[str, Any],
        task: str,
        temperatures: list[float],
        initial_context: dict[str, Any] | None,
        start_time: float,
    ) -> list[str]:
        """Concurrent sampling (max_workers > 1).

        Results are placed by sample index and then read back in order, so the
        aggregation input is identical to the serial path regardless of which
        sample finishes first. Per-sample failures are dropped (partial results
        are valid), matching the serial behavior.
        """
        import contextvars
        from concurrent.futures import ThreadPoolExecutor, as_completed

        def sample(idx: int) -> str:
            # The wall clock is read by the worker right before its sample, as
            # the serial loop does: a sample that has not started when the
            # budget is spent is never generated (AgentTimeoutError).
            self._check_budgets(start_time)
            return self._generate_single(
                fsm_def, task, temperatures[idx], initial_context
            )

        results: list[str | None] = [None] * self.num_samples
        workers = min(self.max_workers, self.num_samples)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            # A plain pool starts its threads with an empty context, so the
            # caller's ContextVars (the event log scope) would be lost: run
            # each sample in a FRESH copy, one Context cannot be entered by two
            # threads (plan 3f4530d3 D-006, as parallel_react does).
            future_to_idx = {
                pool.submit(contextvars.copy_context().run, sample, i): i
                for i in range(self.num_samples)
            }
            for fut in as_completed(future_to_idx):
                idx = future_to_idx[fut]
                try:
                    results[idx] = fut.result()
                except AgentTimeoutError:
                    # Same outcome as the serial loop: the run times out.
                    for pending in future_to_idx:
                        pending.cancel()
                    raise
                except Exception as e:
                    logger.opt(exception=True).warning(
                        "Sample {} failed: {}", idx + 1, e
                    )
                    results[idx] = None

        # sample-index order → deterministic aggregation
        return [r for r in results if r is not None]

    def _register_handlers(self, api: API) -> None:
        """No handlers needed for self-consistency (single-state FSM)."""

    def _generate_single(
        self,
        fsm_def: dict[str, Any],
        task: str,
        temperature: float,
        initial_context: dict[str, Any] | None,
    ) -> str:
        """
        Run a single generation and return the sample text.

        :param fsm_def: The FSM definition dict
        :param task: The task string
        :param temperature: Temperature for this sample
        :param initial_context: Optional initial context
        :return: The reply, stripped (``""`` if blank). The terminal
            ``generate`` state never extracts, so its greeting reply is the
            sample; its ``Answer:`` line is what the vote compares.
        """
        # DECISION plan-2026-10-01T093600-944e2692/D-038: the sample's
        # temperature travels on core's Pass-2 request (context key
        # CONTEXT_KEY_RESPONSE_TEMPERATURE), not on the interface, so it
        # applies through an injected `llm_interface` too. Do NOT pass
        # `temperature=` to API (refused beside an injected interface, and
        # silently dropped before that refusal), and do NOT build a private
        # interface per sample. See decisions.md D-038.
        api = self._create_api(fsm_def)

        context: dict[str, Any] = dict(initial_context) if initial_context else {}
        context[ContextKeys.TASK] = task
        context[CONTEXT_KEY_RESPONSE_TEMPERATURE] = temperature

        # The FSM is one terminal state that speaks: the greeting is the sample.
        conv_id, sample = api.start_conversation(context)
        api.end_conversation(conv_id)
        return (sample or "").strip()
