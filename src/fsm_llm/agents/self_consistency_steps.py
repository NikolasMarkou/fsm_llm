"""The two steps of the self-consistency pattern: the bodies of its private primitives (``pattern_primitives``).

Interface contract:

- ``SAMPLE_FSM``: the one-state FSM a sample runs. ``generate`` is a terminal initial state that speaks and
  extracts nothing, so the greeting of the conversation is the sample; its reply ends with the ``Answer:``
  line the vote compares. Never mutate it, hand a copy to ``API``.
- ``take_sample(context, create_api, seed, deadline, timeout_seconds, holder) -> {"sample": str}``: one
  greeting of ``SAMPLE_FSM`` at ``context["temperature"]`` on ``context["task"]`` (the temperature
  travels on core's reply request, ``CONTEXT_KEY_RESPONSE_TEMPERATURE``), over the caller's *seed*. It
  starts nothing once the run's clock *deadline* (a ``time.monotonic()`` reading) has passed: that is an
  ``AgentTimeoutError``, kept in *holder* with any other run-ending error, and no later sample starts. The
  sample is the reply stripped (``""`` when blank). Raises whatever the conversation raises.
- ``tally(context, aggregate) -> {samples, aggregated_answer, confidence, iteration_count, answer_truncated}``: the vote over
  the ``ok`` entries of ``context["sample_entries"]`` (the join record of the fan-out), in sample order.
  *aggregate* maps the list of samples to the answer (``majority_vote`` by default); ``None`` is no answer
  (``""``). ``confidence`` is the share of samples whose final answer matches the answer's.
  ``answer_truncated`` is true when the answer holds a sample the engine cut at its share of the cap of a
  merged return (its entry says ``truncated``): the run is then judged ``truncated``, never ``ok``.
  ``AgentError`` when no sample came ("All samples failed") or *aggregate* raises or returns what is not
  text.
- ``sample_temperatures(num_samples) -> list[float]``: the temperature of each of *num_samples* samples, spread
  over ``Defaults.SAMPLE_TEMPERATURE_RANGE`` (the middle of the range for one sample).
- ``vote_key(sample) -> str``, ``majority_vote(samples) -> str``: the comparable form of a sample and the
  default aggregation (see each).
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from typing import Any

from fsm_llm.agents.constants import (
    FRAMEWORK_ONLY_KEYS,
    ContextKeys,
    Defaults,
    SelfConsistencyStates,
)
from fsm_llm.agents.exceptions import AgentTimeoutError
from fsm_llm.agents.prompts import build_generate_response_instructions
from fsm_llm.agents.run_guards import RunEndingErrorHolder
from fsm_llm.constants import CONTEXT_KEY_RESPONSE_TEMPERATURE
from fsm_llm.core.definitions import AgentError

__all__ = [
    "SAMPLE_FSM",
    "majority_vote",
    "sample_temperatures",
    "take_sample",
    "tally",
    "vote_key",
]

SAMPLE_FSM: dict[str, Any] = {
    "name": "self_consistency_sample",
    "description": "Self-consistency single sample",
    "initial_state": SelfConsistencyStates.GENERATE,
    "persona": "You are a precise AI assistant. Answer the given task directly and concisely.",
    "states": {
        SelfConsistencyStates.GENERATE: {
            "id": SelfConsistencyStates.GENERATE,
            "description": "Generate an answer to the task",
            "purpose": "Produce a direct, complete answer to the task",
            "extraction_instructions": "",
            "response_instructions": build_generate_response_instructions(),
            "transitions": [],
        }
    },
    "handler_only_keys": list(FRAMEWORK_ONLY_KEYS),
}


def sample_temperatures(num_samples: int) -> list[float]:
    """The temperature of each of *num_samples* samples, spread over ``Defaults.SAMPLE_TEMPERATURE_RANGE``
    (the middle of the range for one sample)."""
    low, high = Defaults.SAMPLE_TEMPERATURE_RANGE
    if num_samples == 1:
        return [(low + high) / 2]
    return [low + (high - low) * i / (num_samples - 1) for i in range(num_samples)]


_ANSWER_LINE = re.compile(
    r"^[ \t*_#>-]*(?:final[ \t]+)?answer[ \t*_]*:(.*)$", re.IGNORECASE | re.MULTILINE
)


def vote_key(sample: str) -> str:
    """The comparable form of a sample: its last ``Answer:`` line value (the whole text when it has
    none), casefolded, whitespace-collapsed, with surrounding markdown emphasis and trailing sentence
    punctuation dropped. Never raises; a blank sample gives ``""``."""
    lines = [m.strip() for m in _ANSWER_LINE.findall(sample or "") if m.strip()]
    text = lines[-1] if lines else (sample or "")
    return " ".join(text.casefold().split()).strip(" *_.!")


# DECISION plan-2026-09-29T103145-06a5ec0a/D-037
# Vote on the normalized final answer, but RETURN a full sample (the first of
# the winning group). Do NOT return the bare vote key: callers and the
# examples show the answer as prose, and a one-word key ("canberra") loses
# the case and the reasoning. Do NOT vote on whole-text equality (PAT-05):
# samples that agree in different prose then never agree.
def majority_vote(samples: list[str]) -> str:
    """Default aggregation: the first sample of the most common final answer.

    Contract: samples are compared by :func:`vote_key`; blank samples never vote; ties go to the answer
    seen first. Returns that group's first sample stripped, or ``""`` when no sample has text. Never
    raises.
    """
    groups: dict[str, list[str]] = {}
    for sample in samples:
        key = vote_key(sample)
        if key:
            groups.setdefault(key, []).append(sample.strip())
    if not groups:
        return ""
    return max(groups.values(), key=len)[0]


def take_sample(
    context: dict[str, Any],
    create_api: Callable[[dict[str, Any]], Any],
    seed: dict[str, Any],
    deadline: float,
    timeout_seconds: float,
    holder: RunEndingErrorHolder,
) -> dict[str, Any]:
    """One sample at ``context["temperature"]``; see the module text."""
    try:
        if holder.is_set:
            raise AgentError("the run is ending: no further sample starts")
        if time.monotonic() >= deadline:
            raise AgentTimeoutError(timeout_seconds)
        # DECISION plan-2026-10-01T093600-944e2692/D-038: the sample's temperature travels on core's
        # Pass-2 request (context key CONTEXT_KEY_RESPONSE_TEMPERATURE), not on the interface, so it
        # applies through an injected `llm_interface` too. Do NOT pass `temperature=` to API (refused
        # beside an injected interface, and silently dropped before that refusal) and do NOT build a
        # private interface per sample. Do NOT run a turn here: a sample is the greeting alone (a tool
        # that ran a turn would hold the outer conversation for it). See decisions.md D-038.
        api = create_api(SAMPLE_FSM)
        conversation_id, reply = api.start_conversation(
            {
                **seed,
                ContextKeys.TASK: context[ContextKeys.TASK],
                CONTEXT_KEY_RESPONSE_TEMPERATURE: context["temperature"],
            }
        )
        api.end_conversation(conversation_id)
    except Exception as error:
        # a budget, timeout or cancel ends the whole run: `Agent._held_stop` reads it after the run (a tool
        # never raises into the engine); any other error is a failed sample, dropped from the vote
        holder.capture(error)
        raise
    return {"sample": (reply or "").strip()}


def tally(
    context: dict[str, Any], aggregate: Callable[[list[str]], str] | None
) -> dict[str, Any]:
    """The vote over the samples that came; see the module text."""
    entries = context.get(ContextKeys.SAMPLE_ENTRIES)
    arrived = [
        (value["sample"], entry.get("truncated") is True)
        for entry in (entries if isinstance(entries, list) else [])
        if isinstance(entry, dict)
        and entry.get("status") == "ok"
        and isinstance(value := entry.get("value"), dict)
        and isinstance(value.get("sample"), str)
    ]
    samples = [text for text, _ in arrived]
    cut_samples = [text.strip() for text, cut in arrived if cut and text.strip()]
    if not samples:
        raise AgentError(
            "All samples failed", details={"num_samples": len(entries or [])}
        )
    # A failing function, or one that returns something that is not text, ends the run as an
    # AgentError like every other pattern's failure; None is "no answer".
    try:
        aggregated = (aggregate or majority_vote)(samples)
        if aggregated is not None and not isinstance(aggregated, str):
            raise TypeError(f"returned {type(aggregated).__name__}, not str")
    except Exception as error:
        raise AgentError(f"SelfConsistency aggregation_fn failed: {error}") from error
    aggregated = aggregated or ""
    winner = vote_key(aggregated)
    votes = sum(1 for s in samples if winner and vote_key(s) == winner)
    return {
        ContextKeys.SAMPLES: samples,
        ContextKeys.AGGREGATED_ANSWER: aggregated,
        # the answer is, or holds, a sample the engine cut (D-053 of plan e2f26d0e)
        ContextKeys.ANSWER_TRUNCATED: any(text in aggregated for text in cut_samples),
        ContextKeys.CONFIDENCE: votes / len(samples),
        ContextKeys.ITERATION_COUNT: len(samples),
    }
