"""The two steps of the self-consistency pattern: the bodies of its private primitives.

``SAMPLE_FSM`` is the one-state FSM a sample runs; its greeting is the sample. Never
mutate it: hand a copy to ``API``.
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
            "conversation": {
                "purpose": "Produce a direct, complete answer to the task",
                "extraction_instructions": "",
                # the closing line is what `vote_key` reads
                "response_instructions": (
                    "Reply in two parts: first your reasoning in one or two sentences, "
                    "then a last line that is exactly 'Answer: <your answer>', stating "
                    "only the answer. Always include that last line."
                ),
            },
            "transitions": [],
        }
    },
    "handler_only_keys": list(FRAMEWORK_ONLY_KEYS),
}


def sample_temperatures(num_samples: int) -> list[float]:
    """The temperature of each of *num_samples* samples.

    Spread over ``Defaults.SAMPLE_TEMPERATURE_RANGE``; the middle of the range for one
    sample.
    """
    low, high = Defaults.SAMPLE_TEMPERATURE_RANGE
    if num_samples == 1:
        return [(low + high) / 2]
    return [low + (high - low) * i / (num_samples - 1) for i in range(num_samples)]


_ANSWER_LINE = re.compile(
    r"^[ \t*_#>-]*(?:final[ \t]+)?answer[ \t*_]*:(.*)$", re.IGNORECASE | re.MULTILINE
)


def vote_key(sample: str) -> str:
    """The comparable form of a sample: its last ``Answer:`` line value, normalized."""
    lines = [m.strip() for m in _ANSWER_LINE.findall(sample or "") if m.strip()]
    text = lines[-1] if lines else (sample or "")
    return " ".join(text.casefold().split()).strip(" *_.!")


# Vote on the normalized final answer but RETURN a full sample of the winning group: never the bare vote key, and never vote on whole-text equality.
def majority_vote(samples: list[str]) -> str:
    """Default aggregation: the first sample of the most common final answer.

    Blank samples never vote; ties go to the answer seen first.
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
    """One sample: ``{"sample": <the greeting of SAMPLE_FSM, stripped>}``.

    It starts nothing once *deadline* (a ``time.monotonic()`` reading) has passed: that
    is an ``AgentTimeoutError``, kept in *holder* with any other run-ending error.
    """
    try:
        if holder.is_set:
            raise AgentError("the run is ending: no further sample starts")
        if time.monotonic() >= deadline:
            raise AgentTimeoutError(timeout_seconds)
        # The sample's temperature travels on core's Pass-2 request (a context key), never as `temperature=` on API or a private interface; a sample is the greeting alone, never a turn.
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
    """The vote over the samples that came, in sample order.

    ``answer_truncated`` is true when the answer holds a sample the engine cut: the run
    is then judged ``truncated``, never ``ok``. ``AgentError`` when no sample came, or
    *aggregate* raises or returns what is not text.
    """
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
    # A failing function, or one that returns something that is not text, is a failed vote; None is "no answer".
    try:
        aggregated = (aggregate or majority_vote)(samples)
        if aggregated is not None and not isinstance(aggregated, str):
            raise TypeError(f"returned {type(aggregated).__name__}, not str")
    except Exception as error:
        raise AgentError(f"SelfConsistency aggregation_fn failed: {error}") from error
    # a blank answer is none: the document routes on the empty text
    aggregated = aggregated if aggregated and aggregated.strip() else ""
    winner = vote_key(aggregated)
    votes = sum(1 for s in samples if winner and vote_key(s) == winner)
    return {
        ContextKeys.SAMPLES: samples,
        ContextKeys.AGGREGATED_ANSWER: aggregated,
        # the answer is, or holds, a sample the engine cut
        ContextKeys.ANSWER_TRUNCATED: any(text in aggregated for text in cut_samples),
        ContextKeys.CONFIDENCE: votes / len(samples),
        ContextKeys.ITERATION_COUNT: len(samples),
    }
