"""Observation summarization for long agent loops.

With ``Agent(auto_summarize_after=...)`` the oldest observations are condensed into
one summary entry instead of being pruned. The default summary is deterministic
truncation with no model call.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.tools import smart_truncate

SummarizeFn = Callable[[list[str]], str]


def _default_summary(entries: list[str]) -> str:
    """Deterministic condensation: join, then structure-aware truncation."""
    joined = " | ".join(entries)
    return smart_truncate(joined, Defaults.MAX_OBSERVATION_LENGTH)


def make_observation_summarizer(
    threshold: int,
    keep_last: int | None = None,
    summarize_fn: SummarizeFn | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build the function that condenses old observations: ``f(context) -> updates``.

    When ``len(observations) > threshold``, all but the most recent *keep_last* entries
    (default ``max(1, threshold // 2)``) are replaced by one summary entry made by
    *summarize_fn* (default: deterministic truncation). Raises ``ValueError`` for
    ``threshold < 1``, ``keep_last < 0`` or ``keep_last >= threshold``.
    """
    if threshold < 1:
        raise ValueError("threshold must be >= 1")
    if keep_last is not None and keep_last < 0:
        raise ValueError("keep_last must be >= 0")  # a negative slice inverts head/tail
    if keep_last is not None and keep_last >= threshold:
        raise ValueError("keep_last must be < threshold")
    keep = (
        keep_last
        if keep_last is not None
        else min(max(1, threshold // 2), threshold - 1)
    )
    summarize = summarize_fn or _default_summary

    def summarizer(context: dict[str, Any]) -> dict[str, Any]:
        obs = context.get(ContextKeys.OBSERVATIONS)
        if not isinstance(obs, list) or len(obs) <= threshold:
            return {}
        head = obs[:-keep] if keep else obs
        tail = obs[-keep:] if keep else []
        if not head:
            return {}
        summary = summarize(head)
        new_obs = [f"[Summary of {len(head)} earlier steps] {summary}", *tail]
        return {
            ContextKeys.OBSERVATIONS: new_obs,
            ContextKeys.OBSERVATION_COUNT: len(new_obs),
        }

    return summarizer
