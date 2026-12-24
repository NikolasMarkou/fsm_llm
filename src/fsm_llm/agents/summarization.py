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


def _default_summary(entries: list[str]) -> str:
    """Deterministic condensation: join, then structure-aware truncation."""
    joined = " | ".join(entries)
    return smart_truncate(joined, Defaults.MAX_OBSERVATION_LENGTH)


def make_observation_summarizer(
    threshold: int,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build the function that condenses old observations: ``f(context) -> updates``.

    When ``len(observations) > threshold``, all but the most recent
    ``max(1, threshold // 2)`` entries are replaced by one summary entry. Raises
    ``ValueError`` for ``threshold < 1``.
    """
    if threshold < 1:
        raise ValueError("threshold must be >= 1")
    keep = min(max(1, threshold // 2), threshold - 1)

    def summarizer(context: dict[str, Any]) -> dict[str, Any]:
        obs = context.get(ContextKeys.OBSERVATIONS)
        if not isinstance(obs, list) or len(obs) <= threshold:
            return {}
        head = obs[:-keep] if keep else obs
        tail = obs[-keep:] if keep else []
        if not head:
            return {}
        summary = _default_summary(head)
        new_obs = [f"[Summary of {len(head)} earlier steps] {summary}", *tail]
        return {
            ContextKeys.OBSERVATIONS: new_obs,
            ContextKeys.OBSERVATION_COUNT: len(new_obs),
        }

    return summarizer
