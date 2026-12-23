"""Embedding vector helpers of the LLM layer: ``EmbedTextsFn`` and ``cosine_similarity``.

Pure Python, no dependency, no model call. ``EmbedTextsFn`` is ``texts -> vectors``, one
vector per text, in order (``LiteLLMEmbedder.embed`` has this shape); a callable of this type
raises whatever its backend raises, and the caller owns the degrade path.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from fsm_llm.logging import logger

EmbedTextsFn = Callable[[Sequence[str]], list[list[float]]]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """The cosine of two equal-length vectors; ``0.0`` when either has zero norm.

    Vectors of different length (e.g. made by different embedding models) are
    not comparable: they score ``0.0`` and log a WARNING, never truncated to the
    shorter length.
    """
    if len(a) != len(b):
        logger.warning(
            f"Embedding dimension mismatch ({len(a)} vs {len(b)}); "
            "scoring 0.0. Were the vectors made by different embedding models?"
        )
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)
