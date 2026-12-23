"""Records and digests that the kind executors write and the turn pipeline also reads: the
provenance digests, the classification record and its soft-failure tuple, the agent-managed
test and the JSON-native copy of a context snapshot.

A helper both the executors and ``engine/turn/`` need lives here, in the lower package; a
helper only the turn uses lives in ``engine/turn/records.py``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from fsm_llm.constants import (
    CONTEXT_KEY_AGENT_TRACE,
    MAX_CONTEXT_FILTER_DEPTH,
    METADATA_KEY_CLASSIFICATION_RESULTS,
    PROVENANCE_METADATA_KEY,
    is_forbidden_context_entry,
)
from fsm_llm.context.filtering import filter_context_tree
from fsm_llm.core.definitions import (
    ClassificationError,
    ClassificationResult,
    FSMInstance,
)

# The one exception tuple both classifier call sites soft-fail on: never widen a site to `except Exception` and never inline a second copy.
# Only the classifier's own error family is soft: ValueError, TypeError, KeyError, RuntimeError or OSError here would turn a bug into a silent stay.
_CLASSIFICATION_SOFT_FAIL_EXCEPTIONS: tuple[type[Exception], ...] = (
    ClassificationError,
)


def _value_digest(value: Any) -> str:
    """Short stable digest of a context value, for provenance comparison.

    Args:
        value: any context value (JSON-native, or anything ``str()``-able).

    Returns:
        First 16 hex chars of the sha256 of the value's sorted-key JSON; a
        ``repr`` fallback covers keys that cannot be sorted. Never raises for
        ordinary values.
    """
    try:
        payload = json.dumps(value, sort_keys=True, default=str)
    except (TypeError, ValueError):
        payload = repr(value)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _record_provenance(instance: FSMInstance, committed: dict[str, Any]) -> None:
    """Record that the pipeline itself extracted ``committed`` (digests only)."""
    prov = instance.context.metadata.setdefault(PROVENANCE_METADATA_KEY, {})
    for key, value in committed.items():
        prov[key] = _value_digest(value)


# Full classification records live in `context.metadata` (an internal data key is dropped before commit), written copy-on-write because callers hold shallow copies.
def _record_classification_result(
    instance: FSMInstance, field_name: str, record: dict[str, Any]
) -> None:
    """Store ``record`` as the latest result of classification field
    ``field_name`` under ``metadata[METADATA_KEY_CLASSIFICATION_RESULTS]``."""
    metadata = instance.context.metadata
    results = dict(metadata.get(METADATA_KEY_CLASSIFICATION_RESULTS) or {})
    results[field_name] = record
    metadata[METADATA_KEY_CLASSIFICATION_RESULTS] = results


def _is_agent_managed(data: dict[str, Any]) -> bool:
    """True when ``data`` is the context of an agent-managed FSM (it carries the
    ``agent_trace`` key); the pipeline then skips the extra extraction calls."""
    return CONTEXT_KEY_AGENT_TRACE in data


def _classification_record(
    result: ClassificationResult, confidence_threshold: float
) -> dict[str, Any]:
    """The inspectable record of one classification: ``intent``, ``confidence``,
    ``reasoning``, ``entities``, plus ``low_confidence: True`` when the
    confidence is below ``confidence_threshold`` (the same ``<`` rule at every
    site). Returns a new dict the caller may extend."""
    record: dict[str, Any] = {
        "intent": result.intent,
        "confidence": result.confidence,
        "reasoning": result.reasoning,
        "entities": dict(result.entities),
    }
    if result.confidence < confidence_threshold:
        record["low_confidence"] = True
    return record


def _drop_forbidden_entry(key: Any, value: Any, _full_key: str) -> str | None:
    """``filter_context_tree`` predicate: drop a secret-shaped entry."""
    if isinstance(key, str) and is_forbidden_context_entry(key, value):
        return "forbidden security pattern"
    return None


def _json_native_values(data: dict[str, Any], keys: list[str]) -> dict[str, Any]:
    """Independent JSON-native copies of ``data[k]`` for each present ``k``;
    a value that does not survive ``json.dumps`` is left out (never
    stringified, so no object repr lands in metadata). Secret-shaped entries
    are then dropped at every depth (``is_forbidden_context_entry``)."""
    out: dict[str, Any] = {}
    for key in keys:
        if key in data:
            try:
                out[key] = json.loads(json.dumps(data[key], allow_nan=False))
            except (TypeError, ValueError, RecursionError):
                continue
    # Filter the stored JSON copy with the never-truncating data walker, at every depth and after the round trip (a cycle is omitted, not cut).
    return filter_context_tree(out, MAX_CONTEXT_FILTER_DEPTH, _drop_forbidden_entry)
