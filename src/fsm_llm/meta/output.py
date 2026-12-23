"""
Output formatting and file writing for meta-agent artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fsm_llm.fileio import atomic_write
from fsm_llm.logging import logger
from fsm_llm.meta.constants import META_NOTES

from .definitions import MetaBuilderResult
from .exceptions import OutputError


def format_artifact_json(artifact: dict[str, Any]) -> str:
    """Pretty-print an artifact dict as JSON."""
    return json.dumps(artifact, indent=2, ensure_ascii=False)


def save_artifact(artifact: dict[str, Any], path: str | Path) -> Path:
    """Write an artifact dict to a JSON file; the resolved path that was written.

    It resolves ``path`` and writes there, creating parent directories as needed.
    It does not confine writes to any base directory: a caller taking the path
    from untrusted input must check it. Raises ``OutputError`` when writing fails.
    """
    path = Path(path).resolve()

    # Serialise first (a bad artifact creates nothing); the write is atomic, so a
    # failed one leaves the old artifact whole.
    try:
        data = format_artifact_json(artifact).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, data)
        logger.info(f"Artifact saved to {path}")
        return path
    except (OSError, TypeError, ValueError) as e:
        raise OutputError(
            f"Failed to save artifact: {e}",
            path=str(path),
        ) from e


def strict_failed(result: MetaBuilderResult, *, strict: bool) -> bool:
    """True when ``--strict`` is on and the build carries any warning: the one rule behind the CLI's
    exit code, its save and its report.
    """
    return strict and bool(result.validation_warnings)


def build_report(
    result: MetaBuilderResult,
    *,
    model: str | None,
    saved_to: str | None,
    strict: bool = False,
) -> dict[str, Any]:
    """The ``--json`` object of ``fsm-llm-meta``: one dict, no prose.

    ``runnable`` is always ``is_valid`` (the key is kept for the wire). ``saved_to`` is the
    path or ``None``, ``note`` the ``META_NOTES`` line of a workflow or agent and ``strict``
    is ``{enabled, failed}`` (``failed`` is ``strict_failed``).
    """
    return {
        "artifact_type": result.artifact_type.value,
        "is_valid": result.is_valid,
        "runnable": result.is_valid,
        "validation_errors": result.validation_errors,
        "validation_warnings": result.validation_warnings,
        "artifact": result.artifact,
        "saved_to": saved_to,
        "model": model,
        "repair_rounds_used": result.repair_rounds_used,
        "note": META_NOTES.get(result.artifact_type.value),
        "strict": {"enabled": strict, "failed": strict_failed(result, strict=strict)},
    }


def format_summary(result: MetaBuilderResult) -> str:
    """Format a human-readable summary of a build result."""
    parts: list[str] = []
    parts.append(f"Artifact type: {result.artifact_type.value}")

    name = result.artifact.get("name", "unnamed")
    parts.append(f"Name: {name}")
    parts.append(f"Valid: {'yes' if result.is_valid else 'no'}")
    parts.append(f"Runnable: {'yes' if result.is_valid else 'no'}")
    if note := META_NOTES.get(result.artifact_type.value):
        parts.append(f"Note: a {note}")
    parts.append(f"Conversation turns: {result.conversation_turns}")

    if result.validation_errors:
        parts.append(f"Validation errors ({len(result.validation_errors)}):")
        for e in result.validation_errors:
            parts.append(f"  - {e}")

    return "\n".join(parts)
