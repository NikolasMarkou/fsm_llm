"""
Output formatting and file writing for meta-agent artifacts.
"""

from __future__ import annotations

import json
import os
import tempfile
from contextlib import suppress
from pathlib import Path
from typing import Any

from fsm_llm.agents.constants import META_NOTES
from fsm_llm.logging import logger

from .definitions import MetaBuilderResult
from .exceptions import OutputError


def format_artifact_json(artifact: dict[str, Any]) -> str:
    """Pretty-print an artifact dict as JSON.

    :param artifact: The artifact dict
    :return: Formatted JSON string
    """
    return json.dumps(artifact, indent=2, ensure_ascii=False)


def save_artifact(artifact: dict[str, Any], path: str | Path) -> Path:
    """Write an artifact dict to a JSON file.

    The function trusts its caller, like any file-write API: it resolves
    ``path`` (so ``..`` segments are collapsed) and writes there, creating
    parent directories as needed. It does not confine writes to any base
    directory; a caller taking the path from untrusted input must check it.

    :param artifact: The artifact dict
    :param path: Output file path
    :return: Resolved path that was written
    :raises OutputError: If writing fails
    """
    path = Path(path).resolve()

    # Serialise first (a bad artifact creates nothing), then write a temp file
    # beside the target and rename it over: a failed write leaves the old
    # artifact whole. The finally-with-unlink is a no-op after the rename.
    tmp: str | None = None
    try:
        data = format_artifact_json(artifact).encode("utf-8")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
        logger.info(f"Artifact saved to {path}")
        return path
    except (OSError, TypeError, ValueError) as e:
        raise OutputError(
            f"Failed to save artifact: {e}",
            path=str(path),
        ) from e
    finally:
        if tmp is not None:
            with suppress(OSError):
                os.unlink(tmp)


def is_runnable(result: MetaBuilderResult) -> bool:
    """True for a valid build of any type: an FSM loads, a workflow or agent passed the executable
    check (it loads and runs; it is not proven to give a good answer, see ``META_NOTES``)."""
    return result.is_valid


def strict_failed(result: MetaBuilderResult, *, strict: bool) -> bool:
    """True when ``--strict`` is on and the build carries any warning (the one rule of the CLI's
    exit code, its save and its report; D-064 of plan 276ef57a)."""
    return strict and bool(result.validation_warnings)


def build_report(
    result: MetaBuilderResult,
    *,
    model: str | None,
    saved_to: str | None,
    strict: bool = False,
) -> dict[str, Any]:
    """The ``--json`` object of ``fsm-llm-meta``: one dict, no prose.

    Keys: ``artifact_type``, ``is_valid``, ``runnable`` (``is_runnable``),
    ``validation_errors``, ``validation_warnings``, ``artifact``, ``saved_to`` (the path or
    ``None``), ``model`` (the model the run used, ``None`` when unknown),
    ``repair_rounds_used``, ``note`` (``META_NOTES`` for a workflow or agent, else
    ``None``) and ``strict`` (``{enabled, failed}``: ``failed`` is ``strict_failed``).
    """
    return {
        "artifact_type": result.artifact_type.value,
        "is_valid": result.is_valid,
        "runnable": is_runnable(result),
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
    """Format a human-readable summary of a build result.

    :param result: The MetaBuilderResult
    :return: Formatted summary string
    """
    parts: list[str] = []
    parts.append(f"Artifact type: {result.artifact_type.value}")

    name = result.artifact.get("name", "unnamed")
    parts.append(f"Name: {name}")
    parts.append(f"Valid: {'yes' if result.is_valid else 'no'}")
    parts.append(f"Runnable: {'yes' if is_runnable(result) else 'no'}")
    if note := META_NOTES.get(result.artifact_type.value):
        parts.append(f"Note: a {note}")
    parts.append(f"Conversation turns: {result.conversation_turns}")

    if result.validation_errors:
        parts.append(f"Validation errors ({len(result.validation_errors)}):")
        for e in result.validation_errors:
            parts.append(f"  - {e}")

    return "\n".join(parts)
