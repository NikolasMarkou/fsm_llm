"""The ``synthesis_result`` dict as a core ``RunResult``.

A ``synthesize`` state ends with ``{status, procedure_id, version, reason}`` in its
result key. That dict is the wire contract (edges read it) and is never replaced;
``synthesis_run_result`` only reads it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.results import Identity, RunResult

__all__ = ["synthesis_run_result"]


def synthesis_run_result(result: Mapping[str, Any]) -> RunResult:
    """The ``RunResult`` of one ``synthesis_result`` dict.

    ``identity.instance_identity`` is the ``procedure_id`` (the library digest),
    ``identity.template_identity`` ``None`` and ``detail`` ``{"version": ...}``.
    ``TypeError`` for a non-mapping, ``ValueError`` for a missing or unknown status
    or an unknown reason (never a guess).
    """
    if not isinstance(result, Mapping):
        raise TypeError(f"a synthesis result is a mapping, got {type(result).__name__}")
    reason = result.get("reason")
    return RunResult(
        status=Status.from_string(result.get("status")),  # type: ignore[arg-type]
        reason=None if reason is None else Reason.from_string(reason),
        detail={"version": result.get("version")},
        identity=Identity(instance_identity=result.get("procedure_id")),
    )
