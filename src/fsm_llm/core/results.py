"""The result envelope of a run: ``RunResult`` and ``Identity``.

``RunResult`` is what a run of anything reports; a runner with a result type of its
own projects it onto this one. ``success`` is derived from ``status`` and is never
stored, passed or dumped. ``RunResult.identity`` is always an ``Identity``, never
``None``; either digest of it may be ``None``. Both models are frozen and refuse an
unknown keyword. Imported by name; ``import fsm_llm`` does not load this module.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .codes import Reason, Status

__all__ = ["Identity", "RunResult", "as_run_result"]


class Identity(BaseModel):
    """The two digests of one run: of the template that was loaded, of the instance that ran.

    ``template_identity`` is the digest of the canonical executable envelope,
    ``instance_identity`` the ``definition_digest`` of the instantiated FSM body.
    ``None`` means not known or not static for this run, never an empty string.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    template_identity: str | None = Field(
        None, description="Digest of the template (canonical envelope), if known"
    )
    instance_identity: str | None = Field(
        None, description="Digest of the instantiated body, if static"
    )


class RunResult(BaseModel):
    """The one envelope of what a run reports (contract C13).

    Fields: ``status`` and ``reason`` (``fsm_llm.core.codes``; a reason only
    where a status needs one), ``outputs`` (the declared keys only), ``answer``,
    ``detail`` (kind-specific, never branched on by library code), ``identity``
    and ``handle`` (a conversation or instance id to resume or inspect).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Status = Field(..., description="How the run ended")
    reason: Reason | None = Field(None, description="Why, when the status needs one")
    outputs: dict[str, Any] = Field(
        default_factory=dict, description="The declared output keys"
    )
    answer: str | None = Field(None, description="The answer text, if any")
    detail: dict[str, Any] = Field(
        default_factory=dict, description="Kind-specific facts about the run"
    )
    identity: Identity = Field(
        default_factory=Identity, description="Template and instance digests"
    )
    handle: str | None = Field(None, description="Id to resume or inspect the run")

    @property
    def success(self) -> bool:
        """True exactly when the run ended ``ok``."""
        return self.status is Status.OK


def as_run_result(value: object) -> RunResult | None:
    """*value* as the core envelope, or ``None`` when it is no result a runner reports.

    A ``RunResult`` is returned as it is. An object with a callable
    ``run_result()`` (the projection of a runner's own result type) gives that
    call's value when it is a ``RunResult``. Anything else, including a ``str`` and
    an object that merely has an ``answer``, is ``None``. An error of
    ``run_result()`` itself propagates.
    """
    if isinstance(value, RunResult):
        return value
    project = getattr(value, "run_result", None)
    if callable(project):
        projected = project()
        if isinstance(projected, RunResult):
            return projected
    return None
