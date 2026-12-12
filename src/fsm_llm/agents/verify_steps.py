"""The step of the verify variant of ``react``: the body of the private primitive ``verify_answer`` (``pattern_primitives``).

A file that declares the option ``max_verify_retries`` and has the ``verify`` variant (``is_verify_file``: the preset
``verified_react`` and a preset over it) gets a ``verify`` call state after ``conclude``: it applies ``verify_answer``,
which hands the answer to the host's ``verification_fn`` and decides, from the verdict and the number of the visit, whether
the run is done, goes back to ``think`` with a corrected task, or ends as ``verification_failed``.

Interface contract:

- ``is_verify_file(envelope) -> bool``: whether the file takes a verifier. Pure, never raises.
- ``rejection_note(feedback) -> str``: the text appended to the task of a retry.
- ``verify_step(context, *, verifier, base_task, answer, outputs, max_retries) -> {"task": str, "verdict": {"ok", "retry"}}``:
  the body of ``VERIFY_TOOL``. *context* holds ``task``, ``forced_stop_reason``, ``max_iterations_reached`` and ``attempt`` (the
  number of the visit of the ``verify`` state, from 1); *verifier* is ``config.verification_fn`` (``None`` accepts);
  *answer* and *outputs* are zero argument readers of the last reply and of the public context of the run. ``ok`` is the
  verdict; ``retry`` is ``True`` only for a rejection that has a retry left and no forced stop behind it (a spent iteration
  budget cannot be spent again); ``task`` is *base_task* (the caller's own, else the task of *context*) followed by the
  rejection note on a retry, and the task of *context* as it was otherwise. It never raises: a verifier that raises is a
  rejection.
- ``bind_verify(agent)``: that body bound to the agent of one run (its ``verification_fn``, ``max_verify_retries`` and attempt
  scope; the base task of a retry is the recalled one when ``memory_recall`` ran). Once the run is cancelled it calls
  nothing and answers ``ok`` false with no retry. ``AgentError`` for a bad ``max_verify_retries``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.run_guards import (
    RUN_OUTPUTS,
    RUN_RECALLED,
    RUN_REPLY,
    RUN_TASK,
    run_cancelled,
)
from fsm_llm.logging import logger
from fsm_llm.tools import require_int_limit

if TYPE_CHECKING:
    from fsm_llm.core.definitions.executable import ExecutableEnvelope

__all__ = [
    "DEFAULT_MAX_VERIFY_RETRIES",
    "MEMORY_VERIFY_VARIANT",
    "VERIFICATION_KEY",
    "VERIFY_RESULT_KEY",
    "VERIFY_TOOL",
    "VERIFY_VARIANT",
    "bind_verify",
    "is_verify_file",
    "rejection_note",
    "verify_step",
]

#: The private primitive the ``verify`` call state applies, the variant of ``react`` that adds the state, and the option
#: that marks a file as taking a verifier.
VERIFY_TOOL = "verify_answer"
VERIFY_VARIANT = "verify"
#: The variant a file that takes a store and a verifier gets beside ``memory`` and ``verify``: conclude, verify,
#: remember, so a rejected answer is not stored.
MEMORY_VERIFY_VARIANT = "memory_verify"
_VERIFY_OPTION = "max_verify_retries"
#: The record of the ``verify`` state and the verdict it returns to the context (both run internals, never outputs).
VERIFY_RESULT_KEY = ContextKeys.VERIFY_RESULT
VERIFICATION_KEY = ContextKeys.VERIFICATION
#: Option default of the preset ``verified_react``: the extra attempts after the first.
DEFAULT_MAX_VERIFY_RETRIES = 1


def is_verify_file(envelope: ExecutableEnvelope) -> bool:
    """Whether *envelope* takes a host verifier (see the module text)."""
    body = envelope.graph
    return (
        VERIFY_VARIANT in body.variants
        and _VERIFY_OPTION in body.options_schema.properties
    )


def rejection_note(feedback: str) -> str:
    """The note a retry's task ends with."""
    return (
        f"[A previous answer was rejected by verification: {feedback}\n"
        "Produce a corrected answer that addresses this.]"
    )


def _verdict(
    verifier: Callable[..., Any], answer: str, outputs: Mapping[str, Any]
) -> tuple[bool, str]:
    """``(ok, feedback)`` of the caller's verifier over an answer."""
    # DECISION plan-2026-09-29T103145-06a5ec0a/D-011: a raising verifier
    # is a rejection (fail closed). Do NOT treat it as a pass: a verifier
    # that crashes on a malformed answer would ship exactly that answer as
    # verified.
    try:
        verdict = verifier(answer, outputs)
    except Exception as e:
        logger.warning(f"verification_fn raised, treating as rejection: {e}")
        return False, f"the verifier raised an error: {e}"
    if isinstance(verdict, dict):
        ok = bool(verdict.get("ok", verdict.get("passed", False)))
        return ok, str(verdict.get("feedback", ""))
    return bool(verdict), ""


def verify_step(
    context: Mapping[str, Any],
    *,
    verifier: Callable[..., Any] | None,
    base_task: str | None,
    answer: Callable[[], str],
    outputs: Callable[[], dict[str, Any]],
    max_retries: int,
) -> dict[str, Any]:
    """The body of ``VERIFY_TOOL``: judge the answer of the run (see the module text)."""
    task = str(context.get(ContextKeys.TASK, ""))
    # DECISION plan-2026-12-09T152531-f2de25c6/D-051
    # A run the engine STOPPED before this step (a cancel, a spent clock or ledger, a provider failure) never
    # reaches it, and it is never retried (a retry would start with a clock and a step ceiling the stop already
    # spent) nor rewritten to `verification_failed`. A cancel on the turn that enters the step is read by
    # `bind_verify` (D-191); a clock or step budget that runs out ON that turn is not, so the verifier can still be
    # called for a run that ends `aborted/budget_spent`. Do NOT move the verifier to after the run
    # (`Agent.finish`), where a stop looks like an answer, and do NOT read a `max_iterations` forced stop as a
    # stop: it ships an answer and the verifier judges it.
    if verifier is None:
        return {"task": task, "verdict": {"ok": True, "retry": False}}
    try:
        text, public = answer(), outputs()
    except Exception as e:
        logger.warning(f"the answer could not be read for verification: {e}")
        text, public = "", {}
    ok, feedback = _verdict(verifier, text, public)
    attempt = context.get("attempt")
    attempt = attempt if isinstance(attempt, int) else 1
    forced = bool(context.get(ContextKeys.FORCED_STOP_REASON)) or (
        context.get(ContextKeys.MAX_ITERATIONS_REACHED) is True
    )
    retry = not ok and not forced and attempt <= max_retries
    if not ok:
        logger.info(
            f"Verification rejected attempt {attempt}/{max_retries + 1}: {feedback}"
        )
    if retry:
        base = base_task if base_task is not None else task
        task = f"{base}\n\n{rejection_note(feedback)}"
    return {"task": task, "verdict": {"ok": ok, "retry": retry}}


def bind_verify(agent: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``verify_step`` bound to *agent* (see the module text)."""
    scope = {} if agent._scope is None else agent._scope
    step = partial(
        verify_step,
        verifier=agent.config.verification_fn,
        # read when the step runs: the readers are put in the scope once the run's `API` exists
        answer=lambda: scope.get(RUN_REPLY, str)(),
        outputs=lambda: scope.get(RUN_OUTPUTS, dict)(),
        max_retries=require_int_limit(
            "max_verify_retries",
            agent._options.get("max_verify_retries", DEFAULT_MAX_VERIFY_RETRIES),
            minimum=0,
        ),
    )

    def verify(context: dict[str, Any]) -> dict[str, Any]:
        if run_cancelled(agent):  # no verdict; the run ends `cancelled` before any edge
            task = str(context.get(ContextKeys.TASK, ""))
            return {"task": task, "verdict": {"ok": False, "retry": False}}
        # a retry keeps the recalled block of a memory file
        return step(context, base_task=scope.get(RUN_RECALLED, scope.get(RUN_TASK)))

    return verify
