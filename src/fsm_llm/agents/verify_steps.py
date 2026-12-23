"""The step of the verify variant of ``react``: the body of ``verify_answer``.

A ``verify`` call state after ``conclude`` hands the answer to the host's
``verification_fn`` and decides whether the run is done, goes back to ``think`` with
a corrected task, or ends as ``verification_failed``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.run_guards import run_cancelled, scope_of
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
    """True when *envelope* takes a host verifier.

    It declares the option ``max_verify_retries`` and has the ``verify`` variant.
    """
    body = envelope.body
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
    # A raising verifier is a rejection (fail closed), never a pass: a verifier that crashes on a malformed answer would ship that answer as verified.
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
    """The body of ``VERIFY_TOOL``: ``{"task": str, "verdict": {"ok", "retry"}}``.

    ``retry`` is true only for a rejection that has a retry left and no forced stop
    behind it. Never raises: a verifier that raises is a rejection.
    """
    task = str(context.get(ContextKeys.TASK, ""))
    # A run the engine stopped before this step is never verified, retried or rewritten: never move the verifier to after the run, and a `max_iterations` forced stop is still judged.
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
    """``verify_step`` bound to *agent* and its attempt scope.

    Once the run is cancelled it calls nothing and answers ``ok`` false with no retry.
    """
    scope = scope_of(agent)
    step = partial(
        verify_step,
        verifier=agent.config.verification_fn,
        # read when the step runs: the readers are put in the scope once the run's `API` exists
        answer=lambda: scope.reply(),
        outputs=lambda: scope.outputs(),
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
        recalled = scope.recalled_task
        return step(context, base_task=scope.task if recalled is None else recalled)

    return verify
