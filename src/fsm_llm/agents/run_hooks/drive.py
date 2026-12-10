"""The run-hook seam as free functions, used by ``agents.agent.Agent`` (plan f2de25c6 step 4.1).

The seam itself is documented in ``hooks`` (the positions ``before_run``, ``after_run`` and ``on_iteration``, what a
factory returns and how a failure travels). This module holds the five steps every run driver repeats, so the two
drivers cannot drift (D-011 of plan f2de25c6: ``Agent`` re-targets the seam, it does not copy it).

Interface contract:

- ``hook_calls(hooks, at, context, *, skip=())``: a lazy iterator over the hooks of ``hooks`` bound at position
  ``at`` (and, with *skip*, not named in it: the hooks a driver serves itself), each built from its registered factory when reached. *context* is a
  zero-argument callable that makes the ``HookContext``; it is called once, and only when some hook is bound there.
  ``AgentError`` for a factory result that is not callable.
- ``run_after(calls)``: call each ``after_run`` hook in order; the first ``Retry`` ends the chain and is returned,
  ``None`` when every hook accepted. ``AgentError`` for any other value; an error of a hook propagates.
- ``open_scope(scope, task, attempt, initial_context, timeout_seconds)``: put what the hooks and a private primitive
  read of an attempt into its scope (``RUN_TASK``, ``RUN_ATTEMPT``, ``RUN_SEED`` and ``RUN_DEADLINE``, the instant the
  attempt's wall clock runs out).
- ``hook_write(api, conversation_id, update)``: the one writer of an ``on_iteration`` hook. ``AgentError`` for an
  internal-prefixed key (the approval grant is one) or a secret-looking entry; the names only are shown.
- ``iteration_hook(api, hooks, context, *, skip=())``: ``hook(conversation_id, step)`` that calls every ``on_iteration`` hook
  of *hooks* (each built from a new context, so a hook keeps nothing between steps) with the step number, a reader of
  the conversation data and ``hook_write``; ``None`` when no hook is bound there.
"""

from __future__ import annotations

import time
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    MutableMapping,
)
from functools import partial
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.definitions import AgentError
from fsm_llm.engine.executables.namespaces import HANDLERS

from .seam import (
    RUN_ATTEMPT,
    RUN_DEADLINE,
    RUN_SEED,
    RUN_TASK,
    HookContext,
    Retry,
)

if TYPE_CHECKING:
    from fsm_llm.core.definitions.executable_pattern import HookBinding

__all__ = [
    "ON_ITERATION",
    "hook_calls",
    "hook_write",
    "iteration_hook",
    "open_scope",
    "run_after",
]

BEFORE_RUN, AFTER_RUN, ON_ITERATION = "before_run", "after_run", "on_iteration"


def hook_calls(
    hooks: Iterable[HookBinding],
    at: str,
    context: Callable[[], HookContext],
    *,
    skip: Collection[str] = (),
) -> Iterator[Callable[..., Any]]:
    """The hooks bound at *at*, each built when reached from its registered factory (see the module text)."""
    bound = [hook for hook in hooks if hook.at == at and hook.hook not in skip]
    built = context() if bound else None
    for hook in bound:
        call = HANDLERS.resolve(hook.hook)(built, hook)
        if not callable(call):
            raise AgentError(f"{hook.hook!r} is not a hook")
        yield call


# DECISION plan-2026-11-24T043150-a555dcfe/D-022 (moved here from the deleted pattern class)
# The `after_run` hooks run in a `finally`, in declared order: a worker's budget or timeout error
# left in the run's holder must re-raise even when the loop itself raised (the `finally` the
# orchestrator had). Do NOT run them only on success, do NOT swallow a hook error, do NOT accept a
# non-callable as a hook. A model-origin document never binds a hook (V7). A
# hook may replace the result of a finished run through `hooks.scope[RUN_RESULT]` (D-025 of
# this plan: REWOO's cut-off answer); on a raising loop or a stream the slot is empty. D-032 adds
# the other two positions and the `Retry` verdict on top of this one seam.
def run_after(calls: Iterable[Callable[..., Any]]) -> Retry | None:
    """Call the ``after_run`` hooks in declared order; the first ``Retry`` ends the chain (see the module text)."""
    for call in calls:
        verdict = call()
        if isinstance(verdict, Retry):
            return verdict
        if verdict is not None:
            raise AgentError(f"an after_run hook returned {verdict!r}, not a Retry")
    return None


def open_scope(
    scope: MutableMapping[str, Any],
    task: str,
    attempt: int,
    initial_context: dict[str, Any] | None,
    timeout_seconds: float,
) -> None:
    """Put what the hooks and a private primitive read of an attempt into its *scope* (see the module text)."""
    scope.update(
        {
            RUN_TASK: task,
            RUN_ATTEMPT: attempt,
            RUN_SEED: initial_context,
            RUN_DEADLINE: time.monotonic() + timeout_seconds,
        }
    )


def hook_write(api: Any, conversation_id: str, update: Mapping[str, Any]) -> None:
    """The one writer of an ``on_iteration`` hook: no internal-prefixed key (the grant is one) and
    no secret-looking entry (``is_forbidden_context_entry``, the one rule; the names only are shown)."""
    if internal := sorted(k for k in update if has_internal_prefix(k)):
        raise AgentError(f"a hook may not write the internal keys {internal}")
    if secret := sorted(
        k for k, v in update.items() if is_forbidden_context_entry(k, v)
    ):
        raise AgentError(f"a hook may not write the secret-looking entries {secret}")
    api.update_context(conversation_id, dict(update))


def iteration_hook(
    api: Any,
    hooks: Iterable[HookBinding],
    context: Callable[[], HookContext],
    *,
    skip: Collection[str] = (),
) -> Callable[[str, int], None] | None:
    """``hook(conversation_id, step)`` over the ``on_iteration`` hooks, or ``None`` with none bound."""
    bound = [h for h in hooks if h.at == ON_ITERATION and h.hook not in skip]
    if not bound:
        return None

    def run(conversation_id: str, step: int) -> None:
        for call in hook_calls(bound, ON_ITERATION, context, skip=skip):
            call(
                step,
                partial(api.get_data, conversation_id),
                partial(hook_write, api, conversation_id),
            )

    return run
