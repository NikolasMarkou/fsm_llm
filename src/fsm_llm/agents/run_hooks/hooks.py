"""The run hooks of the pattern files: the worker error of ``orchestrator``, the cut-plan answer of
``rewoo`` and, for the react presets, verify-and-retry, periodic reflection, memory recall and
remember.

A hook is a FACTORY registered here, at import, in the ``HANDLERS`` namespace of
``fsm_llm.engine.executables.namespaces`` under ``agents.<name>`` and bound under ``run.hooks`` of a
pattern file; ``agents.agent.Agent`` calls it at its position (``drive``). ``HOOKS`` is the
table, ``RETRY_HOOKS`` the names that can return a ``Retry``, ``NATIVE_HOOKS`` the two that ``Agent`` serves itself and
``register_hooks()`` the (idempotent) registration. Interface
contract (the shape by ``at``):

- ``before_run``: ``factory(ctx, binding) -> Callable[[str], str]``, built once per ``run`` from a
  new context; the call takes the task and returns the task the attempts run on.
- ``after_run``: ``factory(ctx, binding) -> Callable[[], Retry | None]``, built per attempt from the
  attempt's context (``ctx.scope`` holds ``RUN_TASK``, ``RUN_ATTEMPT`` and, when the loop returned,
  ``RUN_RESULT``, which a hook may replace); ``None`` accepts, a ``Retry`` rejects the attempt.
- ``on_iteration``: ``factory(ctx, binding) -> Callable[[int, Callable[[], dict], Callable[[dict],
  None]], None]``, built at every step from a new context (a hook keeps nothing between steps) and
  called before the step, after the agent's own ``_on_loop_iteration``, with the step number, a
  reader of the conversation data and a writer that refuses an internal-prefixed key: a hook has no
  other way to write, so none can write the approval grant.
- Failure: a hook error propagates (the hooks after it do not run). Options are read from
  ``ctx.options``, each with the hook's own default.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from fsm_llm.agents.constants import ContextKeys, ErrorMessages, StopReason
from fsm_llm.agents.run_guards import run_holder, run_stopped
from fsm_llm.core.codes import status_of_stop_reason
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.results import RunResult
from fsm_llm.engine.executables.namespaces import HANDLERS
from fsm_llm.logging import logger

from .memory import augment_task_with_memories, remember_interaction
from .seam import RUN_ATTEMPT, RUN_RESULT, RUN_TASK, HookContext, Retry

if TYPE_CHECKING:
    from fsm_llm.core.definitions.executable_pattern import HookBinding

#: The two hooks ``agents.agent.Agent`` serves natively (``agent_verdict``, ``Agent._held_stop``); every other hook
#: runs through the seam of ``run_hooks.drive`` (``skip=NATIVE_HOOKS``).
RAISE_HOOK = "agents.raise_run_ending_error"
REWOO_CUT_OFF_HOOK = "agents.rewoo_cut_off_answer"
NATIVE_HOOKS = frozenset({RAISE_HOOK, REWOO_CUT_OFF_HOOK})

#: Option defaults of the hooks: the defaults of the constructors the presets replaced.
DEFAULT_MAX_VERIFY_RETRIES = 1
DEFAULT_RECALL_K = 3
DEFAULT_RECALL_MIN_SCORE = 0.25

#: The host objects (``callables=`` of the agent) a hook reads, by hook name. A graph pattern takes no host
#: callable except the ones a hook it binds names here (``pattern_graph.refuse_unsupported``); a hook that is
#: not listed declares none. Interface contract: ``hook_callables(hooks)`` is the union over the bindings
#: (``HookBinding.hook`` names), never raises.
MEMORY_CALLABLE = "memory"
HOOK_CALLABLES: Mapping[str, frozenset[str]] = {
    "agents.memory_recall": frozenset({MEMORY_CALLABLE}),
    "agents.memory_remember": frozenset({MEMORY_CALLABLE}),
}


def hook_callables(hooks: Iterable[HookBinding]) -> frozenset[str]:
    """The host object names the bound *hooks* read (see ``HOOK_CALLABLES``)."""
    return frozenset().union(*(HOOK_CALLABLES.get(h.hook, ()) for h in hooks))


def raise_run_ending_error(
    ctx: HookContext, binding: HookBinding | None = None
) -> Callable[[], None]:
    """``agents.raise_run_ending_error`` (``at: after_run``): re-raise what a worker left in the holder."""
    # DECISION plan-2026-09-29T103145-06a5ec0a/D-042: re-raise a worker's
    # AgentTimeoutError/BudgetExhaustedError HERE, after the run. Do NOT
    # re-raise inside the delegation (the tool seam swallows it)
    # and do NOT keep the holder on self (shared across runs, D-014).
    return run_holder(ctx.scope).raise_if_set


def plan_cut_off_answer(outputs: Mapping[str, Any]) -> str | None:
    """The answer of a ``rewoo`` run whose plan was cut off at ``max_tokens``, else ``None``.

    Contract (callers: the ``agents.rewoo_cut_off_answer`` hook and ``agents.agent.Agent``):
    *outputs* is the public context of the finished run (a ``RunResult.outputs`` or a
    ``RunResult.outputs``). Never raises.
    """
    if outputs.get(ContextKeys.PLAN_CUT_OFF) is True:
        return ErrorMessages.REWOO_PLAN_CUT_OFF
    return None


def rewoo_cut_off_answer(
    ctx: HookContext, binding: HookBinding | None = None
) -> Callable[[], None]:
    """``agents.rewoo_cut_off_answer`` (``at: after_run``): a plan cut off at ``max_tokens`` ships its cause."""

    # DECISION plan-2026-11-06T093029-0068b055/D-025: a plan cut off at
    # max_tokens ships the cause as the answer, not the `solve` state's
    # filler about evidence that does not exist. The `solve` call has
    # already been made by then (a second terminal state for the rare cut
    # is not worth a second plan path). Do NOT run the cut plan's
    # prefix and do NOT retry at a higher cap here.
    def rewrite() -> None:
        result = ctx.scope.get(RUN_RESULT)
        if result is not None and (
            answer := plan_cut_off_answer(result_view(result)[1])
        ):
            # a `RunResult` holds no structured output (`Agent.parsed` reads the answer, which is now the cause)
            update: dict[str, Any] = {"answer": answer}
            if not isinstance(result, RunResult):
                update["structured_output"] = None
            ctx.scope[RUN_RESULT] = result.model_copy(update=update)

    return rewrite


_REFLECTION_NOTE = (
    "[Reflection] Pause and assess: are recent actions making progress toward "
    "the task? If you are repeating a failed action or looping, try a different "
    "tool or conclude with your best answer."
)


def result_view(result: Any) -> tuple[str, Mapping[str, Any]]:
    """``(answer, public context)`` of the result of a run: a ``RunResult`` (``outputs``) or the
    ``RunResult`` of ``agents.agent.Agent`` (``outputs``). Never raises."""
    if isinstance(result, RunResult):
        return result.answer or "", result.outputs
    return result.answer, result.final_context


def _verdict(fn: Callable[..., Any], result: Any) -> tuple[bool, str]:
    """``(ok, feedback)`` of the caller's verifier over a result."""
    # DECISION plan-2026-09-29T103145-06a5ec0a/D-011: a raising verifier
    # is a rejection (fail closed). Do NOT treat it as a pass: a verifier
    # that crashes on a malformed answer would ship exactly that answer as
    # verified.
    try:
        verdict = fn(*result_view(result))
    except Exception as e:
        logger.warning(f"verification_fn raised, treating as rejection: {e}")
        return False, f"the verifier raised an error: {e}"
    if isinstance(verdict, dict):
        ok = bool(verdict.get("ok", verdict.get("passed", False)))
        return ok, str(verdict.get("feedback", ""))
    return bool(verdict), ""


def verify_retry(
    ctx: HookContext, binding: HookBinding | None = None
) -> Callable[[], Retry | None]:
    """``agents.verify_retry`` (``at: after_run``): check the answer with ``config.verification_fn``.

    A rejected attempt is retried with the verifier's feedback folded into the task, up to the
    option ``max_verify_retries`` extra attempts; the last answer still rejected ships with
    ``stop_reason="verification_failed"``. With no verifier it accepts.
    """
    fn = getattr(ctx.config, "verification_fn", None)
    limit = ctx.options.get("max_verify_retries", DEFAULT_MAX_VERIFY_RETRIES)

    def check() -> Retry | None:
        result = ctx.scope.get(RUN_RESULT)
        if fn is None or result is None:
            return None
        # DECISION plan-2026-12-09T152531-f2de25c6/D-051
        # A run the engine STOPPED (a cancel, a spent clock or ledger, a provider failure) has no answer: it is
        # returned as it is, never shown to the verifier, never retried (a retry starts with a full new clock
        # and step ceiling) and never rewritten to `verification_failed`. Do NOT drop this test when the hook
        # reads the result, and do NOT read a `max_iterations` forced stop as a stop (`run_stopped`: it ships
        # an answer and the verifier judges it).
        if run_stopped(result):
            return None
        ok, feedback = _verdict(fn, result)
        if ok:
            return None
        attempt = ctx.scope[RUN_ATTEMPT]
        logger.info(
            f"Verification rejected attempt {attempt + 1}/{limit + 1}: {feedback}"
        )
        if attempt < limit:
            return Retry(
                f"[A previous answer was rejected by verification: {feedback}\n"
                "Produce a corrected answer that addresses this.]"
            )
        # REACT-04: the last answer still ships, but it is not verified.
        # ``model_copy`` does not validate, so the derived pair is set here.
        status, reason = status_of_stop_reason(StopReason.VERIFICATION_FAILED)
        update: dict[str, Any] = {"status": status, "reason": reason}
        if isinstance(result, RunResult):
            # the run result of ``Agent``: the stop reason is a key of its ``detail``
            stop = StopReason.VERIFICATION_FAILED.value
            update["detail"] = {**result.detail, "stop_reason": stop}
        else:
            update["stop_reason"] = StopReason.VERIFICATION_FAILED
        ctx.scope[RUN_RESULT] = result.model_copy(update=update)
        return None

    return check


def periodic_reflection(
    ctx: HookContext, binding: HookBinding | None = None
) -> Callable[
    [int, Callable[[], dict[str, Any]], Callable[[dict[str, Any]], None]], None
]:
    """``agents.periodic_reflection`` (``at: on_iteration``): every ``config.reflect_every_n``
    steps a note goes to ``agent_feedback`` for the next think turn (none when it is unset)."""
    n = getattr(ctx.config, "reflect_every_n", None)

    def reflect(
        iteration: int,
        read: Callable[[], dict[str, Any]],
        write: Callable[[dict[str, Any]], None],
    ) -> None:
        if not (n and iteration > 0 and iteration % n == 0):
            return
        # DECISION plan-2026-09-29T103145-06a5ec0a/D-046: the note goes to
        # `agent_feedback`. Do NOT append it to `observations`: the executor
        # sets `observation_count` from that list, and the conclude edge's
        # evidence guard (c1d5bfbc D-008) must count real tool results only.
        # Any pending executor feedback is kept ahead of the note. A note that is still pending is NOT
        # written again (plan 791517ca, step 3): a graph think turn takes several core steps and the
        # feedback is consumed only when the turn selects, so a second firing in between would repeat it.
        try:
            pending = read().get(ContextKeys.AGENT_FEEDBACK)
            note = _REFLECTION_NOTE
            if isinstance(pending, str) and pending.strip():
                if _REFLECTION_NOTE in pending:
                    return
                note = f"{pending}\n{_REFLECTION_NOTE}"
            write({ContextKeys.AGENT_FEEDBACK: note})
        except Exception as e:  # pragma: no cover - defensive
            logger.debug(f"Reflection injection skipped: {e}")

    return reflect


def _memory(ctx: HookContext, name: str) -> Any:
    memory = ctx.callables.get(MEMORY_CALLABLE)
    if memory is None:
        raise AgentError(
            f"{name} needs the host object {MEMORY_CALLABLE!r} and the run has none"
        )
    return memory


def memory_recall(
    ctx: HookContext, binding: HookBinding | None = None
) -> Callable[[str], str]:
    """``agents.memory_recall`` (``at: before_run``): prepend the memories relevant to the task
    (options ``recall_k``, ``recall_min_score``; the task is unchanged when nothing is found)."""
    memory = _memory(ctx, "agents.memory_recall")
    k = ctx.options.get("recall_k", DEFAULT_RECALL_K)
    floor = ctx.options.get("recall_min_score", DEFAULT_RECALL_MIN_SCORE)
    return lambda task: augment_task_with_memories(task, memory, k, min_score=floor)


def memory_remember(
    ctx: HookContext, binding: HookBinding | None = None
) -> Callable[[], None]:
    """``agents.memory_remember`` (``at: after_run``): persist the interaction (options
    ``auto_remember``, ``remember_only_on_success``); a run that raised (no result) or that the engine
    stopped with no answer (a budget, a cancel, an outage) persists the raw task, so a stated fact survives a stop."""
    memory = _memory(ctx, "agents.memory_remember")
    options: Mapping[str, Any] = ctx.options

    def remember() -> None:
        if not options.get("auto_remember", True):
            return
        task, result = ctx.scope[RUN_TASK], ctx.scope.get(RUN_RESULT)
        # DECISION plan-2026-12-09T152531-f2de25c6/D-051 (memory half): a run the engine stopped and that has no
        # answer is stored like a run that raised: the raw task, so a stated fact survives a stop. Do NOT drop
        # a stop with no answer here (`remember_interaction` skips an empty answer, so nothing would be kept).
        if result is None or (run_stopped(result) and not result.answer):
            if task and task.strip():
                try:
                    memory.add(task)
                except Exception as e:  # pragma: no cover - defensive
                    logger.warning(f"Auto-remember (on failure) failed: {e}")
        elif result.success or not options.get("remember_only_on_success", False):
            remember_interaction(memory, task, result.answer)

    return remember


#: ``(registered name, factory)`` of every hook, each function once (a ``NameRegistry``
#: refuses one function under two names).
HOOKS: tuple[tuple[str, Callable[..., Callable[..., Any]]], ...] = (
    (RAISE_HOOK, raise_run_ending_error),
    (REWOO_CUT_OFF_HOOK, rewoo_cut_off_answer),
    ("agents.verify_retry", verify_retry),
    ("agents.periodic_reflection", periodic_reflection),
    ("agents.memory_recall", memory_recall),
    ("agents.memory_remember", memory_remember),
)

#: The hooks that can return a ``Retry`` (D-035 of plan a555dcfe): a retry needs the finished result of
#: a run, which a stream does not have, so a file that binds one of them streams through ``run`` (the
#: answer once). A hook that builds a ``Retry`` joins this set (a test scans ``run_hooks/`` for the call).
RETRY_HOOKS: frozenset[str] = frozenset({"agents.verify_retry"})


def register_hooks() -> None:
    """Register the hooks in ``HANDLERS`` (idempotent: a name is replaced by its own function)."""
    for name, factory in HOOKS:
        HANDLERS.register(name, factory, override=True)


register_hooks()
