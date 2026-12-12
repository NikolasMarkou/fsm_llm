"""The two steps of the memory preset and the helpers they call: the bodies of its private primitives (``pattern_primitives``).

The preset ``auto_memory`` extends ``react`` and selects the ``memory`` variant of that file (``is_memory_file``): a
``recall`` call state before the first think turn and a ``remember`` call state after ``conclude``, each applying one
private primitive of this module. ``MemoryBackend`` is the structural type of a store; ``fsm_llm.agents`` re-exports
``augment_task_with_memories`` and ``remember_interaction``.

Interface contract:

- ``is_memory_file(envelope) -> bool``: whether the file takes a host ``memory`` store (it declares the ``recall_k``
  option and has the ``memory`` variant). Pure, never raises.
- ``augment_task_with_memories(task, memory, recall_k=3, header=..., min_score=0.0) -> str``: *task* with the
  recalled block before it; *task* unchanged when nothing relevant is found or the search raises. Best effort.
- ``remember_interaction(memory, task, answer, metadata=None)``: store ``Q: <task>\nA: <answer>`` (nothing for a blank
  answer); best effort, a failing backend logs a warning.
- ``recall_step(context, *, memory, task, recall_k, min_score) -> {"task": str}``: the body of ``RECALL_TOOL``;
  *task* is the caller's own task (``None``: the ``task`` of *context*), so a second entry of the state gives the
  same text as the first.
- ``remember_step(context, *, memory, task, answer, auto_remember, only_on_success) -> {}``: the body of
  ``REMEMBER_TOOL``. Stores the interaction unless *auto_remember* is false, or *only_on_success* is set and
  *context* holds a forced stop (``forced_stop_reason`` or ``max_iterations_reached``). *answer* is a zero argument
  reader of the last reply of the run. It never raises.
- ``bind_recall(agent)`` and ``bind_remember(agent)``: the two bodies bound to the agent of one run (its store, options
  and attempt scope). The first keeps the task it made in the scope (``RUN_RECALLED``); the second does nothing once
  the run is cancelled. ``AgentError`` when the agent holds no store.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.run_guards import (
    RUN_RECALLED,
    RUN_REPLY,
    RUN_TASK,
    run_cancelled,
)
from fsm_llm.core.definitions import AgentError
from fsm_llm.logging import logger
from fsm_llm.tools import tool

if TYPE_CHECKING:
    from fsm_llm.core.definitions.executable import ExecutableEnvelope

__all__ = [
    "DEFAULT_RECALL_K",
    "DEFAULT_RECALL_MIN_SCORE",
    "MEMORY_CALLABLE",
    "MEMORY_VARIANT",
    "RECALL_TOOL",
    "REMEMBER_RESULT_KEY",
    "REMEMBER_TOOL",
    "RESPOND_TOOL",
    "MemoryBackend",
    "augment_task_with_memories",
    "bind_recall",
    "bind_remember",
    "is_memory_file",
    "recall_step",
    "remember_interaction",
    "remember_step",
]

#: The host object (``callables=``, the ``memory=`` keyword of ``Agent``) the two steps read.
MEMORY_CALLABLE = "memory"
#: The variant of ``react`` that adds the two steps, and the option that marks a file as taking a store.
MEMORY_VARIANT = "memory"
_MEMORY_OPTION = "recall_k"
#: The private primitives the two ``call`` states of the variant apply, and the key of the record of the second
#: (the first writes the default ``call_result``, as every call of ``react`` does).
RECALL_TOOL = "memory_recall"
REMEMBER_TOOL = "memory_remember"
REMEMBER_RESULT_KEY = ContextKeys.REMEMBER_RESULT
#: Option defaults of the two steps: the defaults of the preset ``auto_memory``.
DEFAULT_RECALL_K = 3
DEFAULT_RECALL_MIN_SCORE = 0.25


def is_memory_file(envelope: ExecutableEnvelope) -> bool:
    """Whether *envelope* takes a host memory store (see the module text)."""
    body = envelope.graph
    return (
        MEMORY_VARIANT in body.variants
        and _MEMORY_OPTION in body.options_schema.properties
    )


class MemoryBackend(Protocol):
    """Structural type for an auto-memory backend."""

    def add(self, text: str, *args: Any, **kwargs: Any) -> Any: ...

    def search(
        self, query: str, k: int = ...
    ) -> list[tuple[str, float, dict[str, Any]]]: ...


def augment_task_with_memories(
    task: str,
    memory: MemoryBackend,
    recall_k: int = 3,
    header: str = "[Relevant things you remember]",
    min_score: float = 0.0,
) -> str:
    """Return ``task`` with a block of recalled memories prepended-as-context.

    Returns the task unchanged when nothing relevant is found or recall fails.

    ``min_score`` drops recalled memories whose similarity is below the cutoff
    BEFORE injection. ``search`` returns the top-k by score regardless of how low
    it is, so without a cutoff an unrelated stored fact (e.g. an old calculation)
    leaks into every later turn and the agent repeats it. Substring-fallback
    matches score 1.0 and always pass. (DECISION plan_2026-05-30_5598b755/D-006 [STALE])
    """
    try:
        results = memory.search(task, k=recall_k)
    except Exception as e:
        logger.warning(f"Auto-recall failed: {e}")
        return task
    if min_score > 0.0:
        results = [r for r in results if r[1] >= min_score]
    if not results:
        return task
    block = "\n".join([header, *(f"- {text}" for text, _score, _meta in results)])
    return f"{block}\n\n{task}"


def remember_interaction(
    memory: MemoryBackend,
    task: str,
    answer: str,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Persist a task/answer interaction to the memory backend (best-effort)."""
    if not answer or not answer.strip():
        return
    try:
        memory.add(f"Q: {task}\nA: {answer}", metadata=metadata)
    except TypeError:
        # Backend's add() may not accept metadata kwarg.
        try:
            memory.add(f"Q: {task}\nA: {answer}")
        except Exception as e:  # pragma: no cover - defensive
            logger.warning(f"Auto-remember failed: {e}")
    except Exception as e:
        logger.warning(f"Auto-remember failed: {e}")


def recall_step(
    context: Mapping[str, Any],
    *,
    memory: MemoryBackend,
    task: str | None,
    recall_k: int,
    min_score: float,
) -> dict[str, Any]:
    """The body of ``RECALL_TOOL``: the task with the recalled block before it (see the module text)."""
    base = task if task is not None else str(context.get(ContextKeys.TASK, ""))
    return {
        ContextKeys.TASK: augment_task_with_memories(
            base, memory, recall_k, min_score=min_score
        )
    }


def remember_step(
    context: Mapping[str, Any],
    *,
    memory: MemoryBackend,
    task: str | None,
    answer: Callable[[], str],
    auto_remember: bool,
    only_on_success: bool,
) -> dict[str, Any]:
    """The body of ``REMEMBER_TOOL``: store the interaction of the run (see the module text)."""
    if not auto_remember:
        return {}
    if only_on_success and (
        context.get(ContextKeys.FORCED_STOP_REASON)
        or context.get(ContextKeys.MAX_ITERATIONS_REACHED) is True
    ):
        return {}
    base = task if task is not None else str(context.get(ContextKeys.TASK, ""))
    try:
        reply = answer()
    except Exception as e:
        logger.warning(f"Auto-remember could not read the reply: {e}")
        return {}
    remember_interaction(memory, base, reply)
    return {}


def _store(agent: Any, name: str) -> Any:
    """The host memory store of the run (``AgentError`` naming *name* when the agent holds none)."""
    memory = agent._callables.get(MEMORY_CALLABLE)
    if memory is None:
        raise AgentError(
            f"{name} needs the host object {MEMORY_CALLABLE!r} and the run has none"
        )
    return memory


def bind_recall(agent: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``recall_step`` bound to *agent* (see the module text)."""
    scope = {} if agent._scope is None else agent._scope
    step = partial(
        recall_step,
        memory=_store(agent, RECALL_TOOL),
        # the caller's own task, never the text a first pass wrote into the context
        task=scope.get(RUN_TASK),
        recall_k=agent._options.get("recall_k", DEFAULT_RECALL_K),
        min_score=agent._options.get("recall_min_score", DEFAULT_RECALL_MIN_SCORE),
    )

    def recall(context: dict[str, Any]) -> dict[str, Any]:
        out = step(context)
        scope[RUN_RECALLED] = out[ContextKeys.TASK]
        return out

    return recall


def bind_remember(agent: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``remember_step`` bound to *agent* (see the module text)."""
    scope = {} if agent._scope is None else agent._scope
    step = partial(
        remember_step,
        memory=_store(agent, REMEMBER_TOOL),
        task=scope.get(RUN_TASK),
        # read when the step runs: the reader is put in the scope once the run's `API` exists
        answer=lambda: scope.get(RUN_REPLY, str)(),
        auto_remember=agent._options.get("auto_remember", True),
        only_on_success=agent._options.get("remember_only_on_success", False),
    )
    return lambda context: {} if run_cancelled(agent) else step(context)


# DECISION plan_2026-05-30_5598b755/D-005 [STALE]
# A first-class "answer directly" action. ReAct forces think -> act -> conclude
# and the under-call guard (D-004) requires a tool to have run before concluding,
# which is correct for tool tasks but leaves conversational / recall turns (which
# need no external tool) flailing until the stall-detector fires. `respond` gives
# those turns a valid action: the model answers from the conversation or its
# recalled memory, the answer is recorded as an observation, and the loop
# concludes cleanly. Scoped to the `auto_memory` pattern (the conversational agent) so
# tool-only ReAct agents keep their stricter tool-first behavior.
# The description below holds one em dash, written as the escape \u2014 (the text a model reads is byte
# equal to the one `auto_memory.py` held; the repository carries no new em dash character).
@tool(
    name="respond",
    description=(
        "Answer the user directly when no external tool or lookup is needed \u2014 "
        "for example, replying conversationally or from facts you were given or "
        "recalled from memory. Put your complete answer in `answer`. Do NOT use "
        "this to avoid a tool that is actually required (calculations, searches, "
        "lookups): use the real tool for those."
    ),
)
def _respond(answer: str) -> str:
    """Return the model's direct answer verbatim (recorded as an observation)."""
    return answer


RESPOND_TOOL = _respond._tool_definition
