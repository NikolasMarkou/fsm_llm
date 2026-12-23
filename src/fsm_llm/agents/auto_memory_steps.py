"""The two steps of the memory preset: the bodies of its private primitives.

The ``memory`` variant of ``react`` has a ``recall`` call state before the first think
turn and a ``remember`` call state after ``conclude``. Both steps are best effort: a
failing store logs a warning and never fails the run.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.run_guards import run_cancelled, scope_of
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
    """True when *envelope* takes a host ``memory`` store.

    It declares the ``recall_k`` option and has the ``memory`` variant.
    """
    body = envelope.body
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
    """Return *task* with a block of recalled memories before it.

    Unchanged when nothing relevant is found or the search raises. *min_score* drops
    memories below the cutoff: without one an unrelated stored fact leaks into every
    later turn.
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
    """Store ``Q: <task>`` and ``A: <answer>`` in the memory backend, best effort.

    Nothing is stored for a blank answer; a failing backend logs a warning.
    """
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
    """The body of ``RECALL_TOOL``: ``{"task": <task with the recalled block>}``.

    *task* is the caller's own task (``None``: the ``task`` of *context*), so a second
    entry of the state gives the same text as the first.
    """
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
    """The body of ``REMEMBER_TOOL``: store the interaction of the run. Never raises.

    Nothing is stored when *auto_remember* is false, or when *only_on_success* is set
    and *context* holds a forced stop.
    """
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
    """The host memory store of the run; ``AgentError`` naming *name* without one."""
    memory = agent._callables.get(MEMORY_CALLABLE)
    if memory is None:
        raise AgentError(
            f"{name} needs the host object {MEMORY_CALLABLE!r} and the run has none"
        )
    return memory


def bind_recall(agent: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``recall_step`` bound to *agent*; it keeps the task it made in the scope."""
    scope = scope_of(agent)
    step = partial(
        recall_step,
        memory=_store(agent, RECALL_TOOL),
        # the caller's own task, never the text a first pass wrote into the context
        task=scope.task,
        recall_k=agent._options.get("recall_k", DEFAULT_RECALL_K),
        min_score=agent._options.get("recall_min_score", DEFAULT_RECALL_MIN_SCORE),
    )

    def recall(context: dict[str, Any]) -> dict[str, Any]:
        out = step(context)
        scope.recalled_task = out[ContextKeys.TASK]
        return out

    return recall


def bind_remember(agent: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``remember_step`` bound to *agent*; it does nothing once the run is cancelled."""
    scope = scope_of(agent)
    step = partial(
        remember_step,
        memory=_store(agent, REMEMBER_TOOL),
        task=scope.task,
        # read when the step runs: the reader is put in the scope once the run's `API` exists
        answer=lambda: scope.reply(),
        auto_remember=agent._options.get("auto_remember", True),
        only_on_success=agent._options.get("remember_only_on_success", False),
    )
    return lambda context: {} if run_cancelled(agent) else step(context)


# `respond` is a first-class answer-directly action for conversational and recall turns that need no tool; scoped to `auto_memory` so tool-only ReAct agents stay tool-first.
# The description below holds one em dash, written as the escape \u2014: the text a model reads keeps
# it and this file carries no em dash character.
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
