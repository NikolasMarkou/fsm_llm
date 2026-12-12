"""The run hooks of the pattern files: none is shipped.

A hook is a FACTORY registered here, at import, in the ``HANDLERS`` namespace of
``fsm_llm.engine.executables.namespaces`` under ``agents.<name>`` and bound under ``run.hooks`` of a
pattern file; ``agents.agent.Agent`` calls it at its position (``drive``). ``HOOKS`` is the
table and ``register_hooks()`` the (idempotent) registration. Interface
contract (the shape by ``at``):

- ``before_run``: ``factory(ctx, binding) -> Callable[[str], str]``, built once per ``run`` from a
  new context; the call takes the task and returns the task the attempts run on.
- ``after_run``: ``factory(ctx, binding) -> Callable[[], Retry | None]``, built per attempt from the
  attempt's context (``ctx.scope`` holds ``RUN_TASK``, ``RUN_ATTEMPT`` and, when the loop returned,
  ``RUN_RESULT``, which a hook may replace); ``None`` accepts, a ``Retry`` rejects the attempt.
- ``on_iteration``: ``factory(ctx, binding) -> Callable[[int, Callable[[], dict], Callable[[dict],
  None]], None]``, built at every step from a new context (a hook keeps nothing between steps) and
  called before the step, after the graph upkeep hook of ``Agent``, with the step number, a
  reader of the conversation data and a writer that refuses an internal-prefixed key: a hook has no
  other way to write, so none can write the approval grant.
- Failure: a hook error propagates (the hooks after it do not run). Options are read from
  ``ctx.options``, each with the hook's own default.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fsm_llm.engine.executables.namespaces import HANDLERS

#: ``(registered name, factory)`` of every hook, each function once (a ``NameRegistry``
#: refuses one function under two names).
HOOKS: tuple[tuple[str, Callable[..., Callable[..., Any]]], ...] = ()


def register_hooks() -> None:
    """Register the hooks in ``HANDLERS`` (idempotent: a name is replaced by its own function)."""
    for name, factory in HOOKS:
        HANDLERS.register(name, factory, override=True)


register_hooks()
