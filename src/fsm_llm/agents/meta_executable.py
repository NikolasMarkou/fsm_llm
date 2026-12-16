"""``MetaBuilderExecutable``: the meta-builder as the one executable of kind ``pattern`` that is code.

The other patterns are files an ``Agent`` runs; the meta-builder is a class (``MetaBuilderAgent``)
that drives its own FSM, so nothing document-shaped describes it. ``fsm_llm.agents`` serves it by
id through ``builtin_executables()``.

Interface contract:

- ``MetaBuilderExecutable()``: id ``meta_builder``, lifecycle ``builtin``, capability ``conversational``
  (so the monitor never launches it from a form), contract input ``task`` (a ``str``, no
  ``initial_context``) and outputs ``artifact`` and ``artifact_type``; it needs and reads no host
  object. ``impl`` is the dotted name of ``MetaBuilderAgent``, so ``template_identity`` is the
  code-backed digest and never depends on a task.
- A run is ``await agent.arun(task)`` of a ``MetaBuilderAgent`` built per run with only the
  context's interface and event log (and ``max_seconds`` as the agent's timeout); the artifact is in
  ``outputs`` and an invalid one is ``failed`` with the validation errors in ``detail``. The shared
  checks and the result are ``checked_task`` and ``run_agent`` of ``fsm_llm.agents.executables``.
- ``preview_definition()``: the meta-builder FSM as a fresh dict.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.agents import fsm_definitions
from fsm_llm.agents.definitions import MetaBuilderConfig, config_for_interface
from fsm_llm.agents.executables import checked_task, run_agent
from fsm_llm.agents.meta_builder.agent import MetaBuilderAgent
from fsm_llm.core.definitions.executable import Capability, Contract, Requires
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable

__all__ = ["MetaBuilderExecutable"]


class MetaBuilderExecutable(CodeBackedExecutable):
    """The meta-builder, served as the pattern ``meta_builder``. See the module docstring."""

    def __init__(self) -> None:
        super().__init__(
            id="meta_builder",
            kind="pattern",
            impl=f"{MetaBuilderAgent.__module__}.{MetaBuilderAgent.__qualname__}",
            contract=Contract(inputs=["task"], outputs=["artifact", "artifact_type"]),
            requires=Requires(tools="none"),
            capabilities=(Capability.CONVERSATIONAL,),
        )

    def preview_definition(self) -> dict[str, Any]:
        """The FSM the meta-builder runs, as a fresh dict."""
        return fsm_definitions.build_meta_builder_fsm()

    async def execute(
        self,
        inputs: Mapping[str, Any],
        objects: Mapping[str, Any],
        context: RunContext,
        identity: Identity,
    ) -> RunResult:
        task = checked_task(inputs, context)
        kwargs: dict[str, Any] = {}
        llm = context.resolve_llm()
        if llm is not None:
            kwargs["llm_interface"] = llm
        if context.event_log is not None:
            kwargs["event_log"] = context.event_log
        # DECISION plan-2026-11-20T055240-ace7a8c8/D-068: a run budget sets the agent's timeout and
        # there is no host choice to keep. Do NOT assign `max_seconds` of a run that has none.
        if context.max_seconds is not None:
            kwargs["config"] = config_for_interface(
                MetaBuilderConfig, llm, timeout_seconds=context.max_seconds
            )
        agent = MetaBuilderAgent(**kwargs)

        async def run() -> RunResult:
            result: RunResult = (await agent.arun(task)).run_result()
            return result

        return await run_agent(self, run(), identity)
