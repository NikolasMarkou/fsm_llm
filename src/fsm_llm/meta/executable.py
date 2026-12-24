"""``MetaBuilderExecutable``: the meta-builder as the one executable of kind ``pattern`` that is code.

The other patterns are files an ``Agent`` runs; the meta-builder is a class (``MetaBuilderAgent``)
that binds two primitives to its own document (``documents/meta_builder.json``). ``fsm_llm.meta``
serves it by id as its source of ``executable_sources``. It saves nothing.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.agents.definitions import config_for_interface
from fsm_llm.agents.executables import checked_task, run_agent
from fsm_llm.core.definitions.executable import Capability, Contract, Requires
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.meta.builder.agent import MetaBuilderAgent
from fsm_llm.meta.definition import build_meta_builder_fsm
from fsm_llm.meta.definitions import MetaBuilderConfig

__all__ = ["MetaBuilderExecutable"]


class MetaBuilderExecutable(CodeBackedExecutable):
    """The meta-builder, served as the pattern ``meta_builder``.

    Capability ``conversational``, so the monitor never launches it from a form; it needs
    and reads no host object. A run builds a ``MetaBuilderAgent`` with only the context's
    interface and event log (and ``max_seconds`` as the agent's timeout); an invalid artifact
    is ``failed`` with the validation errors in ``detail``.
    """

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
        return build_meta_builder_fsm()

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
        # A run budget sets the agent's timeout; never assign `max_seconds` of a run that has none.
        if context.max_seconds is not None:
            kwargs["config"] = config_for_interface(
                MetaBuilderConfig, llm, timeout_seconds=context.max_seconds
            )
        agent = MetaBuilderAgent(**kwargs)

        async def run() -> RunResult:
            result: RunResult = (await agent.arun(task)).run_result()
            return result

        return await run_agent(self, run(), identity)
