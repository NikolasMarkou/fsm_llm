"""``MetaBuilderExecutable``: the meta-builder as the one executable of kind ``pattern`` that is code.

The other patterns are files an ``Agent`` runs; the meta-builder is a class (``MetaBuilderAgent``)
that binds two primitives to its own document (``documents/meta_builder.json``). ``fsm_llm.meta``
serves it by id as its source of ``executable_sources``. ``meta_build_tool`` gives a ``call`` state the same
build as a primitive. Neither saves anything.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm import LiteLLMInterface
from fsm_llm.agents.definitions import config_for_interface
from fsm_llm.agents.executables import checked_task, run_agent
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import Capability, Contract, Requires
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables.code_backed import CodeBackedExecutable
from fsm_llm.llm import LLMInterface
from fsm_llm.meta.builder.agent import MetaBuilderAgent
from fsm_llm.meta.definition import build_meta_builder_fsm
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm.meta.exceptions import MetaValidationError
from fsm_llm.tools import ToolDefinition
from fsm_llm.tools.errors import ToolArgumentError

__all__ = ["MetaBuilderExecutable", "meta_build_tool"]

#: The name of the primitive (a tool name allows no dot, so not ``meta.build``).
META_BUILD_TOOL = "meta_build"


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


def meta_build_tool(
    *, llm_interface: LLMInterface | None = None, model: str | None = None
) -> ToolDefinition:
    """The primitive ``meta_build``: one build of the meta-builder, applied by a ``call`` state.

    The HOST supplies the interface (or a ``model`` name) when it builds the tool:
    ``ValueError`` when it gives neither, and the call inputs never name one. The tool
    returns the JSON-safe ``{"status", "artifact", "reason"}``: ``ok`` with the artifact, or
    ``failed`` with reason ``compile_failed`` (the artifact did not pass its checks) or
    ``malformed_output`` (the reply was no spec); a provider outage raises. It needs no
    approval: a build saves nothing. A fresh agent is built per call.
    """
    if llm_interface is None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError(
                "meta_build_tool needs the host's llm_interface= or model=; a call never names one"
            )
        llm_interface = LiteLLMInterface(model=model)
    llm = llm_interface

    def build(request: str = "", artifact_type: str = "fsm") -> dict[str, Any]:
        text = "" if request is None else str(request)
        if not text.strip():
            raise ToolArgumentError(
                "meta_build needs a non-blank 'request'", tool_name=META_BUILD_TOOL
            )
        kind = ArtifactType(artifact_type)  # ValueError: a name that is no profile
        try:
            result = MetaBuilderAgent(llm_interface=llm).run(text, artifact_type=kind)
        except MetaValidationError:
            return {
                "status": Status.FAILED.value,
                "artifact": None,
                "reason": Reason.MALFORMED_OUTPUT.value,
            }
        if not result.is_valid:
            return {
                "status": Status.FAILED.value,
                "artifact": None,
                "reason": Reason.COMPILE_FAILED.value,
            }
        return {"status": Status.OK.value, "artifact": result.artifact, "reason": None}

    return ToolDefinition(
        name=META_BUILD_TOOL,
        description=(
            "Build a draft artifact (an FSM, a workflow or an agent) from a request. "
            "It saves nothing."
        ),
        parameter_schema={
            "type": "object",
            "properties": {
                "request": {"type": "string", "description": "What to build"},
                "artifact_type": {
                    "type": "string",
                    "enum": [member.value for member in ArtifactType],
                    "default": ArtifactType.FSM.value,
                },
            },
            "required": ["request"],
        },
        execute_fn=build,
    )
