"""``MetaBuilderExecutable``: the meta-builder as the one executable of kind ``pattern`` that is code.

The other patterns are files an ``Agent`` runs; the meta-builder is a class (``MetaBuilderAgent``)
that drives its own FSM, so nothing document-shaped describes it. ``fsm_llm.meta`` serves it by id
as its source of ``executable_sources``.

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
- ``meta_build_tool(*, llm_interface=None, model=None) -> ToolDefinition``: the primitive ``meta_build`` a
  ``call`` state applies in place (``register`` it on the ``ToolRegistry`` the host gives ``API(tools=)``;
  a tool name allows no ``.``, so the spelling is ``meta_build``, plan b437dce8 D-011). The HOST supplies the
  interface (or a ``model`` name for a ``LiteLLMInterface``) when it builds the tool; ``ValueError`` when it
  gives neither, and the call inputs never name one. Inputs: ``request`` (the text to build from, caller data;
  blank is a ``ToolArgumentError``) and ``artifact_type`` (``fsm``, ``workflow`` or ``agent``, default
  ``fsm``). It returns the JSON-safe ``{"status", "artifact", "reason"}``: ``ok`` with the artifact and
  ``reason`` ``None``, or ``failed`` with ``artifact`` ``None`` and ``reason`` ``compile_failed`` (the
  artifact did not pass its checks) or ``malformed_output`` (the reply was no spec), so a ``returns`` of
  ``value.artifact`` ends ``failed/return_keys_missing``; a provider outage raises (the call ends
  ``failed/unexpected_error``). It needs no approval: a build writes a draft and saves nothing.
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


def meta_build_tool(
    *, llm_interface: LLMInterface | None = None, model: str | None = None
) -> ToolDefinition:
    """The primitive ``meta_build``: one build of the meta-builder, applied by a ``call`` state.

    See the module docstring for the contract. A fresh ``MetaBuilderAgent`` is built per call, so
    concurrent calls share nothing but the host's interface.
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
