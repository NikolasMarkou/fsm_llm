"""Tools as executables: ``ToolExecutable`` and ``ToolMount`` (the one namespace, D-003).

Layer ``engine`` (plan 31d45e86, step 6, roadmap Phase 1.2). A ``ToolRegistry`` stays the store of
primitives; ``ExecutableRegistry.mount_tools(tools)`` makes its tools reachable BY ID through the
registry, so a tool and an executable share one namespace. The mount is a LAZY OVERLAY, not a
copy: an id the registry does not hold is looked up in the live tool source (a tool registered
after the mount is found), and the collision check is made again at that lookup.

Interface contract:

- ``ToolExecutable(definition, tools)``: an ``Executable`` (a ``CodeBackedExecutable``) of kind
  ``primitive``, version ``"1"``, lifecycle ``builtin``, capability ``tools``. ``id`` is the tool
  name. ``contract.inputs`` are the REQUIRED parameter names of the tool's schema, the other
  parameters are ``optional_inputs``, ``contract.outputs`` is ``["value"]``. ``requires_approval``
  is read from the tool definition. ``template_identity`` is ``describe_tool``'s digest of the
  definition's claims, equal to what ``ToolTargets`` answers. ``resolved()`` is its
  ``ResolvedPrimitive``. ``run``/``arun`` apply the tool once through ``ToolRegistry.execute`` on a
  worker thread (``aoffload``) and return ``RunResult(outputs={"value": result})``; a failed or
  timed out tool is ``failed/unexpected_error`` (``detail["tool_status"]`` is ``unknown`` for a
  timeout: the tool may still run). A tool that ``requires_approval`` is REFUSED here with
  ``failed/approval_required``: approval is decided in the ``call`` form only
  (``engine/api/primitive_approval.py``, plan 31d45e86 step 8). This path takes no approver and no
  grant (a ``RunContext`` has no approver), so it fails closed; do NOT add a grant parameter
  here (a caller could then make one: the call form derives its own after the ask).
- ``ToolMount(tools)``: ``tools`` the source, ``executable(name)`` the overlay answer (``None`` for
  a name that is not a mountable tool), ``clash(executable_id)`` the tool name that equals or
  differs only in case from an executable id, ``overlay(id, version, found, ids)`` the one lookup
  rule of ``ExecutableRegistry.get``, ``verify(executable_ids)`` the mount-time check, and
  ``subset(names)`` the narrowing op: a NEW mount over ``ToolRegistry.subset(names)`` (an unknown
  name raises ``ToolNotFoundError``).
- ``verify`` raises ``ValueError`` listing every tool that cannot be an executable id or a
  contract (a leading ``_`` or ``-``, two tools that differ only in case, a name or a parameter
  list over the id limits): a tool is never skipped silently. It then raises ``NameCollisionError``
  (namespace ``executables``, ``name`` the id) for a tool whose name is, or differs only in case
  from, an executable the registry holds; nothing is mounted on a refusal.
- ``overlay`` raises ``NameCollisionError`` when a held executable id clashes with a tool, and when a
  tool clashes with a held id in case only; otherwise it answers the ``ToolExecutable`` of a tool
  whose id the registry lacks, else ``None``. Fail closed: a collision made after the mount (an
  executable registered later, a tool registered later) raises at the next lookup.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from fsm_llm.aio import aoffload
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions.executable import Capability, Contract
from fsm_llm.core.names import NameCollisionError
from fsm_llm.core.results import Identity, RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.kinds.primitives import (
    PRIMITIVE_KIND,
    PRIMITIVE_VERSION,
    ToolSource,
    describe_tool,
    mount_problems,
    tool_id_problem,
)
from fsm_llm.engine.kinds.targets import ResolvedPrimitive

from .code_backed import CodeBackedExecutable

__all__ = ["OUTPUT_KEY", "ToolExecutable", "ToolMount"]

#: The one output of a primitive: the value the tool returned.
OUTPUT_KEY = "value"
_ERROR_CHARS = 500


class ToolExecutable(CodeBackedExecutable):
    """One tool as an executable. See the module docstring."""

    def __init__(self, definition: Any, tools: ToolSource) -> None:
        shape = describe_tool(definition)
        super().__init__(
            id=shape.name,
            kind=PRIMITIVE_KIND,
            impl=f"tool:{shape.name}",
            contract=Contract(inputs=list(shape.inputs), outputs=[OUTPUT_KEY]),
            capabilities=[Capability.TOOLS],
            optional_inputs=shape.optional_inputs,
            version=PRIMITIVE_VERSION,
        )
        # the identity of a tool is the digest of its claims, the recipe `ToolTargets` also uses
        self.template_identity = shape.template_identity
        self.requires_approval = shape.requires_approval
        self._shape = shape
        self._tools = tools

    def resolved(self) -> ResolvedPrimitive:
        """The primitive answer of this tool, carrying this executable."""
        shape = self._shape
        return ResolvedPrimitive(
            name=shape.name,
            template_identity=shape.template_identity,
            inputs=shape.inputs,
            optional_inputs=shape.optional_inputs,
            requires_approval=shape.requires_approval,
            executable=self,
        )

    async def execute(
        self,
        inputs: Mapping[str, Any],
        objects: Mapping[str, Any],
        context: RunContext,
        identity: Identity,
    ) -> RunResult:
        """Apply the tool once, unless it needs approval (then refuse, fail closed)."""
        if self.requires_approval:
            return self.stopped(
                Status.FAILED,
                Reason.APPROVAL_REQUIRED,
                identity,
                tool=self.id,
                refused="a tool that requires approval runs only in a call state",
            )
        from fsm_llm.tools import ToolCall  # lazy: `import fsm_llm` loads no tool layer

        outcome = await aoffload(
            self._tools.execute,
            ToolCall(tool_name=self.id, parameters=dict(inputs)),
        )
        if outcome.success:
            return RunResult(
                status=Status.OK,
                outputs={OUTPUT_KEY: outcome.result},
                detail={"kind": self.kind, "tool": self.id},
                identity=identity,
            )
        code = getattr(outcome.error_code, "value", None)
        return self.stopped(
            Status.FAILED,
            Reason.UNEXPECTED_ERROR,
            identity,
            tool=self.id,
            tool_status="unknown" if outcome.timed_out else "failed",
            error=str(outcome.error)[:_ERROR_CHARS],
            error_code=code,
        )


class ToolMount:
    """A live tool source mounted into an ``ExecutableRegistry``. See the module docstring."""

    def __init__(self, tools: ToolSource) -> None:
        self.tools = tools

    def executable(self, name: str) -> ToolExecutable | None:
        """The ``ToolExecutable`` of the tool *name*, or ``None`` (not a tool, or not mountable)."""
        if not isinstance(name, str) or tool_id_problem(name) is not None:
            return None
        try:
            definition = self.tools.get(name)
        except Exception:  # an unknown name: not ours
            return None
        return ToolExecutable(definition, self.tools)

    def clash(self, executable_id: str) -> str | None:
        """The tool name equal to *executable_id*, or differing only in case from it."""
        folded = executable_id.casefold()
        for definition in self.tools.list_tools():
            if definition.name.casefold() == folded:
                return str(definition.name)
        return None

    def overlay(
        self,
        id: str,
        version: str | None,
        found: Any,
        ids: Iterable[str],
    ) -> ToolExecutable | None:
        """The lookup rule of ``ExecutableRegistry.get`` (see the module docstring)."""
        if found is not None:
            if (tool := self.clash(id)) is not None:
                raise _collision(id, tool)
            return None
        if version not in (None, PRIMITIVE_VERSION):
            return None
        candidate = self.executable(id)
        if candidate is None:
            return None
        folded = id.casefold()
        for held in ids:
            if held.casefold() == folded:
                raise _collision(held, id)
        return candidate

    def verify(self, executable_ids: Iterable[str]) -> None:
        """Refuse a source that cannot be mounted: ``ValueError``, then ``NameCollisionError``."""
        problems = mount_problems(self.tools)
        for definition in self.tools.list_tools():
            if tool_id_problem(definition.name) is not None:
                continue
            try:
                ToolExecutable(definition, self.tools)
            except Exception as error:
                problems.append(
                    f"tool {definition.name!r} cannot be an executable "
                    f"({type(error).__name__}): its parameter list does not fit the contract limits"
                )
        if problems:
            raise ValueError("cannot mount tools: " + "; ".join(problems))
        for held in executable_ids:
            if (tool := self.clash(held)) is not None:
                raise _collision(held, tool)

    def subset(self, names: Iterable[str]) -> ToolMount:
        """A narrowed mount over ``ToolRegistry.subset(names)``."""
        return ToolMount(self.tools.subset(names))


def _collision(executable_id: str, tool_name: str) -> NameCollisionError:
    return NameCollisionError(
        f"{tool_name!r} is a tool and {executable_id!r} is an executable: they share one "
        "namespace, so one of them must be renamed",
        namespace="executables",
        name=tool_name,
        details={"executable": executable_id, "tool": tool_name},
    )
