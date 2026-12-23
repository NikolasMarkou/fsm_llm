"""``ResolutionMixin``: the target resolution of ``ExecutableRegistry``."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any

from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.executable import InstantiationError
from fsm_llm.engine.kinds.targets import ResolvedPrimitive, ResolvedTarget
from fsm_llm.logging import logger

from .protocol import Executable, ExecutableNotFoundError

if TYPE_CHECKING:  # lazy at run time: the module set a registry import loads is pinned
    from .primitives import ToolMount

__all__ = ["ResolutionMixin"]

#: The code-backed kinds a ``call`` names and refuses (``non_frame_kind``).
_REFUSED_CALL_KINDS = ("pattern",)
#: The kinds that are never a frame: their code and per-run objects would not run. A
#: mounted tool (``primitive``) has no body at all: it is applied in place.
_NEVER_A_FRAME_KINDS = ("pattern", "primitive")


def _program_target(
    target_id: str, executable: Any, program: Any
) -> ResolvedTarget | None:
    """A code-bound frame target (a configured agent): its program builds what is pushed."""
    try:
        preview = program.preview()
    except Exception as error:
        logger.warning(
            f"call target {target_id!r} cannot build a frame: "
            f"{type(error).__name__}: {error}"
        )
        return None
    return ResolvedTarget(
        preview,
        executable.template_identity,
        None,
        inputs=tuple(executable.contract.inputs),
        outputs=tuple(executable.contract.outputs),
        program=program,
    )


class ResolutionMixin:
    """Target resolution of ``ExecutableRegistry``."""

    if TYPE_CHECKING:
        # Provided by ``ExecutableRegistry`` (declared for mypy only).
        _lock: threading.Lock
        _mount: ToolMount | None
        _snapshot: Any

        def get(self, id: str, version: str | None = None) -> Executable: ...

        def get_by_template(self, template_identity: str) -> Executable: ...

    # ---- target resolution --------------------------------------------------------------

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        """The definition a ``call`` pushes for *target_id*, or ``None``.

        The greatest version, instantiated with no variables; for a ``strategy`` its
        declared ``results`` are the target's own output map. ``None`` for a miss, a
        deprecated entry, a body that does not instantiate and a code-backed kind. Never
        raises for a miss, never loads a module by the id and keeps no instance.
        """
        try:
            executable = self.get(target_id)
        except ExecutableNotFoundError:
            return None
        if getattr(executable, "lifecycle", None) is Lifecycle.DEPRECATED:
            return None  # selection refuses a deprecated strategy: so does a call
        program = getattr(executable, "frame_program", None)
        if program is not None:
            return _program_target(target_id, executable, program)
        if getattr(executable, "kind", None) in _NEVER_A_FRAME_KINDS:
            return None
        try:
            instance = executable.instantiate()
        except InstantiationError as error:
            logger.warning(
                f"call target {target_id!r} does not instantiate: {type(error).__name__}"
            )
            return None
        definition = getattr(instance, "definition", None)
        if not isinstance(
            definition, FSMDefinition
        ):  # a code-backed kind has no body to push
            return None
        envelope = getattr(executable, "envelope", None)
        decl = getattr(getattr(envelope, "body", None), "strategy", None)
        contract = getattr(executable, "contract", None)
        outputs = tuple(getattr(contract, "outputs", ()))
        answer_key = (
            ("answer" if "answer" in outputs else next(iter(outputs), None))
            if decl is None
            else decl.results.get(decl.solution_key)
        )
        return ResolvedTarget(
            definition,
            executable.template_identity,
            instance.instance_identity,
            returns=None if decl is None else dict(decl.results),
            inputs=tuple(getattr(contract, "inputs", ())),
            outputs=outputs,
            answer_key=answer_key,
        )

    def non_frame_kind(self, target_id: str) -> str | None:
        """``"pattern"`` when *target_id* names such an executable, else ``None``: the
        kind a ``call`` state is refused for (``failed/push_failed``). Never raises for
        a miss."""
        try:
            kind = getattr(self.get(target_id), "kind", None)
        except ExecutableNotFoundError:
            return None
        return kind if kind in _REFUSED_CALL_KINDS else None

    def resolve_primitive(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedPrimitive | None:
        """The mounted tool *target_id* names, or ``None`` (``NameCollisionError`` when
        the name is also an executable of the registry, or differs from one only in
        case)."""
        mount = self._mount
        if mount is None:
            return None
        latest = self._snapshot.latest
        tool = mount.overlay(target_id, None, latest.get(target_id), latest)
        return None if tool is None else tool.resolved()
