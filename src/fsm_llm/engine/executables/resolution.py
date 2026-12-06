"""The target resolution of ``ExecutableRegistry`` (``ResolutionMixin``): ``resolve_target``,
``resolve_delegated``, ``set_alias`` and ``resolve``, with the ``Resolution`` record.

Layer ``engine`` (plan 0bcc06f1, step 12): split out of ``registry.py`` in a pure move (the
method bodies are unchanged, ``ast.dump`` equal) so the registry keeps its headroom under the
module size cap. The contract of each method is in the docstring of ``registry``; the leaf
``_lock`` rule (D-059 of plan ace7a8c8) is anchored there and binds ``set_alias`` too.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, NamedTuple

from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.executable import Capability, InstantiationError
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.kinds.targets import (
    DelegatedTarget,
    ResolvedPrimitive,
    ResolvedTarget,
    is_run_launcher,
)
from fsm_llm.logging import logger

from .aliases import AliasSpec, is_template_identity, make_alias, pick_route
from .protocol import Executable, ExecutableNotFoundError

if TYPE_CHECKING:  # lazy at run time: the module set `import fsm_llm.workflows.executable` loads is pinned
    from .primitives import ToolMount

__all__ = ["Resolution", "ResolutionMixin"]

#: The kinds that run as code on a host thread (delegated mode); a body kind is a frame. A
#: ``workflow`` runs delegated only when the host bound its ``requires.callables``.
# DECISION plan-2026-11-25T195353-7d9c0955/D-010
# A workflow is never a frame, BY KIND (its host-bound callables and registry would not run in a
# pushed child) and runs delegated through the one kind-generic path. Do NOT key the guard on the
# type of `instance.definition`, allow delegation with an unbound callable, or add a kind branch.
_DELEGATED_KINDS = ("pattern", "workflow")
#: The kinds that are never a frame: their handlers, hooks and per-run objects would not run. A
#: mounted tool (``primitive``) has no body at all: it is applied in place (plan 31d45e86).
_NEVER_A_FRAME_KINDS = ("pattern", "workflow", "primitive")


class Resolution(NamedTuple):
    """What ``resolve`` served: the executable, its template identity and the route taken."""

    executable: Any
    template_identity: str
    route: str


class ResolutionMixin:
    """Target resolution and aliases of ``ExecutableRegistry``."""

    if TYPE_CHECKING:
        # Provided by ``ExecutableRegistry`` (declared for mypy only).
        _lock: threading.Lock
        _aliases: dict[str, AliasSpec]
        _mount: ToolMount | None
        _snapshot: Any

        def get(self, id: str, version: str | None = None) -> Executable: ...

        def get_by_template(self, template_identity: str) -> Executable: ...

    # ---- target resolution --------------------------------------------------------------

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        """The definition a ``call`` pushes for *target_id*, or ``None`` (see the module docstring).

        ``conversation_id`` is accepted for the ``TargetResolver`` Protocol; aliases and
        experiments are not routed here (carried).
        """
        try:
            executable = self.get(target_id)
        except ExecutableNotFoundError:
            return None
        if getattr(executable, "lifecycle", None) is Lifecycle.DEPRECATED:
            return None  # selection refuses a deprecated strategy: so does a call (D-044 (2))
        # DECISION plan-2026-11-24T043150-a555dcfe/D-010
        # A frame is a plain child conversation: the engine runs no handler of it. A pattern and
        # any executable whose `requires.handlers` is non-empty is never pushed as a frame (the
        # call ends `failed/unknown_target`); a pattern runs delegated. Do NOT relax this for
        # `requires.handlers` alone, do NOT move it into the loader (an operator document that
        # lists handlers still runs standalone), do NOT judge it from a record: the executable's
        # own claims decide.
        # DECISION plan-2026-11-24T043150-a555dcfe/D-014
        # D-010 stands except for a built-in strategy that CARRIES a host binding: kind
        # `strategy` with a non-None `setup` (code only, a document cannot set it; the reasoning
        # host registers those handlers on the API that pushes the frame, engine.py:283). Do NOT
        # exempt the kind alone: an operator strategy file that requires handlers has no
        # binding and stays refused. A host that is not ReasoningEngine and pushes such a
        # strategy must register the handlers itself.
        requires = getattr(executable, "requires", None)
        if getattr(executable, "kind", None) in _NEVER_A_FRAME_KINDS or (
            getattr(requires, "handlers", None)
            and not (
                getattr(executable, "kind", None) == "strategy"
                and getattr(executable, "setup", None) is not None
            )
        ):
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
        return ResolvedTarget(
            definition,
            executable.template_identity,
            instance.instance_identity,
            returns=None if decl is None else dict(decl.results),
        )

    def resolve_delegated(
        self,
        target_id: str,
        *,
        launcher: object | None,
        context: RunContext | None = None,
        input_keys: Iterable[str] = (),
        max_steps: int | None = None,
    ) -> DelegatedTarget | None:
        """The code-backed executable a delegated ``call`` runs, or ``None`` (see the docstring)."""
        if not is_run_launcher(launcher):
            return None  # no launcher injected: a code-backed kind is never a target
        try:
            executable = self.get(target_id)
        except ExecutableNotFoundError:
            return None
        kind = getattr(executable, "kind", None)
        if kind not in _DELEGATED_KINDS:
            return None
        if getattr(executable, "lifecycle", None) is Lifecycle.DEPRECATED:
            return None
        if Capability.CONVERSATIONAL in executable.capabilities:
            return None
        callables = None if context is None else context.callables
        if any(
            callables is None or name not in callables
            for name in executable.requires.callables
        ):
            return None
        allowed = {
            *executable.contract.inputs,
            *getattr(executable, "optional_inputs", ()),
        }
        if any(key not in allowed for key in input_keys):
            return None
        if max_steps is not None and "max_steps" in getattr(
            executable, "refused_budgets", ()
        ):
            return None
        return DelegatedTarget(
            target_id,
            kind,
            executable,
            executable.template_identity,
            None,
            tuple(executable.contract.outputs),
        )

    def resolve_primitive(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedPrimitive | None:
        """The mounted tool *target_id* names, or ``None`` (see the registry docstring).

        Raises ``NameCollisionError`` when the name is also an executable of the registry (or
        differs only in case): the lookup rule of ``ToolMount.overlay``. ``None`` with no mount.
        """
        mount = self._mount
        if mount is None:
            return None
        latest = self._snapshot.latest
        tool = mount.overlay(target_id, None, latest.get(target_id), latest)
        return None if tool is None else tool.resolved()

    # ---- aliases ------------------------------------------------------------------------

    def set_alias(
        self, name: str, routes: Mapping[str, float], *, target: str | None = None
    ) -> None:
        """Define or replace an alias (see ``fsm_llm.engine.executables.aliases``)."""
        spec = make_alias(name, routes, target)
        with self._lock:
            self._aliases = {**self._aliases, name: spec}

    def resolve(
        self,
        name: str,
        *,
        experiment: str | None = None,
        conversation_id: str | None = None,
        pinned_template_identity: str | None = None,
    ) -> Resolution:
        """The executable an alias (or a plain id) serves for one conversation.

        A pinned identity is returned as is and never rolls: a resumed conversation keeps what
        it was served. No ``executable/resolve`` event is written (phase S).
        """
        if pinned_template_identity is not None:
            return Resolution(
                self.get_by_template(pinned_template_identity),
                pinned_template_identity,
                "pinned",
            )
        spec = self._aliases.get(name)
        if spec is None:
            plain = self.get(name)
            return Resolution(plain, plain.template_identity, plain.version)
        key = pick_route(spec, experiment, conversation_id)
        chosen = (
            self.get_by_template(key)
            if is_template_identity(key)
            else self.get(spec.target, key)
        )
        return Resolution(chosen, chosen.template_identity, key)
