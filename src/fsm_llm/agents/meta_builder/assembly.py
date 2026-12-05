"""Assembly of one build reply on a fresh builder (plan d454fd62 step 90; the old ``agents/meta_builder.py``, same dotted path).

``_assemble_reply`` parses the untrusted reply into a typed spec (``specs.py``) and routes it to
``_assemble_fsm``, ``_assemble_workflow`` or ``_assemble_agent``; ``_create_builder`` makes the builder of an
artifact type. ``AssemblyMixin`` holds them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from pydantic import ValidationError

from fsm_llm.agents.constants import MetaBuildOutcome, MetaDefaults
from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.exceptions import BuilderError, MetaBuilderError
from fsm_llm.agents.meta_builders import (
    AgentArtifactBuilder,
    ArtifactBuilder,
    FSMArtifactBuilder,
    WorkflowArtifactBuilder,
)
from fsm_llm.agents.meta_builders.executables import Target
from fsm_llm.agents.meta_builders.fsm import check_context_key, check_role_name
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.logging import logger

from .conditions import compile_when
from .roles import compile_roles
from .specs import (
    _SPEC_MODELS,
    _AgentSpec,
    _FSMSpec,
    _given,
    _shape_errors,
    _WorkflowSpec,
)
from .surface import _MetaBuilderSurface


class AssemblyMixin(_MetaBuilderSurface):
    """Deterministic assembly of a build reply (typed spec to builder), and the builder factory."""

    @classmethod
    def _assemble_reply(
        cls,
        builder: ArtifactBuilder,
        artifact_type: ArtifactType,
        text: str,
        roles: RoleFacts | None = None,
    ) -> tuple[str, list[str]]:
        """Assemble one build reply on ``builder``; ``(outcome, errors)``.

        ``malformed`` (nothing assembled) for a JSON-schema echo or a
        wrong-typed field; else ``valid``/``invalid``: ``errors`` are the items the
        assembly refused (each named, none dropped silently) then the builder's own
        validation. An empty or unparseable reply assembles nothing and is
        ``invalid`` (the model answered with no artifact). ``roles`` is the operator's
        names-only ``RoleFacts`` (``MetaBuilderAgent(roles=)``): ``None`` (the default) ignores a
        reply's ``roles`` and ``state.role`` like any unknown key, and only an FSM reads them.
        """
        outcome, assembly_errors, builder_errors = cls._assemble_parts(
            builder, artifact_type, text, roles
        )
        return outcome, [*assembly_errors, *builder_errors]

    @classmethod
    def _assemble_parts(
        cls,
        builder: ArtifactBuilder,
        artifact_type: ArtifactType,
        text: str,
        roles: RoleFacts | None = None,
    ) -> tuple[str, list[str], list[str]]:
        """The body of ``_assemble_reply``: ``(outcome, assembly_errors, builder_errors)``.

        ``assembly_errors`` are the items the assembly refused, ``builder_errors`` the one
        ``builder.validate_complete()`` call (empty for ``malformed``, which assembles nothing).
        The outcome rule is the caller's: ``invalid`` when either list has an item. A caller
        that needs the two lists apart (``meta_design.decompile``) uses this, so the builder is
        validated once.
        """
        raw = extract_json_from_text(text) or {}
        if not raw:
            logger.warning("Build reply has no JSON spec; the build is incomplete")
        elif cls._is_schema_echo(raw):
            # DECISION plan_2026-05-30_26c9510a/D-001 [STALE]: reject a JSON-schema
            # echo — small models sometimes return the type definition ({"type",
            # "properties","required"}) instead of a concrete artifact. Without
            # this guard, _assemble_fsm silently emits an empty stub ("Unnamed
            # FSM", states={}) and the build reports as nominally complete.
            return (
                MetaBuildOutcome.MALFORMED,
                [
                    f"LLM returned a JSON schema instead of a concrete "
                    f"{artifact_type.value.upper()} (keys={list(raw.keys())}). "
                    f"Expected an artifact with actual values, not a type definition."
                ],
                [],
            )
        try:
            spec = _SPEC_MODELS[artifact_type].model_validate(raw)
        except ValidationError as e:
            return MetaBuildOutcome.MALFORMED, _shape_errors(e), []
        assembly_errors: list[str] = []
        if isinstance(spec, _FSMSpec) and isinstance(builder, FSMArtifactBuilder):
            assembly_errors = cls._assemble_fsm(spec, builder, roles)
        elif isinstance(spec, _WorkflowSpec) and isinstance(
            builder, WorkflowArtifactBuilder
        ):
            assembly_errors = cls._assemble_workflow(spec, builder)
        elif isinstance(spec, _AgentSpec) and isinstance(builder, AgentArtifactBuilder):
            assembly_errors = cls._assemble_agent(spec, builder)
        builder_errors = builder.validate_complete()
        outcome = (
            MetaBuildOutcome.INVALID
            if assembly_errors or builder_errors
            else MetaBuildOutcome.VALID
        )
        return outcome, assembly_errors, builder_errors

    @staticmethod
    def _assemble_fsm(
        spec: _FSMSpec, builder: FSMArtifactBuilder, roles: RoleFacts | None = None
    ) -> list[str]:
        """FSM assembly: overview, roles, states in order (the first is initial), gated edges.

        ``roles`` is the operator's facts; with it ``None`` the spec's ``roles`` and every
        state's ``role`` are never read. With it, ``compile_roles`` (``roles.py``) is the one
        judge of the role specs and a state's ``role`` must name a role that compiled.

        Returns one error per item the builder refused (a duplicate or empty state id, a bad
        key, an unknown edge end, a gate that does not compile, two edges with no gate);
        the item is skipped and the error is part of the verdict.
        """
        # DECISION plan-2026-11-28T175224-276ef57a/D-003
        # Every per-item failure below is RETURNED and becomes a validation error of the
        # build. Do NOT go back to logging a WARNING and dropping the item: a reply with
        # a dropped edge was reported valid, which is how a hollow FSM looked good (an
        # unknown edge target vanished with only a log line). A reply the model must
        # repair is the point; the repair loop reads these lines.
        errors: list[str] = []
        builder.set_overview(
            name=spec.name, description=spec.description, persona=spec.persona
        )
        # DECISION plan-2026-12-04T145454-32019baf/D-018
        # roles are written only when the OPERATOR gave names-only facts
        # (`MetaBuilderAgent(roles=)`, `--allow-roles`, `--role-catalog`, monitor `--roles`). With
        # `roles` None the spec's `roles` and each state's `role` are never read, so a roles-off build
        # is byte-identical to today. Do NOT turn roles on from a reply or a request field, and do NOT
        # call G5 or V7 from here: they stay the model-origin gates (D-007), the builder is not one.
        if roles is not None:
            errors.extend(AssemblyMixin._assemble_roles(spec.roles, builder, roles))
        state_ids: list[str] = []
        for i, state in enumerate(spec.states):
            sid = _given(state, "state_id", f"state_{i}")
            if sid.strip() in state_ids:
                errors.append(f"State '{sid.strip()}' is defined twice")
                continue
            keys: list[str] = []
            for key in state.required_context_keys:
                try:
                    keys.append(check_context_key(key))
                except BuilderError as e:
                    errors.append(f"State '{sid}' required_context_keys: {e}")
            wears = None
            if roles is not None:
                wears, found = AssemblyMixin._state_role(sid, state.role, builder)
                errors.extend(found)
            try:
                builder.add_state(
                    state_id=sid,
                    description=_given(state, "description", sid),
                    purpose=_given(state, "purpose", sid),
                    extraction_instructions=state.extraction_instructions,
                    response_instructions=state.response_instructions,
                    required_context_keys=keys,
                    **({} if wears is None else {"role": wears}),
                )
            except BuilderError as e:
                errors.append(f"State #{i} '{sid}': {e}")
                continue
            state_ids.append(sid.strip())
        if state_ids:
            try:
                builder.set_initial_state(state_ids[0])
            except BuilderError as e:
                errors.append(f"Initial state '{state_ids[0]}': {e}")
        gated: dict[str, int] = {}
        fallbacks: dict[str, set[str]] = {}
        for trans in spec.transitions:
            label = f"Transition '{trans.from_state}' -> '{trans.target_state}'"
            try:
                condition = (
                    None
                    if trans.when is None or trans.when.is_blank
                    else compile_when(trans.when.model_dump())
                )
                priority = (
                    MetaDefaults.FALLBACK_PRIORITY
                    if condition is None
                    else (gated.get(trans.from_state, 0) + 1)
                    * MetaDefaults.GATED_PRIORITY_STEP
                )
                builder.add_transition(
                    from_state=trans.from_state,
                    target_state=trans.target_state,
                    description=trans.description,
                    priority=priority,
                    conditions=None if condition is None else [condition],
                )
            except BuilderError as e:
                errors.append(f"{label}: {e}")
                continue
            if condition is None:
                fallbacks.setdefault(trans.from_state, set()).add(trans.target_state)
            else:
                gated[trans.from_state] = gated.get(trans.from_state, 0) + 1
        for source, targets in fallbacks.items():
            if len(targets) > 1:
                errors.append(
                    f"State '{source}' has edges with no 'when' gate to "
                    f"{', '.join(sorted(targets))}; give every edge but one a 'when' gate"
                )
        return errors

    @staticmethod
    def _assemble_roles(
        specs: Any, builder: FSMArtifactBuilder, facts: RoleFacts
    ) -> list[str]:
        """The ``roles`` of a reply onto ``builder``, one error line per role refused (roles on)."""
        if specs is None:
            return []
        if not isinstance(specs, list):
            return ["Reply field 'roles' must be a list of role objects"]
        table, errors = compile_roles(specs, facts)
        for name, role in table.items():
            try:
                builder.set_role(name, role)
            except BuilderError as e:
                errors.append(f"Role '{name}': {e}")
        return errors

    @staticmethod
    def _state_role(
        sid: str, value: Any, builder: FSMArtifactBuilder
    ) -> tuple[str | None, list[str]]:
        """The role a state wears: ``(name | None, error lines)`` (roles on). An empty ``role``
        is no role; a name that is not a defined role is refused and the state is added without
        one (a role whose own definition was refused is not defined)."""
        if value is None or (isinstance(value, str) and not value.strip()):
            return None, []
        try:
            name = check_role_name(value)
        except BuilderError as e:
            return None, [f"State '{sid}' role: {e}"]
        if name not in builder.roles:
            defined = ", ".join(builder.roles) or "none"
            return None, [
                f"State '{sid}' role '{name}' is not one of the roles defined in roles ({defined})"
            ]
        return name, []

    @staticmethod
    def _assemble_workflow(
        spec: _WorkflowSpec, builder: WorkflowArtifactBuilder
    ) -> list[str]:
        """Workflow assembly: the steps in reply order, each with what it runs and reads.

        Returns one error per step the builder refused (D-003 of plan 276ef57a).
        """
        errors: list[str] = []
        builder.set_overview(name=spec.name, description=spec.description)
        for i, step in enumerate(spec.steps):
            sid = _given(step, "id", f"step_{i}")
            try:
                builder.add_step(step_id=sid, run=step.run, reads=step.reads)
            except BuilderError as e:
                errors.append(f"Step #{i} '{sid}': {e}")
        return errors

    @staticmethod
    def _assemble_agent(spec: _AgentSpec, builder: AgentArtifactBuilder) -> list[str]:
        """Agent assembly: overview, base pattern, task text, option defaults.

        Returns one error per item the builder refused (D-003 of plan 276ef57a).
        """
        errors: list[str] = []
        builder.set_overview(
            name=spec.name or "Unnamed Agent", description=spec.description
        )
        # a reply with no `extends` is said once, by validate_complete
        if spec.extends.strip():
            try:
                builder.set_base(spec.extends)
            except BuilderError as e:
                errors.append(str(e))
        builder.set_task(spec.task_template)
        for name, value in spec.options.items():
            try:
                builder.set_option(name, value)
            except BuilderError as e:
                errors.append(f"Option '{name}': {e}")
        return errors

    @staticmethod
    def _is_schema_echo(spec: dict[str, Any]) -> bool:
        """True if the LLM echoed a JSON schema instead of a concrete spec.

        A real artifact spec carries concrete content (``states`` / ``steps``
        / ``extends``). A schema echo is dominated by JSON-schema markers
        (``type`` / ``properties`` / ``required``) with no such content.
        """
        keys = set(spec.keys())
        has_content = bool(
            spec.get("states") or spec.get("steps") or spec.get("extends")
        )
        if has_content:
            return False
        return "properties" in keys or "$schema" in keys or {"type", "required"} <= keys

    @staticmethod
    def _create_builder(
        artifact_type: ArtifactType,
        targets: Iterable[Target] = (),
        lookup: Callable[[str], Any] | None = None,
    ) -> FSMArtifactBuilder | WorkflowArtifactBuilder | AgentArtifactBuilder:
        """The builder of ``artifact_type``; ``targets`` are the executables a workflow step may run
        or the patterns an agent may extend, ``lookup`` the envelopes of those patterns."""
        if artifact_type == ArtifactType.FSM:
            return FSMArtifactBuilder()
        if artifact_type == ArtifactType.WORKFLOW:
            return WorkflowArtifactBuilder(targets)
        if artifact_type == ArtifactType.AGENT:
            return AgentArtifactBuilder(targets, lookup)
        raise MetaBuilderError(f"Unknown artifact type: {artifact_type}")
