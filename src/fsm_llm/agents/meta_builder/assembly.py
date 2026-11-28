"""Assembly of one build reply on a fresh builder (plan d454fd62 step 90; the old ``agents/meta_builder.py``, same dotted path).

``_assemble_reply`` parses the untrusted reply into a typed spec (``specs.py``) and routes it to
``_assemble_fsm``, ``_assemble_workflow`` or ``_assemble_agent``; ``_create_builder`` makes the builder of an
artifact type. ``AssemblyMixin`` holds them.
"""

from __future__ import annotations

from collections.abc import Iterable
from itertools import pairwise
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
from fsm_llm.agents.meta_builders.fsm import check_context_key
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.logging import logger

from .conditions import compile_when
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
        requirement: str,
    ) -> tuple[str, list[str]]:
        """Assemble one build reply on ``builder``; ``(outcome, errors)``.

        ``malformed`` (nothing assembled) for a JSON-schema echo or a
        wrong-typed field; else ``valid``/``invalid``: ``errors`` are the items the
        assembly refused (each named, none dropped silently) then the builder's own
        validation. An empty or unparseable reply assembles nothing and is
        ``invalid`` (the model answered with no artifact).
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
            return MetaBuildOutcome.MALFORMED, [
                f"LLM returned a JSON schema instead of a concrete "
                f"{artifact_type.value.upper()} (keys={list(raw.keys())}). "
                f"Expected an artifact with actual values, not a type definition."
            ]
        try:
            spec = _SPEC_MODELS[artifact_type].model_validate(raw)
        except ValidationError as e:
            return MetaBuildOutcome.MALFORMED, _shape_errors(e)
        assembly_errors: list[str] = []
        if isinstance(spec, _FSMSpec) and isinstance(builder, FSMArtifactBuilder):
            assembly_errors = cls._assemble_fsm(spec, builder)
        elif isinstance(spec, _WorkflowSpec) and isinstance(
            builder, WorkflowArtifactBuilder
        ):
            assembly_errors = cls._assemble_workflow(spec, builder)
        elif isinstance(spec, _AgentSpec) and isinstance(builder, AgentArtifactBuilder):
            assembly_errors = cls._assemble_agent(spec, builder, requirement)
        errors = [*assembly_errors, *builder.validate_complete()]
        return (MetaBuildOutcome.INVALID if errors else MetaBuildOutcome.VALID), errors

    @staticmethod
    def _assemble_fsm(spec: _FSMSpec, builder: FSMArtifactBuilder) -> list[str]:
        """FSM assembly: overview, states in order (the first is initial), gated edges.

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
            try:
                builder.add_state(
                    state_id=sid,
                    description=_given(state, "description", sid),
                    purpose=_given(state, "purpose", sid),
                    extraction_instructions=state.extraction_instructions,
                    response_instructions=state.response_instructions,
                    required_context_keys=keys,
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
    def _assemble_workflow(
        spec: _WorkflowSpec, builder: WorkflowArtifactBuilder
    ) -> list[str]:
        """Workflow assembly: steps chained in reply order, the first initial.

        Returns one error per step or link the builder refused (D-003 of plan 276ef57a).
        """
        errors: list[str] = []
        builder.set_overview(
            workflow_id=spec.workflow_id, name=spec.name, description=spec.description
        )
        step_ids: list[str] = []
        for i, step in enumerate(spec.steps):
            sid = _given(step, "step_id", f"step_{i}")
            try:
                builder.add_step(
                    step_id=sid,
                    step_type=step.step_type,
                    name=_given(step, "name", sid),
                    description=step.description,
                )
                step_ids.append(sid)
            except BuilderError as e:
                errors.append(f"Step #{i} '{sid}': {e}")
        for current, following in pairwise(step_ids):
            try:
                builder.set_step_transition(current, following)
            except BuilderError as e:
                errors.append(f"Link '{current}' -> '{following}': {e}")
        if step_ids:
            try:
                builder.set_initial_step(step_ids[0])
            except BuilderError as e:
                errors.append(f"Initial step '{step_ids[0]}': {e}")
        return errors

    @classmethod
    def _assemble_agent(
        cls, spec: _AgentSpec, builder: AgentArtifactBuilder, requirement: str
    ) -> list[str]:
        """Agent assembly: overview, pattern, tools (first of each name kept).

        Returns one error per tool the builder refused (D-003 of plan 276ef57a).
        """
        errors: list[str] = []
        if spec.name or spec.description:
            builder.set_overview(
                name=spec.name or "Unnamed Agent", description=spec.description
            )
        cls._set_agent_type(builder, spec.agent_type, requirement)
        seen: set[str] = set()
        for tool_spec in spec.tools:
            if tool_spec.name in seen:
                continue
            try:
                builder.add_tool(name=tool_spec.name, description=tool_spec.description)
                seen.add(tool_spec.name)
            except BuilderError as e:
                errors.append(f"Tool '{tool_spec.name}': {e}")
        return errors

    @staticmethod
    def _set_agent_type(
        builder: AgentArtifactBuilder, agent_type: str | None, requirement: str
    ) -> None:
        """Set the pattern from the reply, else the first one named in ``requirement``.

        ``agent_type`` is an enum of the build schema; a missing or unknown
        one falls back to a pattern the requirement names (``plan_execute``
        or "plan execute"); with none, the builder keeps no pattern.
        """
        if agent_type is not None:
            try:
                builder.set_agent_type(agent_type)
                return
            except BuilderError as e:
                logger.warning(f"Build reply agent_type rejected: {e}")
        normalized = requirement.strip().lower()
        for pattern in sorted(builder.valid_agent_types):
            if pattern in normalized or pattern.replace("_", " ") in normalized:
                builder.set_agent_type(pattern)
                return

    @staticmethod
    def _is_schema_echo(spec: dict[str, Any]) -> bool:
        """True if the LLM echoed a JSON schema instead of a concrete spec.

        A real artifact spec carries concrete content (``states`` / ``steps``
        / ``tools``). A schema echo is dominated by JSON-schema markers
        (``type`` / ``properties`` / ``required``) with no such content.
        """
        keys = set(spec.keys())
        has_content = bool(spec.get("states") or spec.get("steps") or spec.get("tools"))
        if has_content:
            return False
        return "properties" in keys or "$schema" in keys or {"type", "required"} <= keys

    @staticmethod
    def _create_builder(
        artifact_type: ArtifactType,
        agent_types: Iterable[str] = (),
        model: str | None = None,
    ) -> FSMArtifactBuilder | WorkflowArtifactBuilder | AgentArtifactBuilder:
        if artifact_type == ArtifactType.FSM:
            return FSMArtifactBuilder()
        if artifact_type == ArtifactType.WORKFLOW:
            return WorkflowArtifactBuilder()
        if artifact_type == ArtifactType.AGENT:
            return AgentArtifactBuilder(agent_types, model=model)
        raise MetaBuilderError(f"Unknown artifact type: {artifact_type}")
