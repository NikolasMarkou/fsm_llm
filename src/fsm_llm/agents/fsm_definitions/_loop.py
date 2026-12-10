"""The typed-field helpers of the agent FSMs: ``loop_field_context_keys``, ``_field`` and ``_schema_field_names``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from fsm_llm import typed_field_extraction
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.constants import has_internal_prefix

if TYPE_CHECKING:  # annotation only: core owns the name, agents keep no copy
    from fsm_llm.core.definitions import TypedFieldType


# DECISION plan-2026-09-29T103145-06a5ec0a/D-050
# `any` is for whole generated ARTIFACTS: EvalOpt `generated_output`,
# MakerChecker `draft_output`, PromptChain `chain_step_result`. Do NOT type
# them `str`: `any` is their baseline type (before step 20), and on a provider
# without a grammar it lets the model return a JSON deliverable as a native
# object. On Ollama it changes nothing for objects (the `any` grammar has no
# object branch, llm/ollama.py `_VALUE_TYPES_ANY`), so a JSON deliverable is still
# an escaped string that max_tokens can cut off; the protection there is core
# llm/parsing.py's envelope salvage (never ships the envelope; a cut-off value is
# logged and returned at confidence 0.3, D-056), not this type. A cut-off
# artifact can still ship as the answer (Known open: output budget, Track B).
# Short prose fields (feedback, critiques, reflections, plan step results,
# ADaPT `attempt_result`, D-057) stay `str`. Answer paths serialise a
# dict/list with base.artifact_text, which treats empty values as no answer.
# (Field types: core `fsm_llm.core.definitions.TypedFieldType`; the builder is core
# `typed_field_extraction`.)

# Context every loop-field prompt sees: the task and the tool observations.
_LOOP_FIELD_CONTEXT_KEYS: tuple[str, ...] = (ContextKeys.TASK, ContextKeys.OBSERVATIONS)


def loop_field_context_keys(extra_context_keys: Sequence[str] = ()) -> list[str]:
    """The ``context_keys`` of a loop field prompt: ``task``, ``observations``,
    then ``extra_context_keys`` (order kept, duplicates dropped).

    Every agent typed field (core ``typed_field_extraction``) and the think
    builders' tool selection configs take their ``context_keys`` from here.
    Raises ``ValueError`` for an extra key that is ``agent_trace`` or
    internal-prefixed (core reads a listed key from raw context, with no
    internal-key filter).

    # DECISION plan-2026-09-29T103145-06a5ec0a/D-017
    Do NOT drop ``context_keys`` from an agent field (``None`` dumps all
    visible context, including the unbounded ``agent_trace``, into every
    per-field prompt), and do NOT cap or rename ``agent_trace`` instead: it
    feeds ``detail["trace"]`` of the ``RunResult`` and marks the FSM as agent-managed for core.
    """
    bad = [
        key
        for key in extra_context_keys
        if key == ContextKeys.AGENT_TRACE or has_internal_prefix(key)
    ]
    if bad:
        raise ValueError(f"context keys not allowed in a field prompt: {bad}")
    return list(dict.fromkeys((*_LOOP_FIELD_CONTEXT_KEYS, *extra_context_keys)))


def _field(
    name: str,
    field_type: TypedFieldType,
    instructions: str,
    extra: Sequence[str] = (),
    *,
    required: bool = True,
) -> dict[str, Any]:
    """One agent typed field: ``typed_field_extraction`` over
    :func:`loop_field_context_keys` ``(extra)``. Raises ``ValueError`` like both."""
    return typed_field_extraction(
        name,
        field_type,
        instructions,
        context_keys=loop_field_context_keys(extra),
        required=required,
    )


def _schema_field_names(output_schema: type | None) -> list[str]:
    """The field names of a pydantic ``output_schema`` (``[]`` for none or a
    class without ``model_fields``)."""
    if output_schema and hasattr(output_schema, "model_fields"):
        return list(output_schema.model_fields.keys())
    return []
