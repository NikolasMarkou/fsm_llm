"""The typed-field helpers of the agent FSMs: ``loop_field_context_keys``, ``_field`` and ``_schema_field_names``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from fsm_llm import typed_field_extraction
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.constants import has_internal_prefix

if TYPE_CHECKING:  # annotation only: core owns the name, agents keep no copy
    from fsm_llm.core.definitions import TypedFieldType


# `any` is for whole generated artifacts (`generated_output`, `draft_output`, `chain_step_result`), never `str`; short prose fields stay `str`.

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

    Do NOT drop ``context_keys`` from an agent field (``None`` dumps all visible context, the
    unbounded ``agent_trace`` included, into every per-field prompt), and do NOT cap or rename
    ``agent_trace`` instead.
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
