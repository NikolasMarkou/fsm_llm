"""Ollama-specific helpers for structured output.

Ollama models with thinking capabilities produce ``<think>...</think>`` traces by
default, which corrupt structured JSON output. This module centralises detection and
parameters so that ``LiteLLMInterface`` applies the same fixes to every call: thinking
off (``reasoning_effort = "none"``), ``temperature = 0`` for structured calls and a
``json_schema`` response format with an explicit schema.
"""

from __future__ import annotations

import copy
import json

from fsm_llm.logging import logger

# ------------------------------------------------------------------
# JSON Schema constants for structured output
# ------------------------------------------------------------------

EXTRACTION_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "extracted_data": {
            "type": "object",
        },
        "confidence": {
            "type": "number",
        },
        "reasoning": {
            "type": "string",
        },
    },
    "required": ["extracted_data", "confidence"],
}

# The `value` schema must carry a type, never `"value": {}`: the model reads that as "an object goes here" and returns dict-wrapped junk.
# Per-field_type `value` type unions. Every union includes "null" (ungrounded ->
# unset) and "string" (models quote numbers/booleans); only `dict` allows "object".
_VALUE_TYPES_ANY: list[str] = ["string", "number", "boolean", "array", "null"]
_VALUE_TYPES_BY_FIELD_TYPE: dict[str, list[str]] = {
    "str": ["string", "null"],
    "int": ["number", "string", "null"],
    "float": ["number", "string", "null"],
    "bool": ["boolean", "string", "null"],
    "list": ["array", "string", "null"],
    "dict": ["object", "string", "null"],
    "any": _VALUE_TYPES_ANY,
}

FIELD_EXTRACTION_JSON_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "field_name": {
            "type": "string",
        },
        "value": {"type": list(_VALUE_TYPES_ANY)},  # default: `any`, no object
        "confidence": {
            "type": "number",
        },
        "reasoning": {
            "type": "string",
        },
    },
    "required": ["field_name", "value", "confidence"],
}

# ------------------------------------------------------------------
# Model detection
# ------------------------------------------------------------------


def is_ollama_model(model: str) -> bool:
    """Whether the litellm model string targets an Ollama backend.

    True only for the ``ollama/`` and ``ollama_chat/`` provider prefixes
    (case-insensitive); a name that merely contains "ollama" is ``False``.
    """
    # Exact provider prefix, never a substring test: a name that merely contains "ollama" got the grammar, /nothink and temperature 0.
    return model.lower().startswith(("ollama/", "ollama_chat/"))


# ------------------------------------------------------------------
# Parameter helpers
# ------------------------------------------------------------------


def apply_ollama_params(
    call_params: dict,
    model: str,
    *,
    structured: bool = True,
) -> None:
    """Turn thinking mode off for an Ollama model, mutating *call_params* in place.

    *structured* (the default) also forces ``temperature=0``; pass ``False`` for
    a response-generation call, which keeps the user's temperature. A no-op for
    any other provider.
    """
    if not is_ollama_model(model):
        return

    # LiteLLM maps ``reasoning_effort`` to Ollama's top-level ``think`` flag;
    # ``"none"`` is thinking off.
    call_params["reasoning_effort"] = "none"

    # Deterministic output for structured calls only
    if structured:
        call_params["temperature"] = 0

    logger.debug(
        f"Applied Ollama params: reasoning_effort=none"
        f"{', temperature=0' if structured else ''}"
    )


def prepare_ollama_messages(
    messages: list[dict[str, str]],
    model: str,
    response_format: dict | None = None,
) -> list[dict[str, str]]:
    """Prepare the messages of an Ollama call; the input list is not mutated.

    Returns a copy whose last user message has ``/nothink`` prepended (thinking
    stays off for Qwen3-family models) and, when *response_format* is a
    ``json_schema``, the schema appended: Ollama's grammar constrains tokens but
    the model does not otherwise see the schema. Any other provider gets
    *messages* back unchanged.
    """
    if not is_ollama_model(model):
        return messages

    last_user_idx = -1
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break

    if last_user_idx == -1:
        return messages

    # Shallow copy to avoid mutating the caller's list
    messages = [msg.copy() for msg in messages]
    content = messages[last_user_idx]["content"]

    # 1. Prepend /nothink
    content = f"/nothink\n{content}"

    # 2. Append schema from response_format if present
    if (
        response_format is not None
        and response_format.get("type") == "json_schema"
        and "json_schema" in response_format
    ):
        schema = response_format["json_schema"].get("schema")
        if schema:
            schema_str = json.dumps(schema)
            content += f"\n\nRespond in JSON matching this schema:\n{schema_str}"

    messages[last_user_idx]["content"] = content

    logger.debug(
        "Applied Ollama message preparation: /nothink prefix + schema in prompt"
    )
    return messages


def build_ollama_response_format(
    call_type: str, field_type: str | None = None
) -> dict | None:
    """Build a ``json_schema`` response format for the given call type.

    Only ``"data_extraction"`` and ``"field_extraction"`` have a schema here; any other
    call type gives ``None`` (the classifier sends its own ``response_format``).
    *field_type* is read for ``"field_extraction"`` only: it selects the ``value`` type
    union, and ``None`` or an unknown type gives the ``any`` union (no object). A typed
    schema is a fresh copy, never the shared constant.
    """
    # imported here: ``call_types`` reads the schema constants of this module
    from .call_types import profile_of

    schema = profile_of(call_type).schema
    if schema is None:
        return None

    if call_type == "field_extraction" and field_type in _VALUE_TYPES_BY_FIELD_TYPE:
        schema = copy.deepcopy(schema)
        schema["properties"]["value"] = {
            "type": list(_VALUE_TYPES_BY_FIELD_TYPE[field_type])
        }
    return {
        "type": "json_schema",
        "json_schema": {
            "name": call_type,
            "schema": schema,
        },
    }
