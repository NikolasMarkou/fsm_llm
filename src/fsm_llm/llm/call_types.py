"""What each ``call_type`` label means: one frozen ``CallProfile`` per call type.

A call type is the free-string label of one model call. Every rule of this layer that reads it
(the forced ``response_format`` and the Ollama temperature of the request builder, the Ollama
schema, the usage kind, the purpose a logged call implies) reads it here.

Interface contract:
    - ``CALL_PROFILES``: the profile of every call type the framework knows, read-only.
    - ``profile_of(call_type) -> CallProfile``: that profile, else the all-default one (a
      ``complete`` request of the caller's own type). Never raises for a ``str``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from fsm_llm.constants import USAGE_KIND_COMPLETE
from fsm_llm.core.codes import Purpose

from .ollama import EXTRACTION_JSON_SCHEMA, FIELD_EXTRACTION_JSON_SCHEMA


@dataclass(frozen=True)
class CallProfile:
    """What one call type implies.

    Attributes:
        usage_kind: the usage counter of the call (a streamed call is ``stream`` whatever
            its type).
        purpose: the event-log label of the call when no purpose scope is set.
        json_reply: the reply is parsed as JSON, so the call runs at temperature 0 on Ollama.
        free_text: the reply stays free text even beside a ``response_format`` (Pass 2 with
            an ``output_schema`` keeps the user's temperature on Ollama).
        schema: the JSON schema of the reply. When set, the builder sends a
            ``response_format`` of its own: this schema on Ollama, ``json_object`` elsewhere.

    No field speaks about tools: the tool rules are not keyed on the call type
    (``RequestMixin._build_call_params``).
    """

    usage_kind: str = USAGE_KIND_COMPLETE
    purpose: Purpose = Purpose.COMPLETE
    json_reply: bool = False
    free_text: bool = False
    schema: Mapping[str, Any] | None = None


CALL_PROFILES: Mapping[str, CallProfile] = MappingProxyType(
    {
        "data_extraction": CallProfile(
            usage_kind="extract",
            purpose=Purpose.EXTRACT,
            json_reply=True,
            schema=EXTRACTION_JSON_SCHEMA,
        ),
        "field_extraction": CallProfile(
            usage_kind="extract",
            purpose=Purpose.EXTRACT,
            json_reply=True,
            schema=FIELD_EXTRACTION_JSON_SCHEMA,
        ),
        "classification": CallProfile(
            usage_kind="classify", purpose=Purpose.CLASSIFY, json_reply=True
        ),
        "response_generation": CallProfile(
            usage_kind="generate", purpose=Purpose.REPLY, free_text=True
        ),
        "response_stream": CallProfile(purpose=Purpose.REPLY),
        # the engine fallback logs the greeting under its own call type
        "greeting": CallProfile(usage_kind="generate", purpose=Purpose.REPLY),
        "completion": CallProfile(),
    }
)

_UNLISTED = CallProfile()


def profile_of(call_type: str) -> CallProfile:
    """The profile of *call_type*; the all-default one for a type the table does not list."""
    return CALL_PROFILES.get(call_type, _UNLISTED)
