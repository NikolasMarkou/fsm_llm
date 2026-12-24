"""Prompt builders for the extraction, classification and response calls.

The builders keep the FSM structure out of the prompts, sanitize the text they embed, filter
secret-looking context entries, bound the history and wrap JSON data in CDATA. Each name is
re-exported here from its defining module; a patch or a private-name import aims at that
module.
"""

from .base import (
    BasePromptBuilder,
)
from .classification import (
    build_classification_context_block,
    build_classification_json_schema,
    build_classification_system_prompt,
    sanitize_text_for_prompt,
)
from .extraction import (
    DataExtractionPromptBuilder,
    FieldExtractionPromptBuilder,
)
from .response import ResponseGenerationPromptBuilder

__all__ = [
    "BasePromptBuilder",
    "DataExtractionPromptBuilder",
    "FieldExtractionPromptBuilder",
    "ResponseGenerationPromptBuilder",
    "build_classification_context_block",
    "build_classification_json_schema",
    "build_classification_system_prompt",
    "sanitize_text_for_prompt",
]
