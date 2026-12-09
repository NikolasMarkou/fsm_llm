"""Prompt builders for the extraction, classification and response calls.

The builders keep the FSM structure out of the prompts, sanitize the text they embed, filter
secret-looking context entries, bound the history and wrap JSON data in CDATA. Pass 2 is
written from the final state of the turn.

The package is the one import surface of the prompt layout (``from fsm_llm.context.layout
import BasePromptBuilder``); each name is re-exported here from its defining module (``base``,
``extraction``, ``response``, ``classification``), and a patch or a private-name import aims at
that module. The sanitizer's tag allow-list and tag pattern (``_SAFE_TAGS``, ``_TAG_PATTERN``)
stay together on ``BasePromptBuilder`` in ``base``.
"""

from .base import (
    BasePromptBuilder,
    BasePromptConfig,
    HistoryManagementStrategy,
)
from .classification import (
    build_classification_context_block,
    build_classification_json_schema,
    build_classification_system_prompt,
    sanitize_text_for_prompt,
)
from .extraction import (
    DataExtractionPromptBuilder,
    DataExtractionPromptConfig,
    FieldExtractionPromptBuilder,
    FieldExtractionPromptConfig,
)
from .response import ResponseGenerationPromptBuilder, ResponsePromptConfig

__all__ = [
    "BasePromptBuilder",
    "BasePromptConfig",
    "DataExtractionPromptBuilder",
    "DataExtractionPromptConfig",
    "FieldExtractionPromptBuilder",
    "FieldExtractionPromptConfig",
    "HistoryManagementStrategy",
    "ResponseGenerationPromptBuilder",
    "ResponsePromptConfig",
    "build_classification_context_block",
    "build_classification_json_schema",
    "build_classification_system_prompt",
    "sanitize_text_for_prompt",
]
