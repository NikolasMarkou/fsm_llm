"""The declarations the mixins of ``MessagePipeline`` share (mypy only)."""

from __future__ import annotations

import threading
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING

from fsm_llm.context.layout import (
    ResponseGenerationPromptBuilder,
)
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FSMInstance,
)
from fsm_llm.core.transition_evaluator import TransitionEvaluator
from fsm_llm.engine.classification import Classifier
from fsm_llm.engine.kinds.services import _PipelineServices

from .records import _TurnRecord

if TYPE_CHECKING:
    _Services = _PipelineServices
else:
    _Services = object


class _PipelineSurface(_Services):
    """What every mixin of ``MessagePipeline`` may rely on: the services the executors read, the
    other attributes of the shell and the methods of the other mixins, declared for mypy only
    (a runtime no-op). A mixin that defines one of these is checked against the declaration.
    """

    if TYPE_CHECKING:
        response_generation_prompt_builder: ResponseGenerationPromptBuilder
        transition_evaluator: TransitionEvaluator
        _classifier_cache: dict[str, Classifier]
        _classifier_cache_lock: threading.Lock

        async def _aexecute_extraction_and_transition_pass(
            self,
            instance: FSMInstance,
            user_message: str | None,
            conversation_id: str,
            *,
            turn: _TurnRecord | None = None,
        ) -> tuple[DataExtractionResponse, bool, str | None]: ...

        async def _aexecute_transition_evaluation_and_execution(
            self,
            instance: FSMInstance,
            user_message: str | None,
            conversation_id: str,
            *,
            turn: _TurnRecord | None = None,
        ) -> tuple[bool, str | None]: ...

        async def _execute_response_generation_pass(
            self,
            instance: FSMInstance,
            user_message: str | None,
            extraction_response: DataExtractionResponse,
            transition_occurred: bool,
            previous_state: str | None,
            conversation_id: str,
        ) -> str | None: ...

        def _stream_response_generation_pass(
            self,
            instance: FSMInstance,
            user_message: str | None,
            extraction_response: DataExtractionResponse,
            transition_occurred: bool,
            previous_state: str | None,
            conversation_id: str,
        ) -> AsyncGenerator[str, None]: ...

        def apply_arrival(
            self, instance: FSMInstance, conversation_id: str
        ) -> None: ...

        def blank_stale_record(
            self, instance: FSMInstance, conversation_id: str
        ) -> None: ...
