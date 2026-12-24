"""The one Pass-1 seam of ``MessagePipeline`` (``Pass1Mixin``): extraction through the state's
executor, the context commit, transition evaluation and execution, then the new state's
``aafter_transition``.
"""

from __future__ import annotations

from fsm_llm.context import clean_context_keys
from fsm_llm.core.definitions import DataExtractionResponse, FSMInstance
from fsm_llm.engine.kinds import executor_for
from fsm_llm.engine.kinds.base import ModelCallFailed
from fsm_llm.engine.kinds.records import _is_agent_managed, _record_provenance
from fsm_llm.logging import logger

from .events import (
    arecord_extraction,
    record_executor_result,
    record_executor_start,
    record_extraction_miss,
)
from .records import _TurnRecord
from .surface import _PipelineSurface


class Pass1Mixin(_PipelineSurface):
    """The Pass-1 seam: extraction through the executor, then the transition."""

    # ----------------------------------------------------------
    # Pass 1: Data extraction + transition
    # ----------------------------------------------------------

    async def _aexecute_extraction_and_transition_pass(
        self,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        *,
        turn: _TurnRecord | None = None,
    ) -> tuple[DataExtractionResponse, bool, str | None]:
        """Execute Pass 1: Data Extraction + Transition Evaluation + Execution.

        ``turn``, when given, receives the transition evaluation outcome. Raises
        ``ModelCallFailed`` when a form's model call failed and no transition took its record.
        """
        log = logger.bind(conversation_id=conversation_id)
        log.debug("Executing data extraction and transition pass")

        # Step 1: the state's own Pass-1 extraction. The state's kind picks the
        # executor: the one dispatch seam of both turn paths.
        source_state = self.get_state(instance, conversation_id)
        executor = executor_for(source_state)
        record_executor_start(source_state)
        failed: ModelCallFailed | None = None
        try:
            extraction_response = await executor.aextract(
                self,
                instance,
                user_message,
                conversation_id,
                source_state,
            )
        except ModelCallFailed as error:
            failed = error
            extraction_response = instance.last_extraction_response = error.response
        record_executor_result(source_state, extraction_response)

        # Step 2: Update context with extracted data
        if extraction_response.extracted_data:
            # An llm state's typed result is committed as is; never run it through `clean_context_keys`, which drops None values and internal-prefixed keys.
            if executor.cleans_extracted:
                extraction_response.extracted_data = clean_context_keys(
                    extraction_response.extracted_data, conversation_id
                )

            if extraction_response.extracted_data:
                committed = extraction_response.extracted_data
                await arecord_extraction(source_state, committed)

                instance.context.update(committed)
                _record_provenance(instance, committed)

        record_extraction_miss(source_state, instance, self.fsm_resolver)

        # Step 3: Transition Evaluation and Execution
        (
            transition_occurred,
            previous_state,
        ) = await self._aexecute_transition_evaluation_and_execution(
            instance, user_message, conversation_id, turn=turn
        )
        # Never leave an untaken failure in the state: the next step would call the dead provider again.
        if failed is not None and not transition_occurred:
            raise failed

        # Step 4: the new state's `after_transition`, for data the same message gave
        # for the NEXT state. Skipped for an agent-managed FSM (no extra LLM call).
        is_agent_fsm = _is_agent_managed(instance.context.data)
        if transition_occurred and not is_agent_fsm:
            new_state = self.get_state(instance, conversation_id)
            await executor_for(new_state).aafter_transition(
                self,
                instance,
                user_message,
                conversation_id,
                extraction_response,
                previous_state,
                new_state,
            )

        log.debug("Data extraction and transition pass completed")
        return extraction_response, transition_occurred, previous_state
