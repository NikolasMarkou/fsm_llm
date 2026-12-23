"""The one Pass-1 seam of ``MessagePipeline`` (``Pass1Mixin``): extraction through the state's
executor, the context commit, transition evaluation and execution, then the new state's
``after_transition``. Shared by the sync and the stream turn.
"""

from __future__ import annotations

from fsm_llm.aio import acall
from fsm_llm.context import clean_context_keys, commit_with_key_rollback
from fsm_llm.core.definitions import DataExtractionResponse, FSMInstance
from fsm_llm.engine.kinds import executor_for
from fsm_llm.engine.kinds.records import _is_agent_managed, _record_provenance
from fsm_llm.handlers import HandlerTiming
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

        ``turn``, when given, receives the transition evaluation outcome.
        """
        log = logger.bind(conversation_id=conversation_id)
        log.debug("Executing data extraction and transition pass")

        # Step 1: the state's own Pass-1 extraction. The state's kind picks the
        # executor (the one dispatch seam of both turn paths): a conversation
        # state runs the unified field-based extraction (converts
        # required_context_keys and merges with explicit field_extractions), a
        # llm state its one llm call (engine/kinds/llm.py).
        source_state = self.get_state(instance, conversation_id)
        executor = executor_for(source_state, self._executors)
        record_executor_start(source_state)
        extraction_response: DataExtractionResponse = await acall(
            executor,
            "extract",
            self,
            instance,
            user_message,
            conversation_id,
            source_state,
        )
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

                # Roll back only the keys this commit wrote, then re-raise; never deep-copy all of `context.data`, that discards the deltas of handlers that succeeded.
                commit_with_key_rollback(
                    instance.context,
                    committed,
                    lambda: self.execute_handlers(
                        instance,
                        HandlerTiming.CONTEXT_UPDATE,
                        current_state=instance.current_state,
                        updated_keys=set(committed.keys()),
                    ),
                    lambda handler_err: log.warning(
                        f"CONTEXT_UPDATE handler failed "
                        f"({type(handler_err).__name__}: {handler_err}), rolling back "
                        f"extracted keys {sorted(committed)}"
                    ),
                )
                # Record provenance only after the handlers succeeded, so a rollback leaves no stale provenance.
                _record_provenance(instance, committed)

        record_extraction_miss(source_state, instance, self.fsm_resolver)

        # Step 3: Transition Evaluation and Execution
        transition_occurred, previous_state = await acall(
            self,
            "_execute_transition_evaluation_and_execution",
            instance,
            user_message,
            conversation_id,
            turn=turn,
        )

        # Step 4: Post-transition extraction — re-extract in the new state
        # if a transition occurred.  This handles the common case where
        # the user provides data relevant to the *next* state in the same
        # message (e.g., providing email+age when the FSM just collected
        # the name).  Skipped for agent-managed FSMs (detected by
        # "agent_trace" context key) to avoid extra LLM calls.
        is_agent_fsm = _is_agent_managed(instance.context.data)
        if transition_occurred and not is_agent_fsm:
            new_state = self.get_state(instance, conversation_id)
            await acall(
                executor_for(new_state, self._executors),
                "after_transition",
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
