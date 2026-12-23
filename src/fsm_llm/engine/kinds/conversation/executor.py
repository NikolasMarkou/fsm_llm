"""``ConversationExecutor`` and ``ConversationPass1``: the conversation kind's Pass 1.

``ConversationExecutor`` is what the registry holds for the ``conversation`` kind (and, as the
passive fallback, for a kind nobody registered). It is a stateless singleton shared by every
pipeline of the process, so it cannot hold a pipeline: each call builds a ``ConversationPass1``
bound to the services of the calling pipeline, which lives for that one call.
"""

from __future__ import annotations

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import DataExtractionResponse, FSMInstance, State
from fsm_llm.core.definitions.results import form_record

from ..base import StateExecutor
from ..services import _PipelineServices
from .bulk import ConversationBulkMixin
from .classification import ConversationClassificationMixin
from .extraction import ConversationExtractionMixin
from .fields import ConversationFieldsMixin
from .post_transition import ConversationPostTransitionMixin


class ConversationPass1(
    ConversationPostTransitionMixin,
    ConversationExtractionMixin,
    ConversationBulkMixin,
    ConversationFieldsMixin,
    ConversationClassificationMixin,
):
    """The conversation kind's Pass-1 methods, bound to one pipeline's services."""

    def __init__(self, services: _PipelineServices) -> None:
        self._services = services


def _with_record(
    state: State, response: DataExtractionResponse
) -> DataExtractionResponse:
    """*response* with the record of the turn under the state's ``result_key``, when it has
    one: what was extracted. The reply is written after the state has routed, so the record
    does not hold it."""
    key = None if state.conversation is None else state.conversation.result_key
    if key is not None:
        failed = response.extraction_failed
        response.extracted_data[key] = form_record(
            state.id,
            Status.FAILED if failed else Status.OK,
            Reason.PROVIDER_ERROR if failed else None,
            {"extracted": sorted(response.extracted_data)},
        )
    return response


class ConversationExecutor(StateExecutor):
    """The conversation kind: field, bulk and classification extraction, and the re-extraction
    after a transition. Also the executor of a kind nobody registered.
    """

    kind = "conversation"

    # Pass 1 is bound to one pipeline's services per call: this executor is a process-wide singleton, so it stores no pipeline and never imports ``engine/turn``.
    def extract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        response: DataExtractionResponse = ConversationPass1(
            pipeline
        )._execute_data_extraction(instance, user_message, conversation_id)
        return _with_record(state, response)

    def after_transition(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        ConversationPass1(pipeline)._extract_after_transition(
            instance,
            user_message,
            conversation_id,
            extraction_response,
            previous_state,
            new_state,
        )

    # The sync ``extract`` and ``after_transition`` stay direct bodies, never ``run_sync`` over the twins: a patch of the sync name must stay what is called.
    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        response = await ConversationPass1(pipeline)._aexecute_data_extraction(
            instance, user_message, conversation_id
        )
        return _with_record(state, response)

    async def aafter_transition(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        await ConversationPass1(pipeline)._aextract_after_transition(
            instance,
            user_message,
            conversation_id,
            extraction_response,
            previous_state,
            new_state,
        )
