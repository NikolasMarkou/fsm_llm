"""``ConversationExecutor`` and ``ConversationPass1``: the conversation kind's Pass 1.

``ConversationExecutor`` is what the registry holds for the ``conversation`` kind (and, as the
passive fallback, for a kind nobody registered). It is a stateless singleton shared by every
pipeline of the process, so it cannot hold a pipeline: each call builds a ``ConversationPass1``
bound to the services of the calling pipeline and runs the method on it.

Interface contract: ``ConversationPass1(services)``, where ``services`` is the pipeline (or a
test double with the members of ``_PipelineServices``). It holds nothing else, lives for one
call and is not shared between threads. The unit tests call its private methods.
"""

from __future__ import annotations

from fsm_llm.core.definitions import DataExtractionResponse, FSMInstance, State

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
        return response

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
        return await ConversationPass1(pipeline)._aexecute_data_extraction(
            instance, user_message, conversation_id
        )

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
