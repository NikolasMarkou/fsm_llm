"""``StateExecutor``, the base class of what a state's kind does in Pass 1 of a turn, and its
two async-first bases.

The contract is the package docstring of ``fsm_llm.engine.kinds``.
"""

from __future__ import annotations

from fsm_llm.aio import aoffload, run_sync
from fsm_llm.core.definitions import DataExtractionResponse, FSMInstance, State

from .services import _PipelineServices


class StateExecutor:
    """What the turn pipeline calls for a state of one kind. Subclass it and register the
    instance; the contract is the package docstring of ``fsm_llm.engine.kinds``.
    """

    # The kind name this executor serves, read by the list form of ``executors=``
    # (``check_executors``): a list entry is registered under it. ``None`` on the base class: an
    # executor that is only ever given in a ``{kind_name: executor}`` mapping needs no ``kind``.
    kind: str | None = None

    # Whether the extracted data is passed through ``clean_context_keys`` before
    # it is committed (it drops None values and internal-prefixed keys).
    cleans_extracted: bool = True

    def extract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        name = type(self).__name__
        if type(self).aextract is not StateExecutor.aextract:
            raise NotImplementedError(
                f"{name} does not override extract: a sync converse needs extract "
                "(aextract serves async callers only)"
            )
        raise NotImplementedError(
            f"{name} overrides neither extract (sync callers) nor aextract (async callers): "
            "override one of them"
        )

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        """The async twin of ``extract``. The default runs ``extract`` on a worker thread in
        async mode, so an executor with only the sync method keeps working (a cancel returns
        at once and the thread runs on)."""
        # DECISION plan-2026-11-19T193704-f150ec28/D-003
        # The default twin runs the SYNC ``extract`` through ``aoffload``. Do NOT make it
        # abstract (the custom executors of the suite override only ``extract``), do NOT run
        # ``extract`` inline in async mode (it would block the loop), and do NOT write it as
        # ``acall(self, "extract", ...)``: ``acall`` looks up ``aextract`` on ``self`` first,
        # which is this method. ``aafter_transition`` follows the same rule.
        response: DataExtractionResponse = await aoffload(
            self.extract, pipeline, instance, user_message, conversation_id, state
        )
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
        """Nothing runs after a transition into this kind of state."""
        return None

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
        """The async twin of ``after_transition``, with the same default as ``aextract``."""
        await aoffload(
            self.after_transition,
            pipeline,
            instance,
            user_message,
            conversation_id,
            extraction_response,
            previous_state,
            new_state,
        )


class AsyncExtractExecutor(StateExecutor):
    """A ``StateExecutor`` whose Pass 1 is its ``aextract``: ``extract`` is ``run_sync`` of it.

    Interface contract: a subclass defines ``aextract`` (the one body) and inherits the sync
    ``extract`` that drives it with no event loop. A subclass with no ``aextract`` recurses (the
    default ``aextract`` runs ``extract``). ``ConversationExecutor`` keeps its own sync route and
    is not one.
    """

    def extract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        return run_sync(
            self.aextract(pipeline, instance, user_message, conversation_id, state)
        )


class AsyncExecutor(AsyncExtractExecutor):
    """``AsyncExtractExecutor`` that also has an ``aafter_transition`` body (``call``).

    Interface contract: a subclass defines ``aextract`` and ``aafter_transition``; the sync
    ``extract`` and ``after_transition`` are ``run_sync`` of them. A subclass with no
    ``aafter_transition`` recurses, like ``AsyncExtractExecutor`` without ``aextract``.
    """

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
        run_sync(
            self.aafter_transition(
                pipeline,
                instance,
                user_message,
                conversation_id,
                extraction_response,
                previous_state,
                new_state,
            )
        )
