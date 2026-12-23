"""The post-transition extraction of the conversation kind
(``ConversationPostTransitionMixin``): what the NEW state's conversation executor runs after a
transition.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.aio import run_sync
from fsm_llm.constants import PROVENANCE_METADATA_KEY
from fsm_llm.context import clean_context_keys
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FSMInstance,
    State,
)
from fsm_llm.handlers import HandlerExecutionError, HandlerTiming
from fsm_llm.logging import logger

from ..records import _record_provenance
from .surface import _ConversationSurface


class ConversationPostTransitionMixin(_ConversationSurface):
    """The extraction the conversation executor runs after a transition."""

    def _extract_after_transition(
        self,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        """``run_sync`` over ``_aextract_after_transition``, the one body."""
        run_sync(
            self._aextract_after_transition(
                instance,
                user_message,
                conversation_id,
                extraction_response,
                previous_state,
                new_state,
            )
        )

    async def _aextract_after_transition(
        self,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        extraction_response: DataExtractionResponse,
        previous_state: str | None,
        new_state: State,
    ) -> None:
        """Post-transition extraction of a conversation state (the conversation
        executor's ``after_transition``).

        Contract: called once, after a transition into ``new_state`` that is not
        an agent-managed FSM's. Re-extracts in ``new_state`` what the same user
        message holds for it (missing field keys, unset classification fields,
        or a full re-run on a revisit) and folds the result into
        ``extraction_response`` (its ``extracted_data``, ``rejected_corrections``
        and ``extraction_failed``) and the context. Returns ``None``. An
        extraction failure is logged and swallowed; a ``HandlerExecutionError``
        propagates (the transition is already committed).
        """
        log = logger.bind(conversation_id=conversation_id)
        # The target state may read a handler-only key; the post-transition pass must not ask the extractor for it either.
        handler_only = self._handler_only_keys(instance)
        new_configs = [
            c
            for c in self._build_field_configs_from_state(new_state)
            if c.field_name not in handler_only
        ]
        missing_configs = [
            c for c in new_configs if instance.context.data.get(c.field_name) is None
        ]
        # A transition into a state whose config-covered keys are set WITH provenance re-runs its Pass 1 so a correction lands; keys are never cleared, a self-loop is no revisit.
        prov_now = instance.context.metadata.get(PROVENANCE_METADATA_KEY, {})
        revisit = (
            previous_state != instance.current_state
            and bool(new_state.extraction_instructions)
            and not new_state.classification_extractions
            and any(
                c.field_name in prov_now
                and instance.context.data.get(c.field_name) is not None
                for c in new_configs
            )
        )
        # Each still-unset classification field of a different, non-agent new state is classified once; classification-owning states stay out of the `revisit` re-run.
        # A framework `result_key` is closed to classification here as in Pass 1; an author-listed `handler_only_keys` entry is not, so no `handler_only` filter here.
        class_configs = (
            [
                c
                for c in self._classification_configs(new_state, instance)
                if instance.context.data.get(c.field_name) is None
            ]
            if previous_state != instance.current_state
            else []
        )
        if revisit or missing_configs or class_configs:
            log.debug(
                f"Post-transition extraction in "
                f"'{instance.current_state}' for "
                f"{'re-run' if revisit else [c.field_name for c in missing_configs]}"
                f" + classification {[c.field_name for c in class_configs]}"
            )
            try:
                post_data: dict[str, Any] = {}
                if revisit:
                    again = await self._aexecute_data_extraction(
                        instance, user_message, conversation_id
                    )
                    post_data = dict(again.extracted_data)
                    extraction_response.rejected_corrections.update(
                        again.rejected_corrections
                    )
                    extraction_response.extraction_failed |= again.extraction_failed
                    # the re-run overwrote the turn's response on the instance
                    instance.last_extraction_response = extraction_response
                elif missing_configs:
                    post_results = await self._aexecute_field_extractions(
                        instance, user_message, missing_configs, conversation_id
                    )
                    for result in post_results:
                        if result.is_valid and result.value is not None:
                            post_data[result.field_name] = result.value
                if class_configs:
                    # Classify the still-unset classification fields of the new state, once.
                    post_data.update(
                        await self._aexecute_classification_extractions(
                            new_state,
                            user_message,
                            instance,
                            conversation_id,
                            configs_override=class_configs,
                        )
                    )

                if post_data:
                    post_data = clean_context_keys(post_data, conversation_id)
                    if post_data:
                        instance.context.update(post_data)
                        # Record provenance at this commit site: a later bulk correction may overwrite only what the pipeline itself extracted.
                        _record_provenance(instance, post_data)
                        extraction_response.extracted_data.update(post_data)
                        self._services.execute_handlers(
                            instance,
                            HandlerTiming.CONTEXT_UPDATE,
                            current_state=instance.current_state,
                            updated_keys=set(post_data.keys()),
                        )
                # Drop a rejected entry only when the stored value now equals it (this re-extraction applied it); never by key: a still-refused value stays listed.
                rej = extraction_response.rejected_corrections
                for key in [
                    k
                    for k, v in rej.items()
                    if k in instance.context.data
                    and str(v).strip().lower()
                    == str(instance.context.data[k]).strip().lower()
                ]:
                    del rej[key]
            except HandlerExecutionError:
                # A handler failure propagates from every call site, never folded into the broad except; the transition is already committed here, so the turn is not atomic.
                raise
            except Exception as e:
                log.warning(f"Post-transition extraction failed (non-fatal): {e}")
