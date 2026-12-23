"""Bulk extraction of the conversation kind (``ConversationBulkMixin``): one call that extracts
whatever a state's ``extraction_instructions`` describe.
"""

from __future__ import annotations

from typing import Any

from fsm_llm.aio import acall
from fsm_llm.constants import (
    CONTEXT_KEY_AGENT_TRACE,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.context.layout import sanitize_text_for_prompt
from fsm_llm.core.definitions import BulkExtractionRequest, FSMInstance, State
from fsm_llm.llm.purpose import role_scope
from fsm_llm.logging import logger
from fsm_llm.runtime import allm_call

from .surface import _ConversationSurface


class _BulkFailed(dict):
    """Empty marker returned by ``_abulk_extract_from_instructions`` when the
    bulk call raised. It compares equal to ``{}`` and is falsy, so every caller
    still sees "nothing extracted"; the call sites read ``isinstance`` first.

    The flag is this marker class: never a ``(dict, bool)`` return or out-parameter,
    a ``context.metadata`` entry or a ``rejected_corrections`` key.
    """


class ConversationBulkMixin(_ConversationSurface):
    """Bulk extraction of the conversation kind."""

    async def _abulk_extract_from_instructions(
        self,
        instance: FSMInstance,
        user_message: str | None,
        state: State,
        conversation_id: str,
    ) -> dict[str, Any]:
        """One bulk call over the state's ``extraction_instructions``.

        Returns the extracted key-value pairs, without empty values and without the keys this
        channel may not write: handler-only, internal-prefixed, secret-looking and the agent
        marker. ``user_message`` of ``None`` builds the prompt from the context the state may
        read and the recent conversation; the request carries ``None``, never ``""``.

        Any exception from the call (a cut reply that does not parse included) is a WARNING
        and the return is the ``_BulkFailed`` marker, so the turn goes on with
        ``extraction_failed=True``.
        """
        log = logger.bind(conversation_id=conversation_id)
        prompt_context: dict[str, Any] | None = None

        if user_message is None:
            # With no message the context is rendered into this prompt through the read_keys scope and the prompt security filter, never dumped raw; the bulk call is not skipped.
            prompt_context = self._services._apply_context_scope(
                instance.context.get_user_visible_data(),
                state,
                conversation_id,
                role=self._services.role_for(instance, state),
            )
            source_sections = self._services.data_extraction_prompt_builder.build_extraction_source_sections(
                instance, prompt_context
            )
            source = "\n".join(source_sections).rstrip() or "(no context available)"
            subject = "the current context and the recent conversation below"
            source_block = (
                "There is no user message. Extract only from this context "
                f"and conversation:\n{source}"
            )
            present_in = "the context or the conversation above"
        else:
            subject = "the user's message"
            source_block = f"User message: {sanitize_text_for_prompt(user_message)}"
            present_in = "the user's message"
        form = state.conversation
        prompt = (
            f"Extract information from {subject}.\n\n"
            f"Instructions: {form.extraction_instructions if form else None}\n\n"
            f"{source_block}\n\n"
            f'Respond with JSON: {{"extracted_data": {{"key": "value", ...}}, '
            f'"confidence": 0.95, "reasoning": "..."}}\n\n'
            f"Only include keys for information actually present in "
            f"{present_in}. Use descriptive snake_case key names."
        )

        # Outside the `try`: a role the catalog cannot serve is a loud error, never a failed
        # bulk pass.
        llm = self._services.llm_for(instance, state)

        # Bulk extraction goes through the public `extract_bulk_data` of the interface, never a cast and a private call of one concrete class.
        try:
            request = BulkExtractionRequest.checked(
                system_prompt=prompt,
                user_message=user_message,
                prompt_context=prompt_context,
            )
            with role_scope(self._services.role_label(instance, state)):
                async with allm_call(llm, "data_extraction", request) as call:
                    response = await acall(llm, "extract_bulk_data", request)
                    await call.aresponse(response)
            # `extract_bulk_data` returns the extraction verbatim: the None and empty values
            # are dropped here.
            # User text steers this channel, so it never plants the agent marker, a secret-named, internal-prefixed or handler-only key; declared names get no exemption.
            handler_only = self._handler_only_keys(instance)
            return {
                k: v
                for k, v in response.extracted_data.items()
                if v is not None
                and v != ""
                and v != {}
                and k != CONTEXT_KEY_AGENT_TRACE
                and k not in handler_only
                and not has_internal_prefix(k)
                and not is_forbidden_context_entry(k, v)
            }
        except Exception as e:
            log.warning(f"Bulk extraction fallback failed: {e}")
            # A failed call is not "nothing to extract": return the marker, see _BulkFailed.
            return _BulkFailed()
