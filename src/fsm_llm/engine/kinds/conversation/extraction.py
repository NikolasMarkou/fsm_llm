"""Data extraction of the conversation kind (``ConversationExtractionMixin``): the Pass-1 body
that combines the bulk, per-field and classification channels, and the keys closed to them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from fsm_llm.aio import acall
from fsm_llm.constants import (
    CONTEXT_KEY_AGENT_TRACE,
    PROVENANCE_METADATA_KEY,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.context import clean_context_keys
from fsm_llm.context.layout import sanitize_text_for_prompt
from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    ClassificationExtractionConfig,
    DataExtractionResponse,
    FieldExtractionConfig,
    FieldExtractionResponse,
    FSMInstance,
    State,
    handler_only_names,
    result_key_names,
)
from fsm_llm.core.state_kinds import classified
from fsm_llm.llm.ollama import is_ollama_model
from fsm_llm.llm.purpose import role_scope
from fsm_llm.logging import logger
from fsm_llm.runtime import allm_call

from ..records import _is_agent_managed, _record_provenance, _value_digest
from .surface import _ConversationSurface

_BulkVerdict = Literal["add", "correct", "reject", "skip"]


def _bulk_verdict(
    value: Any,
    current: Any,
    *,
    user_message: str | None,
    agent_managed: bool,
    configured: bool,
    recorded_digest: str | None,
) -> _BulkVerdict:
    """What the additive bulk pass does with one extracted ``value`` for a key holding
    ``current``. Pure: it reads its arguments and writes nothing.

    Returns ``add`` (the key is unset), ``correct`` (overwrite a value the pipeline itself
    extracted), ``reject`` (a correction the user asked for that may not be applied) or
    ``skip`` (leave the key alone and say nothing).
    """
    if current is None:
        return "add"
    # A correction is something a user message asks for: with no message a set key is neither overwritten nor reported as rejected.
    if (
        user_message is None
        or agent_managed
        or str(value).strip().lower() == str(current).strip().lower()
    ):
        return "skip"
    # An instruction-only key (no config) is never corrected here (skip-if-set), but it is reported below under the same grounding test.
    if configured and recorded_digest == _value_digest(current):
        return "correct"
    # A refused overwrite the user asked for is carried to Pass 2 so the reply claims no change; an ungrounded value is never reported (a phantom correction).
    # Grounded means a whole token of the message of at least 3 characters, matched with lookarounds: never plain `in` (`red` in "bored") and never `\b` (`c++`).
    needle = str(value).strip().lower()
    if len(needle) >= 3 and re.search(
        rf"(?<!\w){re.escape(needle)}(?!\w)", user_message.lower()
    ):
        return "reject"
    return "skip"


@dataclass
class _PassState:
    """What the phases of one data extraction share; each phase writes into it.

    ``configs`` are the field configs of the pass (narrowed to the unset fields by the first
    field pass) and ``cfg_by_name`` all of them by name. ``field_values`` holds the values
    from field calls only: the retry is seeded with them so a dependent field sees the value
    its first prompt saw.
    """

    configs: list[FieldExtractionConfig]
    cfg_by_name: dict[str, FieldExtractionConfig] = field(default_factory=dict)
    memo: dict[tuple[str, str], FieldExtractionResponse] | None = None
    extracted: dict[str, Any] = field(default_factory=dict)
    field_values: dict[str, Any] = field(default_factory=dict)
    confidences: list[float] = field(default_factory=list)
    rejected: dict[str, Any] = field(default_factory=dict)
    bulk_failed: bool = False

    def take(self, results: list[FieldExtractionResponse]) -> None:
        """Keep every valid, non-null field result."""
        for result in results:
            if result.is_valid and result.value is not None:
                self.extracted[result.field_name] = result.value
                self.field_values[result.field_name] = result.value
                self.confidences.append(result.confidence)


class _BulkFailed(dict):
    """Empty marker returned by ``_abulk_extract_from_instructions`` when the
    bulk call raised. It compares equal to ``{}`` and is falsy, so every caller
    still sees "nothing extracted"; the call sites read ``isinstance`` first.

    The flag is this marker class: never a ``(dict, bool)`` return or out-parameter,
    a ``context.metadata`` entry or a ``rejected_corrections`` key.
    """


class ConversationExtractionMixin(_ConversationSurface):
    """Pass 1 data extraction of the conversation kind."""

    def _handler_only_keys(self, instance: FSMInstance) -> frozenset[str]:
        """Keys no field or bulk extraction may write: the FSM author's ``handler_only_keys`` plus
        the ``result_key`` of every state whose kind has one (llm, synthesize, call), which only
        that kind's executor writes.

        Resolved per instance through ``fsm_resolver``, so a stacked child uses its own list, not
        the root's.
        """
        return handler_only_names(self._services.fsm_resolver(instance.fsm_id))

    def _classification_configs(
        self, state: State, instance: FSMInstance
    ) -> list[ClassificationExtractionConfig]:
        """The classification entries of ``state`` that may run: those not named like a framework
        ``result_key``, which only the executor of its state's kind writes. An author-listed
        ``handler_only_keys`` entry stays classifiable.

        The ONE filter of Pass 1, its retry loop and the pass after a transition.
        """
        closed = result_key_names(self._services.fsm_resolver(instance.fsm_id))
        return [c for c in classified(state) if c.field_name not in closed]

    async def _aexecute_data_extraction(
        self, instance: FSMInstance, user_message: str | None, conversation_id: str
    ) -> DataExtractionResponse:
        """The data extraction of the instance's current state (``ConversationExecutor.aextract``).

        One ``extract_field`` call per unset field config, then the state's classification
        extractions, then up to ``extraction_retries`` further passes over required fields still
        missing. With ``extraction_instructions`` a bulk call is added: alone when the state has no
        config (it only fills unset keys), else after the others, where it may also correct a value
        the pipeline itself extracted earlier. Sets ``instance.last_extraction_response`` and
        returns it; nothing is committed here.
        """
        log = logger.bind(conversation_id=conversation_id)
        log.debug("Executing field-based data extraction")

        current_state = self._services.get_state(instance, conversation_id)

        # Build unified field configs; a `handler_only_keys` name gets no config even when a transition reads it (the LLM may not write it).
        handler_only = self._handler_only_keys(instance)
        ps = _PassState(
            configs=[
                c
                for c in self._build_field_configs_from_state(current_state)
                if c.field_name not in handler_only
            ]
        )

        has_field_configs = bool(ps.configs)
        has_classification_configs = bool(
            self._classification_configs(current_state, instance)
        )

        if not has_field_configs and not has_classification_configs:
            response = await self._abulk_only_pass(
                instance, user_message, current_state, conversation_id
            )
            instance.last_extraction_response = response
            return response

        if has_field_configs:
            await self._afield_pass(
                ps, instance, user_message, current_state, conversation_id
            )
        if has_classification_configs:
            ps.extracted.update(
                await self._aexecute_classification_extractions(
                    current_state, user_message, instance, conversation_id
                )
            )
        await self._aretry_missing(
            ps,
            instance,
            user_message,
            current_state,
            conversation_id,
            fields=has_field_configs,
            classifications=has_classification_configs,
        )
        form = current_state.conversation
        if form and form.extraction_instructions:
            await self._aadditive_bulk_pass(
                ps, instance, user_message, current_state, conversation_id
            )

        min_confidence = min(ps.confidences) if ps.confidences else 0.0
        response = DataExtractionResponse(
            extracted_data=ps.extracted,
            confidence=min_confidence,
            rejected_corrections=ps.rejected,
            extraction_failed=ps.bulk_failed,
        )
        instance.last_extraction_response = response

        log.debug(
            f"Data extraction complete: "
            f"{list(ps.extracted.keys())}, "
            f"confidence={min_confidence:.2f}"
        )
        return response

    async def _abulk_only_pass(
        self,
        instance: FSMInstance,
        user_message: str | None,
        state: State,
        conversation_id: str,
    ) -> DataExtractionResponse:
        """The whole extraction of a state with no field and no classification config: one bulk
        call when it has ``extraction_instructions``, else nothing. Only unset keys are filled.
        """
        log = logger.bind(conversation_id=conversation_id)
        bulk_failed = False
        if state.conversation and state.conversation.extraction_instructions:
            log.debug(
                "No field configs but extraction_instructions present; "
                "using bulk extraction fallback"
            )
            bulk_data = await self._abulk_extract_from_instructions(
                instance, user_message, state, conversation_id
            )
            bulk_failed = isinstance(bulk_data, _BulkFailed)
            # Never overwrite a value already set in context (by a `set` binding, for example).
            if bulk_data:
                existing = instance.context.data
                bulk_data = {
                    k: v for k, v in bulk_data.items() if existing.get(k) is None
                }
            if bulk_data:
                return DataExtractionResponse(extracted_data=bulk_data, confidence=0.8)

        log.debug("No fields or classifications to extract for this state")
        return DataExtractionResponse(
            extracted_data={}, confidence=1.0, extraction_failed=bulk_failed
        )

    async def _afield_pass(
        self,
        ps: _PassState,
        instance: FSMInstance,
        user_message: str | None,
        state: State,
        conversation_id: str,
    ) -> None:
        """The first per-field pass. Narrows ``ps.configs`` to the unset fields, sets
        ``ps.cfg_by_name`` and ``ps.memo`` and takes the valid results into ``ps``.
        """
        # Skip fields already set in context. The names are captured first: the additive
        # bulk pass needs the config-covered set, not the filtered one.
        ps.cfg_by_name = {c.field_name: c for c in ps.configs}
        # Identical null extractions are memoised only on Ollama (temperature 0), keyed on the interface the calls use; never a success, and a Mock `.model` must not enable it.
        model = getattr(self._services.llm_for(instance, state), "model", None)
        ps.memo = {} if isinstance(model, str) and is_ollama_model(model) else None
        existing = instance.context.data
        # For an agent FSM an empty list or dict counts as unset (builders seed `[]` for has_context gates); other FSMs keep "empty is set".
        agent_managed = _is_agent_managed(existing)
        ps.configs = [
            c
            for c in ps.configs
            if existing.get(c.field_name) is None
            or (agent_managed and existing[c.field_name] in ([], {}))
        ]
        ps.take(
            await self._aexecute_field_extractions(
                instance, user_message, ps.configs, conversation_id, ps.memo
            )
        )
        logger.bind(conversation_id=conversation_id).debug(
            f"Field extraction pass 1: "
            f"{list(ps.extracted.keys()) or 'no data'}, "
            f"min_confidence={min(ps.confidences) if ps.confidences else 0.0:.2f}"
        )

    async def _aretry_missing(
        self,
        ps: _PassState,
        instance: FSMInstance,
        user_message: str | None,
        state: State,
        conversation_id: str,
        *,
        fields: bool,
        classifications: bool,
    ) -> None:
        """Up to ``state.extraction_retries`` further passes over the required fields and
        classifications that are still missing; stops at the first pass with none.
        """
        log = logger.bind(conversation_id=conversation_id)
        max_retries = state.conversation.extraction_retries if state.conversation else 0
        for retry_num in range(1, max_retries + 1):
            existing_context = instance.context.data

            # A key seeded as None is unset, as in the filter of the first pass; the
            # agent `[]`/`{}` rule is NOT widened to this retry.
            missing_field_configs = (
                [
                    cfg
                    for cfg in ps.configs
                    if cfg.required
                    and cfg.field_name not in ps.extracted
                    and existing_context.get(cfg.field_name) is None
                ]
                if fields
                else []
            )

            missing_class_configs = (
                [
                    cfg
                    for cfg in self._classification_configs(state, instance)
                    if cfg.required
                    and cfg.field_name not in ps.extracted
                    and existing_context.get(cfg.field_name) is None
                ]
                if classifications
                else []
            )

            if not missing_field_configs and not missing_class_configs:
                break

            missing_names = [c.field_name for c in missing_field_configs] + [
                c.field_name for c in missing_class_configs
            ]
            log.info(
                f"Extraction retry {retry_num}/{max_retries}: missing={missing_names}"
            )

            # One call per field: each sees the turn's values of the fields
            # listed BEFORE it (what its first prompt could see), never one
            # listed after it.
            listed = list(ps.cfg_by_name)
            for missing in missing_field_configs:
                earlier = listed[: listed.index(missing.field_name)]
                ps.take(
                    await self._aexecute_field_extractions(
                        instance,
                        user_message,
                        [missing],
                        conversation_id,
                        ps.memo,
                        seed={
                            n: ps.field_values[n]
                            for n in earlier
                            if n in ps.field_values
                        },
                    )
                )

            if missing_class_configs:
                ps.extracted.update(
                    await self._aexecute_classification_extractions(
                        state,
                        user_message,
                        instance,
                        conversation_id,
                        configs_override=missing_class_configs,
                    )
                )

    async def _aadditive_bulk_pass(
        self,
        ps: _PassState,
        instance: FSMInstance,
        user_message: str | None,
        state: State,
        conversation_id: str,
    ) -> None:
        """The bulk call of a state that also has field or classification configs, run after
        them. Takes added and corrected values into ``ps.extracted`` and refused corrections the
        user asked for into ``ps.rejected``; a key this turn already extracted is left alone.
        """
        # This bulk pass adds instruction-only keys and may overwrite a config-covered key only while it still holds what the pipeline extracted (provenance digest); agents never.
        log = logger.bind(conversation_id=conversation_id)
        bulk_data = await self._abulk_extract_from_instructions(
            instance, user_message, state, conversation_id
        )
        ps.bulk_failed = isinstance(bulk_data, _BulkFailed)
        if not bulk_data:
            return
        existing = instance.context.data
        agent_managed = _is_agent_managed(existing)
        prov = instance.context.metadata.get(PROVENANCE_METADATA_KEY, {})
        # A classification-owned key the classifier left unset below threshold stays unset, except in agent FSMs, where `tool_name` relies on this fill.
        owned = set() if agent_managed else {c.field_name for c in classified(state)}
        for key, value in bulk_data.items():
            if value is None or key in ps.extracted or key in owned:
                continue
            cfg = ps.cfg_by_name.get(key)
            if cfg is not None:
                checked = self._validate_field_extraction(
                    FieldExtractionResponse(
                        field_name=key, value=value, confidence=1.0
                    ),
                    cfg,
                )
                value = checked.value
                if (
                    not checked.is_valid
                    or value is None
                    or (isinstance(value, dict) and cfg.field_type != "dict")
                ):
                    continue
            verdict = _bulk_verdict(
                value,
                existing.get(key),
                user_message=user_message,
                agent_managed=agent_managed,
                configured=cfg is not None,
                recorded_digest=prov.get(key),
            )
            if verdict == "add":
                ps.extracted[key] = value
                log.debug(f"Bulk extraction added missing field: {key}")
            elif verdict == "correct":
                ps.extracted[key] = value
                log.debug(f"Bulk extraction corrected field: {key}")
            elif verdict == "reject":
                ps.rejected[key] = value
                log.debug(f"Bulk correction rejected: {key}")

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
        executor's ``aafter_transition``).

        Re-extracts in ``new_state`` what the same user message holds for it (missing
        field keys, unset classification fields, or a full re-run on a revisit) and
        folds the result into ``extraction_response`` and the context. An extraction
        failure is logged and swallowed (the
        transition is already committed).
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
            and new_state.conversation is not None
            and bool(new_state.conversation.extraction_instructions)
            and not new_state.conversation.classification_extractions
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
            except Exception as e:
                log.warning(f"Post-transition extraction failed (non-fatal): {e}")
