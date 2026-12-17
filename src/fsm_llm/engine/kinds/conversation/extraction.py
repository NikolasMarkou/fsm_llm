"""Data extraction of the conversation kind (``ConversationExtractionMixin``): the Pass-1 body
that combines the bulk, per-field and classification channels, and the keys closed to them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from fsm_llm.aio import run_sync
from fsm_llm.constants import PROVENANCE_METADATA_KEY
from fsm_llm.core.definitions import (
    ClassificationExtractionConfig,
    DataExtractionResponse,
    FieldExtractionConfig,
    FieldExtractionResponse,
    FSMInstance,
    State,
    handler_only_names,
    result_key_names,
)
from fsm_llm.llm.ollama import is_ollama_model
from fsm_llm.logging import logger

from ..records import _is_agent_managed, _value_digest
from .bulk import _BulkFailed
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

    ``configured`` says the key has a field config (``value`` is then already validated) and
    ``recorded_digest`` is the provenance digest recorded for the key, or None.

    Returns ``add`` (the key is unset), ``correct`` (overwrite a value the pipeline itself
    extracted), ``reject`` (a correction the user asked for that may not be applied) or
    ``skip`` (leave the key alone and say nothing).
    """
    if current is None:
        return "add"
    # plan-2026-09-30T062855-07ad3f8c/D-023: a correction is something a user
    # message asks for. With no message a set key is neither overwritten nor
    # reported as a rejected correction.
    if (
        user_message is None
        or agent_managed
        or str(value).strip().lower() == str(current).strip().lower()
    ):
        return "skip"
    # DECISION plan-2026-09-19T175721-21cd7f8e/D-052 (4): an instruction-only
    # key (no config) is never corrected (skip-if-set) but IS reported below
    # under the same grounding test. Do NOT correct it here. LV6-01: a back
    # edge that then applies the value prunes the reported entry
    # (post_transition.py, LV6-01).
    if configured and recorded_digest == _value_digest(current):
        return "correct"
    # DECISION plan-2026-09-19T175721-21cd7f8e/D-032: a refused overwrite
    # (handler-set, update_context or unpersisted value, D-015) that the USER
    # asked for is carried to Pass 2 so the reply does not claim a change the
    # store never made (LV3-01). Do NOT report every differing bulk value: an
    # ungrounded one ("navy" after "thanks") would put a phantom correction in
    # the prompt.
    # DECISION plan-2026-09-19T175721-21cd7f8e/D-049
    # The value must be a WHOLE token of the message and at least 3 characters:
    # a substring test let `red` ground on "bored now" and `500` on "1500
    # items". Do NOT use plain `in` again, and do NOT use `\b` (a value like
    # `c++` ends in a non-word character; lookarounds work for it). Cost: a real
    # 1-2 character correction (`US`, `42`) never produces the block, the quiet
    # pre-D-032 behaviour.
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
    field pass) and ``cfg_by_name`` all of them by name. ``memo`` is the null-result memo of the
    turn or None. ``field_values`` holds the values from field calls only (no bulk or
    classification value): the retry is seeded with them so a dependent field sees the value its
    first prompt saw.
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


class ConversationExtractionMixin(_ConversationSurface):
    """Pass 1 data extraction of the conversation kind."""

    def _handler_only_keys(self, instance: FSMInstance) -> frozenset[str]:
        """Keys no field or bulk extraction may write: the FSM author's ``handler_only_keys`` plus
        the ``result_key`` of every state whose kind has one (llm, synthesize, call), which only
        that kind's executor writes.

        Resolved per instance through ``fsm_resolver``, so a stacked child uses its own list, not
        the root's. Empty for a definition with neither.
        """
        return handler_only_names(self._services.fsm_resolver(instance.fsm_id))

    def _classification_configs(
        self, state: State, instance: FSMInstance
    ) -> list[ClassificationExtractionConfig]:
        """The classification entries of ``state`` that may run: those not named like a framework
        ``result_key``, which only the executor of its state's kind writes. An author-listed
        ``handler_only_keys`` entry stays classifiable.

        The ONE filter of Pass 1, its retry loop and the pass after a transition (the decision is
        anchored in ``post_transition.py``). Returns a new list.
        """
        closed = result_key_names(self._services.fsm_resolver(instance.fsm_id))
        return [
            c
            for c in state.classification_extractions or []
            if c.field_name not in closed
        ]

    def _execute_data_extraction(
        self, instance: FSMInstance, user_message: str | None, conversation_id: str
    ) -> DataExtractionResponse:
        """``run_sync`` over ``_aexecute_data_extraction``, the one body."""
        return run_sync(
            self._aexecute_data_extraction(instance, user_message, conversation_id)
        )

    async def _aexecute_data_extraction(
        self, instance: FSMInstance, user_message: str | None, conversation_id: str
    ) -> DataExtractionResponse:
        """The data extraction of the instance's current state (``ConversationExecutor.extract``).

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

        # Build unified field configs. DECISION
        # plan-2026-09-19T175721-21cd7f8e/D-033: a `handler_only_keys` name
        # gets no config even when a transition reads it; a key the LLM may
        # not write must not be minted into a per-field extraction.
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
        if current_state.extraction_instructions:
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
        if state.extraction_instructions:
            # Fallback: bulk extraction for states with instructions
            # but no explicit field configs.  Uses a single LLM call
            # to extract any relevant data the instructions describe.
            log.debug(
                "No field configs but extraction_instructions present; "
                "using bulk extraction fallback"
            )
            bulk_data = await self._abulk_extract_from_instructions(
                instance, user_message, state, conversation_id
            )
            bulk_failed = isinstance(bulk_data, _BulkFailed)
            # Don't overwrite values already set in context (e.g. by
            # handlers) — bulk extraction is best-effort for NEW data.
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
        # Skip fields already set in context (e.g. by handlers). The names
        # are captured first: the additive bulk pass needs the
        # config-covered set, not the filtered one (D-004, D-015).
        ps.cfg_by_name = {c.field_name: c for c in ps.configs}
        # DECISION plan-2026-09-19T175721-21cd7f8e/D-035: identical null
        # extractions are memoised ONLY on Ollama (temperature 0, so an
        # identical prompt returns an identical result and a retry is
        # pure waste). Elsewhere a retry is a deliberate resample: do NOT
        # widen this to every provider, and do NOT memoise a success. The
        # `isinstance(str)` test is load-bearing: a Mock interface's
        # `.model` is truthy and must not enable it.
        # The gate reads the interface the field calls below will use (a role model
        # when the state names one), so a memo never keys on the wrong provider.
        model = getattr(self._services.llm_for(instance, state), "model", None)
        ps.memo = {} if isinstance(model, str) and is_ollama_model(model) else None
        existing = instance.context.data
        # DECISION plan-2026-09-19T175721-21cd7f8e/D-046: for an agent FSM an
        # EMPTY list/dict counts as unset. A builder seeds `[]` so a
        # has_context gate can pass (plan_execute `plan_steps`); without this
        # the seed hides the key from extraction. Non-agent FSMs keep "empty
        # is set": do NOT widen this to every FSM (D-036 rejected that).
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
        max_retries = state.extraction_retries
        for retry_num in range(1, max_retries + 1):
            existing_context = instance.context.data

            # Find missing required field configs. A key seeded as None is
            # unset, as in the filter of the first pass; the agent `[]`/`{}` rule
            # (D-046 of plan 21cd7f8e) is NOT widened to this retry.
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

            # Find missing required classification configs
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
        # DECISION plan-2026-09-19T175721-21cd7f8e/D-015 [supersedes
        # plan-2026-09-19T175721-21cd7f8e/D-004's overwrite condition and
        # plan_2026-05-30_26c9510a/D-001 "merge ONLY keys still absent"]:
        # fields named only in extraction_instructions never get a
        # FieldExtractionConfig, so the per-field passes silently miss them
        # (~50% extraction on multi-field states); this best-effort bulk pass
        # adds them. It is also the only channel for a later-turn correction
        # (LV-03), so a config-covered key may be overwritten, but ONLY while
        # it still holds exactly what the pipeline extracted (digest recorded
        # at the two commit sites; the rule is `_bulk_verdict`). Do NOT go back
        # to D-004's `key in config_names` rule: it let one bulk turn flip a
        # handler-seeded gate value (repro5). A config-covered bulk value is
        # coerced/validated first (never a dict in a str key, never
        # 24 -> "24"); instruction-only keys stay raw and skip-if-set. Agent
        # FSMs (`agent_trace`) keep handler-set state in config-covered keys,
        # so they never overwrite.
        # Do NOT re-extract per field every turn (1+ LLM call per field per
        # turn). Provenance is persisted by save_session and re-seeded by
        # restore_session as JSON-native digests (D-031 supersedes clause (3)
        # "not persisted"): a file without it restores an empty map and fails
        # closed, and the digest is still compared to the stored value, so a
        # handler-seeded or update_context value is never overwritten. Bulk
        # values validate at a fixed confidence 1.0, a classification-owned key
        # is not correctable, and the digest map is visible in
        # get_complete_conversation()['metadata'] and the session file (same
        # trust domain as context_data). See decisions.md D-015, D-031. The
        # no-config fallback (`_abulk_only_pass`) keeps skip-if-set.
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
        # DECISION plan-2026-09-19T175721-21cd7f8e/D-019: a
        # classification-owned key absent because the classifier was
        # below threshold must stay absent (ra02: bulk "buy" bypassed
        # the 0.7 gate). Do NOT apply this to agent FSMs: with
        # use_classification=True `tool_name` is classification-owned
        # AND relies on this fill when the classifier declines.
        owned = (
            set()
            if agent_managed
            else {c.field_name for c in (state.classification_extractions or [])}
        )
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
