# conversation

Path: `src/fsm_llm/engine/kinds/conversation`
Purpose: Pass 1 (data extraction, plus re-extraction after a transition) of the `conversation` state kind of the FSM-LLM engine.

## Scope

- In: field configs of a state, per-field LLM calls with validation and coercion, the bulk call over `extraction_instructions`, `classification_extractions`, retries, the bulk overwrite rule, and the post-transition extraction.
- Not here: the turn driver, the commit of Pass 1 data, transition evaluation and Pass 2 (`src/fsm_llm/engine/turn/`), executor registration (`src/fsm_llm/engine/kinds/registry.py`), shared record helpers such as provenance digests (`src/fsm_llm/engine/kinds/records.py`), prompt builders (`src/fsm_llm/context/layout/`), the classifier itself, and the key-minting rule (`KindSpec.minted_keys` in `src/fsm_llm/core/state_kinds.py`).

## Architecture

`ConversationExecutor` is a stateless process-wide singleton (`_CONVERSATION` in `registry.py`, also the fallback for a kind with no executor and no `requires_executor`). Every call builds `ConversationPass1(pipeline)`, which combines five mixins over one `_PipelineServices` (protocol in `../services.py`).

```mermaid
flowchart TD
    E[ConversationExecutor.extract / aextract] --> D[_aexecute_data_extraction]
    D --> Q{field or classification configs?}
    Q -- neither --> B0[_abulk_only_pass: one bulk call if extraction_instructions, unset keys only]
    Q -- yes --> F[_afield_pass: unset fields, one call each]
    F --> C[_aexecute_classification_extractions: all configs, set or not]
    C --> R[_aretry_missing: up to state.extraction_retries]
    R --> A[_aadditive_bulk_pass: only with extraction_instructions]
    A --> O[DataExtractionResponse, set on instance.last_extraction_response]
    B0 --> O
    AT[ConversationExecutor.after_transition / aafter_transition] --> P[_aextract_after_transition]
    P -- revisit --> D
    P -- missing field keys --> FE[_aexecute_field_extractions]
    P -- unset classification fields --> C
    P --> M[clean_context_keys, context.update, _record_provenance, CONTEXT_UPDATE handlers]
```

Either of the field pass and the classification step is skipped when the state has no config of that sort.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Re-exports `ConversationExecutor` | Import private helpers from their defining module; patch strings aim at the module that does the lookup |
| `executor.py` | `ConversationExecutor`, `ConversationPass1` | Anchors d454fd62/D-030 (no stored pipeline) and f150ec28/D-012 (sync and async routes) |
| `extraction.py` | `ConversationExtractionMixin`, `_PassState`, `_bulk_verdict`, `_handler_only_keys`, `_classification_configs` | `_bulk_verdict` is pure and returns `add`, `correct`, `reject` or `skip` |
| `bulk.py` | `ConversationBulkMixin._abulk_extract_from_instructions`, `_BulkFailed` | `_BulkFailed` is an empty falsy `dict` subclass marking a call that raised |
| `fields.py` | `ConversationFieldsMixin`, `_TYPE_COERCERS`, `_validate_field_extraction` | Coercers: `int`, `float`, `bool`, `str`, `list`, `dict`; `any` is not coerced |
| `classification.py` | `ConversationClassificationMixin`, `_record_out_of_scope` | One classifier call per config; emits `EventType.INTENT_OUT_OF_SCOPE` when a run scope is bound |
| `post_transition.py` | `ConversationPostTransitionMixin` | Revisit re-run, missing-field ask, unset-classification ask |
| `surface.py` | `_ConversationSurface` | mypy-only declarations of `_services` and cross-mixin methods; empty at run time |

## Public interface

`ConversationExecutor(StateExecutor)`, `kind = "conversation"`:

- `extract(pipeline, instance: FSMInstance, user_message: str | None, conversation_id: str, state: State) -> DataExtractionResponse`
- `after_transition(pipeline, instance, user_message, conversation_id, extraction_response: DataExtractionResponse, previous_state: str | None, new_state: State) -> None`
- `aextract(...)`, `aafter_transition(...)`: async twins with the same parameters.

`extract` reads the state from `services.get_state(instance, conversation_id)`; its `state` argument is not passed on. It returns the response and does not commit it: the caller in `engine/turn/pass1.py` commits `extracted_data` with `commit_with_key_rollback` (a `context.update` that overwrites existing keys). `after_transition` does commit: it updates `instance.context`, records provenance, mutates `extraction_response` and runs CONTEXT_UPDATE handlers. `engine/turn/pass1.py` calls it only when a transition occurred and the context has no `agent_trace` key.

`ConversationPass1(services)` is internal but unit tests call its private methods directly.

Members of `_PipelineServices` this package reads: `get_state`, `fsm_resolver`, `llm_for`, `role_for`, `role_label`, `_apply_context_scope`, `_build_classifier_context`, `_get_classifier`, `execute_handlers`, `data_extraction_prompt_builder`, `field_extraction_prompt_builder`.

## Data shapes

- `DataExtractionResponse`: `extracted_data`, `confidence`, `rejected_corrections` (corrections the user asked for that were not applied, for Pass 2), `extraction_failed` (the bulk call raised).
- Confidence of the response: minimum over valid per-field results (0.0 if none) on the main path; `0.8` for a bulk-only pass that found data; `1.0` for a bulk-only pass that found nothing.
- `_PassState`: `configs`, `cfg_by_name`, `memo`, `extracted`, `field_values`, `confidences`, `rejected`, `bulk_failed`.
- Null-result memo: `dict[(field_name, system_prompt + "|" + message), FieldExtractionResponse]`, per data extraction, Ollama models only.
- Provenance: `context.metadata[PROVENANCE_METADATA_KEY]`, key to value digest.
- Classification record: written by `_record_classification_result` per field, with `context_snapshot` when the config has `context_keys`.

## Invariants and constraints

- The async body is the one body. `_execute_data_extraction` and `_extract_after_transition` are `run_sync` wrappers. `ConversationExecutor.extract` and `after_transition` stay sync routes; do not fold them into `run_sync(self.aextract(...))` (D-012).
- Do not keep a pipeline or cached machinery on `ConversationExecutor`; it is shared by all pipelines and threads (D-030).
- Nothing under `engine/kinds/` imports `engine/turn/`, including under `TYPE_CHECKING`.
- `handler_only_names` keys get no field config and are dropped from bulk results. Classification is filtered only by `result_key_names`, so an author-listed `handler_only_keys` entry stays classifiable in Pass 1 and after a transition (52ce5464/D-002).
- `_classification_configs` is the one classification filter for Pass 1, its retry and the post-transition pass. It filters by name only and never by whether the key is set.
- Already-set keys, by channel:
  - First field pass: a config runs only if its key is `None` or absent, whoever set the value. For agent-managed context (`agent_trace` present) a stored `[]` or `{}`, including a handler-seeded one, also counts as unset and is re-extracted. The retry loop does not apply the empty-container rule.
  - Pass 1 classification: the first run has no already-set check. Every eligible config is classified on every Pass 1 and a stored intent overwrites the current value, including one set by a handler or the host. A discarded or soft-failed result writes nothing. Only the retry loop is limited to required, unset configs.
  - Bulk-only pass: unset keys only.
  - Additive bulk pass: a set key changes only through the `correct` verdict below.
  - Post-transition: missing-field and classification asks cover only keys that are absent or `None`.
- Overwrite rule (`_bulk_verdict`): an unset key is added. A set key is skipped with no user message, for agent-managed context, or when the value is equal ignoring case and whitespace. A configured key whose stored value matches its provenance digest is corrected. Otherwise the value is `reject` only if it is at least 3 characters and appears as a whole token in the user message; else skip.
- In the additive bulk pass a key already extracted this turn is left alone, and in a non-agent FSM a classification-owned key is never filled by bulk.
- A config-covered bulk value is validated at confidence 1.0 before the verdict.
- A retried field is seeded only with this turn's field values of configs listed before it.
- `user_message=None` stays `None` on every request, never `""`. A message-free bulk prompt renders context only through `_apply_context_scope` and `build_extraction_source_sections`; never dump `context.data` into it.
- A field with `context_keys` reads `context.data` scoped by the state's `read_keys` first and then narrowed; a field without reads `get_user_visible_data()`, scoped. The state's role is passed to the same helper.
- Field and bulk calls use `services.llm_for(instance, state)` under `role_scope(services.role_label(...))`. The classifier uses `services._get_classifier`, never `llm_for`.
- `llm_for` is called outside the `try` blocks, so a role the catalog cannot serve raises in Pass 1 instead of becoming a failed field or bulk pass.
- Field values and validation reasons are logged only through `redact_context` (e2f26d0e/D-004).
- Bulk correction is allowed only while the stored value still matches the recorded provenance digest. Provenance is recorded only for values this pipeline committed, so a handler or `update_context` value that differs from the recorded extraction is not correctable by bulk. This protection does not extend to Pass 1 classification.
- Post-transition: `after_transition` runs after any transition that fired, an explicit self-loop included. The missing-field ask (target state's config keys that are absent or `None`) needs no state change. A revisit re-run needs a state change, `extraction_instructions`, no `classification_extractions` on the new state, and at least one config-covered key that is set and has provenance. Classification asks run only on a state change.

## Dependencies

- `fsm_llm.aio` (`run_sync`, `acall`): sync and async dual mode.
- `fsm_llm.runtime` (`allm_call`, `emit`, `current_scope`, `visible_entries`, `warn_on_failure`, `EventType`): event log scopes and records.
- `fsm_llm.core.definitions`, `core.coerce`, `core.expressions.as_float`, `core.redaction`, `core.state_kinds.kind_of`.
- `fsm_llm.context` (`clean_context_keys`, `record_cut_off`, `was_cut_off`), `fsm_llm.context.layout.sanitize_text_for_prompt`.
- `fsm_llm.handlers` (`HandlerTiming`, `HandlerExecutionError`), `fsm_llm.llm.purpose.role_scope`, `fsm_llm.llm.ollama.is_ollama_model`.
- `fsm_llm.constants`, `fsm_llm.logging`, sibling modules `..base`, `..records`, `..services`.

## Failure modes

| Failure | Result |
| --- | --- |
| `extract_field` call raises | WARNING, invalid `FieldExtractionResponse` with `value=None`; the turn continues |
| Value fails confidence, coercion or `validation_rules` | `is_valid=False`; not stored. A confidence of exactly 0.0 is always rejected. A value equal to the field name, `field_name` or `value` is rejected as model confusion |
| `extract_bulk_data` call raises (including a cut reply that is not valid JSON) | WARNING, `_BulkFailed()`, response has `extraction_failed=True` |
| Field reply cut at `max_tokens` | `record_cut_off(instance, field=...)`; a cut bulk reply that still parses is committed and not recorded |
| `ClassificationError` on a `required` config | Re-raised as `ClassificationError` (in the post-transition pass the broad `except Exception` then swallows it) |
| `ClassificationError` on an optional config | WARNING, that entry is skipped. No other exception type is soft-failed here |
| Non-fallback intent below `confidence_threshold` | WARNING, discarded, nothing written for the key |
| Other exception in the post-transition extraction | WARNING, swallowed |
| `HandlerExecutionError` in the post-transition pass | Propagates; the transition is already committed and is not rolled back |

## Working here

- Read the `# DECISION` anchors beside the code before editing it. Keep anchor tokens with their code when moving it; `tests/test_fsm_llm_regression/test_decision_anchor_multiset.py` counts them.
- A method one mixin calls on another must be declared in `surface.py` for mypy.
- Do not call the Pass-1 methods from the kind-agnostic pipeline code; `tests/test_fsm_llm/test_executors.py` pins who reads them and which modules this package holds.
- Change which keys get minted in `KindSpec.minted_keys`, not in `_build_field_configs_from_state`; the flow analyses read the same hook.
- A new field type needs a coercer in `_TYPE_COERCERS` that raises `ValueError` or `TypeError` on bad input, since that is what `_validate_field_extraction` catches.
- `_abulk_extract_from_instructions` keeps a 4-argument signature (tests spy on it); signal failure with `_BulkFailed`, not a tuple or out-parameter.
- Test from the git root with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_bulk_extraction.py \
  tests/test_fsm_llm/test_bulk_verdict.py \
  tests/test_fsm_llm/test_multipass_extraction.py \
  tests/test_fsm_llm/test_typed_field_extraction.py \
  tests/test_fsm_llm/test_extraction_retry_seed.py \
  tests/test_fsm_llm/test_classification_extractions.py \
  tests/test_fsm_llm/test_executors.py
make lint
make type-check
make lint-imports
```
