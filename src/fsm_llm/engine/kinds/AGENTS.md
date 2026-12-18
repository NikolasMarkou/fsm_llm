# kinds

Path: `src/fsm_llm/engine/kinds`
Purpose: State executors (what each state kind does in Pass 1 of a turn) and the engine-side seams for call targets, tools and child frames of the FSM-LLM engine.

## Scope

- In: `StateExecutor` and its bases, the executor registry, the executors of the kinds `conversation`, `llm`, `call`, `parallel`, `wait`, call records and inputs, target and primitive resolution Protocols, frame program types, per-frame bindings, records shared with the turn.
- Not here: the turn driver, commit of Pass 1 data, transitions, Pass 2 (`src/fsm_llm/engine/turn/`); everything `settle` does after the turn (pushes and pops, approvals, notices and the inbox) (`src/fsm_llm/engine/api/`); the manager (`src/fsm_llm/engine/fsm/`); the static `KindSpec` registry and definition models (`src/fsm_llm/core/state_kinds.py`, `src/fsm_llm/core/definitions/`); `ExecutableRegistry`, `ToolExecutable`, `Runner` (`src/fsm_llm/engine/executables/`); `ToolRegistry` (`src/fsm_llm/tools/`); the frame programs themselves (`src/fsm_llm/agents/frames.py`, `src/fsm_llm/synthesis/host.py`).
- Terms: a *kind* is what a state does in Pass 1, chosen by which config field the state holds (`llm`, `call`, `parallel`, `wait`, else `conversation`). *Settle* is the step in `engine/api/` that applies a `call`, `parallel` or `wait` record after the turn committed. A *frame* is a child FSM pushed on a conversation's stack. A *primitive* is a tool applied in place. A *record* is the dict a kind writes at its state's `result_key`.
- Child package `conversation/` (`src/fsm_llm/engine/kinds/conversation/`): Pass 1 of the default kind. Exports `ConversationExecutor` only; five mixins over `_PipelineServices`. Summarized in its own section below.

## Architecture

```mermaid
flowchart TD
    P[engine/turn/pass1.py] -->|executor_for state, executors| R[registry.py]
    R --> C[conversation/ ConversationExecutor]
    R --> L[llm.py LLMExecutor]
    R --> CA[call.py CallExecutor]
    R --> PA[parallel.py ParallelExecutor]
    R --> W[wait.py WaitExecutor]
    C -->|field, classification, bulk model calls| D[DataExtractionResponse]
    L -->|one LLMInterface.complete| D
    CA -->|running request or failed record| D
    PA -->|running or failed record| D
    W -->|running record, optional deadline| D
    D -->|turn commits| S[settle in engine/api/]
    S -->|frame| SF[calls.py, call_push.py, eval_run.py]
    S -->|spawn| SS[spawn_run.py]
    S -->|primitive| SP[primitive_run.py, primitive_approval.py]
    S -->|parallel| SPA[parallel_run.py, parallel_spawn.py]
    S -->|wait| SW[notices.py settle_wait]
    CA -.-> T[targets.py, primitives.py, call_inputs.py, call_records.py]
    PA -.-> T
    B[bindings.py FrameBindings] -.->|scope_for conversation_id| CA
    B -.-> PA
```

Class hierarchy: `StateExecutor` <- `AsyncExtractExecutor` (sync `extract` = `run_sync(aextract)`) <- `AsyncExecutor` (also sync `after_transition` = `run_sync`) <- `RecordExecutor`. `LLMExecutor` is an `AsyncExtractExecutor`; `CallExecutor`, `ParallelExecutor`, `WaitExecutor` are `RecordExecutor`s; `ConversationExecutor` subclasses `StateExecutor` directly with its own sync route.

`RecordExecutor` runs the same shape for `call`, `parallel` and `wait`. `aextract`: if the value at `config.result_key` belongs to the state, return empty data; else `_decide`. `aafter_transition` (arrival): the same skip, else `_decide` and `commit_arrival`, so the end-of-turn settle of the entering turn applies the record. A subclass sets `_field` (the `State` attribute holding its config), `_who` (refusal text) and `_decide`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Package contract docstring, re-exports | `ParallelExecutor` and `WaitExecutor` are not re-exported; import from their modules |
| `base.py` | `StateExecutor`, `AsyncExtractExecutor`, `AsyncExecutor`, `RecordExecutor` | Default `aextract` offloads sync `extract` through `aoffload` (f150ec28/D-003) |
| `registry.py` | Module table (`NameRegistry("state_kinds")`), `check_executors`, `executor_for`, `register_executor`, `ExecutorsArg` | Anchors d454fd62/D-026, baa37f40/D-041 |
| `services.py` | `_PipelineServices` Protocol | Add a member only when an executor reads it |
| `conversation/` | Conversation-kind Pass 1 and post-transition extraction | Stateless singleton executor; builds `ConversationPass1(pipeline)` per call |
| `llm.py` | `LLMExecutor`, `aturn`/`turn` | Request is `system(instructions)` (plus the one `<role>` section of a role-wearing state, and the one `extract` instruction of an `extract` turn) plus a copy of the transcript, nothing else (944e2692/D-021); an `extract` turn writes the reply's JSON keys to their context keys |
| `call.py` | `CallExecutor`, `write_call_request`, `write_primitive_request`, `write_eval_request` | Emits `executable/resolve` when a run scope is bound. A code-backed `pattern` target and `preserve_history`/`spawn` on a call to a tool are refused `push_failed`; a role on a call to a frame or to a tool is served by `settle` |
| `call_records.py` | Record builders, ownership tests, value caps, `commit_arrival`, `chosen_target` | Anchors baa37f40/D-025, e2f26d0e/D-049. Import from here, not through `call.py` |
| `call_inputs.py` | `call_inputs`, `filter_caller_inputs`, `InputSide` | The one input reader and the one caller-input filter |
| `parallel.py` | `ParallelExecutor`, `branch_plan`, `Branch`, `Plan`, `JoinTally`, `applications`, `has_run_branch`, `parallel_problem`, `PARALLEL_MODE` | `branch_plan` is the one branch derivation; `settle` re-runs it and applies each tool branch's `role` (`api/parallel_run._branch_roles`) |
| `wait.py` | `WaitExecutor`, `WAIT_MODE`, `now`, `deadline_of`, `expired` | `now()` is the one wait clock; tests bind `time` of this module |
| `targets.py` | `TargetResolver`, `ResolvedTarget`, `PrimitiveResolver`, `ResolvedPrimitive`, `EvalScope`, `RoleBinding`, `role_binding`, `tighter`, `check_targets`, `non_frame_kind` | `ResolvedTarget.mode` can only be `frame` |
| `primitives.py` | `ToolSource`, `ToolTargets`, resolution, narrowing, private tools, approval flag read, input schema check | Anchors e2f26d0e/D-050, e2f26d0e/D-014. Loaded by `import fsm_llm`: must not import `fsm_llm.tools` or `fsm_llm.policy` |
| `frames.py` | `FrameProgram`, `OpenFrame`, `FrameView` Protocols; `FrameResult`, `FrameEnd`, `PushPlan`, `FrameRefusedError`, `admitted`, `private_steps_of` | Implemented outside tests by `fsm_llm.agents.frames` and `fsm_llm/synthesis/host.py` (`SynthesisRegistry.build`, `_CompileFrame`); change a Protocol member with both |
| `bindings.py` | `FrameBindings`: `frames`, `ambient`, `eval_scopes` tables keyed by conversation id | Owned by `MessagePipeline` as `self.bindings`; write only through `bind` and `drop` |
| `records.py` | Provenance digests, classification records, `_CLASSIFICATION_SOFT_FAIL_EXCEPTIONS`, `_is_agent_managed`, `_json_native_values` | Shared with `engine/turn/` |

Files of `conversation/`:

| File | Role | Notes |
| --- | --- | --- |
| `executor.py` | `ConversationExecutor`, `ConversationPass1` (the five mixins combined, bound to one pipeline) | Anchors d454fd62/D-030 (no stored pipeline) and f150ec28/D-012 (sync and async routes) |
| `extraction.py` | `ConversationExtractionMixin`, `_PassState`, `_bulk_verdict`, `_handler_only_keys`, `_classification_configs` | `_bulk_verdict` is pure and returns `add`, `correct`, `reject` or `skip` |
| `bulk.py` | `ConversationBulkMixin._abulk_extract_from_instructions`, `_BulkFailed` | `_BulkFailed` is an empty falsy `dict` subclass marking a call that raised |
| `fields.py` | `ConversationFieldsMixin`, `_TYPE_COERCERS`, `_validate_field_extraction` | Coercers: `int`, `float`, `bool`, `str`, `list`, `dict`; `any` is not coerced |
| `classification.py` | `ConversationClassificationMixin`, `_record_out_of_scope` | One classifier call per config; emits `EventType.INTENT_OUT_OF_SCOPE` when a run scope is bound |
| `post_transition.py` | `ConversationPostTransitionMixin` | Revisit re-run, missing-field ask, unset-classification ask |
| `surface.py` | `_ConversationSurface` | mypy-only declarations of `_services` and cross-mixin methods; empty at run time |

## Public interface

Nothing is exported from `fsm_llm`. `fsm_llm.engine.kinds.__all__`: `CallExecutor`, `ConversationExecutor`, `ExecutorsArg`, `LLMExecutor`, `StateExecutor`, `check_executors`, `executor_for`, `register_executor`.

`StateExecutor` contract:

- `kind: str | None`: name used by the list form of `executors=`.
- `cleans_extracted: bool`: when true the turn runs `clean_context_keys` on the data before commit. False for `llm` and all `RecordExecutor` kinds.
- `extract(pipeline, instance, user_message: str | None, conversation_id: str, state: State) -> DataExtractionResponse`; must set `instance.last_extraction_response` and take no snapshot. May raise `LLMResponseError`.
- `after_transition(pipeline, instance, user_message, conversation_id, extraction_response, previous_state: str | None, new_state: State) -> None`. The turn calls it once after a transition into a state of the kind, never for an agent-managed FSM (context holds `agent_trace`).
- `aextract`, `aafter_transition`: async twins. The defaults run the sync method on a worker thread.

Registry:

- `executor_for(state, executors=None) -> StateExecutor`: per-pipeline map, then module table, then the `conversation` entry of both, then the built-in conversation executor. A kind whose spec has `requires_executor` gets no fallback and raises `MissingExecutorError`.
- `check_executors(executors) -> Mapping[str, StateExecutor]`: read-only copy. `TypeError` for a bad shape or entry, `ValueError` for an unknown kind, `NameCollisionError` for a kind named twice in a list.
- `register_executor(kind_name, executor) -> None`: process-wide add or replace; one instance cannot serve two kind names.

Seams used by `engine/api/`, `engine/executables/` and agents:

- `call_inputs(config: CallApplication, data, *, copy_values=False) -> dict | None`: `None` means an input is missing.
- `filter_caller_inputs(inputs, *, side: InputSide, source: str, owned=(), definition=None, outputs=(), declared_inputs=(), warn=True) -> dict`.
- `branch_plan(config, data, resolver, tools, *, conversation_id) -> Plan | Reason`.
- `chosen_target(config, data) -> str | None`.
- `resolve_primitive(resolver, tools, name, *, conversation_id=None) -> ResolvedPrimitive | None`: raises `NameCollisionError`; `primitive_or_none` returns `None` instead.
- `narrow_scope(resolver, tools, allow: frozenset[str], *, frames=False) -> (resolver, tools)`.
- `FrameBindings.scope_for(conversation_id, targets, tools) -> (resolver, tools)`.
- `check_targets`, `check_tools`, `check_approver`: the checks of `targets=`, `tools=`, `approver=` (`TypeError` on a bad shape).

`ConversationExecutor` (`kind = "conversation"`): `extract`, `after_transition` and their `a` twins with the base signatures. `extract` ignores its `state` argument and reads the state from `services.get_state(instance, conversation_id)`. It returns the response and does not commit it (the turn commits `extracted_data`); `after_transition` does commit (context update, provenance, CONTEXT_UPDATE handlers) and may mutate `extraction_response`.

Members of `_PipelineServices` read by the conversation package: `get_state`, `fsm_resolver`, `llm_for`, `role_for`, `role_label`, `_apply_context_scope`, `_build_classifier_context`, `_get_classifier`, `execute_handlers`, `data_extraction_prompt_builder`, `field_extraction_prompt_builder`. The call executor also reads `scope_for` and `fsm_resolver` (for the role table), the parallel executor `scope_for`; the llm executor reads `role_for`, `role_label` and `llm_for`, and `scope_for` when the state names `functions`.

## Data shapes

Records at a state's `result_key`, all stamped with `state` (the id of the state that wrote them):

| Kind and case | Record |
| --- | --- |
| `llm` | `{kind, text, calls, status, state}` plus `reason` and `value` only when set; `malformed` is `failed/malformed_output` |
| `call` refused | `{status: failed, state, reason, target, template_identity, instance_identity}` |
| `call` frame or spawn request | `{status: running, state, target, template_identity, instance_identity, mode: frame or spawn, request}`; plus `program: true` for a program target |
| `call` primitive request | same with `mode: primitive`, `instance_identity: None` |
| `call.eval` request | `mode: frame`, `target: None`, no `request` |
| `parallel` | `{state, status: running or failed, mode: parallel}` plus `reason` when failed |
| `wait` | `{state, status: running, mode: wait}` plus `deadline` (epoch seconds) when `timeout_seconds` is set |
| one parallel branch entry | `{status, reason, value}` plus `truncated: true` when cut (`branch_entry`) |

`request`: `{target, inputs, max_steps, max_seconds}`; an input over 2000 characters of JSON is a marker, an input under a secret-looking name is `<redacted>`.

Caps: `MAX_RETURN_VALUE_CHARS = 8_000` (value in a record), `MAX_PRIMITIVE_RETURN_CHARS = 1_000_000` (value merged through `returns`; `branch_value_limit(count)` shares it between branches).

`InputSide`: `IN_PROCESS` drops only `owned`; `REMOTE` also drops internal-prefixed names; `FRAME` also drops secret-looking names, the callee's result keys (and their first dot segment) and, unless the callee declares them as inputs, its `outputs` and `handler_only_keys`.

Conversation package:

- `DataExtractionResponse`: `extracted_data`, `confidence`, `rejected_corrections` (user corrections not applied, for Pass 2), `extraction_failed` (the bulk call raised). Confidence: minimum over valid per-field results (0.0 if none) on the main path; `0.8` for a bulk-only pass that found data; `1.0` for a bulk-only pass that found nothing.
- `_PassState`: `configs`, `cfg_by_name`, `memo`, `extracted`, `field_values`, `confidences`, `rejected`, `bulk_failed`. The null-result memo is `dict[(field_name, system_prompt + "|" + message), FieldExtractionResponse]`, per extraction, Ollama models only.
- Provenance: `context.metadata[PROVENANCE_METADATA_KEY]`, key to value digest. Classification record: `context.metadata`, per field, with `context_snapshot` when the config has `context_keys`.

## Invariants and constraints

- This package imports no `engine.turn`, `engine.fsm`, `engine.api` or `engine.session` (`.importlinter` contract `engine-kinds-imports-no-turn-or-manager-or-api`). The contract does not see `TYPE_CHECKING` imports; `tests/test_fsm_llm/test_executors.py` scans for them.
- `call`, `parallel` and `wait` executors make no model call and run nothing in Pass 1 or on arrival. They only write a record, which rolls back with the turn. Side effects belong to `settle`.
- `settle` re-derives target, inputs, budgets and role from the parent's own definition and context. A record is evidence, never an instruction. A role is read from the definition's roles table (`role_binding`), never from a record.
- Skip-if-set is by ownership: `record_belongs(record, state_id)` is true for a dict whose `state` equals the id or is absent. Do not skip on any non-None value and do not add a second ownership rule (baa37f40/D-025). Blanking on re-entry uses the stricter `is_own_record` and happens in the turn, not here.
- An `llm` state skips whenever its `result_key` is non-None, and makes no call on arrival.
- A tool turn of an `llm` state needs a user message in its transcript; an unpaired transcript is refused, never trimmed (944e2692/D-021, D-029, D-039).
- A kind with `requires_executor` must not fall back to conversation (baa37f40/D-041). Do not register a kind as an alias of the built-in conversation executor (d454fd62/D-026).
- Module table is process-wide; the `executors=` map belongs to one pipeline and is never written after construction.
- A custom executor with only sync methods keeps running on its worker thread after a cancel and may write into the live instance. A subclass of `ConversationExecutor` or `LLMExecutor` that overrides only a sync method is bypassed in async mode; override the `a` twin too.
- One namespace for tools and executables: a name that is both is refused (`NameCollisionError`, or `unknown_target`). `resolve_target` is never widened to return a primitive; a tool is never a frame.
- `needs_approval` is true if either the resolved primitive or the source that runs the tool flags it, and true when the source cannot answer (e2f26d0e/D-050). Approval itself is decided in `settle`, not here: a `call` state to a tool may ask the host's approver (`engine/api/primitive_approval.py`), a `parallel` state asks it per tool branch (`engine/api/parallel_run.py`), and ends `failed/approval_required` only when the `aggregate` tool is flagged or the approver has a policy.
- Narrowing (ambient role tools, evaluated-graph allow-list) never widens a scope. A role's `tools` bound tools only; an `EvalScope` bounds executables too (`frames=True`). A program's private step stays only when every host tool it runs is allowed (`admitted`). A role a `parallel` tool branch wears narrows the branch's name and adds its approval in `api/parallel_run._branch_roles`; a run branch wears it through the `Runner`.
- Private primitives stay in their own registry and dispatch by name, private first (e2f26d0e/D-014).
- `filter_caller_inputs` is the one filter with three sides. Do not merge the sides or default `side` (e2f26d0e/D-012).
- A merged parallel value is cut only when the whole list is over the cap, per-branch before the join, and a cut is marked `truncated` (e2f26d0e/D-049).
- Classifier soft failure is exactly `ClassificationError` (`records._CLASSIFICATION_SOFT_FAIL_EXCEPTIONS`); do not widen it or inline a second tuple.
- Classification records live in `context.metadata`, written copy-on-write (8a03483a/D-005).

Conversation package:

- The async body is the one body: `_execute_data_extraction` and `_extract_after_transition` are `run_sync` wrappers. `ConversationExecutor.extract` and `after_transition` stay sync routes; do not fold them into `run_sync(self.aextract(...))` (D-012). Keep no pipeline or cached machinery on the executor: it is shared by all pipelines and threads (D-030).
- Keys in the definition's `handler_only_keys` get no field config and are dropped from bulk results. Classification is filtered only by `result_key_names`, so an author-listed `handler_only_keys` entry stays classifiable (52ce5464/D-002). `_classification_configs` is the one classification filter (Pass 1, its retry, the post-transition pass); it filters by name, never by whether the key is set.
- Already-set keys, by channel:
  - First field pass: a config runs only if its key is `None` or absent, whoever set the value. With `agent_trace` in the context a stored `[]` or `{}` also counts as unset. The retry loop does not apply the empty-container rule.
  - Pass 1 classification: no already-set check; every eligible config runs on every Pass 1 and a stored intent overwrites the current value, including one set by a handler or the host. A discarded or soft-failed result writes nothing. Only the retry loop is limited to required, unset configs.
  - Bulk-only pass (no field or classification config): unset keys only.
  - Additive bulk pass: a set key changes only through the `correct` verdict.
  - Post-transition: missing-field and classification asks cover only keys that are absent or `None`.
- `_bulk_verdict`: an unset key is `add`. A set key is `skip` with no user message, for agent-managed context, or when the value equals the stored one ignoring case and whitespace. A configured key whose stored value matches its provenance digest is `correct`. Otherwise `reject` only if the value is at least 3 characters and appears as a whole token in the user message, else `skip`. Provenance is recorded only for values this pipeline committed, so a handler or `update_context` value is not correctable by bulk; this does not cover Pass 1 classification.
- In the additive bulk pass a key already extracted this turn is left alone, and in a non-agent FSM a classification-owned key is never filled by bulk. A config-covered bulk value is validated at confidence 1.0 before the verdict. A retried field is seeded only with this turn's values of configs listed before it.
- `user_message=None` stays `None` on every request, never `""`. A message-free bulk prompt renders context only through `_apply_context_scope` and `build_extraction_source_sections`; never dump `context.data` into it. A field with `context_keys` reads `context.data` scoped by the state's `read_keys` first and then narrowed; a field without reads `get_user_visible_data()`, scoped. The state's role goes to the same helper.
- Field and bulk calls use `services.llm_for(instance, state)` under `role_scope(services.role_label(...))`. The classifier uses `services._get_classifier`, never `llm_for`. `llm_for` is called outside the `try` blocks, so a role the catalog cannot serve raises in Pass 1.
- Field values and validation reasons are logged only through `redact_context` (e2f26d0e/D-004).
- Post-transition: `after_transition` runs after any transition that fired, an explicit self-loop included. The missing-field ask needs no state change. A revisit re-run needs a state change, `extraction_instructions`, no `classification_extractions` on the new state, and at least one config-covered key that is set and has provenance. Classification asks run only on a state change.

## Dependencies

- `fsm_llm.core`: `definitions` (models, errors, `form_record`, limits), `codes` (`Status`, `Reason`), `state_kinds` (`kind_of`, `get_kind`), `names` (`NameRegistry`, `NameCollisionError`), `expressions.evaluate_logic` (and `as_float` in `conversation/`), `coerce`, `redaction` (`REDACTED`, `redact_context`).
- `fsm_llm.aio`: `run_sync`, `acall`, `aoffload`.
- `fsm_llm.context`: `commit_with_key_rollback`, `record_cut_off`, `was_cut_off`, `clean_context_keys`, `filtering`, prompt builder types, `layout.sanitize_text_for_prompt`.
- `fsm_llm.handlers` (`HandlerTiming`, `HandlerExecutionError`), `fsm_llm.llm` (`LLMInterface`, `check_tool_transcript`, `purpose`, `ollama.is_ollama_model`), `fsm_llm.runtime` (`emit`, `allm_call`, `current_scope`, `to_jsonable`, `warn_on_failure`, `EventType`), `fsm_llm.constants`, `fsm_llm.logging`.
- `fsm_llm.engine.classification.Classifier` (type in `services.py`), `fsm_llm.engine.roles.AmbientRole` (type only, in `bindings.py`).
- No third-party package besides pydantic (`ValidationError` in `llm.py`).

## Failure modes

| Case | Result |
| --- | --- |
| `call` state, pipeline has no resolver | `MissingExecutorError` |
| `call` target unknown, outside `choose.targets` with no `fallback`, or a tool/executable name collision | final record `failed/unknown_target` |
| `call` target is a code-backed pattern | final record `failed/push_failed` plus a WARNING naming the kind |
| `call` to a tool with `preserve_history` or `spawn`; `spawn` of a program (agent) frame | final record `failed/push_failed` (a role on a tool call is not refused here: `settle` narrows by its `tools` and asks its `approval`) |
| `call` to a tool with no tool source | final record `failed/unknown_target` |
| `call` input missing or not fitting the tool schema | final record `failed/inputs_missing` |
| `parallel` with no tool source and no run branch | final record `failed/unknown_target` |
| `parallel` `map.over` not a list or over `PARALLEL_MAX_BRANCHES` (64) items | final record `failed/inputs_missing` |
| `parallel` branch that cannot run | `Branch.reason` set; the other branches still run. An `aggregate` that is no tool fails the whole plan |
| `llm` transcript invalid, response format missing, provider failure, interface without `complete` | `LLMResponseError`; nothing is committed |
| State handed to an executor without its config | `FSMError` |
| CONTEXT_UPDATE handler fails while committing an arrival record | WARNING, only the record keys are rolled back |
| Conversation field call raises | WARNING, invalid `FieldExtractionResponse` with `value=None`; the turn continues |
| Conversation value fails confidence, coercion or `validation_rules` | `is_valid=False`, not stored; a confidence of exactly 0.0 is always rejected; a value equal to the field name, `field_name` or `value` is rejected as model confusion |
| Conversation bulk call raises (a cut reply that is not valid JSON included) | WARNING, `_BulkFailed()`, response has `extraction_failed=True` |
| Conversation field reply cut at `max_tokens` | `record_cut_off(instance, field=...)`; a cut bulk reply that still parses is committed and not recorded |
| `ClassificationError` on a `required` classification entry | Re-raised and fails Pass 1; on an optional entry a WARNING and the entry is skipped; no other exception type is soft-failed; in the post-transition pass the broad `except Exception` swallows it either way |
| Non-fallback intent below `confidence_threshold` | WARNING, discarded, nothing written; the fallback intent is stored at any confidence |
| Other exception in the post-transition extraction | WARNING, swallowed |
| `HandlerExecutionError` in the post-transition pass | Propagates; the transition is already committed and is not rolled back |

## Working here

- Read the `# DECISION` anchors beside the code before editing. Keep anchor tokens with their code when moving it (`tests/test_fsm_llm_regression/test_decision_anchor_multiset.py`).
- New state kind: add its `KindSpec` in `src/fsm_llm/core/state_kinds.py`, add an executor here (a result-record kind subclasses `RecordExecutor` and defines `_field`, `_who`, `_decide`), register it in `registry.py`, and add the settle side in `engine/api/` if it has one. Do not test a kind's config fields in kind-agnostic pipeline code.
- A helper needed by both an executor and `engine/turn/` goes here; a helper only the turn uses goes in `engine/turn/records.py`.
- A new thing an executor needs from the pipeline is a new member of `_PipelineServices`.
- Import private names from their defining module; patch strings aim at the module that performs the lookup, never at this package.
- A method one conversation mixin calls on another must be declared in `conversation/surface.py` for mypy.
- Change which keys the conversation kind mints in `KindSpec.minted_keys`, not in `_build_field_configs_from_state`; the flow analyses read the same hook. A new field type needs a coercer in `_TYPE_COERCERS` that raises `ValueError` or `TypeError` on bad input.
- `_abulk_extract_from_instructions` keeps a 4-argument signature (tests spy on it); signal failure with `_BulkFailed`, not a tuple or out-parameter.
- Test from the git root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_executors.py \
  tests/test_fsm_llm/test_executor_map.py \
  tests/test_fsm_llm/test_required_executor.py \
  tests/test_fsm_llm/test_llm_state.py \
  tests/test_fsm_llm/test_call_executor.py \
  tests/test_fsm_llm/test_call_settle.py \
  tests/test_fsm_llm/test_caller_inputs.py \
  tests/test_fsm_llm/test_target_resolver.py \
  tests/test_fsm_llm/test_one_graph_parallel.py \
  tests/test_fsm_llm/test_wait_engine.py \
  tests/test_fsm_llm/test_bulk_extraction.py \
  tests/test_fsm_llm/test_bulk_verdict.py \
  tests/test_fsm_llm/test_multipass_extraction.py \
  tests/test_fsm_llm/test_typed_field_extraction.py \
  tests/test_fsm_llm/test_extraction_retry_seed.py \
  tests/test_fsm_llm/test_classification_extractions.py
make lint
make type-check
make lint-imports
```
