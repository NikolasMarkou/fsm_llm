# core/definitions

Path: `src/fsm_llm/core/definitions`
Purpose: Pydantic models and pure load-time rules of the FSM language (states, transitions, state-kind configs, roles, extraction, classification), the core exceptions, the pass request/response models, and the executable envelope format.

This is the package `fsm_llm.core.definitions`, the data-model child of `fsm_llm.core`, the bottom layer of the `fsm_llm` package (a Python framework for stateful conversational AI: JSON-defined finite state machines, "FSMs", driven by an LLM). A document that loads here is a valid FSM; the engine in `src/fsm_llm/engine/` runs it.

## Scope

In: the document shape of an FSM definition and what makes it load; runtime data models (`FSMContext`, `Conversation`, `FSMInstance`, `AdvanceResult`); LLM wire models (`CompletionRequest`, `CompletionResponse`, `LLMUsage`); the core exception hierarchy; the template expander; the JSON patch applier; the executable envelope with its identities and instantiation.

Not here: running anything. State executors and turns are in `src/fsm_llm/engine/`; the kind registry (`KindSpec`, `kind_of`, `KINDS`) is `core/state_kinds.py`; the result-edge rule is `core/kind_call.py`; JsonLogic evaluation is `core/expressions/`; the validator and the executable V2 to V7 checks are `core/verify/`; file loading is `core/loaders.py`. No module here makes a model call or resolves a tool, target or role name to an object.

## Architecture

Load path of `FSMDefinition(**dict)`:

```mermaid
flowchart TD
    A[raw dict] --> B{top-level template key?}
    B -- yes, caller runs it first --> C[expand.expand_document]
    B -- no --> D
    C --> D["FSMDefinition before-validator _read_older_shape"]
    D --> E["legacy.read_older_definition: completion to llm, only for an explicit version below 5.0"]
    E --> F["synthesize_form.expand_synthesize_states: a synthesize state becomes 4 states"]
    F --> F2["retry_form.expand_retry_states: a retry state becomes the call, a gate and (with a backoff) a deadline wait"]
    F2 --> G["State validators: _refuse_removed_fields, extraction rules, state_kinds.state_problem, arrival_state_problem"]
    G --> H["validate_fsm_structure: initial state, ids, targets, terminal, reachability"]
    H --> I["_check_kind_rules, arrival_problem, transcript_return_problem, role_problem"]
    I --> J["schema.newer_fields: one WARNING per object"]
    J --> K[loaded FSMDefinition]
```

`FSMDefinition` does not expand templates; `core/loaders.expand_if_template` calls `expand_document` before construction.

Executable envelope path:

```mermaid
flowchart TD
    A[JSON document] --> B["executable.parse_executable: V1"]
    B --> C{body.extends?}
    C -- yes --> D["executable_preset.resolve_extends to a flat document"]
    C -- no --> E
    D --> E["executable_instance.instantiate_envelope"]
    E --> F["pattern: resolve_options, apply_variants, substitute_variables, expand_with_options"]
    E --> G["other labels: substitute_variables on body.fsm"]
    F --> H[FSMDefinition + record]
    G --> H
```

Module import order (low to high): `limits`, `schema`, `errors`, `transition`, `extraction`, `call_eval`, `kinds`, `arrival`, `role`, `parallel`, `wait`, `state`, `fsm`; the `executable*` modules and `expand` sit above `fsm` and `fsm` never imports them.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | The one eager import surface, static `__all__` | Does not import `executable*`, `expand`, `call_chain` or `synthesize_form` at load; import those by module name |
| `fsm.py` | `FSMDefinition`, `FSMContext`, `Conversation`, `FSMInstance`, `fsm_id_of`, `definition_canonical`, `definition_digest`, `sorted_json_digest`, `reachable_from`, `handler_only_names`, `result_key_names`, the three structure-message helpers | `sorted_json_digest` is the one identity recipe (definitions, templates, envelopes) |
| `state.py` | `State` | `State.kind` is a plain property over `kind_of`, never a field |
| `transition.py` | `Transition`, `TransitionCondition`, `TransitionOption`, `check_logic_operators`, `logic_referenced_keys`, `logic_has_unresolvable_reads`, `logic_has_extra_negation_operands`, `logic_model_reads` | One traversal (`_walk_logic_scoped`) serves load checks and key analysis |
| `kinds.py` | `ContextScope`, `SynthesizeConfig`, `CallTargetsFrom`, `CallChoose`, `CallApplication`, `CallStateConfig`, `SpawnInboxEntry`, `checked_public_names`, `is_public_result_key`, `check_result_key`, `check_record_keys`, `transcript_return_problem`, `RESERVED_KEY_NAMES` | The `llm` config moved to `llm_state.py` (plan 2026-12-18) and the `parallel` models to `parallel.py`; `fsm.py` is now the closest to the cap |
| `llm_state.py` | `LLMStateConfig` (the `llm` state form: `tools` xor `functions` xor `extract` xor `response_format_key` xor `plain`, plus `say`, `max_tokens`, `purpose` and the role fields) | Split out of `kinds.py` for headroom; `checked_public_names` checks the `extract` keys, `check_result_key` the result key; `kinds.py` never imports it back |
| `parallel.py` | `ParallelStateConfig`, `ParallelBranch`, `ParallelMap`, `InlineGraph` | Branches extend `CallApplication`; `kinds.py` imports nothing from here |
| `wait.py` | `WaitStateConfig` | `notice` xor `notices` (or neither for a pure deadline); `timeout_seconds` and `on_timeout` go together |
| `retry_form.py` | `RetryConfig`, `holds_retry`, `expand_retry_states` | A `retry` state becomes the wrapped `call`, a silent `S__gate` and (with a backoff) a deadline-only `S__backoff` wait; lazy, imported only when such a state exists |
| `call_eval.py` | `CallEval`, `eval_problem` | Third alternative of a call state beside `target` and `choose` |
| `call_chain.py` | `ChainStep`, `call_chain`, `edge`, `status_in`, `silent_state`, `DONE`, `FAILED` | Builds raw dicts of a linear graph of `call` states; validates nothing; not exported by `__init__` |
| `arrival.py` | `StateResult`, `arrival_state_problem`, `arrival_problem`, `VisitCounts`, `visit_overlay`, `checked_visits`, `definition_counts_visits`, `definition_reads_visits` | The two `definition_*` answers share one memo keyed by object id (256 entries, cleared when full) |
| `role.py` | `Role`, `role_problem`, `worn_roles`, `catalog_need`, `is_role_name`, `role_digest`, `ROLE_*` constants | Names and operator text only |
| `synthesize_form.py` | Expands a `synthesize` state into `S`, `S__run`, `S__count`, `S__done` | Wire names `synthesis.compile` and `synthesis_record_run`; imports nothing of `fsm_llm.synthesis` |
| `classification.py` | `IntentDefinition`, `ClassificationSchema`, `ClassificationExtractionConfig`, `ClassificationPromptConfig`, result and hierarchical models | Intent cap `MAX_CLASSIFICATION_INTENTS` (15) is declared once, on `ClassificationSchema` |
| `extraction.py` | `FieldExtractionConfig`, `FieldType`, `TypedFieldType`, `typed_field_extraction`, `checked_key_names` | Validation-rule keys, types and bounds are checked at load |
| `pass_models.py` | `BulkExtractionRequest`, `FieldExtractionRequest`, `ResponseGenerationRequest` and their responses, `PROMPT_MAX_CHARS`, `USER_MESSAGE_MAX_CHARS` | Requests are `extra="forbid"`; build them with `.checked(...)` |
| `completion.py` | `CompletionRequest`, `CompletionResponse`, `ModelToolCall`, `LLMUsage`, `LLMCallCounts`, `CONTEXT_KEY_CUT_OFF`, `FINISH_REASON_LENGTH` | `truncated` is `finish_reason == "length"` |
| `results.py` | `TransitionEvaluation`, `TransitionEvaluationResult`, `AdvanceResult`, `form_record`, `FormRecord`, `last_failure_reason` | `form_record` is the one place the shared record shape is written; `form_record`, `FormRecord` and `last_failure_reason` are not in `__init__` |
| `errors.py` | Core exception hierarchy | |
| `limits.py` | Identifier pattern, size caps, default result keys, `nests_deeper_than` | New definition caps go here, not in `fsm_llm/constants.py` |
| `schema.py` | `SCHEMA_VERSION_DEFAULT = "5.0"`, `SCHEMA_VERSION_OLDEST = "4.0"`, `FIELD_VERSIONS`, `newer_fields`, `parse_version`, `SchemaFinding`, `EXECUTABLE_SCHEMA_ID` | Leaf: imports nothing from `fsm_llm`, never logs |
| `legacy.py` | Rename of state field `completion` to `llm` | The only older FSM shape read |
| `expand.py` | `expand_document`, `expand_template`, `expand_with_options`, `template_identity`, `template_syntax_found`, `option_reads`, `ExpansionError`, `EXPANSION_CODES` | Iterative; bounded by `MAX_EXPAND_*` from `fsm_llm.constants` |
| `patch.py` | `apply_json_patch`, `JsonPatchError`, `PATCH_OPS` | RFC 6902 subset: `add`, `remove`, `replace`, `test` |
| `executable.py` | `ExecutableEnvelope`, `Contract`, `Requires`, `Capability`, `parse_executable`, `adapter_label`, `newer_envelope_fields`, the error classes, `executable_json_schema`, `schema_text`, `scan_placeholders` | Envelope `schema_version` 2.0, separate from the FSM `version` |
| `executable_pattern.py` | `GraphBody`, `OptionSpec`, `OptionsSchema`, `ItemSpec`, `PropertySpec`, `AgentBlock`, `StrategyDecl`, `PatternBodyError`, `resolve_options`, `apply_variants`, `PATTERN_FIELD_VERSIONS` | Option caps `MAX_OPTIONS` 64, `MAX_VARIANTS` 16, `MAX_VARIANT_OPS` 64 |
| `executable_instance.py` | `identity_of`, `instantiate_envelope`, `instantiate_body`, `rebuild_instance`, `substitute_variables`, `render_inputs`, `variable_problems`, `canonical_digest`, `TemplateExpansionError` | `executable.py` never imports it |
| `executable_preset.py` | `resolve_extends`, `PresetError`, `MAX_EXTENDS_DEPTH` (4) | Cycles and over-deep chains refused |
| `schemas/executable.schema.json` | Generated JSON Schema of `ExecutableEnvelope`, package data | Never edit by hand |

## Public interface

Import the common names from the package: `from fsm_llm.core.definitions import FSMDefinition, State, Transition, FSMError`.

- `FSMDefinition(name, description, states, initial_state, version="5.0", persona=None, handler_only_keys=[], roles={})`; raises pydantic `ValidationError` (a `ValueError`).
- `fsm_id_of(definition) -> str`: `fsm_<name>_<first FSM_ID_HASH_LENGTH (8) hex characters of the digest>`.
- `definition_canonical(definition) -> (digest, text)`, `definition_digest(definition) -> str`.
- `handler_only_names(definition) -> frozenset[str]`: `handler_only_keys` plus `result_key_names`.
- `reachable_from(adjacency, starts) -> set[str]`: breadth-first, a missing node has no successors.
- `logic_referenced_keys(logic) -> set[str]`, `logic_has_unresolvable_reads(logic) -> bool`, `logic_has_extra_negation_operands(logic) -> bool`. By module `.transition`: `check_logic_operators(logic)` (raises `ValueError`), `logic_model_reads(logic, *, visits=True)`.
- `typed_field_extraction(field_name, field_type, instructions, *, context_keys, required=True) -> dict`; `ValueError` for a bad type, an envelope key name, empty or internal-prefixed context keys.
- `apply_json_patch(document, ops, *, max_ops, max_chars) -> dict`: returns a deep copy, raises only `JsonPatchError(code, op)`.
- `<Request>.checked(*, prompt_context=None, **fields)` on each request class: an over-cap `system_prompt` (30000) or `user_message` (10000) raises `PromptTooLargeError`.
- By module name: `expand.expand_document(doc, options=None)`, `executable.parse_executable(data)` (raises `ExecutableDocumentError` with `.problems`), `executable_instance.instantiate_envelope(envelope, *, options=None, variables=None, variants=()) -> (FSMDefinition, record)`, `executable_instance.identity_of(template, instance=None) -> Identity`, `executable_preset.resolve_extends(preset, lookup) -> dict`, `call_chain.call_chain(steps) -> dict`.

## Data shapes

State kind is decided by which config field is set; none set is `conversation`.

| Field on `State` | Kind | Config model | Default `result_key` |
| --- | --- | --- | --- |
| `llm` | `llm` | `LLMStateConfig`: exactly one of `tools`, `functions`, `extract`, `response_format_key`, `plain` | `DEFAULT_COMPLETION_RESULT_KEY` from `fsm_llm.constants` |
| `call` | `call` | `CallStateConfig`: exactly one of `target`, `choose`, `eval`; `on_failure` required | `call_result` |
| `parallel` | `parallel` | `ParallelStateConfig`: `branches` (1 to 64) xor `map`; `join`, `aggregate`, `max_concurrency` 1 to 32 (default 4) | `parallel_result` |
| `wait` | `wait` | `WaitStateConfig`: `notice` xor `notices` (up to 16), `mode`, optional timeout | `wait_result` |
| `synthesize` (raw dict only) | expanded to `S`, `S__run`, `S__count` (`call`) and `S__done` (`conversation`: `clear` plus the author's transitions) | `SynthesizeConfig` | `synthesis_result` |
| `retry` (raw dict only) | expanded to the wrapped `call` state, a silent `S__gate` and (with `backoff_seconds`) a deadline-only `S__backoff` wait | `RetryConfig` | the wrapped call's `result_key` |

Other optional `State` fields: `role` (a name in `FSMDefinition.roles`), `set`, `clear`, `say`, `result` (`StateResult`, terminal only), `origin`.

- `call.inputs` has three forms: a list of public key names, a mapping `{parameter: JsonLogic}`, or a string naming the key of the whole argument object.
- `call.spawn: true` enables `inbox` (at most `SPAWN_MAX_INBOX` entries), `as` (field `member`) and `handle_key`; it refuses `returns`, `max_steps`, `max_seconds`, `preserve_history`. `as` cannot be `parent`, `current_agent` or `handoff_count`. `CallStateConfig` has `serialize_by_alias=True`, so the JSON key `as` survives every dump.
- `call.eval` (`CallEval{graph, allow}`) refuses `spawn`, `preserve_history` and string `inputs`; `graph` must be JsonLogic that names its read key.
- `parallel.join` is `"all"` (default), `"any"` or `{"quorum": n}`; `aggregate` names a tool that gets the entries as its one parameter `entries`.
- `wait.mode` is `"any"`, `"all"` (default) or `{"count": n}`, and only with `notices`.
- Form record: `{"status", "state", "reason"?, "value"?, ...extras}`; `reason` and `value` are omitted when `None`.
- `AdvanceResult.suspended` is `None` or one of `SUSPENSION_REASONS` (`needs_user_input`, `awaiting_notice`, `awaiting_approval`), and `None` on a step that `ended`.
- Executable envelope header keys: `schema` (`fsm-llm/executable`), `schema_version`, `id`, `version`, `name`, `description`, `contract`, `requires`, `capabilities`, `lifecycle`, `variables`, `metadata`, plus `body` (`GraphBody`: exactly one of `fsm` and `extends`). Required: `schema`, `id`, `body`.
- `adapter_label` returns `pattern` (`extends`, `agent`, non-empty options schema or non-empty variants), else `strategy` (`body.strategy` set), else `procedure` (`metadata` has `provenance`), else `fsm`; `workflow` only for a raw document with the removed body.

## Invariants and constraints

- `fsm_id` and library digests hash `model_dump(exclude_defaults=True)` with sorted keys. A new field must default to a value that leaves existing ids unchanged. Do not hash the full dump, and do not special-case `version`.
- Do not add a field, `computed_field` or `PrivateAttr` for derived data on `State` or `FSMDefinition` (`State.kind` is a property; the once-per-object schema warning is tracked in a `WeakValueDictionary` outside the model): each would reach the dump and move ids.
- A declared version older than the fields used is a WARNING only (`newer_fields`). Never make the loader raise for it.
- Loader and `FSMValidator` must agree: load-time rules raise plain `ValueError` from validators. `IntentDefinition` uses a `model_validator` instead of `Field(pattern=)` on purpose, because the validator promotes `value_error` and not `string_pattern_mismatch`.
- Internal-prefix and secret-looking checks go through `fsm_llm.constants.has_internal_prefix` and `is_forbidden_context_entry`. Do not re-inline them. Public host key names go through `kinds.checked_public_names`.
- `visits` is reserved (`RESERVED_PUBLIC_CONTEXT_KEYS`). `set` may write `agent_trace`; `clear` and `result_key` may not (`RESERVED_KEY_NAMES`).
- `set` and `clear` keys may not be a result key of the definition, except on states with `origin == "synthesize"` (`arrival_problem`).
- The only internal key a `call.returns` may name is the `messages_key` of an llm state in the same definition (`transcript_return_problem`). `wait.returns` admits no internal key.
- A role shared by states of different kinds may set only fields every wearing kind takes (`KindSpec.role_fields`); a branch role is judged by the fields of a `call` state. `Role.model` is a connection name and refuses `/` and `:`. `ROLE_TOOL_NAME_PATTERN` is spelled here a second time on purpose (core may not import `tools`).
- `call`, `parallel` and `wait` states, and a `synthesize` form before expansion, have their edges judged at load by `core/kind_call.check_result_edges`: every edge must read the result key or a `handler_only_keys` entry, no edge may pass with no result or a `running` one, and the `on_failure` edge must win outright on `failed` and `aborted` (the timeout sample of a `wait` must go to `on_timeout`).
- `llm` states have a `result_key` but no such rule: only `_llm_check_state` (at least one transition).
- Tree walks over untrusted documents are iterative (`expand`, `patch`, `schema._models_in`, `substitute_variables`, `nests_deeper_than`, `_json_tree`, `template_syntax_found`). Do not make them recursive.
- Template instantiation order is fixed: options, variants, variables, expansion. Substituting after expansion would rescan option values for `{{name}}`.
- `TemplateExpansionError` text is its code alone; `PatternBodyError`, `PresetError` and `JsonPatchError` messages name options, ids, codes and op indexes, never a value.
- `executable_instance.IDENTITY_FORMAT` is the pinned string `"0.15.0"`. Do not replace it with `__version__`.
- `FSMContext.update` writes internal keys without a WARNING. `get_merged_data` overlays `data` on non-hidden working-memory buffers (`data` wins); `working_memory` is `exclude=True`.
- `CONTEXT_KEY_CUT_OFF` (`_cut_off`) is defined here, not in `constants.py`.
- `# DECISION plan-.../D-NNN` comments state what not to do. Read them before editing nearby code, and keep the tokens when moving code (a regression test counts them).

## Dependencies

- `fsm_llm.constants` (key policy, caps, reserved names, JsonLogic allow-list, `MAX_EXPAND_*`), `fsm_llm.logging` (`fsm.py` only), `fsm_llm.text` (`capped_line`, `shown`).
- `fsm_llm.core.state_kinds` (`kind_of`, `get_kind`, `state_problem`, `definition_problem`, `KINDS`), `fsm_llm.core.kind_call` (default result keys, `EdgeRule`, `check_result_edges`), `fsm_llm.core.codes` (`Status`, `Reason`, `Purpose`, `Lifecycle`, `SUSPENSION_REASONS`), `fsm_llm.core.results.Identity` (`executable_instance`), `fsm_llm.core.expressions.evaluate_logic` (`expand.py` only).
- `core.transition_evaluator.TransitionEvaluator` is imported inside functions (`fsm.py`, `synthesize_form.py`): circular at import time.
- `retry_form` imports `kinds` and `limits` eagerly but is itself imported lazily (inside `fsm.py` and `loaders.py` only when a `retry` state exists).
- External: `pydantic` v2 and `pydantic_core`. Nothing from `engine`, `llm`, `tools`, `policy`, `agents` or `synthesis`.

## Failure modes

- Invalid definition or state: pydantic `ValidationError` carrying the `ValueError` text, usually prefixed `State '<id>':`. A refusal raised in the before-validator (a legacy rename clash, a bad `synthesize` form) surfaces the same way.
- `FSMError(message, details=None)` is the root. Subclasses here: `ConversationBusyError`, `RunBudgetExceededError(budget, limit, steps_done)`, `BuildError` (also `ValueError`), `MissingExecutorError` (also `ValueError`), `ModelNotConfiguredError` (also `ValueError`), `OKFError`, `SkillError`, `AgentError`, `FSMDefinitionNotFoundError` (also `ValueError`), `StateNotFoundError`, `InvalidTransitionError`, `LLMResponseError` -> `PromptTooLargeError`, `TransitionEvaluationError`, `ClassificationError` -> `ClassificationResponseError`.
- `JsonPatchError.code` names the patch refusal (`too-many-ops`, `too-large`, `too-deep`, `bad-value`, `bad-document`, `op-shape`, `op-not-allowed`, `bad-pointer`, `bad-index`, `no-target`, `test-failed`); nothing is applied.
- `ExpansionError` (`FSMError`, `ValueError`) with `.code` in `EXPANSION_CODES`.
- `ExecutableError` -> `ExecutableDocumentError` (also `ValueError`, `.problems`) and `InstantiationError` (also `ValueError`) -> `TemplateExpansionError`, `InstanceIdentityMismatchError`. `PatternBodyError` is an `FSMError` and a `ValueError`; `PresetError` subclasses it.
- A 1.x envelope or a `workflow` body is not read; the refusal texts are `ENVELOPE_1X_REFUSAL` and `WORKFLOW_REFUSAL`, both naming `fsm-llm-validate --fsm <file> --upgrade`.

## Working here

- Adding a field to any model reachable from `FSMDefinition`: add it to `_TABLE` in `schema.py` with its introduction version (`tests/test_fsm_llm/test_schema_registry.py` walks the models). Adding a field to an envelope model: add it to `_ENVELOPE_TABLE` in `executable.py` or `PATTERN_FIELD_VERSIONS` in `executable_pattern.py`, then regenerate `schemas/executable.schema.json` with `.venv/bin/python -m tests.executables_corpus --write`.
- New exported name: add it to `__init__.py` `__all__`, then run `make api-snapshot` and review `tests/fixtures/api_snapshot.txt`.
- Patch targets and private imports in tests aim at the defining module, not the package `__init__`.
- Keep `executable*` and `expand` out of `__init__.py`; `import fsm_llm` must not load them (`tests/test_fsm_llm_regression/test_import_laziness.py`).
- A new state kind needs a config model here, a `KindSpec` in `core/state_kinds.py` and an executor in the engine. Do not branch on `state.llm` or `state.call` in consumers where a `KindSpec` answer exists.
- Keep every module under 800 lines (`test_module_size_guard.py`); `fsm.py` is the closest (`kinds.py` was split: the `llm` config is `llm_state.py`).
- Tests, from the repo root: `.venv/bin/python -m pytest tests/test_fsm_llm/test_definitions.py tests/test_fsm_llm/test_state_kinds.py tests/test_fsm_llm/test_schema_registry.py`. Area suites: `test_call_state.py`, `test_wait_state.py`, `test_one_graph_parallel_form.py`, `test_role_definitions.py`, `test_json_patch.py`, `test_one_graph_expand.py`, `test_executable_models.py`, `test_synthesize_field.py`, all under `tests/test_fsm_llm/`.
- `make lint`, `make type-check`, `make lint-imports` before a commit.
