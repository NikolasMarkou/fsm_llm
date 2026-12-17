# core/definitions

Path: `src/fsm_llm/core/definitions`
Purpose: Pydantic models and pure load-time rules of the FSM language (states, transitions, state-kind configs, roles, extraction, classification), the core exceptions, the pass request/response models, and the executable envelope format.

## Scope

In: the document shape of an FSM definition and what makes it load, runtime data models (`FSMContext`, `Conversation`, `FSMInstance`, `AdvanceResult`), LLM wire models (`CompletionRequest`, `CompletionResponse`, `LLMUsage`), the template expander, the JSON patch applier, the executable envelope with its identities and instantiation.

Not here: running anything. State executors and turns live in `fsm_llm/engine/`, the kind registry (`KindSpec`, `kind_of`) in `core/state_kinds.py`, the result-edge rule in `core/kind_call.py`, JsonLogic evaluation in `core/expressions/`, the validator and executable V2 to V7 checks in `core/verify/`, file loading in `core/loaders.py`. No module here makes a model call or resolves a tool, target or role name to an object.

## Architecture

Load path of `FSMDefinition(**dict)`:

```mermaid
flowchart TD
    A[raw dict] --> B{top-level template key?}
    B -- yes, caller runs it first --> C[expand.expand_document]
    B -- no --> D
    C --> D["FSMDefinition before-validator"]
    D --> E["legacy.read_older_definition: completion to llm, only for explicit version below 5.0"]
    E --> F["synthesize_form.expand_synthesize_states: synthesize state to 4 states"]
    F --> G["State validators: extraction rules, state_kinds.state_problem, arrival_state_problem"]
    G --> H["validate_fsm_structure: initial state, ids, targets, terminal, reachability"]
    H --> I["kind cross-state rules, arrival_problem, transcript_return_problem, role_problem"]
    I --> J["schema.newer_fields: WARNING once per object"]
    J --> K[loaded FSMDefinition]
```

`FSMDefinition` does not expand templates itself; `core/loaders.expand_if_template` calls `expand_document` before construction.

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

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | The one eager import surface, static `__all__` | Does not import `executable*` or `expand`; import those by module name |
| `fsm.py` | `FSMDefinition`, `FSMContext`, `Conversation`, `FSMInstance`, `fsm_id_of`, `definition_digest`, `reachable_from`, `handler_only_names`, `result_key_names` | Identity recipe is `definition_canonical` |
| `state.py` | `State` | `State.kind` is a plain property, never a field |
| `transition.py` | `Transition`, `TransitionCondition`, `TransitionOption`, JsonLogic walk helpers, `check_logic_operators` | One traversal (`_walk_logic_scoped`) for load checks and key analysis |
| `kinds.py` | `ContextScope`, `LLMStateConfig`, `SynthesizeConfig`, `CallApplication`, `CallChoose`, `CallStateConfig`, `SpawnInboxEntry`, `checked_public_names` | At 750 lines; split (pure move) before adding code, the repo cap is 800 |
| `parallel.py` | `ParallelStateConfig`, `ParallelBranch`, `ParallelMap`, `InlineGraph` | Extends `CallApplication`; `kinds.py` imports nothing from it |
| `wait.py` | `WaitStateConfig` | `notice` xor `notices`; `timeout_seconds` and `on_timeout` go together |
| `call_eval.py` | `CallEval`, `eval_problem` | Third alternative of a call state besides `target` and `choose` |
| `call_chain.py` | `ChainStep`, `call_chain`, `edge`, `status_in`, `silent_state` | Builds raw dicts of a linear graph of `call` states; validates nothing |
| `arrival.py` | `StateResult`, arrival rules for `set`/`clear`/`say`/`result`, visit counter helpers | `definition_counts_visits`, `definition_reads_visits` are memoized by object id |
| `role.py` | `Role`, `role_problem`, `worn_roles`, `catalog_need`, `is_role_name`, `role_digest` | Names and operator text only |
| `synthesize_form.py` | Expands a `synthesize` state into `S`, `S__run`, `S__count`, `S__done` | Wire names `synthesis.compile` and `synthesis_record_run`; imports nothing of `fsm_llm.synthesis` |
| `classification.py` | Intent schemas, `ClassificationExtractionConfig`, `ClassificationPromptConfig`, results | Intent cap is `MAX_CLASSIFICATION_INTENTS` (15), declared once |
| `extraction.py` | `FieldExtractionConfig`, `typed_field_extraction`, `checked_key_names` | Validation-rule types and bounds checked at load |
| `pass_models.py` | Pass 1 and Pass 2 request/response models | Requests are `extra="forbid"`; build them with `.checked(...)` |
| `completion.py` | `CompletionRequest`, `CompletionResponse`, `ModelToolCall`, `LLMUsage`, `LLMCallCounts`, `CONTEXT_KEY_CUT_OFF` | `truncated` is `finish_reason == "length"` |
| `results.py` | `TransitionEvaluation`, `TransitionEvaluationResult`, `AdvanceResult`, `form_record`, `last_failure_reason` | `form_record` is the one place the shared record shape is written |
| `errors.py` | Core exception hierarchy | |
| `limits.py` | Identifier pattern, size caps, default result keys, `nests_deeper_than` | New definition caps go here, not in `fsm_llm/constants.py` |
| `schema.py` | `SCHEMA_VERSION_DEFAULT = "5.0"`, `FIELD_VERSIONS`, `newer_fields`, `parse_version` | Never logs; every field of every reachable model needs a tier |
| `legacy.py` | Rename of state field `completion` to `llm` | The only old FSM shape read |
| `expand.py` | Template expander: `expand_document`, `expand_template`, `expand_with_options`, `template_identity`, `ExpansionError` | Iterative; bounded by `MAX_EXPAND_*` from `fsm_llm.constants`; closed `EXPANSION_CODES` |
| `patch.py` | `apply_json_patch`, `JsonPatchError` | RFC 6902 subset: `add`, `remove`, `replace`, `test` |
| `executable.py` | `ExecutableEnvelope`, `Contract`, `Requires`, `Capability`, `parse_executable`, `adapter_label`, errors, JSON Schema generation | Envelope `schema_version` 2.0, separate from the FSM `version` |
| `executable_pattern.py` | `GraphBody`, `OptionSpec`, `OptionsSchema`, `AgentBlock`, `StrategyDecl`, `resolve_options`, `apply_variants` | |
| `executable_instance.py` | `identity_of`, `instantiate_envelope`, `instantiate_body`, `rebuild_instance`, `substitute_variables`, `render_inputs`, `canonical_digest` | `executable.py` never imports it |
| `executable_preset.py` | `resolve_extends`, `PresetError` | At most `MAX_EXTENDS_DEPTH` (4) links, cycles refused |
| `schemas/executable.schema.json` | Generated JSON Schema of `ExecutableEnvelope`, shipped as package data | Never edit by hand; `python -m tests.executables_corpus --write` |

## Public interface

Import the common names from the package: `from fsm_llm.core.definitions import FSMDefinition, State, Transition, FSMError`.

- `FSMDefinition(name, description, states, initial_state, version="5.0", persona=None, handler_only_keys=[], roles={})`; raises pydantic `ValidationError` (a `ValueError`).
- `fsm_id_of(definition) -> str`: `fsm_<name>_<hex prefix of definition_digest>`.
- `definition_canonical(definition) -> (digest, text)`, `definition_digest(definition) -> str`.
- `handler_only_names(definition) -> frozenset[str]`: `handler_only_keys` plus `result_key_names`.
- `logic_referenced_keys(logic) -> set[str]`, `logic_has_unresolvable_reads(logic) -> bool`; `check_logic_operators(logic)` and `logic_model_reads(logic, *, visits=True)` are imported from `.transition`.
- `typed_field_extraction(field_name, field_type, instructions, *, context_keys, required=True) -> dict`.
- `apply_json_patch(document, ops, *, max_ops, max_chars) -> dict`: returns a copy, raises only `JsonPatchError(code, op)`.
- `_PromptRequest.checked(*, prompt_context=None, **fields)` on each request class: an over-cap `system_prompt` (30000) or `user_message` (10000) raises `PromptTooLargeError`.
- By module name: `expand.expand_document(doc, options=None)`, `executable.parse_executable(data)` (raises `ExecutableDocumentError` with `.problems`), `executable_instance.instantiate_envelope(envelope, *, options=None, variables=None, variants=()) -> (FSMDefinition, record)`, `executable_instance.identity_of(template, instance=None) -> Identity`, `executable_preset.resolve_extends(preset, lookup) -> dict`.

## Data shapes

State kind is decided by which config field is set; none set is `conversation`.

| Field on `State` | Kind | Config model | Default `result_key` |
| --- | --- | --- | --- |
| `llm` | `llm` | `LLMStateConfig`: `tools` xor `response_format_key` xor `plain` | `DEFAULT_COMPLETION_RESULT_KEY` from `fsm_llm.constants` |
| `call` | `call` | `CallStateConfig`: exactly one of `target`, `choose`, `eval`; `on_failure` required | `call_result` |
| `parallel` | `parallel` | `ParallelStateConfig`: `branches` (1 to 64) xor `map`; `join`, `aggregate`, `max_concurrency` 1 to 32 (default 4) | `parallel_result` |
| `wait` | `wait` | `WaitStateConfig`: `notice` xor `notices` (up to 16), `mode`, optional timeout | `wait_result` |
| `synthesize` (raw dict only) | expanded to `S`, `S__run`, `S__count` (`call`) and `S__done` (`conversation`: `clear` plus the author's transitions, no `call`) | `SynthesizeConfig` | `synthesis_result` |

Other optional `State` fields: `role` (name in `FSMDefinition.roles`), `set`, `clear`, `say`, `result` (`StateResult`, terminal only), `origin`.

- `call.inputs` has three forms: a list of public key names, a mapping `{parameter: JsonLogic}`, or a string naming the key of the whole argument object.
- `call.spawn: true` enables `inbox`, `as` (field `member`), `handle_key`; it refuses `returns`, `max_steps`, `max_seconds`, `preserve_history`. `as` cannot be `parent`, `current_agent` or `handoff_count`.
- `call.eval` refuses `spawn`, `preserve_history` and string `inputs`.
- Form record: `{"status", "state", "reason"?, "value"?, ...extras}`; `reason` and `value` are omitted when `None`.
- Executable envelope header keys: `schema` (`fsm-llm/executable`), `schema_version`, `id`, `version`, `name`, `description`, `contract`, `requires`, `capabilities`, `lifecycle`, `variables`, `metadata`, plus `body` (`GraphBody`: exactly one of `fsm` and `extends`). Required: `schema`, `id`, `body`.
- `adapter_label` returns `pattern` (has `extends`, `agent`, non-empty options schema or variants), else `strategy`, else `procedure` (`metadata` has `provenance`), else `fsm`.

## Invariants and constraints

- `fsm_id` and library digests hash `model_dump(exclude_defaults=True)` with sorted keys. A new field must default to a value that leaves existing ids unchanged. Do not hash the full dump, and do not special-case `version`.
- Do not add a field, `computed_field` or `PrivateAttr` for derived data on `State` or `FSMDefinition` (`State.kind` is a property; the once-per-object warning uses a `WeakValueDictionary`): each would reach the dump and move ids.
- A declared version older than the fields used is a WARNING only. Never make the loader raise for it.
- Loader and `FSMValidator` must agree. Load-time rules raise plain `ValueError` from validators; `IntentDefinition` uses a `model_validator` instead of `Field(pattern=)` on purpose, because the validator promotes `value_error` and not `string_pattern_mismatch`.
- Internal-prefix and secret-looking checks go through `fsm_llm.constants.has_internal_prefix` and `is_forbidden_context_entry`. Do not re-inline them. Public host key names go through `kinds.checked_public_names`.
- `visits` is reserved. `set` may write `agent_trace`; `clear` and `result_key` may not.
- `set`/`clear` keys may not be a result key of the definition, except on states with `origin == "synthesize"`.
- The only internal key a `call.returns` may name is the `messages_key` of an llm state in the same definition (`transcript_return_problem`). `wait.returns` admits no internal key.
- A role that is shared by states of different kinds may set only fields every wearing kind takes (`KindSpec.role_fields`). `Role.model` refuses `/` and `:`.
- `call`, `parallel` and `wait` states, and a `synthesize` form before it is expanded, have their edges judged at load by `core/kind_call.check_result_edges`: every edge must read the result key or a `handler_only_keys` entry, no edge may pass with no result or a `running` one, and the `on_failure` edge must win outright on `failed` and `aborted` (the timeout sample of a `wait` must go to `on_timeout` instead).
- `llm` states also have a `result_key` but no such rule: they have no `on_failure` and no `check_definition` hook, only the requirement of at least one transition. An `llm` state with a single ungated edge loads.
- Tree walks over untrusted documents are iterative (`expand`, `patch`, `schema._models_in`, `substitute_variables`, `nests_deeper_than`). Do not make them recursive.
- Template instantiation order is fixed: options, variants, variables, expansion. Substituting after expansion would rescan option values for `{{name}}`.
- `TemplateExpansionError` and `PatternBodyError` messages carry codes and names, never a value.
- `executable_instance.IDENTITY_FORMAT` is a pinned string. Do not replace it with `__version__`.
- `FSMContext.update` writes internal keys without a WARNING. `get_merged_data` overlays `data` on non-hidden working-memory buffers (`data` wins).
- `CONTEXT_KEY_CUT_OFF` (`_cut_off`) is defined here, not in `constants.py`.
- `# DECISION plan-.../D-NNN` comments state what not to do. Read them before editing nearby code, and keep the tokens when moving code.

## Dependencies

- `fsm_llm.constants` (key policy, caps, reserved names), `fsm_llm.logging`, `fsm_llm.text` (message capping).
- `fsm_llm.core.state_kinds` (`kind_of`, `state_problem`, `definition_problem`, `KINDS`), `fsm_llm.core.kind_call` (default result keys, `check_result_edges`), `fsm_llm.core.codes` (`Status`, `Reason`, `Purpose`, `Lifecycle`), `fsm_llm.core.results.Identity`, `fsm_llm.core.expressions.evaluate_logic` (expander only).
- `core.transition_evaluator.TransitionEvaluator` is imported lazily inside functions (circular at import time).
- External: `pydantic` v2 and `pydantic_core`. Nothing from `engine`, `llm`, `tools`, `policy`, `agents` or `synthesis`.

## Failure modes

- Invalid definition or state: pydantic `ValidationError` carrying the `ValueError` text, usually prefixed `State '<id>':`.
- `FSMError(message, details=None)` is the root. Subclasses here: `ConversationBusyError`, `RunBudgetExceededError`, `BuildError` (also `ValueError`), `MissingExecutorError` (also `ValueError`), `ModelNotConfiguredError` (also `ValueError`), `OKFError`, `SkillError`, `AgentError`, `FSMDefinitionNotFoundError` (also `ValueError`), `StateNotFoundError`, `InvalidTransitionError`, `LLMResponseError` -> `PromptTooLargeError`, `TransitionEvaluationError`, `ClassificationError` -> `ClassificationResponseError`.
- `JsonPatchError.code` names the patch refusal; nothing is applied.
- `ExpansionError` (`FSMError`, `ValueError`) with `.code` in `EXPANSION_CODES`.
- `ExecutableError` -> `ExecutableDocumentError` and `InstantiationError` -> `TemplateExpansionError`, `InstanceIdentityMismatchError`.
- A 1.x envelope or a `workflow` body is not read; the refusal texts are `ENVELOPE_1X_REFUSAL` and `WORKFLOW_REFUSAL`, both naming `fsm-llm-validate --fsm <file> --upgrade`.

## Working here

- Adding a field to any model reachable from `FSMDefinition`: add it to `_TABLE` in `schema.py` with its introduction version (`tests/test_fsm_llm/test_schema_registry.py` walks the models). Adding a field to an envelope model: add it to `_ENVELOPE_TABLE` or `PATTERN_FIELD_VERSIONS`, then regenerate `schemas/executable.schema.json` with `.venv/bin/python -m tests.executables_corpus --write`.
- New exported name: add it to `__init__.py` `__all__`, then run `make api-snapshot` and review `tests/fixtures/api_snapshot.txt`.
- Patch targets and private imports in tests aim at the defining module, not the package `__init__`.
- Keep `executable*` and `expand` out of `__init__.py`; `import fsm_llm` must not load them.
- A new state kind needs a config model here, a `KindSpec` in `core/state_kinds.py` and an executor in the engine. Do not branch on `state.llm` or `state.call` in consumers where a `KindSpec` answer exists.
- Tests, from the repo root: `.venv/bin/python -m pytest tests/test_fsm_llm/test_definitions.py tests/test_fsm_llm/test_state_kinds.py tests/test_fsm_llm/test_schema_registry.py`. Area suites are `test_call_state.py`, `test_wait_state.py`, `test_one_graph_parallel_form.py`, `test_role_definitions.py`, `test_json_patch.py`, `test_one_graph_expand.py`, `test_executable_models.py`, `test_synthesize_field.py`.
- `make lint`, `make type-check`, `make lint-imports` before a commit.
