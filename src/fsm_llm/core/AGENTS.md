# core

Path: `src/fsm_llm/core`
Purpose: The FSM language: what a definition or an executable document is, whether it is valid, which transition wins for a given context, and how to draw it. Everything here is decided from a document and a dict of data.

## Scope

- In: the pydantic models and load rules, the state-kind registry, JsonLogic evaluation, transition ranking, the static checks and the model-origin gates, diagrams, the plain-file libraries, and the vocabularies and seams the upper layers share (`codes.py`, `results.py`, `names.py`, `tool_observer.py`, `redaction.py`).
- Out: running a turn or a state (`engine/`), any model call (`llm/`), running a tool (`tools/`), approvals (`policy/`), writing the event log (`runtime/`), the synthesis gates (`synthesis/`, whose gate G5 imports its predicates from here).
- Bottom layer: `core` imports the kernel (`constants`, `logging`, `text`, `fileio`, `security`, and `cli_support` only inside a function), `pydantic` and itself. The contract `core-imports-no-higher-layer` in `.importlinter` forbids every layer and subpackage above it.
- `core/__init__.py` is empty: import from a module or a nested package by name. The console scripts `fsm-llm-validate` (`verify/cli.py`) and `fsm-llm-visualize` (`visualize/cli.py`) live here.

## Layout

| Path | Holds |
| --- | --- |
| `definitions/` | Models and pure load rules: `fsm.py` (`FSMDefinition`, `FSMContext`, `Conversation`, `FSMInstance`, `fsm_id_of`, `definition_canonical`, `sorted_json_digest`), `state.py` (`State`), `transition.py` (`Transition`, `check_logic_operators`, the read-key walks of an expression), the form configs `llm_state.py`, `kinds.py` (`CallStateConfig`, `ContextScope`, the key-name checks), `call_eval.py`, `parallel.py`, `wait.py`; `arrival.py` (`set`, `clear`, `say`, `result`, visit counts), `role.py`, `extraction.py`, `classification.py`, `schema.py` (versions, `FIELD_VERSIONS`), `limits.py` (identifier pattern, caps), `legacy.py` (the one older shape read: the state field `completion` as `llm` under an explicit older `version`), `errors.py`, `patch.py` (`apply_json_patch`), and the wire models `completion.py`, `pass_models.py`, `results.py` (`AdvanceResult`, `TransitionEvaluation`, `form_record`) |
| `definitions/expand.py`, `synthesize_form.py`, `retry_form.py`, `call_chain.py` | The macros: the template expander (`expand_document`, `{"$": expr}` and `{"$each": ...}` over `options`), the derived forms `synthesize` and `retry` (each expands into `call` states and helpers), and `call_chain` (builds a linear graph of `call` states as raw dicts, validates nothing) |
| `definitions/executable*.py`, `definitions/schemas/` | The executable envelope 2.0: `executable.py` (`ExecutableEnvelope`, `parse_executable`, `adapter_label`, `schema_text`), `executable_pattern.py` (`GraphBody`, options, variants), `executable_instance.py` (`identity_of`, `instantiate_envelope`, `render_inputs`), `executable_preset.py` (`resolve_extends`), and the shipped `schemas/executable.schema.json` |
| `expressions/` | The JsonLogic evaluator: `evaluator.py` (`evaluate_logic`, the data and lambda operators, the work counter), `registry.py` (`operations`, the short-circuit set), `access.py` (`get_var`, `is_missing`), `comparison.py`, `arithmetic.py`, `arrays.py`, `logic_and_text.py`, `undefined.py`. The docstring of `__init__.py` is the specification of the None, UNDEFINED and missing rules |
| `verify/` | `validator.py` with `structure.py`, `graph.py` and `result.py` (`FSMValidator`), `flow.py` (`analyze_data_flow`, `analyze_liveness`), `check.py` (`check_fsm`, `check_executable`, `CheckReport`, the lint rules), `roles.py`, `role_file.py` and `team.py` (role catalog and team rules), `executable.py` (`load_executable`, checks V1 to V7), `executable_model.py` (V7 and the predicates shared with G5), `executable_pattern.py`, `key_positions.py`, `eval_gate.py` (`judge_eval_graph`), `upgrade.py` (`upgrade_fsm_file`, `convert_envelope`), `cli.py` |
| `visualize/` | `graph.py` (`FSMGraph`, `build_fsm_graph`, `to_mermaid`, `to_dot`), `ascii_render.py` (`visualize_fsm_ascii`), `ascii_styles.py`, `ascii_layout.py`, `shapes.py` (the input checks), `cli.py`. It reads raw dicts: no loader, no validator, no expansion |
| `state_kinds.py`, `kind_call.py`, `kind_llm.py`, `kind_hooks.py`, `state_kinds_forms.py` | The static kind registry: `KindSpec`, `KINDS` (`conversation`, `llm`, `call`, `parallel`, `wait`), `kind_of`, `raw_kinds`, `state_problem`, `definition_problem`. `kind_call.py` holds `check_result_edges`, the sample records, the default result keys and the hooks of `call`, `parallel` and `wait`. The executors are in `engine/kinds/` |
| `transition_evaluator.py` | `TransitionEvaluator`: DETERMINISTIC, AMBIGUOUS or BLOCKED for a state and a context; `winning_targets`, `transition_passes` |
| `loaders.py` | `read_json_object`, `expand_if_template`, `load_fsm_from_file`, `load_fsm_definition` |
| `codes.py`, `results.py` | The closed vocabularies `Status`, `Reason`, `SUSPENSION_REASONS`, `CompletionKind`, `Lifecycle`, `MessageSource`, `ToolErrorCode`, `Purpose`, `LlmFailureCode` and the `message_source` scope; the run envelope `RunResult` and `Identity` |
| `names.py` | `NameRegistry`: a namespace with lazy entry points, used by the engine's kind and executable tables and by the tool registry |
| `coerce.py`, `redaction.py`, `tool_observer.py` | `coerce_int`, `coerce_float`, `coerce_confidence`, `parse_bool_word`; `redact_context`; the ContextVar seam through which `tools` and `policy` reach the event log (`runtime/scope.py` installs the log side) |
| `fsm_library.py`, `executable_library.py`, `design_library.py` | Plain-file libraries under one root: `fsms/<name>.json` (`save_fsm`, `load_fsm`, `list_fsms`), `executables/<name>.json` (`save_executable`, `load_executable_doc`, `list_executables`), `design/<name>.json` (`save_design`, `load_design`, `list_designs`). `fsm_library.py` holds the helpers all three share and `LibraryError` |

## Rules

Imports and laziness:

- `import fsm_llm` must not load `core.results`, `definitions.expand`, `definitions.executable`, `executable_instance`, `executable_pattern`, `executable_preset`, `verify.executable`, `verify.executable_model` or `verify.executable_pattern` (`tests/test_fsm_llm_regression/test_import_laziness.py`). Never re-export them from a package `__init__`; import them by module name, inside a function where the importing module is eager.
- `verify/upgrade.py` and `visualize/cli.py` are loaded by `import fsm_llm`: what only the converter or the command needs (the executable modules, `cli_support`) is imported inside the function.
- `state_kinds.py` and its leaves (`kind_call.py`, `kind_llm.py`, `kind_hooks.py`, `state_kinds_forms.py`) and `definitions/schema.py` import nothing of the models, so `definitions` can import them. A service a hook needs from above is passed in as an argument.

Loader and checkers:

- `FSMValidator.validate()` is never stricter than `FSMDefinition(**data)`. A load rule raises a plain `ValueError` from a model validator (a pydantic `Field(pattern=)` mismatch would pass the validator). A stricter rule goes in `verify/check.py`, `roles.py` or `team.py`. The allow-list of pydantic error types in `validator.py` stays an allow-list.
- `validate()` runs no flow analysis. `CheckReport.load_errors`, not `is_valid`, is the save gate of `save_fsm`: a flow error never refuses a save.
- Templates and derived forms expand before anything is validated, never at run time. `loaders.expand_if_template` is the one hook (template, then `synthesize`, then `retry`); `FSMDefinition` itself expands only the two derived forms and reads the legacy field. `FSMValidator`, `check_fsm` and the loader all call the hook, so each judges what will run.
- A document with no `template` key is returned by the expander untouched, byte for byte. The expander is iterative and bounded by `MAX_EXPAND_*` in `constants.py`.
- Kind rules live once, in the `KindSpec`. A consumer asks `kind_of` or `raw_kinds` and never tests `state.llm` or `state.call`. A new kind is a config model in `definitions/`, a spec in `KINDS` and an executor in `engine/kinds/`.
- The ranking is `TransitionEvaluator._winning_entries` and nothing else (lowest `priority`; a tie is one candidate per target). The loader certifies failure edges with it, so never copy it.
- Result-edge rule of `call`, `parallel`, `wait` and `synthesize` states (`kind_call.check_result_edges`): no edge passes with no record or a `running` one, and the `on_failure` edge must win outright on `failed` and `aborted`, not merely pass or tie. The timeout sample of a `wait` must be won by `on_timeout`.
- Walks over a document are iterative (expander, patch, schema registry, validator, flow): a deep document must not raise `RecursionError`.

Identity:

- `fsm_id` and the library digests hash `model_dump(exclude_defaults=True)` with sorted keys (`fsm.definition_canonical`), so a definition that omits a field keeps its id. A new field needs a default that leaves every existing dump unchanged and an entry in `schema._TABLE`. Never hash the full dump and never special-case `version`.
- No field, `computed_field` or `PrivateAttr` for derived data on `State` or `FSMDefinition`: it would reach the dump and move every id. `State.kind` is a property.
- A declared `version` older than the fields a definition uses is one WARNING, never a load error.
- `executable_instance.IDENTITY_FORMAT` is a pinned string that reaches the model through call records. Never derive it from `__version__`.
- Template instantiation order is fixed: options, variants, variables, expansion. Variables are filled before the expansion so an option value is never rescanned for `{{name}}`.

Model-origin documents:

- What a model may not write lives once, in `verify/executable_model.py`, and is shared by V7 (`_model_problems`), synthesis gate G5 (`synthesis/policy.py`) and the `call.eval` gate (`verify/eval_gate.py`). Add a refusal there, never in one gate alone.
- The predicates: `document_refusals` (a persona, template syntax, a `roles` table), `state_claim_refusals` (a state `role`, `origin`), `unwritable_forms` (`synthesize`, `retry`, `parallel`, `wait`), `CALL_SETTING_KEYS` (`eval`, `preserve_history`, `spawn`, `inbox`, `as`, `handle_key`), `LLM_SETTING_KEYS` (`plain`, `max_tokens`, `purpose`, `functions`, `say`, `extract`), `MODEL_SETTING_KEYS` of a classification entry (`model`, `prompt_config`), a validation-rule `pattern`, and `refused_key_kinds` (a reserved, internal or secret-looking key name).
- Where a raw state names a context key is read once, by `verify/key_positions.key_uses`. A new key-naming field goes into `Position` and `key_uses`; each gate then decides whether it judges it.
- V7 judges the body and never trusts a claim (`requires`, `capabilities`, `contract`, `lifecycle`). Body tools and call targets must be on the allow-list whatever `requires` says, a call target must also be in `requires.executables`, `allow=None` is the empty list, and the only lifecycle a model may claim is `draft`.
- `load_executable` defaults to `origin="operator"` and `check_executable` to `origin="model"`. Pass `origin="model"` for every document a model wrote.
- `eval_gate.judge_eval_graph` is the one place a graph value becomes a runnable definition. It judges the raw keys before loading, never expands a template, and its refusal codes hold no model text.
- `parallel_raw_declared_targets` and `wait_raw_declared_targets` never return an empty tuple: G5 reads "names a target" as "refuse the state".
- A 1.x executable document and a `workflow` body are read only by `verify/upgrade.convert_envelope`, behind `fsm-llm-validate --upgrade`. `load_executable` refuses them in one line. No second reader.
- Finding text may quote model-authored names. It reaches a prompt only through `CheckReport.repair_text` (control-stripped, defanged, capped).
- Error and log text names operators, options, ids, codes and types, never a value: JsonLogic logs, `PatternBodyError`, `PresetError`, `JsonPatchError`, `TemplateExpansionError`, role-file refusals.

Key names:

- An internal key is decided only by `constants.has_internal_prefix`, a secret-looking one only by `constants.is_forbidden_context_entry`. The reserved names are `constants.RESERVED_CONTEXT_KEYS` and `RESERVED_PUBLIC_CONTEXT_KEYS` (`visits`), joined with `agent_trace` in `definitions/kinds.RESERVED_KEY_NAMES`. Never re-inline one of them.
- A host key that a form takes or returns goes through `kinds.checked_public_names`, a result key through `kinds.check_result_key`, the `set` and `clear` keys of every origin through `arrival.arrival_state_problem` and `arrival_problem`.
- The one internal key a `call.returns` may name is the `messages_key` of an `llm` state of the same definition (`kinds.transcript_return_problem`). A `wait` return key is never internal.
- A `wait` correlation key is host-owned: it must be a `handler_only_keys` entry and classified by no state.
- A role holds names and operator text only. `Role.model` is a connection name and refuses `/` and `:`. `ROLE_TOOL_NAME_PATTERN` repeats the tool charset on purpose, because core may not import `tools`.

Wire strings and generated files:

- The values of `codes.py` are wire strings (result records, the envelope, the event log). Never rename a value with its identifier, and format a member with `.value`. `status_of_tool_status("unknown")` raises on purpose: an unknown outcome is not a failure.
- Also on the wire: the default result keys in `kind_call.py`, the names `synthesis.compile` and `synthesis_record_run` in `synthesize_form.py`, the header value `fsm-llm/executable`, the codes of `LIBRARY_CODES`, `EXPANSION_CODES` and `JsonPatchError.code`.
- `definitions/schemas/executable.schema.json` is generated from the models by `.venv/bin/python -m tests.executables_corpus --write`. Never edit it by hand. A new envelope field first goes into `_ENVELOPE_TABLE` (`executable.py`) or `PATTERN_FIELD_VERSIONS` (`executable_pattern.py`).

Expressions, seams and libraries:

- Operators are pure and bounded (depth, work and result size from `constants.py`). `and`, `or` and `if` stay lazy and never enter `registry.operations`. A new operator goes into `constants.ALLOWED_JSONLOGIC_OPERATIONS` and exactly one dispatch table, with `JSONLOGIC_RAW_ARGUMENT_OPERATIONS` and `JSONLOGIC_LAMBDA_OPERATIONS` kept in step (the load-time walk in `definitions/transition.py` reads them).
- A change of operator semantics changes how deployed definitions route. A numeric string must match `comparison._PLAIN_NUMBER_RE`, never bare `float()`.
- `tool_observer.begin_tool` propagates an observer error (a call that cannot be logged must not run). `end_tool`, `begin_approval` and `end_approval` never raise.
- `codes.message_source` is a record for `turn/start`. Never read it in policy, handlers or a prompt, and wrap one `converse` call, never a `yield`.
- Library paths are confined with `security.resolve_within`, writes go through `fileio.atomic_write` (a create without `overwrite` is exclusive), reads use `regular_only`. `save_executable` checks at origin `model` before the file exists, takes the `id` from the name and refuses the id of a built-in in any letter case.
- `visualize.graph.build_fsm_graph` is the one graph of a definition for the exporters and the monitor. Do not build nodes and edges elsewhere, truncate text in it, or wire `FSMValidator` into a renderer.

## Failure modes

- `FSMError(message, details=None)` in `definitions/errors.py` is the root. Defined there: `ConversationBusyError`, `RunBudgetExceededError`, `BuildError`, `MissingExecutorError`, `ModelNotConfiguredError`, `FSMDefinitionNotFoundError` (these four are also `ValueError`), `OKFError`, `SkillError`, `AgentError`, `StateNotFoundError`, `InvalidTransitionError`, `LLMResponseError` and its subclass `PromptTooLargeError`, `TransitionEvaluationError`, `ClassificationError` and its subclass `ClassificationResponseError`.
- An invalid definition: pydantic `ValidationError` (a `ValueError`) from `FSMDefinition`. `load_fsm_from_file` raises `FileNotFoundError` for a missing file and `ValueError` for everything else; `load_fsm_definition` raises `FSMDefinitionNotFoundError` for an id that is no path.
- The checkers return results, not exceptions: `FSMValidationResult`, `CheckReport`, `GraphVerdict`, `UpgradeResult.refusal`. `ValueError` is for a host bug: a malformed catalog or role file, a bad `origin`.
- `evaluate_logic` raises `TransitionEvaluationError` for a spent bound, an operator off the allow-list or a division by zero; any other operator error is logged and gives False, or UNDEFINED for arithmetic. Inside `TransitionEvaluator` a condition whose logic raises does not pass.
- Expansion: `ExpansionError` (`FSMError` and `ValueError`, with a `code`) for a template, a plain `ValueError` for a derived form.
- Executables: `ExecutableError`, with `ExecutableDocumentError` (`.problems`) and `InstantiationError` (both also `ValueError`), then `TemplateExpansionError` and `InstanceIdentityMismatchError` under the latter. `PatternBodyError` (`FSMError` and `ValueError`) and its subclass `PresetError`. `JsonPatchError` carries a `code` and applies nothing.
- Libraries: `LibraryError(code)` (also a `ValueError`), under the root `LibraryFailure` it shares with `fsm_llm.synthesis.LibraryError`, a different class.
- Names: `NameCollisionError`, `NameNotFoundError`, `RegistryFrozenError`, all `NameRegistryError(FSMError)`.

## Testing

Run from the repository root with `.venv/bin/python -m pytest <path>`.

- Models and identity: `tests/test_fsm_llm/test_definitions.py`, `test_definition_identity.py`, `test_schema_registry.py` (every field of every model reachable from `FSMDefinition` is in the version table).
- Kinds and ranking: `test_state_kinds.py`, `test_kind_call.py`, `test_transition_evaluator.py`, and `test_kind_equality.py`, which compares `fsm_id`, dump hashes, findings and request bytes with `tests/test_fsm_llm/fixtures/kind_equality_baseline.json`. A difference there is a behaviour change to explain, not a fixture to refresh.
- Forms and macros: `test_call_state.py`, `test_wait_state.py`, `test_one_graph_parallel_form.py`, `test_role_definitions.py`, `test_synthesize_field.py`, `test_retry_form.py`, `test_one_graph_expand.py`, `test_json_patch.py`.
- Expressions: `test_expressions.py`, `test_one_graph_array_ops.py`, `test_one_graph_obj.py`.
- Checkers: `test_validator_unit.py`, `test_flow_analysis.py`, `test_check_fsm.py`, `test_check_executable.py`, `test_role_check.py`, `test_role_catalog_rules.py`, `test_role_facts.py`, `test_team_checks.py`.
- Executables and gates: `test_executable_models.py` (holds `schemas/executable.schema.json` equal to the models), `test_executable_load.py`, `test_call_eval.py`, `test_call_eval_refusals.py`, `test_model_key_positions.py`, `test_upgrade_executable.py`, `test_convert_envelope.py` (reads `tests/fixtures/envelope_1x/`), `test_executables_corpus.py` (compares `tests/fixtures/executables/`, written by `python -m tests.executables_corpus --write`).
- The rest: `test_codes.py` (the values equal the wire strings), `test_names.py`, `test_run_result.py`, `test_fsm_library.py`, `test_executable_library.py`, `test_visualizer_unit.py`.
- Across packages, in `tests/test_fsm_llm_regression/`: `test_import_laziness.py`, `test_import_contract.py`, `test_module_size_guard.py`, and `test_api_snapshot.py` against `tests/fixtures/api_snapshot.txt` (regenerate with `make api-snapshot` after a public name change).
