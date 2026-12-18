# core

Path: `src/fsm_llm/core`
Purpose: Bottom layer package of FSM-LLM: the FSM language (models, load rules, state kinds), JsonLogic evaluation, transition selection, static verification, diagrams, plain-file libraries and shared vocabularies. No model calls.

FSM-LLM (`fsm_llm`, distribution `llm-fsm`) is a Python framework in which JSON-defined finite state machines (FSMs) are driven by an LLM. `core` is its lowest layer: everything decidable from a definition document and a dict of data.

## Scope

- In: what can be decided from a definition document and a dict of data, plus the seams and value types that layers above share.
- Out: running turns and state executors (`fsm_llm/engine/`), LLM requests (`fsm_llm/llm/`), tool execution (`fsm_llm/tools/`), approvals (`fsm_llm/policy/`), event log writing (`fsm_llm/runtime/`), synthesis gates (`fsm_llm/synthesis/`).
- `core` imports the kernel (`constants`, `logging`, `text`, `fileio`, `security`, `cli_support`) and itself. `cli_support` is imported inside a function (`visualize/cli.py`). `core` imports no `engine`, `llm`, `context`, `handlers`, `tools`, `policy`, `okf`, `skills` or subpackage module (contract `core-imports-no-higher-layer` in `.importlinter`).
- `core/__init__.py` is empty. Import by module or child package.

## Architecture

```mermaid
flowchart TD
    subgraph children[child packages]
        D[definitions: models, load rules, errors, expander, executable envelope]
        E[expressions: evaluate_logic]
        V[verify: FSMValidator, check_fsm, check_executable, upgrade, CLI]
        Z[visualize: FSMGraph, ASCII, Mermaid, DOT, CLI]
    end
    L[loaders.py] --> D
    SK[state_kinds.py: KINDS registry] --> KC[kind_call.py]
    SK --> KL[kind_llm.py]
    SK --> KH[kind_hooks.py]
    SK --> KF[state_kinds_forms.py]
    D -->|kind_of, state_problem, definition_problem| SK
    D -->|expander only| E
    TE[transition_evaluator.py] --> D
    TE -->|evaluate_logic, is_missing| E
    D -.->|lazy import, edge rule at load| TE
    V --> D
    V --> L
    V --> SK
    Z -->|read_json_object| L
    Z -->|raw_kinds| SK
    FL[fsm_library.py] -->|check_fsm| V
    EL[executable_library.py] -->|check_executable| V
    EL --> FL
    DL[design_library.py] --> FL
    R[results.py] --> C[codes.py]
    D --> C
```

How the parts connect:

- Load: `loaders.load_fsm_from_file` reads JSON, calls `expand_if_template` (`definitions.expand` for a `template` header, `definitions.synthesize_form` for a `synthesize` state), then constructs `FSMDefinition`. Validators on the models ask `state_kinds` for each kind's rules and, for `call`, `parallel` and `wait`, run the state's edges through the real `TransitionEvaluator` on sample results.
- Select: `TransitionEvaluator` merges context data, overlays `visits`, evaluates each condition with `expressions.evaluate_logic`, and ranks passing transitions by `priority`.
- Verify: `verify` judges the same documents statically and reads the same kind specs, loader helpers and JsonLogic read helpers from `definitions`.
- Draw: `visualize` reads raw dicts through `loaders.read_json_object`; it runs neither the loader nor the validator.
- Store: the three libraries share the helpers of `fsm_library.py` (confinement, exclusive create, capped read, `LibraryError`) and differ in subfolder and in what they check before a write.

## Child packages

| Package | Role | Main entry points |
| --- | --- | --- |
| `definitions/` | Pydantic models and pure load-time rules; `FSMError` hierarchy; template expander; JSON patch; executable envelope 2.0, identities, instantiation | `FSMDefinition`, `State`, `Transition`, `fsm_id_of`; by module name `expand`, `executable`, `executable_instance`, `executable_preset` |
| `expressions/` | Pure, bounded JsonLogic evaluator with a closed operator allow-list | `evaluate_logic(logic, data)`, `get_var`, `is_missing` |
| `verify/` | Static verification, model-origin rules (V7), `call.eval` gate, role and team rules, `--upgrade` | `FSMValidator`, `check.check_fsm`, `check.check_executable`, `executable.load_executable`, `eval_gate.judge_eval_graph`, `fsm-llm-validate` |
| `visualize/` | One graph model and three renderers | `build_fsm_graph`, `to_mermaid`, `to_dot`, `visualize_fsm_ascii`, `fsm-llm-visualize` |

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `loaders.py` | `read_json_object`, `expand_if_template`, `load_fsm_from_file`, `load_fsm_definition` | `expand_if_template` is the one expansion hook; an id that is not a path raises `FSMDefinitionNotFoundError` (no registry) |
| `transition_evaluator.py` | `TransitionEvaluator`, `TransitionEvaluatorConfig` | `_winning_entries` is the one ranking, shared by `evaluate_transitions` and `winning_targets` |
| `state_kinds.py` | `KindSpec`, `KINDS`, `StateKindName`, `CONVERSATION`, `LLM`, `CALL`, `PARALLEL`, `WAIT`, `kind_of`, `get_kind`, `raw_kinds`, `state_problem`, `definition_problem`, `owned_result_keys`, `declared_tool_names` | Stdlib plus sibling leaves only, so `definitions` can import it. `KINDS` order is the detection order |
| `kind_call.py` | `EdgeRule`, `check_result_edges`, `CALL_SAMPLES`, `PARALLEL_SAMPLES`, `WAIT_SAMPLES`, `wait_samples`, hooks of `call`, `parallel`, `wait`, default result keys | Stdlib-only leaf; services it needs from above are passed in as arguments |
| `kind_llm.py` | Hooks of the `llm` kind | Stdlib-only leaf |
| `kind_hooks.py` | Registry-free hook defaults, `_on_failure_check`, `_result_key_of` | Imported only by `state_kinds` |
| `state_kinds_forms.py` | `RawLintServices` | Re-exported by `state_kinds`; import it from there |
| `codes.py` | `Status`, `Reason`, `SUSPENSION_REASONS`, `CompletionKind`, `Lifecycle`, `MessageSource`, `ToolErrorCode`, `Purpose`, `LlmFailureCode`, `message_source`, `current_message_source`, `status_of_stop_reason`, `status_of_tool_status` | Stdlib only; values are wire strings |
| `results.py` | `RunResult`, `Identity`, `as_run_result` | Frozen, `extra="forbid"`; `success` is a property |
| `coerce.py` | `coerce_confidence`, `coerce_int`, `coerce_float`, `parse_bool_word` | Bool vocabulary is closed (`true/yes/y/1`, `false/no/n/0`) |
| `names.py` | `NameRegistry` and its errors | Entry-point group read once, on first miss or `freeze()` |
| `redaction.py` | `redact_context`, `REDACTED`, `CYCLE_PLACEHOLDER` | Lives here so `tools` can use it without importing `context` |
| `tool_observer.py` | `ToolObserver` protocol, `install_tool_observer`, `reset_tool_observer`, `begin_tool`, `end_tool`, `begin_approval`, `end_approval` | ContextVar seam; `runtime/scope.py` installs the log side |
| `fsm_library.py` | `save_fsm`, `list_fsms`, `load_fsm`, `fsm_path`, `safe_name`, `SaveResult`, `LibraryError`, `LibraryFailure`, `LIBRARY_CODES`, `MAX_FSM_BYTES` | Also holds the private helpers shared by the other two libraries |
| `executable_library.py` | `save_executable`, `list_executables`, `load_executable_doc`, `executable_path`, `executables_path`, `executables_dir`, `refuse_reserved` | Save checks at origin `model` before the file exists and sets `id` to the name |
| `design_library.py` | `save_design`, `load_design`, `list_designs`, `design_path`, `MAX_DESIGN_BYTES`, `MAX_DESIGNS_LISTED` | 4 MiB cap, mode 0600, lists the 100 newest files |

## Public interface

- `TransitionEvaluator(config=None).evaluate_transitions(current_state: State, context: FSMContext, extracted_data=None) -> TransitionEvaluation`; raises `TransitionEvaluationError`.
- `TransitionEvaluator.transition_passes(transition, context: dict) -> bool`, `TransitionEvaluator.winning_targets(transitions, context: dict) -> list[str]` (`[]` blocked, one deterministic, several ambiguous).
- `load_fsm_from_file(path: str, *, options=None) -> FSMDefinition`; `FileNotFoundError` for a missing file, `ValueError` for everything else.
- `load_fsm_definition(fsm_id_or_path: str, *, options=None) -> FSMDefinition`.
- `kind_of(state) -> KindSpec` (never raises), `get_kind(name) -> KindSpec` (`KeyError` for unknown).
- `check_result_edges(rule: EdgeRule, transitions, handler_only, evaluator, logic_keys, owned) -> str | None`: a refusal message or `None`.
- `save_fsm(root, name, data, *, overwrite=False, inputs=(), catalog=None) -> SaveResult(path, name, warnings)`.
- `save_executable(root, name, doc, *, allow, bases=None, resolver=None, reserved=(), overwrite=False) -> SaveResult`; `allow` is required (it may be `None`, which means an empty allow-list).
- `save_design(root, name, doc, *, overwrite=False) -> Path`; `load_design(root, name) -> dict`; `list_designs(root) -> [(name, mtime, document_or_None)]`.
- `NameRegistry(namespace, *, entry_point_group=None)` with `register`, `get`, `resolve`, `list`, `items`, `name_of`, `freeze`, `load_entry_points`.
- `redact_context(data: dict) -> dict`.
- `message_source(source)` context manager and `current_message_source()`.
- Console scripts served from here: `fsm-llm-validate --fsm PATH [--upgrade]` (`verify/cli.py`), `fsm-llm-visualize --fsm PATH [--style full|compact|minimal] [--format ascii|mermaid|dot]` (`visualize/cli.py`). Both are declared in `pyproject.toml`.

## Data shapes

State kinds (`state_kinds.KINDS`):

| Kind | Config field | Default result key | `requires_*` | `role_fields` |
| --- | --- | --- | --- | --- |
| `conversation` | none | none | none | `persona`, `instructions`, `model`, `context_scope` |
| `llm` | `llm` | kernel constant `DEFAULT_COMPLETION_RESULT_KEY` | none | `persona`, `instructions`, `model`, `tools`, `context_scope` |
| `call` | `call` | `call_result` | `requires_targets` | `persona`, `instructions`, `model`, `tools`, `approval`, `max_seconds` |
| `parallel` | `parallel` | `parallel_result` | none | none |
| `wait` | `wait` | `wait_result` | `requires_executor` | none |

`synthesize` is not a kind: it is expanded into `call` states and one conversation state before validation. The module docstring of `state_kinds.py` names the five kinds and says `synthesize` is a derived form; `TestRegistryShape.test_the_module_docstring_names_the_same_kinds_as_the_registry` holds the two together.

- Result records carry a `status` (a `codes.Status` value) and a `reason` when set (a `codes.Reason` value). `kind_call` holds the sample records the loader tests edges against: `absent` (no record), `running`, `failed`, `aborted`, plus `partial` for a several-notice wait and `timeout` for a wait with a timeout.
- `EdgeRule.routed` maps a sample label to the state its failure edge goes to instead of `on_failure`. Only `wait_edge_rule` sets it: `{"timeout": on_timeout}` for a wait with a timeout, whose timeout sample is `failed` with reason `budget_spent`.
- `RunResult`: `status`, `reason`, `outputs`, `answer`, `detail`, `identity: Identity(template_identity, instance_identity)`, `handle`.
- `SUSPENSION_REASONS` is the frozenset `needs_user_input`, `awaiting_notice`, `awaiting_approval`.
- `LibraryError.code` is one of `LIBRARY_CODES`: `bad_name`, `exists`, `not_found`, `invalid`, `io`, `unsafe_path`.
- Library layout under one root: `fsms/<name>.json` (2 MiB read cap), `executables/<name>.json`, `design/<name>.json`. Names fully match `[a-z0-9][a-z0-9_-]{0,63}` after lowercasing and turning whitespace runs into `-`.

## Invariants and constraints

- Transition ranking is by `priority` only: unique lowest number wins; a tie at the lowest number across distinct targets is AMBIGUOUS; equal-priority edges to one target are one candidate; none passing is BLOCKED. Change the ranking only in `_winning_entries`, because the loader certifies failure edges with it.
- For `call`, `parallel` and `wait`, the `on_failure` edge must win outright on the `failed` and `aborted` samples. Exception: the `timeout` sample of a `wait` (`failed/budget_spent`) must be won by the `on_timeout` edge. No edge may pass with no result or a `running` one (including the partial `running` record of a several-notice wait). Do not relax "win outright" to "passes" or "wins or ties".
- Kind rules live once, in the `KindSpec`. Consumers read the spec and never test `state.llm` or `state.synthesize`. `State.kind` is a property, never a field, or `fsm_id` moves.
- `parallel_raw_declared_targets` and `wait_raw_declared_targets` never return an empty tuple: synthesis gate G5 reads "names a target" as "refuse the state".
- A `wait` correlation key must be in `handler_only_keys` and classified by no state.
- `FSMValidator.validate()` is never stricter than `FSMDefinition(**data)`. Stricter rules go in `verify/check.py` and its siblings.
- `fsm_id` hashes the non-default fields of a definition. A new model field needs a default that keeps existing ids and an entry in `definitions/schema.py`.
- `begin_tool` propagates an observer error (a call that cannot be logged must not run). `end_tool`, `begin_approval` and `end_approval` never raise. The observer gets a read-only view of the arguments.
- The `message_source` scope is a record for `turn/start`. Do not read it in policy, handlers, the HITL gate or a prompt, and do not hold it across a `yield`.
- `redact_context` replaces values and keeps keys, fails closed past `MAX_CONTEXT_FILTER_DEPTH`. Matching goes through `constants.is_forbidden_context_entry`; never inline a secret pattern.
- Library writes go through `fileio.atomic_write`; a create without `overwrite` is exclusive (`os.link`). Stored files are read with `regular_only` (a FIFO would block a plain `open`). Paths are confined with `security.resolve_within` and must equal the plain path (no symlinks).
- `save_fsm` refuses only `CheckReport.load_errors`; flow errors come back as warnings. `save_executable` refuses any `check_executable` error at origin `model`, takes the `id` from the name, and refuses a name equal in any case to a reserved built-in id.
- Enum members of `codes.py` are formatted with `.value`, never an f-string or `str()`. `status_of_tool_status("unknown")` raises on purpose: an unknown outcome is not a failure. `parse_bool_word` has a closed vocabulary; do not add words.
- `expressions` operators are pure and bounded (depth, work, result size). `and`/`or`/`if` stay lazy.
- Executable modules and `definitions.expand` stay lazy: `import fsm_llm` must not load them.

## Dependencies

- Internal: `fsm_llm.constants` (key policy, caps, JsonLogic allow-list, reserved names), `fsm_llm.logging`, `fsm_llm.text` (`safe_text` and capping), `fsm_llm.fileio` (`atomic_write`, `read_bytes`), `fsm_llm.security` (`resolve_within`, credential shapes), `fsm_llm.cli_support` (CLIs, lazy).
- External: `pydantic` v2. `names.py` uses `importlib.metadata` inside its entry-point load.
- Main dependents: `engine`, `llm`, `runtime`, `tools`, `policy`, `handlers`, `context`, `synthesis`, `agents`, `meta`, `monitor`, `fsm_llm/__init__.py`, `fsm_llm/__main__.py`, `fsm_llm/runner.py`.

## Failure modes

- Invalid definition: pydantic `ValidationError` (a `ValueError`) from `FSMDefinition`; wrapped as `ValueError` by `load_fsm_from_file`; returned as findings by `FSMValidator` and `check_fsm`.
- JsonLogic: `TransitionEvaluationError` for bounds, a disallowed operator, division by zero and similar; most other operator errors are logged and give `False`. Inside `TransitionEvaluator`, a condition that raises is a non-passing condition.
- Libraries: `LibraryError` with a `code`. It shares the root `LibraryFailure` with `fsm_llm.synthesis.LibraryError`, which is a different class.
- Names: `NameCollisionError`, `NameNotFoundError`, `RegistryFrozenError`, all `NameRegistryError(FSMError)`. A failing entry point is warned and skipped.
- Template or `synthesize` expansion failure: `ValueError` (`ExpansionError` for a template).
- Coercion: `coerce_int` and `coerce_float` raise `ValueError` for a bool or a non-finite value; `coerce_confidence` maps NaN, infinity and an overflowing integer to its `default`.

## Working here

- Read the `# DECISION plan-.../D-NNN` comments next to the code you edit. They state what not to do, and their tokens are counted by a regression test.
- Keep modules under 800 physical lines. `definitions/fsm.py` (717 lines) is the closest, and `definitions/kinds.py` was split (the `llm` config became `llm_state.py`): split in a pure-move commit before adding code.
- New state kind: config model in `definitions/`, `KindSpec` in `state_kinds.py` with hooks in a leaf module, add it to `KINDS`, and an executor in `engine/kinds/`.
- New JsonLogic operator: allow-list in `fsm_llm/constants.py` plus exactly one dispatch table in `expressions/`.
- New lint rule: `verify/check.py`, `verify/roles.py` or `verify/team.py`, never `FSMValidator.validate()`.
- New status or reason string: add it to `codes.py`; `tests/test_fsm_llm/test_codes.py` checks drift against the owning modules.
- Public name changes: run `make api-snapshot` and review `tests/fixtures/api_snapshot.txt`.
- Tests, from the git repository root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_transition_evaluator.py \
    tests/test_fsm_llm/test_state_kinds.py tests/test_fsm_llm/test_kind_call.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_codes.py \
    tests/test_fsm_llm/test_names.py tests/test_fsm_llm/test_run_result.py
.venv/bin/python -m pytest tests/test_fsm_llm/test_fsm_library.py \
    tests/test_fsm_llm/test_executable_library.py
make lint && make type-check && make lint-imports
```
