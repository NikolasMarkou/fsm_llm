# fsm_llm.reasoning

Path: `src/fsm_llm/reasoning`
Purpose: Multi-strategy structured reasoning on the core `fsm_llm` engine: one run of an orchestrator FSM classifies a problem, calls one of the strategy FSMs, validates the result with bounded retries and returns a core `RunResult`.

## Scope

- In: `solve`/`asolve`, strategy eligibility, the private tools of the graphs, the arithmetic evaluator, the executable wrappers, the `python -m fsm_llm.reasoning` CLI (no console script), and the JSON definitions under `strategies/` (data only, read with `importlib.resources`, never imported as code).
- Not here: the FSM runtime (`API`, `call` states, frame push and pop, `ExecutableRegistry`, `RunContext`, `RunResult`), which is core `fsm_llm`; the `reasoning_react` agent pattern, which lives in `fsm_llm.agents` and runs `reasoning.solve` by name without importing this package.
- Ships in the `llm-fsm` distribution; the `reasoning` extra has no dependencies. `__version__` is re-exported from `fsm_llm.__version__`. The JSON files ship through `[tool.setuptools.package-data]` `"fsm_llm.reasoning" = ["strategies/*.json"]` in `pyproject.toml`.
- Layer position: a sibling of `agents`, `synthesis` and `workflows`, above `simulation` and `engine`. It imports core layers, never `agents` or `meta`.

## Architecture

```mermaid
flowchart TD
    A[asolve] --> G[solving.solve_graph: fit orchestrator and classifier to selection.eligible_choices]
    G --> API[one API.from_definition, targets + private tools]
    API --> pa[problem_analysis]
    pa --> ss[strategy_selection] --> cl[classify: call reasoning.classifier]
    cl --> sel[select: tool reasoning_select] --> rec[record_selection]
    rec --> ex[execute_reasoning: call, choose on classified_problem_type]
    ex --> syn[synthesize_solution] --> val[validate: tool reasoning_validate]
    val --> vr[validate_refine]
    vr -->|retries left| ex
    vr -->|valid or max retries| fa[final_answer]
    cl -->|failed or aborted| sf[solve_failed]
    sel -->|failed or aborted| sf
    val -->|failed or aborted| sf
```

The states from `problem_analysis` on are `strategies/orchestrator.json`. There is no handler and no Python loop over steps: fixed steps are `set`, `clear` and `call` in the JSON, and core `arun_until_terminal` drives the run with message-free steps. A `failed` or `aborted` record of `classify`, `select` or `validate` goes to `solve_failed`; a failed or aborted strategy call still goes on to `synthesize_solution`. `execute_reasoning` is a `call` with `choose.key` `classified_problem_type`, the nine `reasoning.<name>` ids as closed `targets` (plus `targets_from` `{"capability": "strategy"}`) and `fallback` `reasoning.analytical`; in a solve Python replaces `targets` and the classifier intents with the eligible strategies of the registry. `classify` calls `reasoning.classifier`, a 4-state FSM whose last state holds the closed classification.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `solving.py` | `asolve`, `solve`, `solve_graph`, `SolveGraph`, `failed_record`, `final_solution`, `reasoning_summary` | One `API` per solve, closed in a `finally`. `_Targets` serves the fitted classifier under `reasoning.classifier` and delegates other ids to the registry. |
| `selection.py` | `StrategyChoice`, `strategy_choices`, `eligible_choices`, `classification_intents`, `find_choice`, `builtin_choices`, `choices_for`, `ANALYTICAL`, `PROBLEM_KEYS` | The one eligibility rule (anchor D-033 of plan baa37f40). Targets, classifier intents, spelling table, CLI types and solution keys all derive from it. |
| `primitives.py` | `private_primitives`, `strategy_for`, `validate_solution`, `execute_calculation`, `is_solution` | Tools `reasoning_calculate` (always) and, when `choices` is given, `reasoning_select`, `reasoning_validate`. |
| `calculator.py` | `evaluate_expression`, `calculate` | Standard library only; imports nothing of `fsm_llm`. Input is untrusted model text. |
| `executables.py` | `builtin_executables`, `strategy_builtins`, `strategy_registry`, `strategy_id`, `SOLVE_ID` | Nine `GraphExecutable` strategies plus `reasoning.solve` (`_SolveDocument`, run through `asolve`, not resumable). |
| `strategy_files.py` | `FSM_NAMES`, `STRATEGY_ORDER`, `load_document`, `load_fsm`, `strategy_facts`, `solution_keys`, `strategy_id` | Imports nothing else of the package. Holds the `# DECISION` anchors that bind the JSON files. |
| `constants.py` | `ReasoningType`, `OrchestratorStates`, `ContextKeys`, `Defaults`, `ErrorMessages`, `ORCHESTRATOR_HANDLER_ONLY_KEYS`, `SOLVE_DRIVER_KEYS`, tool and executable ids, `solve_step_budget` | State-name constants must match `strategies/orchestrator.json`; `select`, `record_selection`, `validate` have no constant. |
| `utilities.py` | `lookup_reasoning_type`, `map_reasoning_type`, `get_available_reasoning_types` | Built per call from `selection.choices_for`. |
| `exceptions.py` | `ReasoningError`, `ReasoningExecutionError`, `ReasoningRegistryError` | |
| `__main__.py` | CLI `main() -> int` | Output formats `text`, `json`, `detailed`; `--save` (`save_results_to_file`) writes JSON when the suffix is `.json` or `--output json` is set, else text. |
| `__init__.py` | Static `__all__`; registers `_builtin_executables` as source `reasoning` in `EXECUTABLE_SOURCES` | `pyproject.toml` also declares the entry point `reasoning = "fsm_llm.reasoning:_builtin_executables"`. After changing entry points run `.venv/bin/pip install -e . --no-deps`. |
| `strategies/` | 11 `fsm-llm/executable` 2.0 JSON envelopes, see the next table | FSM under `body.fsm`; strategies add `body.strategy` = `{aliases, results, solution_key}`. |

Files of `strategies/` (the id is the executable id; `solution_key` is what the final answer reads):

| File | id | States in order | `solution_key` |
| --- | --- | --- | --- |
| `orchestrator.json` | `reasoning.solve` | problem_analysis, strategy_selection, classify, select, record_selection, execute_reasoning, synthesize_solution, validate, validate_refine, final_answer, solve_failed | none |
| `classifier.json` | `reasoning.classifier` | analyze_domain, analyze_structure, identify_reasoning_needs, recommend_strategy | none |
| `simple_calculator.json` | `reasoning.simple_calculator` | extract_elements, perform_calculation, record_calculation | `calculation_result` |
| `analytical.json` | `reasoning.analytical` | decompose, analyze_components, identify_patterns, integrate_findings | `integrated_analysis` |
| `deductive.json` | `reasoning.deductive` | identify_premises, apply_logic, derive_conclusion | `deductive_conclusion` |
| `inductive.json` | `reasoning.inductive` | gather_observations, identify_commonalities, form_hypothesis, test_generalization | `inductive_hypothesis` |
| `abductive.json` | `reasoning.abductive` | identify_observations, generate_hypotheses, evaluate_hypotheses, select_best_explanation | `best_explanation` |
| `analogical.json` | `reasoning.analogical` | define_target_problem, find_source_analogs, map_correspondences, transfer_insights, evaluate_analogy_fit | `analogical_solution` |
| `creative.json` | `reasoning.creative` | explore_perspectives, generate_ideas, combine_concepts, evaluate_novelty | `best_creative_solution` |
| `critical.json` | `reasoning.critical` | identify_claims, examine_evidence, analyze_logic, consider_alternatives, form_judgment | `critical_assessment` |
| `hybrid.json` | `reasoning.hybrid` | identify_components, apply_analytical, apply_logical, apply_creative, critical_evaluation, integrate_solution, finalize_hybrid | `final_hybrid_solution` |

## Public interface

`__all__`: `solve`, `asolve`, `ReasoningType`, `ReasoningError`, `ReasoningExecutionError`, `ReasoningRegistryError`, `get_available_reasoning_types`, `__version__`.

```python
async def asolve(
    problem: str, *,
    registry: ExecutableRegistry | None = None,
    context: RunContext | None = None,
    model: str | None = None,
    llm_interface: LLMInterface | None = None,
    initial_context: Mapping[str, Any] | None = None,
    max_steps: int | None = None,
    max_seconds: float | None = None,
) -> RunResult
def solve(problem: str, **options: Any) -> RunResult   # run_sync over asolve
def get_available_reasoning_types(*, registry=None) -> dict[str, str]
```

- `registry=None` is the nine built-ins. A registry must yield at least two eligible strategies, one named `analytical`.
- `context` supplies interface, event log, cancel token, shared ledger, limits and tools, never `callables`. An explicit `llm_interface` wins. `max_steps`/`max_seconds` narrow the context's and may not widen them.
- `model` goes through `fsm_llm.llm.resolve_model` (argument, then env `LLM_MODEL`) and is used only without an injected interface.
- `max_steps=None` is `solve_step_budget(30, 10)` = 180 for the shipped files, narrowed by the context's limit.

Outcomes of `asolve` that are returned as a `RunResult`:

| Outcome | `status/reason` | Payload |
| --- | --- | --- |
| Finished | `ok` | `answer`, `outputs["final_solution"]`, `handle`; `detail`: `reasoning_trace`, `summary`, `final_context`, `all_responses` |
| Cancel token set (before or during the run) | `aborted/cancelled` | `detail["message"]`, `detail["partial_context"]` (`None` before the run starts) |
| Budget or shared ledger spent | `aborted/budget_spent` | plus `budget`, `limit`, `steps_done` or shared-ledger detail |
| Run loop dwell rule stopped it | `aborted/<suspension reason>` (message says it needs user input) | plus `suspended=True`, `steps_done` |
| `LLMResponseError` in the cause chain | `failed/<reason of the error>`, for example `provider_error` or `prompt_too_large` | plus `error` (exception type name only) |
| Ended in `solve_failed` (`classify`, `select` or `validate` call failed or aborted) | the record's own status and reason (`solving.failed_record` accepts `failed` and `aborted`, so this can be `aborted/budget_spent`) | `partial_context` is the final data |

Other module-level surface:

- `utilities.map_reasoning_type(type_str, *, registry=None) -> str`: name or alias, case and padding ignored; unknown is `analytical` with a WARNING. `utilities.lookup_reasoning_type` is the form that returns `None`.
- `executables.builtin_executables() -> list[GraphExecutable]`: nine strategies in `STRATEGY_ORDER`, then `reasoning.solve`. `strategy_registry() -> ExecutableRegistry`: new registry with the nine strategies only.
- `reasoning.solve` as an executable: input `problem`, optional `context` (mapping) and `preferred_reasoning_type` (str). Its result drops `final_context`, `all_responses`, `partial_context` and `message` from `detail` and carries both identities. It refuses seed, setup, finish, `seconds_exempt_states`, handle, on_start and resumable runs with `TypeError`.
- `primitives.private_primitives(choices=None) -> ToolRegistry`: a host that pushes a built-in calculator graph from its own `call` state passes `API(tools=private_primitives())`.
- `strategy_files` readers: `load_document(name)` (deep copy of the envelope, `KeyError` outside `FSM_NAMES`), `load_fsm(name)` (deep copy of `body.fsm`), `strategy_facts(name)` (`{aliases, results, solution_key, description}`, `KeyError` outside `STRATEGY_ORDER`), `solution_keys()`, `strategy_id(name)` = `reasoning.<name>`.
- CLI: `python -m fsm_llm.reasoning [PROBLEM] [--type/-t TYPE] [--executables DIR] [--context/-c JSON] [--model/-m MODEL] [--env-file PATH] [--output/-o text|json|detailed] [--save/-s FILE] [--verbose/-v] [--quiet/-q] [--list-types] [--version]`. `--type` accepts exact strategy names of the loaded registry (miss: exit 2) and sets `preferred_reasoning_type`. `--quiet` with `--verbose` is refused. Exit 0 ok, 1 failure, 2 usage error from argparse, 130 Ctrl-C.

## Data shapes

- `ReasoningType(str, Enum)`: `simple_calculator`, `analytical`, `deductive`, `inductive`, `abductive`, `analogical`, `creative`, `critical`, `hybrid`.
- `STRATEGY_ORDER`: `simple_calculator`, `analytical`, `deductive`, `inductive`, `creative`, `critical`, `hybrid`, `abductive`, `analogical` (written explicitly; a glob would be alphabetical).
- `StrategyChoice` (frozen): `name`, `target_id`, `description` (one line, at most 300 characters), `aliases`, `solution_key`.
- `PROBLEM_KEYS`: `problem_statement`, `problem_components`, `constraints`, `problem_type`. These are the inputs a pushed strategy gets and the only inputs an eligible strategy may declare.
- Envelope of every file in `strategies/`: `schema` `"fsm-llm/executable"`, `schema_version` `"2.0"`, `id`, `name`, `description`, `capabilities`, `lifecycle` `"builtin"`, `body.fsm`; `contract` on all but `classifier.json`, `requires` on all but `hybrid.json`.
- Strategies: `capabilities` `["strategy"]`, `contract.inputs` `["problem_statement"]`, `contract.outputs` `[]` (a run returns every non-None key of `results`). `requires` is `{}` except `simple_calculator.json` (`tools` `["reasoning_calculate"]`) and absent in `hybrid.json`.
- `orchestrator.json`: `capabilities` `[]`; `contract` `problem` in, `final_solution` out; `requires.tools` `reasoning_select`, `reasoning_validate`; `requires.executables` `reasoning.classifier`. `problem_statement`, which the states read, is seeded by `solving.py` and not declared in the contract. `classifier.json`: no `contract`, `requires.tools` `[]`.
- `body.strategy.results` maps the key written into the caller's context to the key in the strategy's own context; the call state merges those values when the child frame is popped. Renames: `deductive_conclusion` <- `conclusion`; `inductive_hypothesis` <- `hypothesis`; `best_explanation` <- `best_hypothesis`; `explanation_confidence` <- `confidence_in_explanation`; `analogical_solution` <- `adapted_solution_or_understanding`; `analogy_confidence` <- `analogy_confidence_rating`; `assessment_confidence` <- `confidence_rating`; `hybrid_synthesis_summary` <- `reasoning_synthesis`; `calculation_error_details` <- `calculation_error`. Other result keys keep their names (for example `key_insights`, `integrated_analysis`, `logical_validity`, `generalization_strength`, `innovation_rating`).
- Classifier output to orchestrator context: `solving._CLASSIFIER_RETURNS` (`recommended_reasoning_type`, `classification_justification` <- `strategy_justification`, `problem_domain`, `alternative_approaches`).
- `reasoning_trace` in the result: `{steps, total_steps, reasoning_types_used, final_confidence, execution_time_seconds}`; `steps` are orchestrator state names.
- `Defaults`: `MAX_RETRIES` 3, `MIN_SOLUTION_LENGTH` 20, `MAX_TOTAL_STEPS` 50, `STRATEGY_DESCRIPTION_CHARS` 300. Call frame budgets in the orchestrator file: `classify` 10 steps, `execute_reasoning` 30.

## Invariants and constraints

Selection and routing:

- One eligibility rule, `selection.strategy_choices`: kind and capability `strategy`, latest version of its id, has a strategy declaration, not `deprecated`, contract inputs within `PROBLEM_KEYS`, ASCII identifier name unique case-insensitively. Do not filter a second time elsewhere and do not make `procedure` executables eligible.
- `execute_reasoning.call.choose.targets` and the classifier's intents come from the same list in `solve_graph`. Intents are capped at 15 with `analytical` kept.
- Strategy choice (`primitives.strategy_for`): the classifier's recommendation (unknown or missing: `analytical` with a WARNING), then a known `preferred_reasoning_type` overrides it.
- A model reply must not pick the strategy or open the validation gate. `ORCHESTRATOR_HANDLER_ONLY_KEYS` (`validation_result`, `validation_checks`, `max_retries_reached`, `retry_count`, `solution_confidence`, `reasoning_type_selected`, `classified_problem_type`, `calculation_result`, `calculation_error_details`, `preferred_reasoning_type`) are the `handler_only_keys` of the orchestrator; do not remove one. `classified_problem_type` is set only from the `select` record (`call_result.value.target` in `record_selection`) and the verdict only from `validation_record` (in `validate_refine`). `reasoning_strategy`, a model extraction, never drives the choice.
- `SOLVE_DRIVER_KEYS` (`reasoning_type_selected`, `classified_problem_type`, `call_result`, `validation_record`) are dropped from a caller's `initial_context`.

Validation and retries:

- `validate_solution` checks `has_solution`, `has_insights`, `sufficient_detail` (over 20 characters), `addresses_problem` (content-word overlap); arithmetic problems skip the last three in substance. `0` and `False` are solutions; a present `calculation_error_details` means no solution. `retry_count` starts at 0 (`problem_analysis` sets it); a failed check increments it (up to 3) before `max_retries_reached = retries >= 3` is computed, so there are at most 3 attempts (2 re-runs) and the third failure goes to `final_answer`. The `validate_refine` `purpose` text "max 3 times" is prompt text and does not set the limit.
- `final_solution` reads `final_solution`, `proposed_solution`, then each choice's `solution_key`; with none it returns `Maximum retry attempts exceeded` or `Solution process completed, but no explicit solution found.`
- `execute_reasoning` clears `proposed_solution`, `key_insights`, `validation_result` and nulls `calculation_result` and `calculation_error_details` on every entry. Do not move the clear to `synthesize_solution` (a retry would judge the old answer). `final_answer` sets the fixed refusal text over whatever the model wrote when a calculation was refused.
- A failed `classify`, `select` or `validate` goes to `solve_failed`; do not route a failed `validate` to `validate_refine`.

Calculator:

- The model only writes the expression; `record_calculation` writes `calculation_result` and `calculation_error` from the handler-only `call_result` with `set`. A call whose status is not `ok` yields `the calculator did not run`. Do not write them through `returns`.
- Bounds: 200 characters, 100 expression nodes, `|exponent| <= 1000`, integers up to 2048 bits, finite results, operators `+ - * / // % **` and unary `+ -`. `^` is refused; do not rewrite it to `**`. A refused or unrun calculation is never replaced by the model's own arithmetic.
- The edge `extract_elements` to `perform_calculation` is unconditional; do not gate it on the expression. All three states have empty `response_instructions` (no reply call).

Strategy files:

- No file needs a handler. State `id` equals its key. Prompts tell the model not to ask the user questions; runs are message-free.
- `hybrid` is the only strategy with a loop: `critical_evaluation` returns to `identify_components` while `needs_refinement == true` and `visits.critical_evaluation < 3`, else goes to `integrate_solution`. `identify_components` clears the body keys and `needs_refinement` on every entry; without the clear the loop is a no-op. Do not replace the `visits` bound with a model-counted value.
- The eight chat strategies (all but `simple_calculator`) give every state `context_scope.read_keys`: the four problem keys plus keys of earlier states, never the state's own declared keys; `hybrid` has its own windows and its first state also reads `evaluation_results`. Do not strip or widen these: unscoped prompts exceed the prompt size cap.
- File text must equal `json.dumps(json.loads(text), indent=2, ensure_ascii=True) + "\n"` (ASCII, LF).
- Comments cannot live in JSON; the `# DECISION` anchors that bind these files are in `strategy_files.py`.

Runtime:

- A solve keeps nothing between calls. Do not cache the `API` or add a solver object with a lock. Partial context is read before `api.close()`.
- On a suspended run, `context.raise_if_stopped()` runs before the suspension is mapped, so a cancel or a spent shared ledger wins.
- `KeyboardInterrupt` and `SystemExit` are not caught by the solve body and propagate unwrapped.
- No `converse` call, no handler registration and no import of `fsm_llm.agents` in this package.

## Dependencies

- Core `fsm_llm`: `API`, `FSMDefinition`, `aio.run_sync`, `core.codes`, `core.results.RunResult`, `engine.context.RunContext`, `engine.executables` (registry, `GraphExecutable`, `code_backed.stop_of`, `directory.load_directory_registry`), `engine.kinds.primitives.with_private_tools`, `engine.kinds.targets.ResolvedTarget`, `engine.api.suspension.run_suspension`, `llm.resolve_model`, `tools`, `text.capped_line`, `logging`. The JSON files rely on the executable envelope loader, `call`/`set`/`clear` state fields, `handler_only_keys`, `context_scope`, `visits`, `classification_extractions` and JsonLogic expressions.
- CLI also uses `cli_support` and `context.filtering.redacting_json_default`.
- Standard library otherwise (`ast`, `argparse`, `json`, `importlib.resources`). No third-party packages.

## Failure modes

- Hierarchy: `FSMError` -> `ReasoningError` -> `ReasoningExecutionError(message, reasoning_type=None, **kwargs)` and `ReasoningRegistryError` (also a `ValueError`).
- Raised before any model call: `ValueError` (`problem` not a `str`, a bad or widened limit, an injected interface without `complete`), `TypeError` (a `registry` or `context` of the wrong type), `ReasoningRegistryError` (no eligible `analytical`, or fewer than two eligible strategies, from `selection.eligible_choices`), `ModelNotConfiguredError` (no model and no injected interface).
- Raised during the run: an error whose cause chain holds no `RunCancelledError`, `RunBudgetExceededError` or `LLMResponseError` (`code_backed.STOP_ERRORS`) raises `ReasoningExecutionError` with `details={"conversation_id", "partial_context"}`.
- Not raised: the three stop errors above, a dwell-rule stop, and a failed or aborted `classify`, `select` or `validate` call. These return a `RunResult` with no answer.
- A missing or unparsable strategy file raises its own error from `strategy_files._document` (a packaging bug). A file that is not a valid executable makes `executables._envelope` raise `ExecutableError` with the first five validation errors.
- `fsm-llm-validate` exits valid but warns on most strategy files (`required_context_keys` with no transition condition on them) and, in the orchestrator, on `classify`, `select` and `execute_reasoning` sharing the result key `call_result`. Records are stamped per state, so the files work as written.
- The `validate_refine` extraction instructions say "Handlers set validation_result and manage retry_count", but no handler exists; the state's `set` writes both.
- CLI: a result with no answer is one `error:` line on stderr and exit 1; a traceback prints only with `--verbose`. Library logging is enabled only by `--verbose`.

## Working here

- Read the `# DECISION` anchors first: `solving.py`, `selection.py`, `calculator.py`, `constants.py`, `__main__.py`, and `strategy_files.py` for every rule about the JSON files.
- After editing a `body.fsm`, regenerate fixtures in `tests/fixtures/executables/reasoning/` with `.venv/bin/python -m tests.executables_corpus --write` and review the hash pins in `tests/test_fsm_llm_reasoning/test_golden_tables.py`.
- The `recommend_strategy` state of `strategies/classifier.json` is generated from `selection.py`: `.venv/bin/python -m tests.test_fsm_llm_reasoning.classifier_file --write`. Do not edit it by hand.
- New built-in strategy: add `strategies/<name>.json` with the envelope shape above, add the name to `FSM_NAMES` and `STRATEGY_ORDER`, add the `ReasoningType` member, add `reasoning.<name>` to `execute_reasoning.call.choose.targets`, regenerate the classifier file and the fixtures. CLI `--type` and `--list-types` need no edit.
- `simple_calculator.json` holds the calculator instruction text twice (`field_extractions[0].extraction_instructions` and the state's `extraction_instructions`); they are identical today, keep them in sync.
- Check one file: `.venv/bin/fsm-llm-validate --fsm src/fsm_llm/reasoning/strategies/<name>.json`.
- Use `ContextKeys` constants in Python. A key the model must never write goes into the FSM's `handler_only_keys`.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/` (strategy files: `test_strategy_files.py`, `test_strategy_scopes.py`, `test_strategy_contract.py`, `test_golden_tables.py`, `test_classifier_intents.py`, `test_orchestrator_call.py`). The LLM is mocked or scripted; `test_engine_scripted.py` runs whole solves through core.
- Real run: `.venv/bin/python -m fsm_llm.reasoning "What is 2 + 2?" --model ollama_chat/qwen3.5:4b`.
- Lint and types from the repo root: `make lint`, `make type-check`.
