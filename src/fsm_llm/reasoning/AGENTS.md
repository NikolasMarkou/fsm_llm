# fsm_llm.reasoning

Path: `src/fsm_llm/reasoning`
Purpose: Multi-strategy structured reasoning on the core `fsm_llm` engine: one run of an orchestrator FSM classifies a problem, calls one of the strategy FSMs, validates the result with bounded retries and returns a core `RunResult`.

## Scope

- In: `solve`/`asolve`, strategy eligibility, the private tools of the graphs, the arithmetic evaluator, the executable wrappers, the `python -m fsm_llm.reasoning` CLI (no console script), and the JSON definitions under `strategies/`.
- Not here: the FSM runtime (`API`, `call` states, frame push and pop, `ExecutableRegistry`, `RunContext`, `RunResult`), which is core `fsm_llm`; the `reasoning_react` agent pattern, which lives in `fsm_llm.agents` and runs `reasoning.solve` by name without importing this package.
- Ships in the `llm-fsm` distribution; the `reasoning` extra has no dependencies. `__version__` is re-exported from `fsm_llm.__version__`.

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

The states from `problem_analysis` on are `strategies/orchestrator.json`. There is no handler and no Python loop over steps: fixed steps are `set`, `clear` and `call` in the JSON, and core `arun_until_terminal` drives the run with message-free steps. A `failed` or `aborted` record of `classify`, `select` or `validate` goes to `solve_failed`; a failed or aborted strategy call still goes on to `synthesize_solution`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `solving.py` | `asolve`, `solve`, `solve_graph`, `SolveGraph`, `failed_record`, `final_solution`, `reasoning_summary` | One `API` per solve, closed in a `finally`. `_Targets` serves the fitted classifier under `reasoning.classifier` and delegates other ids to the registry. |
| `selection.py` | `StrategyChoice`, `strategy_choices`, `eligible_choices`, `classification_intents`, `find_choice`, `builtin_choices`, `choices_for`, `ANALYTICAL`, `PROBLEM_KEYS` | The one eligibility rule (anchor D-033 of plan baa37f40). Targets, classifier intents, spelling table, CLI types and solution keys all derive from it. |
| `primitives.py` | `private_primitives`, `strategy_for`, `validate_solution`, `execute_calculation`, `is_solution` | Tools `reasoning_calculate` (always) and, when `choices` is given, `reasoning_select`, `reasoning_validate`. |
| `calculator.py` | `evaluate_expression`, `calculate` | Standard library only; imports nothing of `fsm_llm`. Input is untrusted model text. |
| `executables.py` | `builtin_executables`, `strategy_builtins`, `strategy_registry`, `strategy_id` | Nine `GraphExecutable` strategies plus `reasoning.solve` (`_SolveDocument`, run through `asolve`, not resumable). |
| `strategy_files.py` | `FSM_NAMES`, `STRATEGY_ORDER`, `load_document`, `load_fsm`, `strategy_facts`, `solution_keys`, `strategy_id` | Imports nothing else of the package. Holds the `# DECISION` anchors that bind the JSON files. |
| `constants.py` | `ReasoningType`, `OrchestratorStates`, `ContextKeys`, `Defaults`, `ErrorMessages`, `ORCHESTRATOR_HANDLER_ONLY_KEYS`, `SOLVE_DRIVER_KEYS`, tool and executable ids, `solve_step_budget` | State-name constants must match `strategies/orchestrator.json`; `select`, `record_selection`, `validate` have no constant. |
| `utilities.py` | `lookup_reasoning_type`, `map_reasoning_type`, `get_available_reasoning_types` | Built per call from `selection.choices_for`. |
| `exceptions.py` | `ReasoningError`, `ReasoningExecutionError`, `ReasoningRegistryError` | |
| `__main__.py` | CLI `main() -> int` | |
| `__init__.py` | Static `__all__`; registers `_builtin_executables` as source `reasoning` in `EXECUTABLE_SOURCES` | `pyproject.toml` also declares the entry point `reasoning = "fsm_llm.reasoning:_builtin_executables"`. |
| `strategies/` | 11 `fsm-llm/executable` 2.0 JSON envelopes: `orchestrator` (`reasoning.solve`), `classifier` (`reasoning.classifier`), and `reasoning.<name>` for each of the nine strategies | Package data, read with `importlib.resources`. FSM under `body.fsm`; strategies add `body.strategy` = `{aliases, results, solution_key}`. |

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
- CLI: `python -m fsm_llm.reasoning [PROBLEM] [--type/-t TYPE] [--executables DIR] [--context/-c JSON] [--model/-m MODEL] [--env-file PATH] [--output/-o text|json|detailed] [--save/-s FILE] [--verbose/-v] [--quiet/-q] [--list-types] [--version]`. `--type` accepts exact strategy names of the loaded registry (miss: exit 2) and sets `preferred_reasoning_type`. Exit 0 ok, 1 failure, 2 usage error from argparse, 130 Ctrl-C.

## Data shapes

- `ReasoningType(str, Enum)`: `simple_calculator`, `analytical`, `deductive`, `inductive`, `abductive`, `analogical`, `creative`, `critical`, `hybrid`.
- `STRATEGY_ORDER`: `simple_calculator`, `analytical`, `deductive`, `inductive`, `creative`, `critical`, `hybrid`, `abductive`, `analogical` (written explicitly; a glob would be alphabetical).
- `StrategyChoice` (frozen): `name`, `target_id`, `description` (one line, at most 300 characters), `aliases`, `solution_key`.
- `PROBLEM_KEYS`: `problem_statement`, `problem_components`, `constraints`, `problem_type`. These are the inputs a pushed strategy gets and the only inputs an eligible strategy may declare.
- `body.strategy.results` maps caller key to strategy-context key (for example `deductive_conclusion` <- `conclusion`); the call state merges those values into the orchestrator's context when the child frame is popped.
- Classifier output to orchestrator context: `solving._CLASSIFIER_RETURNS` (`recommended_reasoning_type`, `classification_justification` <- `strategy_justification`, `problem_domain`, `alternative_approaches`).
- `reasoning_trace` in the result: `{steps, total_steps, reasoning_types_used, final_confidence, execution_time_seconds}`; `steps` are orchestrator state names.
- `Defaults`: `MAX_RETRIES` 3, `MIN_SOLUTION_LENGTH` 20, `MAX_TOTAL_STEPS` 50, `STRATEGY_DESCRIPTION_CHARS` 300. Call frame budgets in the orchestrator file: `classify` 10 steps, `execute_reasoning` 30.

## Invariants and constraints

- One eligibility rule, `selection.strategy_choices`: kind and capability `strategy`, latest version of its id, has a strategy declaration, not `deprecated`, contract inputs within `PROBLEM_KEYS`, ASCII identifier name unique case-insensitively. Do not filter a second time elsewhere and do not make `procedure` executables eligible.
- `execute_reasoning.call.choose.targets` and the classifier's intents come from the same list in `solve_graph`. Intents are capped at 15 with `analytical` kept.
- Strategy choice (`primitives.strategy_for`): the classifier's recommendation (unknown or missing: `analytical` with a WARNING), then a known `preferred_reasoning_type` overrides it.
- A model reply must not pick the strategy or open the validation gate. `ORCHESTRATOR_HANDLER_ONLY_KEYS` are `handler_only_keys` of the orchestrator; `classified_problem_type` is set only from the `select` record and the verdict only from `validation_record`. `reasoning_strategy`, a model extraction, never drives the choice.
- `SOLVE_DRIVER_KEYS` (`reasoning_type_selected`, `classified_problem_type`, `call_result`, `validation_record`) are dropped from a caller's `initial_context`.
- `validate_solution` checks `has_solution`, `has_insights`, `sufficient_detail` (over 20 characters), `addresses_problem` (content-word overlap); arithmetic problems skip the last three in substance. `0` and `False` are solutions; a present `calculation_error_details` means no solution. `retry_count` starts at 0; a failed check increments it (up to 3) before `max_retries_reached = retries >= 3` is computed, so there are at most 3 attempts (2 re-runs) and the third failure goes to `final_answer`.
- `final_solution` reads `final_solution`, `proposed_solution`, then each choice's `solution_key`; with none it returns `Maximum retry attempts exceeded` or `Solution process completed, but no explicit solution found.`
- `execute_reasoning` clears the previous attempt on every entry. Do not move the clear to `synthesize_solution`.
- Calculator: the model only writes the expression. Bounds: 200 characters, 100 expression nodes, `|exponent| <= 1000`, integers up to 2048 bits, finite results, operators `+ - * / // % **` and unary `+ -`. `^` is refused; do not rewrite it to `**`. A refused or unrun calculation is never replaced by the model's own arithmetic.
- `hybrid` is the only strategy with a loop: back to `identify_components` while `needs_refinement == true` and `visits.critical_evaluation < 3`; the entry state clears the body keys, without which the loop is a no-op.
- The eight chat strategies (all but `simple_calculator`) scope every state's prompt with `context_scope.read_keys`. Do not strip or widen these: unscoped prompts exceed the prompt size cap.
- A solve keeps nothing between calls. Do not cache the `API` or add a solver object with a lock. Partial context is read before `api.close()`.
- On a suspended run, `context.raise_if_stopped()` runs before the suspension is mapped, so a cancel or a spent shared ledger wins.
- `KeyboardInterrupt` and `SystemExit` are not caught by the solve body and propagate unwrapped.
- No `converse` call, no handler registration and no import of `fsm_llm.agents` in this package.

## Dependencies

- Core `fsm_llm`: `API`, `FSMDefinition`, `aio.run_sync`, `core.codes`, `core.results.RunResult`, `engine.context.RunContext`, `engine.executables` (registry, `GraphExecutable`, `code_backed.stop_of`, `directory.load_directory_registry`), `engine.kinds.primitives.with_private_tools`, `engine.kinds.targets.ResolvedTarget`, `engine.api.suspension.run_suspension`, `llm.resolve_model`, `tools`, `text.capped_line`, `logging`.
- CLI also uses `cli_support` and `context.filtering.redacting_json_default`.
- Standard library otherwise (`ast`, `argparse`, `json`, `importlib.resources`). No third-party packages.

## Failure modes

- Hierarchy: `FSMError` -> `ReasoningError` -> `ReasoningExecutionError(message, reasoning_type=None, **kwargs)` and `ReasoningRegistryError` (also a `ValueError`).
- Raised before any model call: `ValueError` (`problem` not a `str`, a bad or widened limit, an injected interface without `complete`), `TypeError` (a `registry` or `context` of the wrong type), `ReasoningRegistryError` (no eligible `analytical`, or fewer than two eligible strategies, from `selection.eligible_choices`), `ModelNotConfiguredError` (no model and no injected interface).
- Raised during the run: an error whose cause chain holds no `RunCancelledError`, `RunBudgetExceededError` or `LLMResponseError` (`code_backed.STOP_ERRORS`) raises `ReasoningExecutionError` with `details={"conversation_id", "partial_context"}`.
- Not raised: the three stop errors above, a dwell-rule stop, and a failed or aborted `classify`, `select` or `validate` call. These return a `RunResult` with no answer.
- CLI: a result with no answer is one `error:` line on stderr and exit 1; a traceback prints only with `--verbose`. Library logging is enabled only by `--verbose`.

## Working here

- Read the `# DECISION` anchors first: `solving.py`, `selection.py`, `calculator.py`, `constants.py`, `__main__.py`, and `strategy_files.py` for every rule about the JSON files (JSON holds no comments).
- JSON files must be canonical text: `json.dumps(..., indent=2, ensure_ascii=True)` plus one newline, LF, with each state's `id` equal to its key.
- After editing a `body.fsm`, regenerate fixtures in `tests/fixtures/executables/reasoning/` with `.venv/bin/python -m tests.executables_corpus --write` and review the hash pins in `tests/test_fsm_llm_reasoning/test_golden_tables.py`.
- The `recommend_strategy` state of `strategies/classifier.json` is generated: `.venv/bin/python -m tests.test_fsm_llm_reasoning.classifier_file --write`. Do not edit it by hand.
- New built-in strategy: add `strategies/<name>.json`, add the name to `FSM_NAMES` and `STRATEGY_ORDER`, add the `ReasoningType` member, add `reasoning.<name>` to `execute_reasoning.call.choose.targets`, regenerate the classifier file and the fixtures. CLI `--type` and `--list-types` need no edit.
- Use `ContextKeys` constants in Python. A key the model must never write goes into the FSM's `handler_only_keys`.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/`. The LLM is mocked or scripted; `test_engine_scripted.py` runs whole solves through core.
- Real run: `.venv/bin/python -m fsm_llm.reasoning "What is 2 + 2?" --model ollama_chat/qwen3.5:4b`.
- Lint and types from the repo root: `make lint`, `make type-check`.
