# test_fsm_llm_reasoning

Path: `tests/test_fsm_llm_reasoning`
Purpose: Offline unit tests for the reasoning engine subpackage `fsm_llm.reasoning` (source in `src/fsm_llm/reasoning/`).

## Scope

Covers `constants.py`, `exceptions.py`, `primitives.py`, `solving.py`, `utilities.map_reasoning_type`, `strategy_files` (the package-data loader; `test_strategy_files.py`), `engine.py`, and `__main__.py` (JSON output helpers and `--verbose`). No test calls a real LLM or needs network or env keys. `test_engine_scripted.py` runs whole `ReasoningEngine.solve_problem` solves through core with a scripted `LLMInterface` (`_ScriptedLLM`, injected as `llm_interface=`) and asserts every call: no user exchange and no "Continue reasoning" in history, push and pop of the strategy FSM, the retry loop reaching `max_retries_reached`, the hybrid back edge bounded, handler-only verdict keys, the budget error with `partial_context`, critical handlers, classifier value normalisation.

## Architecture

Tests call the functions of `primitives.py` and `solving.py` with small context dicts keyed by `ContextKeys` constants, or drive whole solves on a scripted interface (`test_engine_scripted.py`). Further techniques recur:

- The strategy choice is `primitives.strategy_for(recommended, preferred, choices, analytical)`, a module function with no engine (`test_engine.py`); a missing or over-budget strategy is injected by patching `executables.strategy_registry` or `solving.load_fsm`, a verdict or a choice by patching `primitives.validate_solution` or `primitives.strategy_for` (the tools look the module names up at call time).
- Source assertions: `inspect.getsource(...)` or the file text of the package modules, then string checks (`test_engine.py`, `test_orchestrator_call.py`, `test_cli_output.py`).
- Subprocess probe: `test_cli_logging.py` runs `sys.executable -c _PROBE`. The probe imports `fsm_llm.reasoning.__main__`, replaces `solve_problem_with_engine` with a stub that logs `I-PROBE` (info) and `D-PROBE` (debug) from a namespace named `fsm_llm.reasoning.engine`, sets `sys.argv` to `['fsm-llm-reasoning', 'what is 2+2?', '-o', 'json', ...]`, and exits with `m.main()`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `test_cli_logging.py` | The parametrized cases: `["--verbose"]` gives one `I-PROBE` line in stderr, `[]` gives none; `D-PROBE` never appears | Subprocess, `timeout=60`, deletes `FSM_LLM_LOG_LEVEL` |
| `test_cli_output.py` | `_format_json_output` and `_save_as_json` redact foreign objects and drop secret-looking and internal keys; the detailed output lists the state names; CLI escape of unencodable output, `--quiet` output, summary facts stated once | Uses `tmp_path`; includes the plan 5980fbb7 step 18 CLI fixes |
| `test_calculator.py` | The calculator's evaluator is total: a table of adversarial inputs (the plain ones plus huge literals, chains and nests) each ends in a value or a `ValueError`, refusals, fixed messages, the text bound before the parser (spy), the pow pre-check (spy), inclusive exponent and node bounds | Runs on every Python of the matrix; a `bool`, complex or non-finite result is refused |
| `test_constants.py` | Constant values | Pins literal strings and numbers |
| `test_engine.py` | `map_reasoning_type`, `strategy_for`, ANALYTICAL-only fallback (D-009), final solution keys, cleanup of a failed solve, `execution_time_seconds` | Uses a loguru sink for the warnings |
| `test_engine_scripted.py` | Whole solves through core on `_ScriptedLLM` (also imported by `tests/test_fsm_llm_regression/test_engine_integration.py`; its `complete` answers the strategy choice from `script["recommended_reasoning_type"]` and keeps those requests in `completions`) | Asserts calls, history, stack, retries, budget and failure details |
| `test_classifier_intents.py`, `classifier_file.py` | The closed-intent classification of `recommend_strategy` (plan baa37f40 step 5b, D-019); `classifier_file.py` is the writer of that state in `classifier.json` (`python -m tests.test_fsm_llm_reasoning.classifier_file --write`) | The file equals its derivation; one `complete` request; fallback, unknown and low confidence give `analytical` (the last with one WARNING); no `complete` is refused at construction |
| `test_solve_stream.py` | The streaming solve (plan baa37f40 step 19, D-036) | Lazy start and call-time limit checks, strategy replies yielded while the strategy frame is live, `.result()` only after exhaustion, the tuple wrapper equal to the stream's result with the same model requests, the lock and the conversation released by exhaustion, an error, `close()`, `with`, a dropped stream, a signal and a cancel; no thread |
| `test_solve_budgets.py` | The budgets of a solve (plan baa37f40 step 16, D-032) | Derived default (`solve_step_budget`), explicit `max_steps` and `max_seconds` (a ticking stand-in for the run loop's clock through `bind_api_clock`), refusal before any call, `SolveExecutable` mapping, the agents call surface by AST |
| `test_selection.py`, `test_selection_intents.py` | Selection over the registry (plan baa37f40 steps 17 and 17b, D-033, D-034) | `_document` builds a user strategy from the analytical body; the warnings are captured with a loguru sink; the one function `strategy_choices` and every consumer; named mutants (a string import, the kind filter widened, the cached solution keys, a second filter on the intents) were run on a git-archive copy |
| `test_cli_registry.py` | The reasoning CLI over the registry (plan baa37f40 step 18, D-035) | in-process `main()` with a stub engine that supports `with`; a real engine on `_ScriptedLLM` for one end-to-end row |
| `test_orchestrator_call.py` | The orchestrator graph (plan baa37f40 step 15, plan e2f26d0e step 6.4, D-017) | The file, `check_fsm`, no handler registered, the LLM call sequence of a solve, the classifier and strategy frames and their inputs, the retry clear, the choice (classified, then preferred, never a model reply), a failed classify, select or validate, an interrupt inside a frame, the event log |
| `test_strategy_contract.py`, `test_strategy_files.py` | The strategy envelope contract and the reasoning FSMs as package data (plan baa37f40 steps 1 and 14, D-009, D-030) | Contract blocks and `results` maps, canonical file text, fixtures compared as text, `FSM_NAMES` and `STRATEGY_ORDER`, the D-054 anchor and the handler-only list of the orchestrator file |
| `test_executables.py` | The nine strategies and `reasoning.solve` as executables (plan ace7a8c8 step 23.2, D-061) | The `reasoning` executable source, ids, contracts, a run on `FsmBodyExecutable`, `strategy_registry()` |
| `test_cli_stdout.py` | The CLI's own output reaches the terminal without the logger | `main()` in-process, product output through `print()` and failures through `report_error` |
| `test_exceptions.py` | The exception hierarchy | `details`, `reasoning_type` attributes |
| `test_strategy_scopes.py` | The `context_scope` of the eight chat strategy files (plan 276ef57a step 22, D-048): structure (problem keys first, never an own key, only declared keys, the two-state window, the hybrid windows) and a verbose scripted model (2300 and 1800 character answers) that must finish every strategy under the prompt cap | The 2300 character row is red for six of the eight on a tree without the scopes |
| `test_golden_tables.py` | sha256 of the canonical JSON of the FSM definitions and of the strategy tables (enum, registry keys, aliases, descriptions, the strategies' `results` maps, solution order) | Captured before the prompt sentences, state ids and tables were generated; a hash moves only on purpose |
| `test_primitives.py` | `primitives.py`: the validator, `is_solution`, the calculator, the private registry and `final_solution`, `reasoning_summary` | The safety rows of the old handler tests |
| `__init__.py` | Empty package marker | |

## Public interface under test

- `ReasoningType` (str enum), exactly these values: `simple_calculator`, `analytical`, `deductive`, `inductive`, `abductive`, `analogical`, `creative`, `critical`, `hybrid`. Unknown value raises `ValueError`.
- `OrchestratorStates`: `problem_analysis`, `strategy_selection`, `classify`, `execute_reasoning`, `synthesize_solution`, `validate_refine`, `final_answer`, `solve_failed`.
- `ErrorMessages` placeholders: `INVALID_REASONING_TYPE` `{type}`, `FSM_NOT_FOUND` `{name}`; `MAX_RETRIES_EXCEEDED` non-empty. `CALCULATION_ERROR`, `VALIDATION_FAILED`, `CONTEXT_TOO_LARGE` and `Defaults.MAX_CONTEXT_SIZE` are pinned absent (removed in plan 07ad3f8c).
- `primitives.validate_solution(context) -> dict`: the verdict keys `validation_result`, `solution_confidence`, `validation_checks` (`has_solution`, `has_insights`, `sufficient_detail`, `addresses_problem`), `retry_count`, `max_retries_reached`.
- `solving.final_solution(context, solution_keys) -> str` and `solving.reasoning_summary(trace) -> str`.
- `map_reasoning_type(str) -> str`: case-insensitive, unknown maps to `"analytical"`.
- `fsm_llm.reasoning.__main__._format_json_output(solution, trace_info)` and `_save_as_json(save_path, problem, solution, trace_info)`.

## Data shapes

Pinned `Defaults`: `MAX_RETRIES == 3`, `MIN_SOLUTION_LENGTH == 20`, `MAX_TOTAL_STEPS == 50`.

Pinned `ContextKeys` strings include `problem_statement`, `problem_type`, `problem_components`, `proposed_solution`, `final_solution`, `key_insights`, `validation_result`, `solution_confidence`, `reasoning_push_pending`, `reasoning_type_selected`, `retry_count`, `max_retries_reached`, `calculation_expression`, `calculation_result`, `calculation_error`, `deductive_conclusion`, `inductive_hypothesis`, `best_creative_solution`, `critical_assessment`, `final_hybrid_solution`, `best_explanation`, `analogical_solution`.

## Invariants and constraints

- A strategy the call cannot resolve is the call's own failure, not an engine error (plan baa37f40 D-031 (7)): the `execute_reasoning` record ends `failed/unknown_target` and the solve goes on to `synthesize_solution`; the closed list is built from the registry, and a registry with no eligible `analytical` (the fallback) or with fewer than two eligible strategies raises `ReasoningRegistryError` at engine construction. Never substitute an arbitrary type: a value outside the list takes the fallback `analytical`.
- `final_solution`: `final_solution` beats every other key, then `proposed_solution`, then each merged result key; `max_retries_reached` alone gives the retry message.
- A strategy returns the keys of its `results` map (one table, pinned by the `results_maps` hash of `test_golden_tables.py`), which core `settle` merges (`test_call_settle.py::TestTheTargetsOwnOutputMap`).
- `validate_solution`: `simple_calculator` accepts short answers and relaxes `has_insights`; a solution shorter than `MIN_SOLUTION_LENGTH` fails; a failure increments `retry_count`; `retry_count == MAX_RETRIES` sets `max_retries_reached`; an empty `problem_statement` makes `addresses_problem` follow `has_solution`.
- Source-level pins: the package holds no `converse(`, no `"Continue reasoning"` and no `register_handler`.
- `strategy_files` must not define `get_fsm_by_name`, `list_available_fsms`, `get_reasoning_fsms_only`; `fsm_llm.reasoning.reasoning_modes`, `STRATEGIES`, `StrategySpec` and `_TYPE_MAP` are gone (`test_strategy_files.py`).
- CLI JSON output and saved results replace an object's `__str__` with `<redacted:ClassName>`.
- Exceptions: `ReasoningError(msg, details=None)` has `details == {}` by default; `ReasoningExecutionError(msg, reasoning_type=None)`; both subclasses catchable as `ReasoningError`.

## Dependencies

- `fsm_llm.reasoning` submodules: `constants`, `engine`, `exceptions`, `primitives`, `solve`, `selection`, `utilities`, `strategy_files`, `__main__`.
- `fsm_llm.logging.logger` (loguru) for the fallback-warning check.
- `pytest` only; no fixtures from `tests/conftest.py` are used here except the built-ins `tmp_path` and `monkeypatch`.

## Failure modes

- Library logging is disabled at import. A test that needs a log line must call `logger.enable("fsm_llm")`, add a sink, and restore with `logger.remove(sink_id)` and `logger.disable("fsm_llm")` in `finally`. `caplog` cannot see loguru output.
- Enabling logging is process-global, which is why the CLI test uses a subprocess. Do not move it in-process.
- Rewording engine source can fail the source-assertion tests even when behaviour is unchanged.

## Working here

- Run: `.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/`.
- Conventions: files `test_<module>.py`, classes `Test<Feature>`, local helpers prefixed `_` (for example `_make_engine`, `_PROBE`).
- When changing a pinned constant, state name, or source string in `src/fsm_llm/reasoning/`, update the matching assertion here in the same change, and read any `# DECISION` anchors near the edited code first (D-009 fallback, D-016 verbose logging, D-004 logging off by default are referenced in these tests).
- Keep tests offline: construct `ReasoningEngine` with a scripted `llm_interface`.
- No document states this suite's test count; measure it with `.venv/bin/python -m pytest tests/test_fsm_llm_reasoning --collect-only -q | tail -1`.
