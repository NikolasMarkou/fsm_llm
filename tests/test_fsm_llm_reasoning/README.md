# test_fsm_llm_reasoning

Unit tests for structured reasoning in the FSM-LLM repository. The code lives in `src/fsm_llm/reasoning/` and solves a problem by picking one of the reasoning strategies (each a finite state machine, or FSM) and running it through an orchestrator FSM.

## What it is for

These tests check the building blocks of a solve and whole solves without calling a real LLM. They cover the constants, the exception classes, the private primitives that choose and validate, the strategy files, the executables and the CLI. A group of tests also locks in fixes from earlier code audits so they cannot quietly come back. Nothing here needs a network, an API key or a running model.

## How it works

Each test imports from `fsm_llm.reasoning.*` and calls functions directly with small hand-built context dicts, or runs a whole solve on a scripted `LLMInterface`. Some audit tests read source code with `inspect.getsource` and assert that certain strings are, or are not, present. The CLI logging test starts a fresh Python process with a stubbed solver, so global logging state does not leak into the test run.

## Files

- `__init__.py` - empty, marks the directory as a package.
- `test_cli_logging.py` - tests that the CLI `--verbose` flag turns library logging on and that it stays off without it.
- `test_cli_output.py` - tests that CLI JSON output and JSON save files redact foreign objects and drop secret-looking keys, that unencodable output is escaped on an ASCII terminal, and that `--quiet` prints the solution only.
- `test_constants.py` - tests for `ReasoningType`, state name constants, `ContextKeys`, `Defaults`, and message templates.
- `test_calculator.py` - the bounded arithmetic evaluator behind `simple_calculator`.
- `test_engine.py` - `map_reasoning_type`, the strategy choice (`primitives.strategy_for`), the answer keys, execution time and cleanup of a failed solve.
- `test_engine_scripted.py` - whole `solve` calls offline through the core engine with a scripted `LLMInterface`: orchestrator, classifier FSM, pushed and popped strategy FSM, validation retry loop, spent budgets, failures that keep `partial_context`, caller context that cannot drive the push, interrupts.
- `test_classifier_intents.py` - tests that the strategy choice is a core classification with the nine strategies as closed intents: the classifier file equals its derivation (`classifier_file.py`, the writer), one `complete` request with a closed `enum`, the fallback, unknown and low-confidence picks and an outage end on `analytical`, an interface without `complete` is refused before any call.
- `test_orchestrator_call.py` - tests that the orchestrator pushes its strategy through the `call` state `execute_reasoning` (plan baa37f40 step 15, D-031): the file, the model call sequence of a solve, the retry clear, the choice (classified, preferred, never a model reply), absent `constraints`, the reply order, an interrupt inside the pushed frame, the event log of a call frame and the declared-inputs-only census row.
- `test_solve_budgets.py` - the budgets of a solve (plan baa37f40 step 16, D-032): the default step budget derived from the `call.max_steps` of the orchestrator file (180 for the shipped one, no literal), `max_steps` and `max_seconds` bounding the one run, a bad limit refused before any model call, and the limits of a run context narrowed and never widened.
- `test_selection.py`, `test_selection_intents.py` - tests the selection over the registry (plan baa37f40 steps 17 and 17b, D-033, D-034): `strategy_choices` and its eligibility rules with one warning per skipped strategy, `solve(registry=)`, a user strategy chosen by `preferred_reasoning_type` or by the classifier and returning its own answer, the classifier intents derived from the same list as `choose.targets` (cap 15, `analytical` kept, one line each), and the named errors.
- `test_cli_registry.py` - tests the reasoning CLI over the registry (plan baa37f40 step 18, D-035): `--executables DIR`, `--type` checked against the registry names (exit 2), `--list-types`, one warning line per unreadable file or collision, a failed solve as one line and Ctrl-C as 130.
- `test_strategy_contract.py` - tests that each strategy file declares one input and no output, keeps its body byte equal, and that the registry resolves a strategy with its own output map (plan baa37f40 step 14, D-030).
- `test_exceptions.py` - tests for `ReasoningError` and `ReasoningExecutionError`.
- `test_executables.py` - the nine strategies and `reasoning.solve` as executables.
- `test_primitives.py` - the validator, the calculator and the private tool registry.
- `test_strategy_files.py` - the FSM definitions as package data.
- `test_strategy_scopes.py` - the `context_scope` of the eight chat strategy files and a verbose scripted run under the prompt cap.
- `test_golden_tables.py` - tests that pin the FSM definitions and the strategy tables by sha256.

## How to use it

From the repository root, with the project virtualenv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/
.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/test_engine_scripted.py -v
```

## Things to know

- The tests import `fsm_llm.reasoning`, a subpackage of the core `fsm_llm` package.
- Library logging is off by default. Tests that check a log line turn it on with `logger.enable("fsm_llm")`, add a temporary sink, and turn it off again. `pytest`'s `caplog` does not work here because the logger is loguru, not the standard `logging` module.
- `test_cli_logging.py` runs a child Python process with a 60 second timeout and clears `FSM_LLM_LOG_LEVEL` for it.
- Several audit tests match exact strings in the source: `solving.py` must contain no `converse(`, no `"Continue reasoning"`, no `json.dumps` and no `default=str`.
