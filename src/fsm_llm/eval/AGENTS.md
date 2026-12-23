# eval

Path: `src/fsm_llm/eval`
Purpose: Evaluation tooling and the `fsm-llm-eval` CLI: it runs dataset cases (scripted FSM conversations or single executable runs) over repeated trials with pass rates and Wilson intervals.

## Scope

- In: the `run` command (in-process conversations through `API`, or one `Executable.run` per trial, checked against declared expectations), the layered `EvalConfig`, run directories and records.
- Out: the conversation turn loop (`fsm_llm.simulation.driver.play`), the statistics (`fsm_llm.simulation.stats`), any model-as-judge scoring, the examples scorer (`scripts/eval_examples.py`, a script of the checkout that imports this package).
- A subpackage imported by name; `fsm_llm/__init__.py` never imports it.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`); re-exports `pass_rate` and `wilson_ci` |
| `__main__.py` | The CLI: `run` (process entry), `main_cli`, the parser, the `run` command |
| `config.py` | `EvalConfig` (pydantic, `extra="forbid"`), `load_config`, `merge_config` (both take a subclass as `config_type`) |
| `cases.py` | `Expectations`, `ConversationCase`, `TrialResult`, `CaseReport`, `load_cases`, `check_expectations`, `run_case_trial`, `run_cases`, `run_dataset`, `write_case_report` |
| `executables.py` | The executable side of a case: `resolve_executable`, `run_executable` (ids from the executable registry) |
| `records.py` | `append_row`, `read_rows`, `write_json`, `git_commit`, `git_short_hash`, `model_slug`, `make_run_dir`, `open_run_dir` |
| `pool.py` | The interruptible thread pool: `run_interruptible`, `sigterm_as_interrupt` |
| `constants.py` | Defaults, `EXIT_BELOW_THRESHOLD`, file names and suffixes |
| `exceptions.py` | `EvalError`, `EvalConfigError`, `EvalDatasetError` |
| `__version__.py` | Re-exports the package version |

## Rules

- Nothing here reads `examples/` or needs a checkout: `fsm-llm-eval run` works from an install.
- `scripts/eval_examples.py` imports `EvalConfig`, `load_config`, `merge_config`, the records and `pool.py`: a change to one of them reaches the scorer (`tests/test_fsm_llm_eval/test_examples.py`, `test_examples_cli.py`).
- Never accept an empty `expect`: a case with no declared check passes every trial and reads as a measured success. That holds when Python `checks` are passed too.
- A failure of a trial is data: `run_case_trial` returns `error` or `failures` and never raises. A check that raises is a trial error.
- One trial is a fresh `API`, or a fresh registry, executable and interface. An executable run gets no tools, callables, approver or event log.
- Trials run on threads in one process, never a subprocess per trial: a hung model call is bounded only by the provider's own request timeout.
- With an injected `llm_interface_factory` no model is needed: model resolution must not raise then, and the run is labelled `injected` when nothing names a model.
- No built-in default model: without a factory the model is `--model` or `config.model`, then `LLM_MODEL`, else `ModelNotConfiguredError`.
- `llm_kwargs` values are never written to `results.json`, and it may not set the reserved keys (`model`, `llm_interface`, `temperature`, ...).
- A run never writes into an existing run: a run directory is created new, with a numeric suffix when the name is taken; an explicit `output_dir` must be new or empty.
- The run directory name format is compared across runs: keep it.
- Logging is enabled in `run()` at the process entry, never in `main_cli()`: tests call `main_cli` in process.
- Settings precedence: defaults, then the dataset `config`, then `--config FILE`, then flags.

## Failure modes

- `EvalConfigError` (an `EvalError`): a config that is unreadable, not UTF-8, not JSON, holds an unknown key, a bad value or a reserved `llm_kwargs` key.
- `EvalDatasetError` (an `EvalError`): a dataset that is missing or malformed, an invalid case, a missing FSM file, an executable that does not load, a duplicate id, no cases.
- `EvalError` (an `FSMError`): a run directory that cannot be created, an `output_dir` that is not empty.
- `ModelNotConfiguredError`: no model and no factory; raised before a run directory is made.
- CLI exit codes: 0 ok (a low score included), 1 for a usage error or any error above, 2 only below `--fail-under PCT`, 130 for Ctrl-C or SIGTERM (the partial report is written with `interrupted: true`).

## Testing

- `pytest tests/test_fsm_llm_eval/` (offline; case tests inject a double from `fsm_llm.testing`).
- The same folder tests the examples scorer (`test_examples.py`, `test_examples_cli.py`, `test_scoring.py`, `test_example_inputs.py`, `test_timeout_table.py`), loaded by `support.py`.
- A sample dataset: `evaluation/datasets/simple_greeting_cases.json` with `name_capture_fsm.json`.
