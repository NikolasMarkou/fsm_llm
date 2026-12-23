# eval

Path: `src/fsm_llm/eval`
Purpose: Evaluation tooling and the `fsm-llm-eval` CLI: it scores the repository example scripts 0 to 4, and runs dataset cases (scripted FSM conversations or single executable runs) over repeated trials with pass rates and Wilson intervals.

## Scope

- In: the `examples` command (one subprocess per example script, heuristic scoring, a scorecard), the `run` command (in-process conversations through `API`, or one `Executable.run` per trial, checked against declared expectations), the layered `EvalConfig`, run directories and records.
- Out: the conversation turn loop (`fsm_llm.simulation.driver.play`), the statistics (`fsm_llm.simulation.stats`), any model-as-judge scoring.
- A subpackage imported by name; `fsm_llm/__init__.py` never imports it.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`); re-exports `pass_rate` and `wilson_ci` |
| `__main__.py` | The CLI: `run` (process entry), `main_cli`, the parser, the two commands |
| `config.py` | `EvalConfig` (pydantic, `extra="forbid"`), `load_config`, `merge_config` |
| `examples.py` | Example discovery, `run_example`, `run_examples`, logs, the scorecard, `get_timeout` |
| `scoring.py` | `classify_result(result) -> (score, failures)`: the rubric |
| `cases.py` | `Expectations`, `ConversationCase`, `TrialResult`, `CaseReport`, `load_cases`, `check_expectations`, `run_case_trial`, `run_cases`, `run_dataset`, `write_case_report` |
| `executables.py` | The executable side of a case: `resolve_executable`, `run_executable` (ids from the executable registry) |
| `records.py` | `append_row`, `read_rows`, `write_json`, `git_commit`, `git_short_hash`, `model_slug`, `make_run_dir`, `open_run_dir` |
| `_pool.py` | The interruptible thread pool and the tracking of child processes |
| `constants.py` | Defaults, `EXIT_BELOW_THRESHOLD`, `SCORE_LABELS`, `EXAMPLE_INPUTS`, `EXAMPLE_TIMEOUTS`, `CATEGORY_TIMEOUTS` |
| `exceptions.py` | `EvalError`, `EvalConfigError`, `EvalDatasetError` |
| `__version__.py` | Re-exports the package version |

## Rules

- The example scorer needs a checkout: `examples/` is in the repository, not in the wheel. `fsm-llm-eval run` works from an install.
- Scores are comparable only within one scorer version and one model. Change the rubric in `scoring.py` only for a rubric reason, never in the same change as a structural one.
- The score is a heuristic over the output of a script: it overstates, and it is no proof that an example is correct.
- Timeout precedence is the per-example table, then the category table, then `--timeout`, with no `min` or `max` against the default: changing it breaks comparability with earlier runs.
- An example whose stdin script or agent timeout changes needs `EXAMPLE_INPUTS` or `EXAMPLE_TIMEOUTS` updated in the same change (`test_example_inputs.py`, `test_timeout_table.py`).
- Never accept an empty `expect`: a case with no declared check passes every trial and reads as a measured success. That holds when Python `checks` are passed too.
- A failure of a trial is data: `run_case_trial` returns `error` or `failures` and never raises. A check that raises is a trial error.
- One trial is a fresh `API`, or a fresh registry, executable and interface. An executable run gets no tools, callables, approver or event log.
- Trials run on threads in one process, never a subprocess per trial: a hung model call is bounded only by the provider's own request timeout.
- On a model server with one slot use `--workers 1`: extra workers queue, and the timeout of an example counts the wait.
- With an injected `llm_interface_factory` no model is needed: model resolution must not raise then, and the run is labelled `injected` when nothing names a model.
- No built-in default model: without a factory the model is `--model` or `config.model`, then `LLM_MODEL`, else `ModelNotConfiguredError`.
- `llm_kwargs` values are never written to `results.json`, and it may not set the reserved keys (`model`, `llm_interface`, `temperature`, ...).
- A run never writes into an existing run: a run directory is created new, with a numeric suffix when the name is taken; an explicit `output_dir` must be new or empty.
- The run directory name format is compared across runs: keep it.
- Logging is enabled in `run()` at the process entry, never in `main_cli()`: tests call `main_cli` in process.
- Child processes are tracked per pool call, never in a module global, and ended as a process group when a run is interrupted.
- Settings precedence: defaults, then the dataset `config`, then `--config FILE`, then flags.

## Failure modes

- `EvalConfigError` (an `EvalError`): a config that is unreadable, not UTF-8, not JSON, holds an unknown key, a bad value or a reserved `llm_kwargs` key.
- `EvalDatasetError` (an `EvalError`): a dataset that is missing or malformed, an invalid case, a missing FSM file, an executable that does not load, a duplicate id, no cases.
- `EvalError` (an `FSMError`): a run directory that cannot be created, an `output_dir` that is not empty.
- `ModelNotConfiguredError`: no model and no factory; raised before a run directory is made.
- CLI exit codes: 0 ok (a low score included), 1 for a usage error or any error above, 2 only below `--fail-under PCT`, 130 for Ctrl-C or SIGTERM (the partial report is written with `interrupted: true`).
- An example that times out keeps its partial output and scores 1; one that could not start scores 0.

## Testing

- `pytest tests/test_fsm_llm_eval/` (offline; case tests inject a double from `fsm_llm.testing`).
- `tests/test_fsm_llm_eval/test_scoring.py` holds the golden table of the rubric: a rubric change edits it on purpose.
- A sample dataset: `evaluation/datasets/simple_greeting_cases.json` with `name_capture_fsm.json`.
