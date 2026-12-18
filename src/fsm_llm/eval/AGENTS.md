# fsm_llm.eval

Path: `src/fsm_llm/eval`
Purpose: Evaluation tooling and the `fsm-llm-eval` CLI: scores the repository example scripts 0-4, and runs dataset cases (scripted FSM conversations or single executable runs) over repeated trials with pass rates and Wilson intervals.

## Scope

- `examples` command: one subprocess per example script, heuristic scoring, scorecard.
- `run` command: in-process conversations through `fsm_llm.API`, or one `Executable.run` per trial, checked against declared expectations.
- Shared: layered `EvalConfig`, run-directory rule, records, interruptible thread pool.
- Not here: the conversation turn loop (`fsm_llm.simulation.driver.play`), the statistics (`fsm_llm.simulation.stats`; there is no `stats.py`), LLM-as-judge scoring, repeats/median for example runs.
- Layer: top row beside `monitor` in the `.importlinter` layers contract. `fsm_llm/__init__.py` never imports it. The `eval` extra is `[]`.

## Architecture

```mermaid
flowchart TD
    cli[__main__: run / main_cli] --> cfg[config: load_config, merge_config]
    cli --> ex[examples: discover_examples, run_examples]
    cli --> cs[cases: load_cases, run_cases]
    ex --> sc[scoring: classify_result]
    ex --> pool[_pool: run_interruptible]
    ex --> trk[_pool: run_tracked]
    cs --> pool
    ex --> rec[records: open_run_dir, write_json]
    cs --> rec
    cs --> pl[simulation.driver.play]
    pl --> api[fsm_llm.API]
    cs --> xe[executables: run_executable]
    xe --> eng[engine.executables: ExecutableRegistry, Executable.run]
    cs --> st[simulation.stats: pass_rate]
```

- Examples run: `discover_examples` -> `create_output_dir` (git hash of the examples tree's parent) -> `run_examples` (threads, each `run_example` = one subprocess + `classify_result`) -> a log per finished example -> results sorted by name -> `write_scorecard`.
- Cases run: `load_cases` -> `merge_config` -> `create_run_dir` (git hash of the dataset's directory) -> `run_cases` (threads over (case, trial), each `run_case_trial`) -> one row flushed to `rows.jsonl` per trial -> trials sorted by `(case_id, trial)` -> `_summarise` -> `write_case_report`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__main__.py` | `run`, `main_cli`, `build_parser`, `_cmd_examples`, `_cmd_run` | `_Parser` exits 1 on usage errors; only `run` calls `setup_cli_logging("WARNING")` |
| `config.py` | `EvalConfig`, `load_config`, `merge_config` | pydantic `extra="forbid"`; `_TABLE_FIELDS` merge key by key; `_RESERVED_LLM_KWARGS`. Model resolution is not here (it is `fsm_llm.llm.resolve_model`) |
| `examples.py` | discovery, `run_example`, `run_examples`, logs, scorecard, `get_timeout`, `health_score`, `score_totals`, `create_output_dir` | D-003 anchor on timeout precedence |
| `scoring.py` | `classify_result(result) -> (score, failures)` | golden parity table in `tests/test_fsm_llm_eval/test_scoring.py` |
| `cases.py` | `Expectations`, `ConversationCase`, `TrialResult`, `CaseReport`, loading, `run_case_trial`, `run_cases`, `run_dataset`, `write_case_report` | D-004 anchors (empty `expect`, trials on threads), D-025 anchor (`_run_model_label`) |
| `executables.py` | `is_document_path`, `resolve_executable`, `run_executable` | ids from `ExecutableRegistry.load_sources()`; imports no `agents` or `reasoning` module |
| `records.py` | `append_row`, `read_rows`, `write_json`, `utc_now`, `git_commit`, `git_short_hash`, `model_slug`, `make_run_dir`, `open_run_dir` | run dir names are compared across runs; keep the format |
| `_pool.py` | `run_interruptible`, `run_tracked`, `sigterm_as_interrupt`, `PoolInterrupted`, `_ChildScope` | D-028 anchor on terminating children |
| `constants.py` | defaults, `EXIT_BELOW_THRESHOLD = 2`, `SCORE_LABELS`, `EXAMPLE_INPUTS`, `EXAMPLE_TIMEOUTS`, `CATEGORY_TIMEOUTS` | flat module constants |
| `exceptions.py` | `EvalError(FSMError)`, `EvalConfigError`, `EvalDatasetError` | |
| `__init__.py`, `__version__.py` | static `__all__`, version re-export from `fsm_llm` | |

## Public interface

CLI (`fsm-llm-eval` = `fsm_llm.eval.__main__:run`, also `python -m fsm_llm.eval`):

- `examples [--model M] [--env-file PATH] [--workers N] [--timeout S] [--category C] [--filter S] [--output-dir D] [--examples-dir P] [--python EXE] [--config FILE] [--fail-under PCT] [--list]`. `--filter` maps to `name_filter`.
- `run DATASET [--model M] [--env-file PATH] [--trials N] [--temperature T] [--max-tokens N] [--workers N] [--output-dir D] [--config FILE] [--fail-under PCT] [--list]`.
- `--version`; no subcommand prints help to stderr and returns 1. `--list` of either command needs no model and exits 0 before any run directory is made (`examples --list` still exits 1 when nothing is discovered).
- The `fsm-llm-eval` console script and `python -m fsm_llm.eval` both call `run()`, which calls `setup_cli_logging("WARNING")` (`$FSM_LLM_LOG_LEVEL` overrides) and then `main_cli(argv)`.
- Exit codes: 0 ok (also for low scores); 1 usage error, bad config or dataset, no model, unwritable output, missing `--env-file`, missing examples dir, no example matched; 2 only below `--fail-under PCT` (`below_percent`); 130 Ctrl-C or SIGTERM.
- `--env-file` is applied by `main_cli` before the handler runs. It is not an `EvalConfig` field.

Python (exported from `fsm_llm.eval`):

- `load_config(path) -> dict[str, Any]`; `merge_config(*layers) -> EvalConfig`.
- `discover_examples(config) -> list[ExampleTarget]`; `get_timeout(name, category, default, example_timeouts=..., category_timeouts=...) -> int`; `run_example(target, model, python, cwd) -> ExampleResult` (never raises); `run_examples(targets, config, model, run_dir, progress=None) -> ExampleReport`; `write_example_log(result, output_dir) -> Path`; `write_scorecard(report, config, git_hash, now=None) -> Path`; `classify_result(result) -> tuple[int, list[str]]`.
- `load_cases(path) -> tuple[list[ConversationCase], dict[str, Any]]`; `check_expectations(expect, trial) -> list[str]` (`[]` = pass).
- `run_case_trial(case, config, trial, llm_interface_factory=None, *, checks=(), stop=None) -> TrialResult` (never raises). For an fsm case `stop` is passed to `play` and checked before every turn; for an executable case it is called once, before the run.
- `run_cases(cases, config, run_dir, *, llm_interface_factory=None, progress=None, dataset=None, checks=()) -> CaseReport`. `create_run_dir(config, model, dataset)` (in `cases.py`, not exported) opens the run directory named after the dataset's git commit.
- `run_dataset(path, *, config=None, llm_interface_factory=None, checks=(), progress=None, **overrides) -> CaseReport`; `config` is a file path, a mapping or an `EvalConfig` (only its set fields count); `overrides` are `EvalConfig` field names and win.
- `write_case_report(report, config, dataset=None) -> Path`.
- `append_row`, `read_rows`, `write_json`, `utc_now`, `git_commit`, `git_short_hash`, `model_slug`, `make_run_dir`, `open_run_dir`.
- `pass_rate`, `wilson_ci` re-exported from `fsm_llm.simulation.stats`.
- A check is `Callable[[TrialResult], list[str]]`. Progress callbacks get `(completed, total, result_or_trial)` on the calling thread.

## Data shapes

`EvalConfig` defaults: `model=None`, `workers=4`, `timeout=120` (int seconds, examples), `output_root="evaluation"`, `output_dir=None`, `fail_under=None` (0-100), `examples_dir="examples"`, `python=None` (running interpreter), `category=None`, `name_filter=None`, `example_inputs={}`, `example_timeouts={}`, `category_timeouts={}`, `trials=3`, `temperature=None`, `max_tokens=None`, `llm_kwargs={}`. Precedence: defaults < dataset `config` (`run` only) < `--config FILE` < flags (flags default to `None`).

`llm_kwargs` may not set `fsm_definition`, `definition`, `path`, `llm_interface`, `model`, `temperature`, `max_tokens`, `handlers`, `transition_config`, `session_store`. Ignored with a factory. For an fsm case it is passed to `API`. For an executable case keys in `engine.context.API_SETTINGS` (`max_history_size`, `transition_config`, `handler_timeout`; `transition_config` is already reserved) go to `RunContext.api_settings`, any other `API`-only parameter is a trial error, and the rest goes to `LiteLLMInterface`.

Model: without a factory, `llm.resolve_model(config.model)` (config, then `LLM_MODEL`, else `ModelNotConfiguredError`). With a factory, the label is the factory's non-blank `model` attribute, else the resolved model, else `"injected"`.

Dataset: a JSON list, an object `{"config": {...}, "cases": [...]}` (no other top-level keys), or `.jsonl` (one case per line, blank lines skipped, no embedded config). Unknown case keys are rejected.

| Case field | fsm case | executable case |
| --- | --- | --- |
| `id` | required, unique | required, unique |
| subject | `fsm`: path relative to the dataset file, or inline dict | `executable`: registry id, or a `.json` envelope path relative to the dataset file; must load at dataset load |
| input | `turns` (at least one), `initial_context` | `inputs`, `max_seconds` (> 0, default `DEFAULT_RUN_MAX_SECONDS` = 900) |
| `expect` checks | `final_state`, `visited_states`, `context`, `context_keys`, `responses_contain`, `ended` | `status`, `context` and `context_keys` (over `outputs`), `responses_contain` (over the answer) |
| default failure | turns left unsent, unless `expect.ended` is set | status not `ok`, unless `expect.status` is set |

Output:

- Run dir: `<output_root>/<YYYY-MM-DD_HH-MM>_<git-short-hash>_<model-slug>[_N]/`, or `output_dir` verbatim (must be new or empty). Slug: last `/` segment, `:` -> `-`. Hash is `unknown` when git fails.
- Examples: `scorecard.md`, `results.json` (`date, git_commit, model, health_score, total_examples, distribution, results[{name, category, score, failures, duration, exit_code, timed_out}], wall_time_s, workers, default_timeout, evaluator, interrupted`), `logs/<category>/<category>_<example>.log`.
- Cases: `rows.jsonl` (`case_id, trial, passed, failures, error, final_state, visited_states, responses, context, ended, turns_sent, duration`, plus `status, reason` only for an executable row), `results.json` (`date, git_commit, model, dataset, evaluator, config, overall, cases[{id, description, k, n, rate, wilson_ci, first_failure, failure_counts}], wall_time_s, interrupted`), `summary.md`.
- `write_json`: indent 2, sorted keys, trailing newline.

Example names: `<category>/<dir>`, plus `_manual` for `run_manual.py`; all `run.py` first, then all `run_manual.py`, each sorted by path; scripts fewer than two directories deep are skipped. The child env is the parent env plus `LLM_MODEL`, `PYTHONDONTWRITEBYTECODE=1`, `PYTHONUNBUFFERED=1`, `PYTHONIOENCODING=utf-8`, `PYTHONUTF8=1`; cwd is the parent of `examples_dir`.

## Scoring rules

`classify_result`, in order:

1. `exit_code == -1`, or nonzero exit under 3.0 s with empty stdout: score 0 (`F-SCHEMA` on a validation or pydantic message without an import error, else `F-CODE`).
2. Timed out: score 1, `F-LOOP`.
3. Signals: `F-CODE`, `F-TOOL`, `F-EXTRACT`, `F-LOOP`, `F-PARSE` (not added when `F-CODE` is already present); a line-anchored `Error:` or `Error during` in stdout adds `F-CODE`; a line-anchored `Success: False` in stdout adds `F-MODEL`; an extraction rate with `total > 0` and `extracted * 2 <= total`, or all fields `[MISSING]`, adds `F-EXTRACT`; `F-TRANS` only together with `F-EXTRACT` (one distinct `State:` value, or empty handler metrics).
4. Nonzero exit: 2 if stripped stdout is over 300 characters, else 1 (`F-CODE` is added if no code was found).
5. Exit 0, first matching rule:
   - no failure codes: 4
   - `F-EXTRACT` and `F-TRANS`: 1
   - `F-EXTRACT` without `F-TRANS`, whatever other codes come with it: 1 if the `Extraction rate: X/Y` line has `X == 0`, else 2 (also 2 with no rate line). Example: "no tool was selected" plus `Extraction rate: 0/3` is `(1, ['F-TOOL', 'F-EXTRACT'])`.
   - no `F-EXTRACT`: one code 3, two or more 2
   
   Then a line-anchored `Error:`/`Error during` line or `Success: False` in stdout caps the score at 2 (it never raises a 1).

## Invariants and constraints

- Change the rubric only for rubric reasons, never in the same change as a structural one. Scores are comparable only under one rubric.
- Timeout precedence is per-example table > category table > `--timeout`, with no `min`/`max` against the default (D-003). Change a tabled timeout from a `--config` file or the table.
- `tests/test_fsm_llm_eval/test_timeout_table.py` scans `Agent(...)` calls in `examples/` (a non-literal `timeout_seconds` is skipped). A literal `timeout_seconds` must be below the example's harness timeout. An agent on the default 300 s `timeout_seconds` needs a harness timeout either below 300 s (the harness fires first; e.g. 180 s for `agents/react_search` and `agents/rewoo`, 240 s for `agents/adapt`, `agents/reflexion` and `meta/meta_review_loop`) or at least 360 s, budget + 60 (the agent's timeout fires first; e.g. `agents/debate`). Not every such example is tabled at 360 s.
- `EXAMPLE_INPUTS` is pinned against the examples' source by `test_example_inputs.py`; the `meta/build_*` scripts have no trailing `quit`.
- An empty `expect` is rejected even when Python `checks` are passed (D-004).
- Case trials stay on threads in one process; no subprocess per trial (D-004).
- Do not let `resolve_model` raise when a factory is given (D-025).
- A trial's failure is data: `run_case_trial` returns `error` or `failures` and never raises. A raising check is a trial error; a close failure fails the trial.
- One trial = a fresh `API` (closed by `play`) or a fresh registry, executable and interface. An executable run gets no tools, callables, approver or event log.
- `llm_kwargs` values are never written to `results.json` (`"<not recorded>"`); non-JSON context values in rows go through `redacting_json_default`.
- A run never writes into an existing run: `make_run_dir` uses `exist_ok=False` and suffixes up to `MAX_RUN_DIR_SUFFIX = 1000`.
- `setup_cli_logging` only in `run()`, never in `main_cli()` (tests call `main_cli` in-process).
- Children are tracked per `run_interruptible` call (thread-local scope), never in a module global, and signalled as a process group on POSIX (D-028).
- `run_examples` creates `logs/` before the first example starts.

## Dependencies

- `fsm_llm.engine.api.conversation.API`, `fsm_llm.engine.context` (`RunContext`, `API_SETTINGS`), `fsm_llm.engine.executables` (`Executable`, `ExecutableRegistry`).
- `fsm_llm.llm` (`LLMInterface`, `LiteLLMInterface`, `resolve_model`).
- `fsm_llm.simulation.driver.play`, `fsm_llm.simulation.stats` (`pass_rate`, `wilson_ci`, `below_percent`).
- `fsm_llm.core.definitions` (`FSMError`, `ModelNotConfiguredError`), `fsm_llm.core.codes.Status`.
- `fsm_llm.context.filtering.redacting_json_default`, `fsm_llm.fileio.read_bytes`, `fsm_llm.cli_support`, `fsm_llm.constants`, `fsm_llm.logging.setup_cli_logging`.
- pydantic v2; the `git` binary is optional (metadata only).

## Failure modes

- `EvalConfigError`: unreadable or non-UTF-8 config, invalid JSON, unknown key, bad value, reserved `llm_kwargs`, bad embedded config.
- `EvalDatasetError`: missing, non-UTF-8 or malformed dataset, invalid case, missing FSM file, executable that does not load, duplicate id, zero cases.
- `EvalError`: run directory cannot be created or `output_dir` is not empty.
- `ModelNotConfiguredError`: no model and no factory. `run_dataset` raises it before a run directory is created. The CLI prints it on one line and exits 1.
- Example timeout: `exit_code=None`, `timed_out=True`, partial output kept, child process group killed. Could not start: `exit_code=-1`. A worker future that raises: score-0 result with `runner error: ...`.
- Ctrl-C or SIGTERM (main thread only, not over `SIG_IGN`): queued work is cancelled, example children get SIGTERM, 2 s grace, then SIGKILL, the partial report is written with `interrupted: true`. In-process case trials already running cannot be stopped and finish unreported.
- A hung LLM call in a case trial waits for litellm's own request timeout.
- `git_commit` raises when git fails; `git_short_hash` returns `unknown`.

## Working here

- New expectation: optional field on `Expectations`, a branch in `check_expectations`, a rule in `ConversationCase._one_subject` if it applies to one kind of case only, and a test where the check fails.
- New `EvalConfig` field: default in `constants.py`, bounded field in `config.py`, a flag with default `None` in `__main__.py`, and its name in the `fields` tuple of `_cmd_examples` or `_cmd_run`. Table-like dict fields go in `_TABLE_FIELDS`.
- New export: add it to the static `__all__` in `__init__.py`, then run `make api-snapshot` if the public API snapshot changes.
- An example whose stdin reading or agent timeout changes needs `EXAMPLE_INPUTS` or `EXAMPLE_TIMEOUTS` updated in the same change.
- Read the `# DECISION` anchors (D-003 in `examples.py`, D-004 and D-025 in `cases.py`, D-028 in `_pool.py`) before editing nearby.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_eval/` (`test_cases.py`, `test_cli.py`, `test_config.py`, `test_example_inputs.py`, `test_examples.py`, `test_executable_cases.py`, `test_records.py`, `test_scoring.py`, `test_timeout_table.py`). Offline; case tests inject `fsm_llm.testing.MockLLM2Interface`.
- Sample dataset: `evaluation/datasets/simple_greeting_cases.json` with `evaluation/datasets/name_capture_fsm.json`.
