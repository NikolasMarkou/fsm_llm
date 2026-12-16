# fsm_llm.eval

Path: `src/fsm_llm/eval`
Purpose: Evaluation tooling inside the core `fsm_llm` package: the examples evaluator (run every example script, score it 0-4, write a scorecard), conversation cases (scripted multi-turn conversations against any FSM, checked against declared expectations over repeated trials), a layered `EvalConfig`, binomial statistics, append-only result rows, and collision-safe run directories. CLI `fsm-llm-eval` (`pyproject.toml`: `fsm_llm.eval.__main__:run`).

## Scope

Two evaluation kinds behind one CLI, sharing config, records, the statistics of `fsm_llm.simulation` and the run-directory rule:

- `examples`: one subprocess per example script, heuristic scoring, the output layout of the historical `scripts/eval.py` (that script has been removed from the repo; this package replaces it).
- `run`: in-process conversations through `fsm_llm.API`, or single runs of an executable through the `Executable` protocol, pass/fail per trial, Wilson intervals.

The `eval` extra in `pyproject.toml` is `[]` (nothing beyond core deps). Version comes from `fsm_llm.__version__`.

Not here: LLM-as-judge scoring, repeats/median for example runs, a stats subcommand, bench glue (the manifest gate, drift checks and wire capture lived in `scripts/bench_common.py`, which was deleted with the synthesis bench, plan baa37f40 D-012; the rows stay in git history).

## Architecture

```mermaid
flowchart TD
    cli[__main__: run / main_cli] --> cfg[config: merge_config, resolve_model]
    cli --> ex[examples: discover_examples, run_examples, write_scorecard]
    cli --> cs[cases: load_cases, run_cases, write_case_report]
    ex --> sc[scoring: classify_result]
    ex --> pool[_pool: run_interruptible]
    cs --> pool
    ex --> rec[records: open_run_dir, write_json, git_short_hash]
    cs --> rec
    cs --> st[simulation.stats: pass_rate]
    cs --> pl[simulation.play: the turn loop]
    pl --> api[fsm_llm.API]
    cs --> xe[executables: run_executable]
    xe --> ex2[engine.executables: registry, Executable.run]
```

Examples run: `discover_examples(config)` -> `create_output_dir` (`open_run_dir`, git hash of the examples tree's parent) -> `run_interruptible` over `config.workers` threads, each driving one subprocess (`run_example`, scored once with `classify_result`) -> log written as each finishes (`write_example_log`) -> results sorted by name -> `write_scorecard` (`scorecard.md` + `results.json`).

Cases run: `load_cases(path)` -> `merge_config` -> `open_run_dir` (git hash of the dataset's directory) -> `run_interruptible` over (case, trial) pairs, each a fresh `API` (`run_case_trial`) -> row appended and flushed to `rows.jsonl` per trial -> trials sorted by `(case_id, trial)` -> `_summarise` -> `write_case_report` (`results.json` + `summary.md`).

Scoring (`classify_result`, checked in order): score 0 when `exit_code == -1`, or nonzero exit under 3.0 s with empty stdout (codes `F-CODE` or `F-SCHEMA`); score 1 on timeout (`F-LOOP`); then output signals add `F-CODE`, `F-TOOL`, `F-EXTRACT`, `F-LOOP`, `F-PARSE`, `F-TRANS` (`F-TRANS` only together with `F-EXTRACT`); nonzero exit gives 2 (stdout over 300 chars) or 1; exit 0 gives 4 with no failures, 1 for extract plus trans or zero extraction, 2 for partial extraction, 3 for a single other failure, else 2. A clean exit that printed a line-anchored `Error:` (or `Error during ...`, indented or not, stdout only) adds `F-CODE`, and one that printed `Success: False` adds `F-MODEL`; either caps the score at 2 (`_REPORTED_FAILURE_CAP`), so such a run no longer scores 4 (it never lifts a score already below 2). An extraction rate of at most 50% (`extracted * 2 <= total`) is a partial failure; exactly 50% used to pass. Mid-line `Error:` prose, `Error Rate:` metric lines, `ValueError: ...` and stderr are not read.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__main__.py` | `run(argv=None) -> int`, `main_cli(argv=None) -> int`, `build_parser()` | `__all__ = ["main_cli", "run"]`; `_Parser` exits 1 on usage errors; only `run` calls `setup_cli_logging("WARNING")` |
| `config.py` | `EvalConfig`, `load_config`, `merge_config`, `resolve_model` | pydantic, `extra="forbid"`; `_TABLE_FIELDS` merge key by key; `_RESERVED_LLM_KWARGS` |
| `examples.py` | `ExampleTarget`, `ExampleResult`, `ExampleReport`, `discover_examples`, `get_timeout`, `run_example`, `run_examples`, `write_example_log`, `write_scorecard`, `create_output_dir`, `health_score` | D-003 anchor on timeout precedence |
| `scoring.py` | `classify_result(result) -> (score, failures)` | moved verbatim from `scripts/eval.py` at commit `0facf56`; golden parity table in `tests/test_fsm_llm_eval/test_scoring.py` |
| `cases.py` | `Expectations`, `ConversationCase`, `TrialResult`, `CaseReport`, `load_cases`, `check_expectations`, `run_case_trial`, `run_cases`, `run_dataset`, `write_case_report` | D-004 anchors on `run_cases` and `Expectations._at_least_one_check`; `run_case_trial` plays its turns through `fsm_llm.simulation.driver.play` and then checks the expectations (the loop is not here) |
| `executables.py` | `resolve_executable(name)`, `run_executable(case, config, factory, stop)` | the executable side of a case: ids from `ExecutableRegistry.load_sources()` (entry points, no import of `agents` or `reasoning`), a `.json` name is an envelope file added to that registry; one `Executable.run` under a `RunContext` |
| `records.py` | `append_row`, `read_rows`, `write_json`, `utc_now`, `git_commit`, `git_short_hash`, `model_slug`, `make_run_dir`, `open_run_dir` | run dirs never reused |
| (no `stats.py`) | `pass_rate`, `wilson_ci` re-exported from `fsm_llm.simulation.stats` | the statistics moved to the layer package `fsm_llm.simulation` (plan c720601d, roadmap 6.6); `fsm_llm.eval.stats` no longer exists (BREAKING in `CHANGELOG.md`); `below_percent`, the exact `--fail-under` test, is imported from there by `__main__.py` |
| `_pool.py` | `run_interruptible(work, items, workers, on_done) -> bool`, `sigterm_as_interrupt()`, `run_tracked(args, *, cwd, env, input, timeout)`, `PoolInterrupted` | returns `True` when interrupted; SIGTERM raises `KeyboardInterrupt` for the run only (main thread, not over `SIG_IGN`), the old handler is restored. `run_tracked` is `subprocess.run` (captured utf-8 text, the same `TimeoutExpired` partial output) over `Popen`: on POSIX each child starts in its own session, a timeout kills its process group, and inside a `run_interruptible` worker the child is registered with that run's `_ChildScope`, which an interrupt terminates (SIGTERM to the group, `CHILD_TERMINATE_GRACE_SECONDS` = 2.0, then SIGKILL; D-028 of plan 0068b055). A child spawned after the interrupt is refused with `PoolInterrupted`. The registry is per `run_interruptible` call (a thread-local), never a module global |
| `constants.py` | defaults, exit codes, `SCORE_LABELS`, `EXAMPLE_INPUTS`, `EXAMPLE_TIMEOUTS`, `CATEGORY_TIMEOUTS`, `EXAMPLE_SCRIPT_NAMES` | tables moved verbatim from `scripts/eval.py` (`0facf56`) |
| `exceptions.py` | `EvalError`, `EvalConfigError`, `EvalDatasetError` | rooted at `fsm_llm.core.definitions.FSMError` |
| `__init__.py`, `__version__.py` | static `__all__`, version re-export | |

## Public interface

CLI (`fsm-llm-eval`, `python -m fsm_llm.eval`):

- `examples [--model M] [--env-file PATH] [--workers N] [--timeout S] [--category C] [--filter S] [--output-dir D] [--examples-dir P] [--python EXE] [--config FILE] [--fail-under PCT] [--list]`. `--filter` maps to `name_filter`.
- `run DATASET [--model M] [--env-file PATH] [--trials N] [--temperature T] [--max-tokens N] [--workers N] [--output-dir D] [--config FILE] [--fail-under PCT] [--list]`.
- Top level: `--version`; no subcommand prints help to stderr and returns 1.
- Exit codes: `0` success, also for low scores; `1` usage error, bad config or dataset (incl. non-UTF-8, invalid JSON), unwritable output, missing examples dir, no example matched; `2` only with `--fail-under PCT` when the health score (`examples`) or overall pass rate (`run`) is below PCT (`below_percent`, exact rationals); `130` Ctrl-C or SIGTERM (`fsm_llm.constants.CLI_EXIT_INTERRUPTED`), after the partial report is written. `main_cli` catches `EvalError` (stderr, exit 1) and a stray `KeyboardInterrupt` (exit 130).

`--env-file PATH` (`cli_support.add_env_file`, on both commands) is applied by `main_cli` before the handler runs, so the model it supplies reaches `resolve_model` and the example subprocesses; a missing, unreadable or non-UTF-8 file is one `fsm-llm-eval: error:` line, exit 1. A run that no source gives a model prints the `ModelNotConfiguredError` message as one `fsm-llm-eval: error:` line and exits 1 (plan ace7a8c8 D-048: no default model). It is not an `EvalConfig` field.

`EvalConfig` fields and defaults: `model=None` (resolved at run time by `llm.resolve_model(config.model)`, the one resolver: `config.model`, then `$LLM_MODEL`, else `ModelNotConfiguredError`; blank counts as absent; eval has no resolver of its own; a factory-injected run needs no model and is labelled by the factory's `model`, else the named model, else `injected`: `cases._run_model_label`), `workers=4` (>=1), `timeout=120` (>=1), `output_root="evaluation"`, `output_dir=None`, `fail_under=None` (0-100), `examples_dir="examples"`, `python=None` (running interpreter), `category=None`, `name_filter=None`, `example_inputs={}`, `example_timeouts={}`, `category_timeouts={}` (merged over the built-in tables), `trials=3` (>=1, cases only), `temperature=None` (>=0), `max_tokens=None` (>=1), `llm_kwargs={}`.

`llm_kwargs` (cases only): extra `API(...)` kwargs, merged key by key across layers. May not set `fsm_definition`, `definition`, `path`, `llm_interface`, `model`, `temperature`, `max_tokens`, `handlers`, `transition_config`, `session_store`. Ignored when a factory is given. Values never written to `results.json` (replaced by `"<not recorded>"`).

Precedence: defaults < dataset-embedded `config` (`run` only) < `--config FILE` < explicit flags (`merge_config(*layers)`, later wins; `None` layers skipped). Flags default to `None`, so only passed flags override.

Python:

- `load_config(path) -> dict` (the layer; validated alone, errors name the file). `merge_config(*layers) -> EvalConfig`. `resolve_model(config) -> str`.
- `discover_examples(config) -> list[ExampleTarget]` (`[]` when the dir is missing or nothing matches); `get_timeout(name, category, default, example_timeouts=EXAMPLE_TIMEOUTS, category_timeouts=CATEGORY_TIMEOUTS) -> int`; `run_example(target, model, python, cwd) -> ExampleResult` (never raises); `run_examples(targets, config, model, run_dir, progress=None) -> ExampleReport`; `write_example_log(result, output_dir) -> Path`; `write_scorecard(report, config, git_hash, now=None) -> Path`.
- `load_cases(path) -> (cases, embedded_config)`; `run_cases(cases, config, run_dir, *, llm_interface_factory=None, progress=None, dataset=None, checks=()) -> CaseReport`; `run_dataset(path, *, config=None, llm_interface_factory=None, checks=(), progress=None, **overrides) -> CaseReport` (load, layer `embedded < config (file path, mapping, or EvalConfig with only its set fields) < overrides`, open the run dir, run); With `llm_interface_factory` no model is needed: the report and the run directory are labelled by the factory's own `model` attribute, else the model the config or `LLM_MODEL` names, else `injected`; without a factory and without a model both runners raise `ModelNotConfiguredError` before any trial runs or any directory is made.  `run_case_trial(case, config, trial, llm_interface_factory=None, *, checks=(), stop=None) -> TrialResult` (never raises; `stop`, a callable checked before every turn, ends the trial there when true, as an ended conversation does; `run_cases` does not pass it, runtime synthesis's G6b simulator does); `check_expectations(expect, trial) -> list[str]` (`[]` = pass); `write_case_report(report, config, dataset=None) -> Path`.
- A check is `Callable[[TrialResult], list[str]]` (failure messages); a raising check becomes a trial error. Progress callbacks: `(completed, total, result_or_trial)`.
- `ExampleReport.interrupted` / `CaseReport.interrupted`: `True` after Ctrl-C or SIGTERM; results then hold only finished work.
- `pass_rate(k, n) -> {"k","n","rate","wilson_ci":[lo,hi]}` (n=0 -> rate 0.0, CI `[0.0, 1.0]`) and `wilson_ci(k, n, z=1.96)` are defined in `fsm_llm.simulation.stats` and re-exported by `fsm_llm.eval`; `below_percent(k, n, percent)` (n=0 is below any positive percent) is imported from `fsm_llm.simulation`. Impossible counts raise `ValueError`.
- `open_run_dir(output_dir, output_root, model, cwd=None) -> Path`; `make_run_dir(root, model, cwd=None, now=None) -> Path`.

## Data shapes

- Dataset: a JSON list of cases, a JSON object `{"config": {...}, "cases": [...]}` (no other top-level keys), or `.jsonl` (one case per line, blank lines skipped, no embedded config). Case: `id` (unique, non-empty), exactly one of `fsm` and `executable`, `expect`, `description` (`""`). An `fsm` case (path relative to the dataset file, or an inline definition dict; after loading, a string is an absolute path) has `initial_context` (`{}`) and `turns` (at least one user message). An `executable` case (a registry id, or a `.json` envelope path relative to the dataset file; resolved at load) has `inputs` (`{}`) and `max_seconds` (default 900), and no `turns` or `initial_context`. Unknown keys are rejected.
- `expect` (at least one check; only declared checks run): `final_state` (state after the last turn sent), `visited_states` (each was current after start or after a turn, any order), `context` (exact values in `get_data`), `context_keys` (present and not null), `responses_contain` (case-insensitive substring in at least one response, greeting included), `ended` (bool).
- Unsent turns (the conversation ended before the last turn) fail the trial unless `expect.ended` is declared.
- For an executable case `context`/`context_keys` read `RunResult.outputs`, `responses_contain` the answer, and `status` (executable cases only) the run's status; a status that is not `ok` fails the trial unless `expect.status` is declared. `final_state`, `visited_states` and `ended` are refused at load. Its row also holds `status` and `reason`; a conversation row has neither key.
- Example discovery: `EXAMPLE_SCRIPT_NAMES = ("run.py", "run_manual.py")`, all `run.py` first then all `run_manual.py`, each sorted by path; scripts fewer than two directories deep are skipped. Name `<category>/<dir>` plus `_manual` for `run_manual.py`. `interactive` = source contains `input(` (informational). Subprocess env: a copy plus `LLM_MODEL=<model>` and `PYTHONDONTWRITEBYTECODE=1`; cwd is the parent of `examples_dir`.
- Examples run dir `<output_root>/<YYYY-MM-DD_HH-MM>_<git-short-hash>_<model-slug>[_N]/`: `scorecard.md` (Scores, Summary, Timing with "Total wall time" = real elapsed and "Total example time" = sum of durations), `results.json` (`date, git_commit, model, health_score, total_examples, distribution, results[{name, category, score, failures, duration, exit_code, timed_out}]` plus `wall_time_s, workers, default_timeout, evaluator, interrupted`), `logs/<category>/<category>_<name>.log` (`run_examples` creates `logs/` before the first example starts, so an interrupted run leaves the directory the closing banner names).
- Cases run dir (same naming): `rows.jsonl` (one `TrialResult.to_row()` per trial: `case_id, trial, passed, failures, error, final_state, visited_states, responses, context, ended, turns_sent, duration`; non-JSON context values go through `redacting_json_default`), `results.json` (`date, git_commit, model, dataset, evaluator, config, overall, cases[{id, description, k, n, rate, wilson_ci, first_failure, failure_counts}], wall_time_s, interrupted`), `summary.md`.
- `write_json`: indent 2, sorted keys, trailing newline. `utc_now`: `YYYY-MM-DDTHH:MM:SSZ`.
- Model slug: last `/` segment, `:` -> `-`. Git hash `unknown` when git fails.

## Invariants and constraints

- Example scores equal the historical `scripts/eval.py` `classify_result` (commit `0facf56`, golden table in `test_scoring.py`) for every input that has no `Error:` line, no `Success: False` line and no extraction rate of exactly 50% or lower; the 2026-11-06 rubric change (plan 0068b055 step 12.19, `TestReportedFailure`) lowers those, so scores and baselines from before it (EVALUATE.md Runs 001 to 009) are not comparable with new ones. Change the rubric only for rubric reasons, never together with a structural change, and say so in `EVALUATE.md`.
- `results.json` for example runs keeps every old key with the same meaning; new keys are additive only. Names stay `<category>/<dir>[_manual]`.
- Timeout precedence: per-example table > category table > `--timeout` (D-003 anchor in `examples.py`: no `min`/`max` with the default). Change a tabled timeout from a `--config` file, never by reordering.
- An example's own agent budget stays below its harness timeout: the examples that run on the default agent `timeout_seconds` (300 s) are tabled at 360 s (budget + 60), so the agent's `Error: Agent timed out` line always comes before a kill. `test_timeout_table.py` parses `examples/` with `ast` for `Agent(timeout_seconds=...)` and the default and fails when a harness timeout (table, category or default) ties or is below an agent budget. The timeout counts queueing: a request waiting behind another worker's generation on a server with one slot (`OLLAMA_NUM_PARALLEL=1`) uses up the example's time, so run `--workers 1` there (see `EVALUATE.md`).
- Stdin scripts (`EXAMPLE_INPUTS`) are pinned against the examples' source by `test_example_inputs.py`: a script exists only for an example that reads stdin (`input()` or `run_interactive()`), the `meta/build_*` scripts have no trailing `quit` (`run_interactive()` reads to EOF and would send it to the builder as a message), and `agents/react_hitl_combined` gets a task that names the gated `publish_report` tool ("Use the publish_report tool to publish a one-paragraph summary of recent AI papers") so its `y` answers a real approval prompt (the vaguer "... and publish a summary report" was skipped by the default model in all three live runs; a model that skips the gated tool still turns the `y` into a second task).
- A run never writes into an existing run: `make_run_dir` adds `_2` ... up to `MAX_RUN_DIR_SUFFIX = 1000` (`exist_ok=False`); an explicit `--output-dir` must be new or empty.
- `setup_cli_logging` only in `run()`, never in `main_cli()` (tests call `main_cli` in-process).
- An empty `expect` is rejected even when Python `checks` are passed (D-004).
- Case trials stay on threads in one process; do not move them to a subprocess per trial (D-004).
- `fsm_llm/__init__.py` never imports this subpackage.
- One case trial = one fresh `API`, closed in `finally`, or one fresh registry and `Executable.run`; trial exceptions are data (`error` set), never a crashed run.
- `on_done` callbacks in `run_interruptible` run on the calling thread, so `results`/`trials` lists need no lock.

## Dependencies

- `fsm_llm`: `api.API` (cases), `llm.LLMInterface` (factory type), `llm.resolve_model`, `constants.ENV_LLM_MODEL`/`CLI_EXIT_INTERRUPTED`, `definitions.FSMError`, `context.filtering.redacting_json_default`, `logging.setup_cli_logging`.
- pydantic v2; stdlib `subprocess`, `concurrent.futures`, `argparse`, `fractions`, `math`. `git` binary optional (metadata only).

## Failure modes

- `EvalError(FSMError)(message, details=None)` -> `EvalConfigError` (bad config file, unknown key, bad value, reserved `llm_kwargs`, bad embedded config), `EvalDatasetError` (missing or malformed dataset, invalid case, missing FSM file, duplicate id, zero cases, malformed JSONL line with its number). Unwritable output raises `EvalError`. The CLI reports all of them on stderr and exits 1.
- Example timeout: partial output kept (the child runs with `PYTHONUNBUFFERED=1` beside `PYTHONDONTWRITEBYTECODE`, so output printed before the kill reaches the log instead of dying in a block-buffered pipe; it also runs with `PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1`, because the runner encodes its stdin script and decodes its pipes as UTF-8 and a Windows child would otherwise write cp1252; `TimeoutExpired` output is `bytes` on Python 3.11 and is decoded), `exit_code=None`, `timed_out=True`, score 1 (`F-LOOP`). Interpreter missing: `exit_code=-1`, score 0. A worker future that raises becomes a score-0 result with `runner error: ...`.
- A hung LLM call in a case trial cannot be killed in-process; the trial waits for litellm's own request timeout.
- Ctrl-C and SIGTERM (what `timeout(1)` sends; `_pool.sigterm_as_interrupt` turns it into `KeyboardInterrupt` inside `run_interruptible`): queued work is cancelled, the running example subprocesses are terminated (`_pool.run_tracked`: SIGTERM to each child's process group, 2 s grace, SIGKILL), so the process exits right after the report instead of when they finish (it used to wait for them, up to the 360 s harness timeout); in-flight work that runs in this process (the `run` command's trials, which start no subprocess) cannot be stopped and finishes in the background unreported, the partial report is written with `interrupted: true` (`logs/` already exists, even when no example had finished), and the CLI exits 130. Any other exception from `on_done` cancels the queue and propagates.
- `api.close()` failure marks the trial failed with `close failed: ...` unless an error is already set.
- `git_commit` (bench semantics) raises when git fails; `git_short_hash` returns `unknown`.

## Working here

- New expectation: add an optional field to `Expectations` and a branch in `check_expectations`, plus a test where the check FAILS.
- New `EvalConfig` field: default in `constants.py`, field with bounds in `config.py`, flag in `__main__._add_common_options` or the subparser with default `None`, and add it to the handler's `fields` tuple in `_cmd_examples` or `_cmd_run`. Table-like dict fields go in `_TABLE_FIELDS`.
- New export: add it to the static `__all__` in `__init__.py`.
- Import as `from fsm_llm import eval as fsm_eval` or import names directly; a bare `from fsm_llm import eval` shadows the builtin.
- Read the `# DECISION` anchors (D-003 in `examples.py`, D-004 in `cases.py`) before editing nearby.
- Tests: `.venv/bin/python -m pytest tests/test_fsm_llm_eval/` (`test_records.py`, `test_config.py`, `test_scoring.py`, `test_examples.py`, `test_timeout_table.py`, `test_example_inputs.py`, `test_cases.py`, `test_cli.py`); offline, cases use `MockLLM2Interface`.
- Sample dataset: `evaluation/datasets/simple_greeting_cases.json` (the plumbing cases over `examples/basic/simple_greeting/fsm.json` plus `name_is_extracted` over `name_capture_fsm.json`, which a do-nothing model fails). Keep at least one case that depends on the model.
- Do not edit `examples/`: its scripts are the evaluation baselines this package runs.
