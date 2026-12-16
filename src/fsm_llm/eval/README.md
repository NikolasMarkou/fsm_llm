# fsm_llm.eval

Evaluation tools for FSM-LLM, living at `src/fsm_llm/eval` inside the core `fsm_llm` package. It runs the repository examples and scores them, and it runs scripted conversations against any FSM (finite state machine definition) and checks the results, reporting pass rates with confidence intervals.

## What it is for

LLM behaviour varies from run to run, so "it worked once" is not a measurement. This package gives two ways to measure:

- **Examples evaluation** (`fsm-llm-eval examples`): runs every `examples/<category>/<name>/run.py` (and `run_manual.py`) in its own process, feeds interactive ones a fixed script of user input, scores each 0 (crash) to 4 (pass) from its output, and writes a scorecard. This is the evaluation described in `EVALUATE.md` at the repository root; run it from the repository root or pass `--examples-dir`.
- **Conversation evaluation** (`fsm-llm-eval run`): you write a small dataset of conversations: which FSM, what the user says, and what should be true at the end (final state, states visited, extracted values, words in the replies, whether it ended). Each conversation runs several times (trials), and the report gives the pass rate per case with a 95% Wilson confidence interval (a range that likely holds the true pass rate, sound even for small trial counts).

## How it works

```mermaid
flowchart TD
    C[defaults < dataset config < --config file < flags] --> E[fsm-llm-eval examples]
    C --> R[fsm-llm-eval run dataset]
    E --> P[one subprocess per example, N in parallel]
    P --> S[heuristic score 0-4 per example]
    S --> O1[scorecard.md, results.json, logs/]
    R --> T[each case x trials, fresh fsm_llm.API per trial, N threads]
    T --> X[check expectations: pass or fail]
    X --> O2[rows.jsonl, results.json, summary.md]
```

Every run writes into a new directory under `evaluation/`, named `<YYYY-MM-DD_HH-MM>_<git-short-hash>_<model>`, where the model part is the text after the last `/` with `:` turned into `-`. If that name already exists, `_2`, `_3`, ... is added; a run never overwrites another. An explicit `--output-dir` must be new or empty.

The examples score is a heuristic: it reads the example's exit code, timing and printed output (tracebacks, `Extraction rate: X/Y`, `[EXTRACTED]`/`[MISSING]`, `State: <name>` lines). The health score is the sum of scores divided by 4 times the number of examples.

## Files

- `__main__.py` - the `fsm-llm-eval` command and its subcommands.
- `config.py` - `EvalConfig` (every setting with its default), loading JSON config files, merging settings layers, choosing the model.
- `examples.py` - finds, runs and reports example scripts.
- `scoring.py` - the 0-4 heuristic that reads an example's output.
- `cases.py` - conversation datasets, one trial of one case, whole runs and their reports.
- `executables.py` - the run of a case that names an executable instead of an FSM.
- `records.py` - append-only JSONL rows, JSON output, run-directory names.
- There is no `stats.py`: the Wilson interval, `pass_rate` and the exact `--fail-under` comparison live in `fsm_llm.simulation.stats`, and `fsm_llm.eval` re-exports `pass_rate` and `wilson_ci`.
- `_pool.py` - the thread pool both runners use, with Ctrl-C handling.
- `constants.py` - defaults, exit codes, score labels, and the per-example input and timeout tables.
- `exceptions.py` - error classes.
- `__init__.py`, `__version__.py` - public exports, version (the same as `fsm_llm`).

## How to use it

The package ships in every install; the `eval` extra adds no third-party dependency (`pip install "llm-fsm[eval]"` is the same as `pip install llm-fsm`). Both commands need a reachable model unless you pass a fake LLM from Python. Shared flags are `--model`, `--env-file` (read a `.env` file into the environment first; the process environment wins, and no `.env` is read without it), `--workers` (default 4), `--output-dir`, `--config` and `--fail-under`. Extra workers only help when the model server runs requests in parallel: on a server with one slot (for example `OLLAMA_NUM_PARALLEL=1`) they queue behind each other, and an example's timeout counts the wait, so examples time out that finish alone. Use `--workers 1` there, or raise the server's parallelism.

Examples (run from the repository root, where `examples/` lives):

```bash
fsm-llm-eval examples --list                      # what would run
fsm-llm-eval examples --model ollama_chat/qwen3.5:4b --workers 4
fsm-llm-eval examples --category agents --fail-under 80
fsm-llm-eval examples --filter react --timeout 60
```

A conversation dataset (`cases.json`), with the FSM path relative to the dataset file:

```json
{
  "config": {"trials": 3},
  "cases": [
    {
      "id": "reaches_farewell",
      "fsm": "bots/greeting.json",
      "turns": ["Hi!", "That's all, bye!"],
      "expect": {"final_state": "farewell", "ended": true}
    },
    {
      "id": "remembers_name",
      "fsm": "bots/greeting.json",
      "turns": ["My name is Ada"],
      "expect": {"context": {"name": "Ada"}, "responses_contain": ["Ada"]}
    }
  ]
}
```

```bash
fsm-llm-eval run cases.json --list        # case ids
fsm-llm-eval run cases.json --trials 5 --model gpt-4o-mini
fsm-llm-eval run cases.json --temperature 0 --max-tokens 512
python -m fsm_llm.eval run cases.json     # same command without the console script
```

A case has an `id` (unique), `fsm` (a path relative to the dataset file, or an inline FSM definition), `turns` (at least one user message), `expect`, and optionally `initial_context` and `description`. `expect` accepts `final_state`, `visited_states`, `context` (exact values), `context_keys` (present and not null), `responses_contain` (case-insensitive, the start reply included) and `ended`; it must declare at least one. A dataset can also be a plain JSON list of cases, or a `.jsonl` file with one case per line (no embedded `config` then). `--fail-under PCT` on `fsm-llm-eval run` is compared with the overall pass rate over all trials.

A case can name an `executable` instead of an `fsm`: a built-in id from the executable registry (an agent pattern or preset, a `reasoning.*` strategy) or an envelope file, a name ending in `.json`, relative to the dataset file. It takes `inputs` instead of `turns` and an optional `max_seconds` (default 900), and each trial is one run through `Executable.run`:

```json
[
  {
    "id": "six_by_seven",
    "executable": "reasoning.simple_calculator",
    "inputs": {"problem_statement": "What is 6 times 7?"},
    "expect": {"status": "ok", "context": {"calculation_result": 42}}
  }
]
```

For such a case `expect.status` is the status the run ended with, `context` and `context_keys` read the run's outputs and `responses_contain` reads its answer. A run that does not end `ok` fails the trial unless `status` is declared. `final_state`, `visited_states`, `ended`, `turns` and `initial_context` belong to conversations and are refused when the dataset is loaded, as is an executable that does not load. The run gets no tools, approver or event log, so an executable that needs them does not get through, and of the `API` settings in `llm_kwargs` it takes `max_history_size`, `transition_config` and `handler_timeout`. A trial's row also holds `status` and `reason`.

LLM settings beyond model, temperature and max tokens go in `llm_kwargs` in a config file or the dataset's `config`; they are passed to `fsm_llm.API` (the FSM, `model`, `temperature`, `max_tokens`, `llm_interface`, `handlers`, `transition_config` and `session_store` cannot be set there; for example `{"llm_kwargs": {"api_base": "http://localhost:11434", "max_history_size": 10}}`). `results.json` records their keys, never their values.

From Python, one call does what `fsm-llm-eval run` does:

```python
from fsm_llm.eval import TrialResult, run_dataset

def polite(trial: TrialResult) -> list[str]:      # a custom check
    return [] if "thank" in trial.responses[-1].lower() else ["no thanks said"]

report = run_dataset("cases.json", trials=2, checks=[polite])
print(report.overall)   # {"k": ..., "n": ..., "rate": ..., "wilson_ci": [lo, hi]}
```

`run_dataset(path, *, config=None, llm_interface_factory=None, checks=(), progress=None, **overrides)` layers settings like the CLI: `config` (a JSON file path, a dict or an `EvalConfig`) sits where `--config` does and `overrides` where the flags do. A check gets each finished trial and returns one message per failure. Pass `llm_interface_factory=lambda: MyFakeLLM()` to test offline without a model: no `LLM_MODEL` is needed, and the run is labelled by the factory's own `model` attribute, else the model the config or `LLM_MODEL` names, else `injected` (without a factory and without a model the runner raises `ModelNotConfiguredError` before it creates a run directory). The building blocks (`load_cases`, `merge_config`, `open_run_dir`, `run_cases`) are public too.

## Things to know

- Settings come in layers, later ones winning: built-in defaults, the `config` object inside a dataset, a `--config FILE` (JSON), then flags. An unknown key or a bad value is an error (exit 1), not a silently ignored setting.
- Importing `fsm_llm` loads no `.env` file (it sets `LITELLM_MODE=PRODUCTION` around its `import litellm`), so a stale `.env` cannot change `LLM_MODEL`; check the model named in the scorecard.
- The model is the first set of: `--model`, `model` in the `--config` file, `model` in the dataset's `config`, `$LLM_MODEL`; with none of them set the command prints the `ModelNotConfiguredError` message on one stderr line and exits 1 (there is no default model; a machine that wants one keeps `LLM_MODEL` in its gitignored `.env`, and `make eval-examples` passes `--env-file .env`). A dataset that sets `model` therefore beats an exported `LLM_MODEL`. Example scripts get the chosen model as `LLM_MODEL` in their environment.
- An `fsm` path in a case is relative to the dataset file; `output_root`, `output_dir` and `examples_dir` are relative to the current directory, wherever they are set.
- Exit codes: `0` finished (even with low scores), `1` usage or input error (including a file that is not UTF-8 or not JSON, a missing examples directory, and no example matching the filters), `2` only when `--fail-under PCT` is given and the score is below it, `130` interrupted (Ctrl-C or SIGTERM). Use `--fail-under` in CI; the comparison is exact, so 57 of 100 passes `--fail-under 57`.
- Ctrl-C stops a run: work not yet started is cancelled, the report files are written for what finished (marked "Interrupted"), and the command exits 130. SIGTERM (what `timeout(1)` and service managers send) is handled the same way, so a run cut by `timeout` still leaves `scorecard.md` and `results.json` (or `summary.md`); `examples` creates `logs/` before the first example starts, so that directory exists too. The SIGTERM handler needs the main thread and does not override an ignored SIGTERM. An interrupt also terminates the example subprocesses that are running (on POSIX each runs in its own session; SIGTERM to its process group, 2 seconds of grace, then SIGKILL), so the command exits right after writing the report; `run` trials are threads of the process, which cannot be stopped, so there a running trial finishes in the background (bounded by the provider's request timeout).
- Each example script runs with `PYTHONUNBUFFERED=1`, so the log of an example killed by its timeout holds the output it printed before the kill; an empty log then means the example printed nothing, not that its output was lost. It also runs with `PYTHONIOENCODING=utf-8` and `PYTHONUTF8=1`, so non-ASCII text survives the pipes on a host whose locale is not UTF-8 (a Windows console is cp1252).
- A trial passes only when every expectation it declares holds (and every custom check returns no failures). A case must declare at least one expectation, so an empty `expect` cannot pass by default.
- Once the conversation ends, remaining turns are not sent. That counts as a failure unless the case declares `ended`, so an FSM that ends too early cannot pass a `final_state` check.
- A trial that raises (model down, bad FSM) counts as a failed trial with the error recorded; the run continues.
- Conversation trials run in threads inside one process. A hung model call cannot be stopped early; it ends when litellm's own request timeout fires.
- Example timeouts: a per-example table value wins over the category value, which wins over `--timeout`. To change a tabled example's timeout, set `example_timeouts` (or `category_timeouts`) in a `--config` file.
- A timed-out example keeps its partial output and scores 1. An example whose interpreter cannot start scores 0.
- Import it as `from fsm_llm import eval as fsm_eval`, or import names directly (`from fsm_llm.eval import wilson_ci`), so the builtin `eval` is not shadowed. `import fsm_llm` alone does not load this package.
- A sample dataset is in `evaluation/datasets/simple_greeting_cases.json`. Its `simple_greeting` cases check plumbing only (their transitions are unconditional, so any model passes); `name_is_extracted`, over `evaluation/datasets/name_capture_fsm.json`, passes only when the model extracts the user's name. Write your cases like the last one: make the pass depend on what the model does.
