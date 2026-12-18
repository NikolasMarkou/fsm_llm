# fsm_llm.eval

Evaluation tools for FSM-LLM, in `src/fsm_llm/eval` inside the `fsm_llm` Python package. It runs the repository's example scripts and scores them, and it runs test cases (scripted conversations with an FSM, or single runs of an executable) and reports how often they pass.

## What it is for

An LLM answers differently from run to run, so "it worked once" tells you little. This package measures behaviour in two ways. `fsm-llm-eval examples` runs every example script in its own process and scores each one from 0 (crash) to 4 (pass) by reading its output. `fsm-llm-eval run` takes a dataset of cases, repeats each case several times (trials) and checks what you said should be true at the end. It reports a pass rate with a 95% Wilson confidence interval, a range that likely holds the true pass rate and stays sensible with few trials. Both write their results into a new directory on disk.

An FSM here is a finite state machine definition in JSON that `fsm_llm.API` runs as a conversation. An executable is a runnable unit known to `fsm_llm`, named by a registry id (for example `reasoning.simple_calculator`) or given as a JSON envelope file.

## How it works

```text
      defaults < dataset config < --config file < command-line flags
                                  │
              ┌───────────────────┴───────────────────┐
              ▼                                       ▼
  ┌───────────────────────┐               ┌───────────────────────┐
  │ fsm-llm-eval examples │               │ fsm-llm-eval run      │
  │ find run.py scripts   │               │ load dataset cases    │
  └───────────────────────┘               └───────────────────────┘
              │                                       │
              ▼                                       ▼
  ┌───────────────────────┐               ┌───────────────────────┐
  │ one subprocess each   │               │ each case x trials    │
  │ N in parallel         │               │ N threads             │
  └───────────────────────┘               └───────────────────────┘
              │                                       │
              ▼                                       ▼
  ┌───────────────────────┐               ┌───────────────────────┐
  │ heuristic score 0-4   │               │ check expectations    │
  │ from exit and output  │               │ pass or fail          │
  └───────────────────────┘               └───────────────────────┘
              │                                       │
              ▼                                       ▼
     scorecard.md                            rows.jsonl
     results.json                            results.json
     logs/                                   summary.md
```

Unless you pass `--output-dir`, each run writes into a new directory under `evaluation/`, named `<YYYY-MM-DD_HH-MM>_<git-short-hash>_<model>`. The model part is the text after the last `/`, with `:` turned into `-`. If the name is taken, `_2`, `_3` and so on is added.

The examples score reads the exit code, timeouts and printed text (tracebacks, `Error:` lines, `Success: False`, `Extraction rate: X/Y`, `[EXTRACTED]`/`[MISSING]`, `State: <name>`). The health score is the sum of scores divided by 4 times the number of examples.

## Files

- `__main__.py` - the `fsm-llm-eval` command and its two subcommands.
- `config.py` - `EvalConfig` (all settings with defaults), JSON config files, merging of settings layers.
- `examples.py` - finds, runs and reports the example scripts.
- `scoring.py` - the 0-4 heuristic that reads one example's output.
- `cases.py` - datasets, one trial of one case, whole runs and their reports.
- `executables.py` - the run of a case that names an executable instead of an FSM.
- `records.py` - JSONL rows, JSON output, run-directory names, git hash.
- `_pool.py` - the thread pool both runners use, Ctrl-C and SIGTERM handling, and termination of example subprocesses.
- `constants.py` - defaults, score labels, and the per-example stdin scripts and timeouts.
- `exceptions.py` - `EvalError`, `EvalConfigError`, `EvalDatasetError`.
- `__init__.py` - public exports, including `pass_rate` and `wilson_ci` (defined in `fsm_llm.simulation.stats`).
- `__version__.py` - the version, taken from `fsm_llm`.

## How to use it

The package ships with `pip install llm-fsm`; the `eval` extra adds no dependency. You need a model: pass `--model`, set `LLM_MODEL`, or use `--env-file .env`. There is no default model.

Score the examples (from the repository root, where `examples/` lives):

```bash
fsm-llm-eval examples --list
fsm-llm-eval examples --model ollama_chat/qwen3.5:4b --workers 4
fsm-llm-eval examples --category agents --fail-under 80
```

Write a conversation dataset, `cases.json`. The `fsm` path is relative to the dataset file:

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

Run it:

```bash
fsm-llm-eval run cases.json --list
fsm-llm-eval run cases.json --trials 5 --model gpt-4o-mini
python -m fsm_llm.eval run cases.json --temperature 0 --max-tokens 512
```

`expect` accepts `final_state`, `visited_states`, `context` (exact values), `context_keys` (present and not null), `responses_contain` (case-insensitive) and `ended`. It must declare at least one. A dataset can also be a plain JSON list of cases, or a `.jsonl` file with one case per line.

A case can run an executable instead of a conversation. It takes `inputs` instead of `turns`, an optional `max_seconds` (default 900), and may check `status`:

```json
[
  {
    "id": "six_by_seven",
    "executable": "reasoning.simple_calculator",
    "inputs": {"problem_statement": "What is 6 times 7?"},
    "expect": {"status": "ok"}
  }
]
```

From Python, without the CLI:

```python
from fsm_llm.eval import TrialResult, run_dataset

def polite(trial: TrialResult) -> list[str]:
    return [] if "thank" in trial.responses[-1].lower() else ["no thanks said"]

report = run_dataset("cases.json", trials=2, checks=[polite])
print(report.overall)  # {"k": ..., "n": ..., "rate": ..., "wilson_ci": [lo, hi]}
```

A check receives each finished trial and returns one message per failure. To test offline, pass `llm_interface_factory=` a callable that returns a fake LLM interface (for example `lambda: fsm_llm.testing.MockLLM2Interface()`); no model is needed then.

## Things to know

- Settings come in layers, later ones winning: defaults, the `config` object inside a dataset, a `--config FILE`, then flags. An unknown key or a bad value is an error. A dataset that sets `model` beats an exported `LLM_MODEL`.
- Exit codes: `0` finished (even with low scores), `1` usage or input error, `2` only when `--fail-under PCT` is given and the score is below it, `130` interrupted by Ctrl-C or SIGTERM.
- On an interrupt, queued work is cancelled and the report is written for what finished. Running example subprocesses are terminated. A conversation trial already running is a thread and finishes in the background, unreported.
- Extra workers only help if the model server handles requests in parallel. On a one-slot server use `--workers 1`, because an example's timeout counts the time it waits.
- Example timeouts: the per-example table in `constants.py` wins over the category table, which wins over `--timeout`. Override a tabled value with `example_timeouts` or `category_timeouts` in a `--config` file.
- A case passes a trial only when every declared expectation holds. If the conversation ends before all turns are sent, the trial fails unless the case declares `ended`. An executable run that does not end `ok` fails unless the case declares `status`.
- An executable case gets no tools, approver or event log, and cannot check `final_state`, `visited_states` or `ended`.
- A trial that raises (model down, bad FSM) is a failed trial with the error recorded; the run continues.
- Extra LLM or `API` settings go in `llm_kwargs` in a config file or a dataset's `config`. `results.json` records their keys, never their values.
- The score is a heuristic and overstates. Scores are comparable only under the same rubric in `scoring.py`.
- Import with `from fsm_llm import eval as fsm_eval` or import names directly, so the builtin `eval` is not shadowed.
- `--list` on either command shows what was found and exits without running or needing a model.
- A sample dataset is in `evaluation/datasets/simple_greeting_cases.json` at the repository root; it uses the FSM files `examples/basic/simple_greeting/fsm.json` and `evaluation/datasets/name_capture_fsm.json`.
