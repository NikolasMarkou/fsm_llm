# FSM-LLM Evaluation Process

This document defines the evaluation methodology for testing FSM-LLM examples against LLM backends. It provides a repeatable, model-agnostic process for measuring framework quality over time.

---

## Quick Start

```bash
# Automated parallel evaluation (recommended when the server can serve requests in parallel)
python scripts/eval_examples.py --model ollama_chat/frob/ternary-bonsai-2.5 --workers 4

# One worker: use it when the server has ONE slot (for example OLLAMA_NUM_PARALLEL=1)
python scripts/eval_examples.py --workers 1

# Only a specific category
python scripts/eval_examples.py --category agents

# Filter by name
python scripts/eval_examples.py --filter react

# List discovered examples without running
python scripts/eval_examples.py --list

# Fail a CI job (exit 2) when the health score is below 80%
python scripts/eval_examples.py --fail-under 80

# Scripted conversation evaluation of any FSM (see "Conversation evaluations")
fsm-llm-eval run evaluation/datasets/simple_greeting_cases.json --trials 3
```

The examples scorer is `scripts/eval_examples.py`, a script of the checkout that is
not in the wheel. Run it from the repository root, or pass `--examples-dir`, since
`examples/` is resolved from the current directory. `fsm-llm-eval` is installed with
the package (`fsm_llm.eval`, extra `eval`) and runs conversation evaluations only;
`python -m fsm_llm.eval` is the same program. Two behaviours differ from the removed
`scripts/eval.py`: an `--output-dir` that already holds files is refused (exit 1)
instead of reused, and usage errors exit 1 instead of argparse's 2 (exit 2 now means
below `--fail-under`).

Output goes to a new `evaluation/<timestamp>_<hash>_<model>/` (`_2`, `_3`, ... appended if that name exists) containing:
- `scorecard.md` -- human-readable results with scores, timing, and category breakdown
- `results.json` -- machine-readable results for scripting and diff
- `logs/<category>/<name>.log` -- full stdout+stderr per example

---

## 1. Evaluation Scope

### What We Test

Every `run.py` under `examples/` is an evaluation target. The suite auto-discovers examples:

```bash
find examples/ -name "run.py" | sort
```

The count will grow over time. The scoring system is ratio-based (percentages), so adding examples doesn't break historical comparisons.

A run is comparable only with a run over the same examples, scorer version and model.

### Categories

| Category | Tests | Focus |
|----------|-------|-------|
| `basic/` | Core FSM conversations | Extraction, transitions, response quality |
| `intermediate/` | Multi-state FSMs | Complex transitions, context accumulation |
| `advanced/` | Stacking, handlers, concurrency | FSM stacking, handler hooks, context isolation |
| `classification/` | Intent classification | Classification accuracy, routing correctness |
| `agents/` | Agent patterns | Tool use, iteration control, agent composition |
| `reasoning/` | Structured reasoning | Reasoning engine, validation, FSM stacking |
| `workflows/` | Workflow orchestration | Step execution, context passing, async |
| `meta/` | Meta-builder | Artifact generation, interactive building |

---

## 2. Running an Evaluation

### Automated (recommended)

Use `python scripts/eval_examples.py` to run all examples in parallel:

```bash
python scripts/eval_examples.py [options]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--model` | `$LLM_MODEL` (none: exit 1) | LLM model identifier |
| `--workers` | 4 | Parallel workers, one example subprocess each. More workers only help when the model server runs requests in parallel. On a server with one slot (for example `OLLAMA_NUM_PARALLEL=1`) they queue behind each other, and the per-example timeout counts the wait, so examples time out that finish alone: use `--workers 1`, or raise the server's parallelism |
| `--timeout` | 120 | Default timeout per example (seconds) |
| `--category` | all | Filter by category (basic, agents, etc.) |
| `--filter` | all | Substring match on example name |
| `--output-dir` | auto-generated | Exact output directory; must be new or empty |
| `--examples-dir` | `examples` | Examples tree to scan |
| `--python` | the running interpreter | Interpreter for the example scripts |
| `--config` | none | JSON file of settings (flags override it) |
| `--fail-under` | none | Exit 2 when the health score is below this percentage |
| `--list` | -- | List examples and exit (dry run) |

The runner auto-discovers examples, classifies them as interactive or automated, pipes pre-configured stdin for interactive ones, applies per-category and per-example timeout overrides, and runs them in parallel on a thread pool, one subprocess per example.

**Timeout overrides** (built-in tables in `scripts/eval_examples.py`):
- basic/intermediate: 120s (default)
- agents/workflows/advanced: 180s
- reasoning: 300s
- Known slow examples (e_commerce, reflexion, orchestrator, etc.): 240-360s. The 23 examples whose agents run on the default agent `timeout_seconds` (300 s) are at 360 s (budget + 60 s), so the agent's own timeout (an `Error: Agent timed out after 300.0 seconds` line) always comes before a harness kill; `tests/test_fsm_llm_eval/test_timeout_table.py` scans `examples/` and fails when a harness timeout ties or is below an example's own agent budget.
- The timeout clock also runs while a request waits for a busy server, so too many workers for the server's slots show up as timeouts (score 1), not as slowness: see `--workers` above.

Stdin scripts (`EXAMPLE_INPUTS` in the same file) are checked against the examples by `tests/test_fsm_llm_eval/test_example_inputs.py`: an example that never reads stdin has none, the `meta/build_*` scripts end without `quit` (the builder reads to EOF and would take `quit` as a message), and `agents/react_hitl_combined` is sent a task that names the gated `publish_report` tool so its `y` answers a real approval prompt (a model that skips the gated tool still turns the `y` into a second task).

A per-example value wins over the category value, which wins over `--timeout`, so `--timeout` cannot shorten a tabled example. To change a tabled value, pass a config file, for example `{"example_timeouts": {"agents/debate": 400}, "category_timeouts": {"agents": 240}}`; table entries in the file are merged over the built-in ones. Settings precedence is built-in defaults < `--config FILE` < flags; unknown keys are an error.

**Exit codes**: `0` the run finished (also with a low score), `1` usage error, bad config (including a file that is not UTF-8 or not JSON), unwritable output, a missing examples directory, or no example matched, `2` only when `--fail-under PCT` is given and the health score is below it (compared exactly: 116/200 meets 58), `130` interrupted. Ctrl-C cancels the examples not yet started and still writes `scorecard.md` and `results.json` for the finished ones, marked interrupted (`"interrupted": true`). SIGTERM (what `timeout(1)` and service managers send) is read the same way as Ctrl-C, for `examples` and `run`: the partial report is written and the exit code is 130. For `examples` the running example subprocesses are terminated too (step 12.34), so the process exits right after the report; before that it stayed alive until they finished. Before that change a `timeout`-killed run left a directory holding `logs/` only; `examples` now also creates `logs/` before the first example starts, so an interrupt before any example finished leaves `logs/`, `scorecard.md` and `results.json`. The handler lives for the run only, and is not installed off the main thread or over an ignored SIGTERM.

### Prerequisites

```bash
# Ensure the model is available
ollama list  # for Ollama models
# or set OPENAI_API_KEY for cloud models
```

**Which model runs.** The model is `--model`, then the process environment `LLM_MODEL`, then the file named by `--env-file`; with none of them set the command exits 1 with the `ModelNotConfiguredError` message, because the library has no built-in model (a machine that wants one keeps `LLM_MODEL` in its own `.env`, and `make eval-examples` passes `--env-file .env`). Importing `fsm_llm` loads no `.env` file (`fsm_llm.llm` sets `LITELLM_MODE=PRODUCTION` around its `import litellm`), so only the process environment or `--env-file` fills `LLM_MODEL`. The scorecard and `results.json` name the model that really ran, so read them.

### Manual (single example)

For debugging or manual scoring of individual examples:

**Interactive examples** (have `input()` calls):
```bash
echo -e "input line 1\ninput line 2\n..." | LLM_MODEL=$LLM_MODEL .venv/bin/python examples/<category>/<name>/run.py 2>&1
```

**Automated examples** (run to completion):
```bash
LLM_MODEL=$LLM_MODEL .venv/bin/python examples/<category>/<name>/run.py 2>&1
```

### What to Observe

For each example, evaluate these dimensions:

1. **Startup** -- Does it initialize without errors?
2. **Core Function** -- Does it perform its primary purpose?
3. **Transitions** -- Do FSM state transitions fire correctly?
4. **Extraction** -- Are context fields extracted from user input?
5. **Tool Use** -- (agents only) Are tools called and do they execute?
6. **Completion** -- Does it finish without crashing or infinite loops?
7. **Output Quality** -- Is the LLM output coherent and on-topic?

### Conversation evaluations (`fsm-llm-eval run`)

The example scores above come from a heuristic over stdout. To test a specific FSM's behaviour, write a dataset of scripted conversations with expected outcomes and run it several times:

```bash
fsm-llm-eval run DATASET [--model M] [--trials N] [--temperature T] [--max-tokens N] [--workers N] [--output-dir D] [--config FILE] [--fail-under PCT] [--list]
```

A dataset is a JSON list of cases, a JSON object `{"config": {...}, "cases": [...]}`, or a `.jsonl` file with one case per line. Each case has an `id`, an `fsm` (path relative to the dataset file, or an inline definition), optional `initial_context`, the user `turns`, and `expect` with at least one of `final_state`, `visited_states`, `context` (exact values), `context_keys` (present and not null), `responses_contain` (case-insensitive substrings) and `ended`. A trial passes when every declared check holds and every turn was sent (an FSM that ends before the last turn fails unless the case declares `ended`); a trial that raises (model down, bad FSM) is a failed trial with the error recorded. The sample `evaluation/datasets/simple_greeting_cases.json` has three plumbing cases over `examples/basic/simple_greeting` (unconditional transitions: any model passes) and `name_is_extracted` over `evaluation/datasets/name_capture_fsm.json`, which passes only when the model extracts the user's name. A useful case makes its pass depend on the model.

Each case runs `trials` times (default 3), in-process through `fsm_llm.API`, one fresh `API` per trial. Settings precedence: defaults < the dataset's `config` < `--config FILE` < flags, so a dataset that sets `model` beats `$LLM_MODEL`. LLM settings: `temperature`, `max_tokens`, and `llm_kwargs` (extra `fsm_llm.API` arguments such as `api_base`; recorded by key only). From Python, `fsm_llm.eval.run_dataset(path, trials=5, checks=[...])` does the same in one call; a check is a function of the finished trial returning failure messages. The run directory (same naming as example runs) holds `rows.jsonl` (one row per trial, written as each finishes), `results.json` (per-case and overall `k`, `n`, `rate` and Wilson 95% `wilson_ci`, plus the config used) and `summary.md`. Report a pass rate with its interval: with 3 trials, 3/3 still has a Wilson lower bound of about 44%. `--fail-under PCT` compares the overall pass rate exactly (57/100 meets 57). Exit codes and Ctrl-C behaviour are the same as for `examples`.

---

## 3. Scoring Rubric

Each example receives a single score from 0-4:

| Score | Label | Criteria |
|-------|-------|----------|
| **4** | **PASS** | Fully functional. All transitions fire, tools work, output is correct and coherent. No errors. |
| **3** | **MOSTLY** | Works with minor issues. Core function succeeds but has cosmetic problems (wrong counter, extra loop iteration, slightly off output). |
| **2** | **PARTIAL** | Partially functional. Some features work but key behaviors fail (transitions don't fire, tools not used, gets stuck). Requires workarounds. |
| **1** | **BROKEN** | Starts but fails at core function. Crashes mid-run, hits iteration limits, produces wrong results, infinite loops. |
| **0** | **CRASH** | Cannot start. Import errors, validation failures, crashes before any useful output. |

**Rules the automatic scorer applies on top of the table** (since 2026-11-06, plan `0068b055`): a run that exits 0 but prints a line starting with `Error:` (or `Error during ...`; indentation allowed, stdout only) or a line starting with `Success: False` is capped at 2 (failure codes `F-CODE` and `F-MODEL`), and an extraction rate of at most 50% (`Extraction rate: 1/2 (50%)`) is a partial failure (exactly 50% used to pass). `Error:` quoted mid-line in prose, `Error Rate:` metric lines, `ValueError: ...` and stderr are not read. **Scores before this change (Runs 001 to 010) were given by the older rule, so they are not comparable with scores after it**: an example that said it failed but exited cleanly could score 4. The heuristic still overstates.

### Distinguishing Scores

- **4 vs 3**: Does everything work, or is there a minor glitch that doesn't affect the main outcome?
- **3 vs 2**: Does the example achieve its purpose (even if imperfectly), or does it fail at its primary goal?
- **2 vs 1**: Do some components work independently, or does the whole thing fall apart?
- **1 vs 0**: Does it at least start and produce some output, or does it crash immediately?

---

## 4. Failure Classification

When an example scores below 4, classify the failure:

| Code | Category | Description |
|------|----------|-------------|
| `F-CODE` | Code Bug | Framework bug, not model-related. Fails with any model. |
| `F-MODEL` | Model Limitation | Small model can't handle the task (bad classification, no tool use). |
| `F-TRANS` | Transition Failure | FSM transitions don't fire despite correct context. |
| `F-EXTRACT` | Extraction Failure | Pass 1 doesn't extract expected fields. |
| `F-TOOL` | Tool Failure | Tool execution errors (calling convention, params). |
| `F-LOOP` | Loop/Budget | Agent exceeds iteration limit or gets stuck in a loop. |
| `F-PARSE` | Parse Failure | Can't parse LLM output (scores, JSON, structured data). |
| `F-SCHEMA` | Schema Error | Pydantic validation, FSM definition errors. |

An example can have multiple failure codes. Record all that apply.

---

## 5. Scorecard Format

After running all examples, record results in this format:

```
# Evaluation Scorecard
# Date: YYYY-MM-DD
# Model: <model identifier>
# Evaluator: <name>
# Example count: <N>

## Scores

| # | Example | Score | Failures | Notes |
|---|---------|-------|----------|-------|
| 1 | basic/simple_greeting | 4 | | Clean pass |
| 2 | basic/form_filling | 2 | F-TRANS, F-EXTRACT | Never reaches confirmation state |
| ... | ... | ... | ... | ... |

## Summary

- Total examples: N
- Score distribution: X at 4, Y at 3, Z at 2, W at 1, V at 0
- Overall score: <sum> / <max possible> = <percentage>%
- Category breakdown:
  - basic: X/Y (Z%)
  - intermediate: ...
  - advanced: ...
  - classification: ...
  - agents: ...
  - reasoning: ...
  - workflows: ...
  - meta: ...
- Top failure codes: F-TOOL (N), F-TRANS (N), F-MODEL (N), ...
```

---

## 6. Aggregate Metrics

### Overall Health Score

```
Health = (sum of all scores) / (4 * number of examples) * 100
```

A perfect run scores 100%. This is the primary metric for tracking progress.

### Category Health

Same formula applied per-category. Identifies which subsystem needs the most work.

### Failure Distribution

Count how many examples have each failure code. This drives prioritization:
- High `F-CODE` count = framework bugs to fix (highest priority)
- High `F-MODEL` count = model compatibility issues (tune prompts or set minimum model size)
- High `F-TOOL` count = tool system bugs (single root cause, high leverage fix)

### Regression Detection

Compare current run's per-example scores against the previous run. Flag:
- **Regressions**: Score decreased (something broke)
- **Improvements**: Score increased (a fix worked)
- **New examples**: First-time evaluation (no comparison)

**Comparability break (2026-09-29 restructure).** Since the extensions moved under
`fsm_llm`, one library-wide `logger.disable("fsm_llm")` silences agents, reasoning,
workflows, monitor and harness logs, and no example enables logging. Before, their
warnings and tracebacks reached stderr, which `scripts/eval_examples.py` scans for failure signals and
which the per-example logs keep. Runs from before and after that change are not
comparable, for agent examples especially: re-baseline before flagging a regression or
improvement, and expect thinner per-example logs.

---

## 7. Model Compatibility Matrix

Track results across models to understand minimum viable model size:

```
| Example | qwen3.5:4b | qwen3.5:9b | gpt-4o-mini | Notes |
|---------|------------|------------|-------------|-------|
| basic/simple_greeting | 4 | 4 | 4 | Works on all |
| classification/intent_routing | 1 | 3 | 4 | Needs 9B+ for classification |
| ... | ... | ... | ... | ... |
```

---

## 8. Storing Results

All evaluation results live in the `evaluation/` directory. `scripts/eval_examples.py` and `fsm-llm-eval run` generate output automatically.

### Output Structure

Each run creates a timestamped directory (the names below are an illustration of the layout, not directories that exist in the repository):

```
evaluation/
├── 2026-03-29_14-38_0aec60a_qwen3.5-4b/      # Auto-generated by the scorer
│   ├── scorecard.md                            # Human-readable results
│   ├── results.json                            # Machine-readable results
│   └── logs/                                   # Per-example logs
│       ├── basic/
│       │   ├── basic_simple_greeting.log
│       │   └── basic_form_filling.log
│       ├── agents/
│       │   ├── agents_debate.log
│       │   └── ...
│       └── ...
├── 2026-03-28:10-15_36aed00_qwen3.5-4b.md     # Legacy manual runs
└── ...
```

### What Gets Generated

`python scripts/eval_examples.py` produces three outputs per run:

1. **`scorecard.md`** -- date, git commit, model, scores table (per-example with score/duration/failures), summary (health score, distribution, category breakdown, top failure codes), timing stats. "Total wall time" is the real elapsed time of the run; "Total example time" is the sum of the example durations (sequential equivalent). Scorecards written by `scripts/eval.py` before the `fsm_llm.eval` move labelled that sum "Total wall time", so compare old and new runs on "Total example time"
2. **`results.json`** -- same data in machine-readable format for scripting, diffing, and trend analysis. The keys of the old format are unchanged; newer runs add `wall_time_s`, `workers`, `default_timeout` and `evaluator`
3. **`logs/<category>/<name>.log`** -- full stdout+stderr capture per example, with metadata header (exit code, duration, timeout status). The example child runs with `PYTHONUNBUFFERED=1`, so the log of an example killed by its timeout holds the output it printed before the kill (earlier runs left such a log empty, which made a slow model look like a loop)

### Custom Output Directory

```bash
# Override the auto-generated path (must be new or empty)
python scripts/eval_examples.py --output-dir evaluation/my_run
```

A run never overwrites another: when the auto-generated name already exists (two runs in the same minute on the same commit and model), `_2`, `_3`, ... is appended. Before the `fsm_llm.eval` move, such a rerun overwrote the first run's files.

### Comparing Runs

```bash
# Compare JSON results between runs
diff <(jq '.results[] | {name, score}' evaluation/run_a/results.json) \
     <(jq '.results[] | {name, score}' evaluation/run_b/results.json)

# Filter by model
ls evaluation/*bonsai*

# Check a specific example's log
cat evaluation/<run-dir>/logs/agents/agents_debate.log
```

---

## 9. Evaluation Log Index

The newest run. Earlier entries are in the git history of this file. Clones of other examples were removed after this run, so its totals are not comparable with a run over the current set.

---

### Run 015 -- 2026-12-16 (release 0.16.0, the One Graph remainder)

- **Model**: `ollama_chat/frob/ternary-bonsai-2.5` | **Commit**: `0775eef5` | **Workers**: 1 | **Timeout**: 120 s default | **Wall time**: 7428.6 s
- **Health Score**: 389/420 = 92.6% as run, on 105 examples. On the 103 examples shared with the baseline run of the same day and settings (`3a62d53d`, the commit before this work, 384/412 = 93.2%): 381/412 = 92.5% as run.
- **Changed examples**: one, `advanced/budget_review` 4 -> 1. It was the first example of the run and its first model call timed out at 120 s while Ollama loaded the model; run again alone on the warm server it scores 4. With that score the 103 shared examples total 384/412 = 93.2%, equal to the baseline.
- **New examples**: `agents/team_blackboard` 4, `agents/team_contract_net` 4.
- The commits after `0775eef5` keep the tool identity digest independent of the package version and touch comments and the gate script.

_New evaluation runs should be appended above this line._
