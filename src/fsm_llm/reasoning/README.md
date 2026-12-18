# fsm_llm.reasoning

Structured problem solving with a language model. This is the subpackage at `src/fsm_llm/reasoning/` of the `llm-fsm` Python package: you give it a problem as text, it picks one of nine ways of reasoning, works through it step by step and returns an answer.

## What it is for

A single prompt to a model often skips steps or answers without checking itself. This subpackage splits the work into a finite state machine (FSM): a set of named steps with rules for moving between them. The framework it sits on (`fsm_llm`) runs the steps and calls the model in each one. Decisions that should not be left to the model, such as which strategy runs, whether an answer passes validation and the result of a sum, are made by Python code. You can use it from Python, from the command line, or by name as the executable `reasoning.solve`.

## How it works

```text
                problem (str) + optional context (dict)
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │ analyse the problem     │
                     │ type and components     │
                     └─────────────────────────┘
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │ classify                │
                     │ model recommends a type │
                     └─────────────────────────┘
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │ select                  │
                     │ Python picks the        │
                     │ strategy to run         │
                     └─────────────────────────┘
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │ run that strategy       │◄─────┐
                     │ as a child FSM          │      │
                     └─────────────────────────┘      │
                                  │                   │
                                  ▼                   │
                     ┌─────────────────────────┐      │  rejected:
                     │ synthesise and validate │──────┘  run again
                     │ Python gives a verdict  │         (max 2 re-runs)
                     └─────────────────────────┘
                                  │  valid, or third attempt rejected
                                  ▼
                     RunResult (status, answer)
```

The whole flow is one FSM file, `strategies/orchestrator.json`. `solving.py` loads it, fits it to the strategies that are available, runs it on the core engine and reads the answer out. The orchestrator has no handler and no Python loop: fixed steps are written in the JSON and the engine steps through them without any user message. A strategy gets at most 3 attempts: the first run and 2 re-runs. If the classify, select or validate step ends `failed` or `aborted`, the solve stops with no answer and returns that step's own status and reason (for example `aborted/budget_spent`). A strategy run that fails still goes on to synthesis and validation.

The classifier is a second, short FSM (`strategies/classifier.json`) that the orchestrator runs as a child. Its last step asks the model to pick one of the available strategies from a closed list. The choice that actually runs is made afterwards by the Python tool `reasoning_select`, which also honours a caller's preferred type.

## The nine strategies

Each is one JSON file in `strategies/`, run as a child FSM. The number is the count of states in the file.

| Name | States | What it does |
| --- | --- | --- |
| `simple_calculator` | 3 | The model writes one arithmetic expression, Python computes it. |
| `analytical` | 4 | Split into parts, analyse them, integrate. Also the fallback. |
| `deductive` | 3 | From premises to a conclusion. |
| `inductive` | 4 | From observations to a general hypothesis. |
| `abductive` | 4 | From observations to the best explanation. |
| `analogical` | 5 | Map a known case onto the problem. |
| `creative` | 4 | Generate and combine ideas, rate their novelty. |
| `critical` | 5 | Examine claims, evidence and logic, then judge. |
| `hybrid` | 7 | Analytical, logical and creative passes, with a critical check that can loop back twice. |

The files are canonical JSON, one `fsm-llm/executable` document each (schema version 2.0): the FSM is under `body.fsm`, and a strategy also declares its aliases (other spellings of its name), which result keys it hands back and which key holds its answer. The orchestrator has 11 states and the classifier 4.

## Files

- `solving.py` - `solve` and `asolve`, the one run of the orchestrator.
- `selection.py` - the single rule for which strategies a solve may choose.
- `primitives.py` - the three private tools the FSMs call: select a strategy, validate a solution, calculate.
- `calculator.py` - a bounded arithmetic evaluator that never calls `eval`.
- `executables.py` - the nine strategies and `reasoning.solve` as executables for an `ExecutableRegistry`.
- `strategy_files.py` - reads the JSON files and holds their names and order.
- `constants.py` - strategy names, context keys, tool names, retry and step limits.
- `utilities.py` - maps a spelling such as a name or alias to a strategy name, lists the strategies.
- `exceptions.py` - `ReasoningError`, `ReasoningExecutionError`, `ReasoningRegistryError`.
- `__main__.py` - the command line, `python -m fsm_llm.reasoning`.
- `__init__.py` - public exports; registers the executables as the `reasoning` source.
- `__version__.py` - re-exports the version of `fsm_llm`.
- `strategies/` - eleven JSON files, data only: the orchestrator, the classifier that recommends a type, and one file per strategy. The prompts and steps live here.

## How to use it

From Python (needs a model, from `model=` or the environment variable `LLM_MODEL`):

```python
from fsm_llm.reasoning import solve

result = solve(
    "If all birds have wings and a robin is a bird, what follows?",
    model="ollama_chat/qwen3.5:4b",
)
if result.answer is not None:
    print(result.answer)
    print(result.detail["summary"])
else:
    print(result.status.value, result.detail["message"])
```

Inside an event loop, use `await asolve(...)` with the same arguments.

List the strategies (no model needed):

```python
from fsm_llm.reasoning import get_available_reasoning_types

for name, description in get_available_reasoning_types().items():
    print(name, "-", description)
```

Read one strategy file without a model:

```python
from fsm_llm.reasoning.strategy_files import load_fsm

print(list(load_fsm("deductive")["states"]))
# ['identify_premises', 'apply_logic', 'derive_conclusion']
```

From the command line, in the repository root:

```bash
.venv/bin/python -m fsm_llm.reasoning --list-types
.venv/bin/python -m fsm_llm.reasoning "What is 15% of 240?" --model ollama_chat/qwen3.5:4b
.venv/bin/python -m fsm_llm.reasoning "Why did sales drop in March?" \
    --type abductive --output detailed --save result.json --model ollama_chat/qwen3.5:4b
```

Check one strategy file:

```bash
.venv/bin/fsm-llm-validate --fsm src/fsm_llm/reasoning/strategies/deductive.json
```

## Things to know

- There is no built-in default model. Pass `model=` or `--model`, set `LLM_MODEL`, give `--env-file PATH`, or inject your own `llm_interface`.
- Some outcomes are returned, as a `RunResult` with a status that is not `ok` and no answer: a spent step or time budget, a cancel, a provider error, a run that stands still, and a failed or aborted `classify`, `select` or `validate` step. `detail["message"]` says why.
- Any other error while the run is going raises `ReasoningExecutionError`, with the partial context in its `details`.
- Problems with the call itself raise their own error before any model call: `ValueError` (a `problem` that is not a string, a bad or widened limit, an injected interface without `complete`), `TypeError` (a `registry` or `context` of the wrong type), `ReasoningRegistryError` (a registry without an eligible `analytical` or with fewer than two eligible strategies) and `ModelNotConfiguredError` (no model set).
- `ok` means the run finished. It does not mean the answer is correct: after 3 failed validations the solve still ends and returns what it has.
- The default step budget of a solve is 180 steps. `max_steps` and `max_seconds` can set limits.
- The calculator accepts only numbers, `+ - * / // % **` and parentheses. `^` is refused. A model can still translate the question into the wrong expression.
- You can add your own strategies as `*.json` documents, through `solve(registry=...)` or `--executables DIR`. The registry must still contain `analytical` and at least one other eligible strategy.
- A new built-in strategy is not picked up by dropping a file in `strategies/`: its name must be added to the lists in `strategy_files.py`.
- Strategy and orchestrator files must stay canonical text (`json.dumps(..., indent=2, ensure_ascii=True)`, one final newline, LF). A test fails on other formatting.
- The prompts tell the model never to ask the user a question. A solve runs with no user messages.
- Tests are in `tests/test_fsm_llm_reasoning/` and do not call a real model: `.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/`.
