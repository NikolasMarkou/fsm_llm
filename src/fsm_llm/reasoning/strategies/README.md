# reasoning/strategies

Eleven JSON files that define how `fsm_llm.reasoning` solves a problem with an LLM. The folder lives at `src/fsm_llm/reasoning/strategies/` and holds data only, no Python.

## What it is for

A finite state machine (FSM) is a set of named steps with rules for moving between them. Each file here describes one FSM. Nine files are reasoning strategies (ways of thinking through a problem), one is a classifier that picks a strategy, and one is an orchestrator that runs the whole solve. Keeping them as JSON means a prompt or a step can change without touching engine code. The files are shipped as package data and read by `src/fsm_llm/reasoning/strategy_files.py`.

## How it works

```text
                       problem (text)
                             │
                             ▼
                  ┌─────────────────────┐
                  │ orchestrator.json   │
                  │ analyse the problem │
                  └─────────────────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ classifier.json     │
                  │ recommend one of 9  │
                  └─────────────────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │ one strategy file   │◄─────┐
                  │ runs as a sub-FSM   │      │
                  └─────────────────────┘      │
                             │                 │
                             ▼                 │
                  ┌─────────────────────┐      │
                  │ orchestrator.json   │      │  solution invalid
                  │ synthesise, check   │──────┘  and retries left
                  └─────────────────────┘
                             │  valid, or all 3 attempts failed
                             ▼
                       final_solution
```

The orchestrator calls the classifier as a sub-FSM, turns its recommendation into a target id such as `reasoning.deductive`, and calls that strategy. After the strategy finishes, the orchestrator writes a proposed solution and has a validation tool judge it. A rejected solution runs the strategy again, at most 2 times (3 attempts in total). After the third rejection the orchestrator goes on to the final answer. If the classifier, the strategy choice or the validation tool does not run, the orchestrator ends in `solve_failed` with status `failed`. If the strategy itself fails, the orchestrator still goes on to synthesise and validate.

## Files

- `orchestrator.json` - id `reasoning.solve`. 11 states: analysis, strategy selection, classification, choice, strategy call, synthesis, validation, final answer, and `solve_failed`.
- `classifier.json` - id `reasoning.classifier`. 4 states; the last one picks a strategy from 9 closed choices (confidence threshold 0.6, fallback `analytical`).
- `simple_calculator.json` - arithmetic. The model writes one expression and the tool `reasoning_calculate` computes it in Python. 3 states.
- `analytical.json` - split into components, analyse them, find patterns, integrate. 4 states. Also the fallback strategy.
- `deductive.json` - premises, logical steps, conclusion. 3 states.
- `inductive.json` - observations, commonalities, hypothesis, test. 4 states.
- `abductive.json` - observations, hypotheses, evaluation, best explanation. 4 states.
- `analogical.json` - define the problem, find analogs, map, transfer, evaluate the fit. 5 states.
- `creative.json` - perspectives, ideas, combinations, novelty evaluation. 4 states.
- `critical.json` - claims, evidence, logic, alternatives, judgment. 5 states.
- `hybrid.json` - analytical, logical and creative passes, a critical check that can loop back twice, then integration. 7 states.

## How to use it

Run a full solve (needs a model):

```bash
.venv/bin/python -m fsm_llm.reasoning "If all birds have wings and a robin is a bird, what follows?" \
    --type deductive --model ollama_chat/qwen3.5:4b
```

Read a definition from Python (no model needed):

```python
from fsm_llm.reasoning.strategy_files import load_fsm, strategy_facts

fsm = load_fsm("deductive")
print(list(fsm["states"]))
# ['identify_premises', 'apply_logic', 'derive_conclusion']
print(strategy_facts("deductive")["solution_key"])
# deductive_conclusion
```

Validate a file:

```bash
.venv/bin/fsm-llm-validate --fsm src/fsm_llm/reasoning/strategies/deductive.json
```

## Things to know

- Every file is an `fsm-llm/executable` document, `schema_version` 2.0. The FSM itself is under `body.fsm`. Strategy files also have `body.strategy` (aliases, result map, solution key).
- Files are canonical text: `json.dumps(..., indent=2, ensure_ascii=True)` plus one newline, LF endings. A test fails on any other formatting.
- Each `body.fsm` is compared against a fixture in `tests/fixtures/executables/reasoning/` and pinned by hash, so an edit needs those updated too.
- Part of `classifier.json` is generated. Do not edit its `recommend_strategy` state by hand; run `.venv/bin/python -m tests.test_fsm_llm_reasoning.classifier_file --write`.
- A new file is not picked up automatically. Its name must be added to the lists in `strategy_files.py`.
- The validator reports warnings on most of these files (required keys with no transition condition on them; in the orchestrator also several call states sharing the result key `call_result`). They still load as valid.
- Prompts tell the model never to ask the user a question. A solve runs with no user messages.
