# reasoning

Path: `src/fsm_llm/reasoning`
Purpose: Structured reasoning as a library written in the graph language (`docs/idea.md`, section 6): an orchestrator graph classifies a problem, applies one strategy graph through a `call` state, validates the answer with bounded retries and returns a core `RunResult`.

## Scope

- In: `solve` and `asolve`, the eligibility rule for strategies, the private tools the graphs apply, the bounded arithmetic evaluator, the executables `reasoning.<name>` and `reasoning.solve`, the CLI `python -m fsm_llm.reasoning` (no console script) and the JSON documents under `strategies/`.
- Not here: the evaluator. `API`, the `call` kind, frames, `ExecutableRegistry`, `RunContext` and `RunResult` belong to the engine and core. This package holds no state loop, no stack and no handler.
- Not here: the `reasoning_react` agent pattern. It lives in `fsm_llm.agents` and reaches `reasoning.solve` by name through a registry.
- A subpackage: `import fsm_llm` does not load it. It imports the engine and the layers below it, never its siblings `agents`, `synthesis` and `workflows`, and never `meta` (`.importlinter`, the layers contract).

## Layout

| Path | Holds |
| --- | --- |
| `strategies/` | Package data: `orchestrator.json` (id `reasoning.solve`), `classifier.json` (`reasoning.classifier`) and one `<name>.json` per strategy (`reasoning.<name>`). Each is an `fsm-llm/executable` 2.0 envelope with the FSM under `body.fsm`; a strategy adds `body.strategy` = `{aliases, results, solution_key}` |
| `strategy_files.py` | The one reader of those files: `FSM_NAMES`, `STRATEGY_ORDER`, `load_document`, `load_fsm`, `strategy_facts`, `solution_keys`, `strategy_id`. Imports nothing else of the package. JSON takes no comment, so the rule comments of the files sit above `load_fsm` |
| `solving.py` | `asolve`, `solve`, `solve_graph` (fits the orchestrator and the classifier to a registry), `failed_record`, `final_solution`, `reasoning_summary` |
| `selection.py` | `strategy_choices` (the one eligibility rule), `StrategyChoice`, `eligible_choices`, `classification_intents`, `find_choice`, `builtin_choices`, `choices_for`, `PROBLEM_KEYS` |
| `primitives.py` | `private_primitives` (the tools `reasoning_calculate`, `reasoning_select`, `reasoning_validate`), `strategy_for`, `validate_solution`, `execute_calculation`, `is_solution` |
| `calculator.py` | `evaluate_expression`, `calculate`. Standard library only; imports nothing of `fsm_llm` |
| `executables.py` | `builtin_executables` (each strategy as a `GraphExecutable`, then `reasoning.solve`), `strategy_builtins`, `strategy_registry` |
| `constants.py` | `ReasoningType`, `OrchestratorStates`, `ContextKeys`, `Defaults`, `ORCHESTRATOR_HANDLER_ONLY_KEYS`, `SOLVE_DRIVER_KEYS`, the tool and executable ids, `solve_step_budget` |
| `utilities.py` | `lookup_reasoning_type`, `map_reasoning_type`, `get_available_reasoning_types`, built from `selection.choices_for` on each call |
| `exceptions.py` | `ReasoningError`, `ReasoningExecutionError`, `ReasoningRegistryError` |
| `__main__.py` | The CLI, `main() -> int` |
| `__init__.py` | The static `__all__` and the registration of the `reasoning` executable source |

## Rules

The run:

- A strategy is a JSON document, never Python. `strategy_files` reads it with `importlib.resources`, checks the name against `FSM_NAMES` before it reaches a path and hands out deep copies only.
- A strategy runs only as the frame a `call` state pushes. `execute_reasoning` of the orchestrator chooses by `classified_problem_type` from a closed `targets` list with the fallback `reasoning.analytical`; `classify` calls `reasoning.classifier`; `select` and `validate` apply private tools. Never push or pop a frame, loop over states or register a handler in Python here.
- A solve runs on the message-free step loop: `astart_conversation`, then one `arun_until_terminal` with `before_step=context.step_hook()`. Never send a message (no `converse`). The prompts tell the model not to ask the user; a run that stands still ends `aborted/needs_user_input`.
- One `API` per solve, closed in a `finally`. Do not cache it or add a solver object: a solve keeps nothing between calls. Read the partial context before `api.close()`.
- When the loop stopped without ending, call `context.raise_if_stopped()` before the suspension is mapped: a cancel or a spent shared ledger wins over `needs_user_input`.
- The model comes from `llm.resolve_model` only. An injected interface needs no model and must implement `complete`. A `RunContext` gives the interface, event log, cancel token, ledger, limits and tools, never `callables` or a grant. `max_steps` and `max_seconds` narrow the limits of the context and never widen them.
- The default step budget is `constants.solve_step_budget` over the `max_steps` of the `classify` and `execute_reasoning` calls of the orchestrator file. Change the file, not a number in Python.

Selection:

- `selection.strategy_choices` is the one eligibility rule: kind and capability `strategy`, the latest version of its id, a strategy declaration, not `deprecated`, contract inputs within `PROBLEM_KEYS`, a unique ASCII identifier name. Never filter a second time and never list a `procedure` executable.
- The `choose.targets` list and the intents of the classifier come from the same list in `solve_graph`. Never build one of them separately: a model could be shown a strategy the call refuses.
- No model reply picks the strategy or opens the validation gate. `ORCHESTRATOR_HANDLER_ONLY_KEYS` are the `handler_only_keys` of the orchestrator: `classified_problem_type` is set only from the `select` record and the verdict only from `validation_record`. Do not remove a key from the list.
- `SOLVE_DRIVER_KEYS` are dropped from a caller's `initial_context`: a forged call record would answer a call of the graph before it runs.
- The strategy is the recommendation of the classifier (unknown or missing: `analytical` with a WARNING); a `preferred_reasoning_type` that names an eligible strategy overrides it.

The graph files:

- `execute_reasoning` clears the last attempt (`proposed_solution`, `key_insights`, `validation_result`, the calculator keys) on every entry. Do not move the clear to a later state: a retry would be judged on the old answer.
- A failed or aborted `classify`, `select` or `validate` goes to `solve_failed`; a failed strategy call goes on to `synthesize_solution`. Do not route a failed `validate` to `validate_refine`.
- Retries are counted by `reasoning_validate` against `Defaults.MAX_RETRIES`, never by the model. Prompt text that names a limit sets nothing.
- `hybrid` has the only loop. Its back edge is bounded by `visits.critical_evaluation` and `identify_components` clears its keys on every entry. Do not ask the model to count.
- Every state of a chat strategy keeps `context_scope.read_keys`. Do not strip or widen it: an unscoped prompt exceeds the prompt size cap.
- File text is canonical: `json.dumps(json.loads(text), indent=2, ensure_ascii=True) + "\n"`. The `recommend_strategy` state of `classifier.json` is generated from `selection.py`; never edit it by hand.
- A state name in `OrchestratorStates` must equal its key in `orchestrator.json`.
- A new built-in strategy needs the file, its name in `FSM_NAMES` and `STRATEGY_ORDER`, a `ReasoningType` member and its id in `execute_reasoning.call.choose.targets`; then regenerate the classifier file and the fixtures (Testing).

The calculator:

- The expression is untrusted model text. `evaluate_expression` never calls `eval` or `compile` and is total: every refusal is a `ValueError` with a fixed message. Do not widen the operators or rewrite `^` to `**`.
- The model writes only the expression. `record_calculation` writes the result keys from the handler-only `call_result` with `set`, never through `returns`; a call that did not run reads as a refusal. A refused calculation is no solution, and `final_answer` writes the fixed refusal over the text of the model.
- The edge from `extract_elements` to `perform_calculation` is unconditional. Do not gate it on the expression: a missing expression must end as a refusal, not as a run that stands still.

Executables and the entry point:

- `pyproject.toml` declares `reasoning = "fsm_llm.reasoning:_builtin_executables"` in the entry-point group `fsm_llm.executable_sources`, and importing the package registers the same factory in `EXECUTABLE_SOURCES`. The factory imports `executables.py` on its first call, so importing the package loads no executable module. After a change of the entry points run `.venv/bin/pip install -e . --no-deps`.
- `fsm_llm.agents` never imports this package (contract `agents-import-no-reasoning`): it runs `reasoning.solve` by name through that source.
- `reasoning.solve` as an executable runs through `asolve`. It is never resumable and refuses a seed, setup, finish, handle, `on_start` and `seconds_exempt_states` with `TypeError`. Its result drops `final_context`, `all_responses`, `partial_context` and `message` from `detail`.
- The private tools are offered to no caller and named by no model. A host that pushes a built-in calculator graph from its own `call` state passes `API(tools=private_primitives())`.

The CLI:

- Product output is `print`, never the logger. Library logging is enabled only by `--verbose`.

## Failure modes

- `ReasoningError(FSMError)` is the root of the package.
- `ReasoningExecutionError(message, reasoning_type=None, **kwargs)`: raised by `solving._arun` for any failure of the run whose cause chain holds no stop error (`code_backed.STOP_ERRORS`), with `details={"conversation_id", "partial_context"}` and chained from the cause.
- `ReasoningRegistryError` (also a `ValueError`): raised by `selection.eligible_choices` before any model call, for a registry with no eligible `analytical` or fewer than two eligible strategies.
- Also before any model call: `ValueError` (a `problem` that is no `str`, a bad or widened limit, an interface without `complete`), `TypeError` (a `registry` or `context` of the wrong type), `ModelNotConfiguredError`.
- Returned, not raised: a `RunResult` with no answer, `detail["message"]` and `detail["partial_context"]`. A set cancel token is `aborted/cancelled`; a spent step, time or shared budget is `aborted/budget_spent`; a run the loop stopped without ending is `aborted/<suspension reason>` with `detail["suspended"]`; an `LLMResponseError` in the cause chain is `failed/<its reason>` with the exception type name only; a run that ended in `solve_failed` carries the status and reason of the failed call record.
- `KeyboardInterrupt` and `SystemExit` are not caught by the solve body; the `API` is still closed.
- A missing or unparsable strategy file raises its own error (a packaging bug, not an input). A file that is no valid executable raises `ExecutableError` from `executables._envelope`.
- `load_document` and `load_fsm` raise `KeyError` for a name outside `FSM_NAMES`, `strategy_facts` for one outside `STRATEGY_ORDER`.
- CLI exit codes: 0 ok, 1 failure (one `error:` line on stderr, a traceback only with `--verbose`; a result with no answer is a failure), 2 usage error (an unknown `--type` included), 130 Ctrl-C.

## Testing

- `.venv/bin/python -m pytest tests/test_fsm_llm_reasoning/`. No test calls a real model: whole solves run through the engine on scripted doubles (`test_engine_scripted.py`, `test_orchestrator_call.py`).
- `tests/fixtures/executables/index.json` pins the hash, the `fsm_id` and the digest of every FSM of `strategies/`, beside the text fixtures `tests/fixtures/executables/reasoning/<name>.json` (`tests/test_fsm_llm/test_executables_corpus.py`). After an edit of a `body.fsm` run `.venv/bin/python -m tests.executables_corpus --write` and review the diff.
- `test_classifier_intents.py` holds `classifier.json` equal to its derivation; regenerate with `.venv/bin/python -m tests.test_fsm_llm_reasoning.classifier_file --write`.
- `test_strategy_files.py` holds the `handler_only_keys` of the orchestrator equal to `ORCHESTRATOR_HANDLER_ONLY_KEYS`; `test_strategy_scopes.py` checks the read scopes against the instruction text.
- Check one file: `.venv/bin/fsm-llm-validate --fsm src/fsm_llm/reasoning/strategies/<name>.json`.
