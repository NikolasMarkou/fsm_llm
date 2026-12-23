# simulation

Path: `src/fsm_llm/simulation`
Purpose: The generic simulator for FSM definitions: a scripted turn loop, budgeted trials, the scenario-writer call, the judge distinctness rule and binomial statistics.

## Scope

- In: playing a conversation, bounding a run, asking a model for scenarios, naming and checking the models involved, pass-rate math.
- Out: a verdict on a trial, the synthesis policy, gates and prompts (`fsm_llm.synthesis`), eval case expectations and reports (`fsm_llm.eval`), any provider code.
- A layer package above `engine`: it ships in every install, `import fsm_llm` does not load it, and it is imported by name. Its consumers are `synthesis` (gate G6b, `run_g6b`), `eval` (case trials and statistics) and `meta/design/tryrun.py`.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`) |
| `driver.py` | `Trial` and `play(make_api, initial_context, turns, *, stop=None)`: the turn loop |
| `simulator.py` | `Simulator(executor, judge=None, *, allow_same_model=False, clock=...)` and `Budget` |
| `roles.py` | `Roles` and `roles_of`: the distinctness rule |
| `scenarios.py` | `write_scenarios`: the one scenario-writer call |
| `exceptions.py` | `SimulationError`, `CODE_JUDGE_NOT_DISTINCT` |
| `stats.py` | `wilson_ci`, `pass_rate`, `below_percent` (standard library only) |

## Rules

- It imports no consumer: only core, `llm`, `runtime`, `engine` and the kernel. Never `eval`, `synthesis`, `agents`, `meta`, `workflows`, `reasoning`, `monitor`, `testing` or an entry module (`.importlinter`, contract `simulation-imports-no-consumer` and the layers contract; `tests/test_fsm_llm/test_simulation_layering.py`).
- The executor is the interface the caller gave: one object, metered through its `usage()`, never closed, never replaced and never rebuilt from a model name.
- A `Trial` is data and carries no verdict. Do not add an expectation or a pass or fail field to it; the consumer judges.
- The `Simulator` is handed turns only and never reads a model-written field of a scenario.
- Judge distinctness (`roles_of`): the judge is refused when it is the same object as the executor or the compiler, when either name is empty, or when the names are equal after the provider prefix is cut and case is folded. It fails closed on an unnamed model. It is a guard against a default, not a proof.
- The refusal message names no model, and a role never enters a library record or a `Reason`.
- `Simulator.__init__` applies the rule, so with `judge=None` (the judge is then the executor) construction needs `allow_same_model=True`.
- The budget is read between turns through `play(stop=...)`: before the trial and before every turn after the first. A stopped trial returns `None` and is dropped; it is never counted as a failed procedure.
- Do not enforce the budget by wrapping the interface to refuse calls: the pipeline swallows an extraction error and the turn would run on.
- `play` runs every turn under the message source `simulator` and closes the `API` in every case. An error of a trial is data (`Trial.error`, `Trial.close_error`), not a raise.
- `write_scenarios` makes exactly one `complete` call under the purpose `simulate` and fences nothing: the caller fences the untrusted text in `user`.
- A scenario that is odd in any way is dropped whole, never repaired. Each kept turn is control-stripped, defanged and cut by `text.safe_text`. No other text of the reply goes anywhere.
- `below_percent` compares in rationals. Do not replace it with float division (116 of 200 would read as below 58 percent).

## Failure modes

- `SimulationError(code="judge_not_distinct")` (an `FSMError`): `Simulator.__init__`, `Simulator.roles` and `roles_of`.
- `ValueError`: an executor with no callable `usage`, a scenario writer that does not implement `complete`; `wilson_ci` and `pass_rate` for `k < 0`, `n < 0` or `k > n`.
- `play` catches `Exception` from `make_api`, the conversation and `stop` into `Trial.error`, and from `close` into `Trial.close_error`; a `BaseException` propagates.
- `write_scenarios` returns `[]` for an `LLMResponseError`, a cut reply, a reply that is not `final` or JSON that does not parse.

## Testing

- `pytest tests/test_fsm_llm/test_simulation_driver.py tests/test_fsm_llm/test_simulation_simulator.py tests/test_fsm_llm/test_simulation_scenarios.py tests/test_fsm_llm/test_simulation_roles.py tests/test_fsm_llm/test_simulation_stats.py tests/test_fsm_llm/test_simulation_layering.py`
- The consumers: `tests/test_fsm_llm_synthesis/test_simulation.py`, `tests/test_fsm_llm_synthesis/test_roles.py`, `tests/test_fsm_llm_eval/` and `tests/test_fsm_llm_meta/` (a change to `play` or `Trial` reaches them).
