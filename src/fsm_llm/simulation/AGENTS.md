# simulation

Path: `src/fsm_llm/simulation`
Purpose: Generic simulator for FSM definitions: scripted turn loop, budgeted trials, scenario-writer call, judge distinctness rule, binomial statistics.

## Scope

- Layer package L5 of `fsm_llm` (above `engine`, below `agents`, `synthesis`, `workflows`, `reasoning`, `meta`, `monitor`, `eval`). Ships in every install, needs no extra, and `import fsm_llm` does not load it; import it by name.
- Here: playing conversations, bounding a run, writing scenarios with a model, naming and checking the models involved, pass-rate math.
- Not here: verdicts on a trial, synthesis policy, gates or prompts (`fsm_llm.synthesis`), eval case expectations and reports (`fsm_llm.eval`), any provider or litellm code.
- Consumers: `synthesis/simulation.py` (`run_g6b`, the bounded-simulation gate G6b), `eval/cases.py` (`play`, `pass_rate`), `eval/__init__.py` (`pass_rate`, `wilson_ci`), `eval/__main__.py` (`below_percent`), `meta/design/tryrun.py` (`play`), `synthesis/constants.py` (imports from `exceptions`), `synthesis/host.py`, `synthesis/primitives.py`, `synthesis/compile_primitives.py`.

## Architecture

```mermaid
flowchart TD
    caller[caller] -->|executor, judge| sim[Simulator.__init__]
    sim -->|roles_of| check{judge distinct or allow_same_model?}
    check -->|no| err[SimulationError judge_not_distinct]
    check -->|yes| ready[Simulator]
    ready -->|judge| ws[write_scenarios: one complete call, Purpose.SIMULATE]
    ready -->|budget| b[Budget: seconds + calls of executor.usage]
    b --> t{spent before trial?}
    t -->|yes| none1[return None]
    t -->|no| play[play: fresh API.from_definition over executor]
    play --> loop{ended or stop?}
    loop -->|no| turn[api.converse under MessageSource.SIMULATOR]
    turn --> loop
    loop -->|yes or turns done| close[api.close in finally]
    close --> cut{stopped by budget?}
    cut -->|yes| none2[return None]
    cut -->|no| trial[return Trial]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public surface, static `__all__` | Snapshotted by `scripts/api_snapshot.py` |
| `driver.py` | `Trial`, `play` | Imports `API` from `fsm_llm.engine.api.conversation` |
| `simulator.py` | `Simulator`, `Budget` | Anchors D-006 of plan c720601d, D-060 of plan 2cefeb61 |
| `roles.py` | `Roles`, `roles_of` | Anchor D-009 of plan c720601d; `roles_of` is not re-exported |
| `scenarios.py` | `write_scenarios` | Uses `purpose_scope`, `extract_json_from_text`, `safe_text` |
| `exceptions.py` | `SimulationError`, `CODE_JUDGE_NOT_DISTINCT` | Value is `"judge_not_distinct"` |
| `stats.py` | `wilson_ci`, `pass_rate`, `below_percent` | Standard library only |

## Public interface

Exported from `fsm_llm.simulation`:

```python
def play(make_api: Callable[[], API], initial_context: Mapping[str, Any],
         turns: Sequence[str], *, stop: Callable[[], bool] | None = None) -> Trial

class Simulator:
    def __init__(self, executor: LLMInterface, judge: LLMInterface | None = None, *,
                 allow_same_model: bool = False,
                 clock: Callable[[], float] = time.monotonic) -> None
    # attributes: executor, judge, allow_same_model
    def roles(self, compiler: LLMInterface | None = None) -> Roles
    def budget(self, max_seconds: float, max_calls: int) -> Budget
    def trial(self, fsm: FSMDefinition | dict[str, Any],
              initial_context: Mapping[str, Any], turns: Sequence[str], *,
              budget: Budget) -> Trial | None

@dataclass(frozen=True)
class Budget:  # meter, clock, max_seconds, max_calls, start, calls0
    def calls(self) -> int
    def spent(self) -> bool

def write_scenarios(llm: LLMInterface, *, system: str, user: str,
                    kinds: Collection[str], max_scenarios: int, max_turns: int,
                    turn_chars: int, max_tokens: int) -> list[dict[str, Any]]

class SimulationError(FSMError):
    def __init__(self, message: str, *, code: str, details: dict[str, Any] | None = None)
    # attribute: code

def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]
def pass_rate(k: int, n: int) -> dict[str, Any]
def below_percent(k: int, n: int, percent: float) -> bool
```

Also exported: `Trial`, `Roles`, `CODE_JUDGE_NOT_DISTINCT`.

Module-level, not exported: `roles.roles_of(compiler, executor, judge, *, allow=False) -> Roles`.

## Data shapes

- `Trial` (mutable dataclass): `responses: list[str]` (greeting first), `visited_states: list[str]` (state after start, then after each turn), `turns_sent: int`, `final_state: str | None`, `context: dict` (from `api.get_data`), `ended: bool`, `error: str | None` (`"Type: text"`), `close_error: str | None` (`"close failed: ..."`), `duration: float` (seconds, includes close).
- `Roles` (frozen dataclass): `compiler`, `executor`, `judge` as `str | None` (stripped model name, `None` when unnamed), `same_model_allowed: bool`.
- Scenario: `{"kind": str, "turns": list[str]}`. `write_scenarios` expects the reply text to contain a JSON object with a `scenarios` list of such rows.
- `pass_rate` result: `{"k": k, "n": n, "rate": float, "wilson_ci": [lo, hi]}`; `n == 0` gives rate 0.0 and `[0.0, 1.0]`.

## Invariants and constraints

- Imports only core, llm, runtime, engine and kernel modules. Never import `eval`, `synthesis`, `agents`, `meta`, `workflows`, `reasoning`, `monitor`, `testing` or an entry module (`.importlinter` contracts `layers-section-5-2` and `simulation-imports-no-consumer`).
- The executor is the interface the caller gave: one object, metered through its `usage().calls`, never closed, never replaced, never built from a model name.
- A trial is data with no verdict. Do not add an expectation or pass/fail field to `Trial`, and do not add `run` or `replay` to `Simulator` (D-006).
- Do not read a model-written field of a scenario in `Simulator` (D-006).
- The budget is read between turns through `play(stop=...)`. `Simulator.trial` checks it before the trial and before every turn after the first. A stopped trial returns `None` and is not a failed procedure. Do not enforce the bound by wrapping the interface to refuse calls: the pipeline swallows an extraction error and the turn would run on (D-060).
- `play` checks `has_conversation_ended` before `stop`, runs every `converse` under `message_source(MessageSource.SIMULATOR)` (the greeting from `start_conversation` is outside that scope), and closes the API in every case where `make_api` returned one.
- Judge rule (`roles_of`, D-009): the judge is compared with the executor and, when given, the compiler. Refused when it is the same object, when either name is empty, or when the names are equal after `_form` (format characters removed, part after the last `/`, stripped, case folded). Compiler equal to executor is allowed. The error message names no model. `allow=True` skips the check. Do not add a `Reason` or a policy field for this.
- `Simulator.__init__` calls `self.roles()`, so a non-distinct judge is refused at construction. With `judge=None` the judge is the executor, so construction needs `allow_same_model=True`.
- `write_scenarios` makes exactly one `complete` call under `Purpose.SIMULATE` and adds no fencing of untrusted text: the caller fences `user`. A scenario that is invalid in any way is dropped whole, never repaired. Turns pass through `safe_text(t, turn_chars)`.
- `below_percent` compares in rationals with `percent` taken as `Fraction(repr(percent))`. Do not replace it with float division.

## Dependencies

- `fsm_llm.engine.api.conversation.API`: conversations in `play` and `Simulator.trial`.
- `fsm_llm.core.codes`: `MessageSource`, `message_source`, `Purpose`.
- `fsm_llm.core.definitions`: `FSMDefinition`, `FSMError`, `CompletionRequest`, `LLMResponseError`.
- `fsm_llm.llm`: `LLMInterface`, `interface_model`, `implements_complete`; `fsm_llm.llm.json_extraction.extract_json_from_text`; `fsm_llm.llm.purpose.purpose_scope`.
- `fsm_llm.text.safe_text`: cleaning of scenario turns.
- No third-party imports of its own.

## Failure modes

- `ValueError` from `Simulator.__init__`: executor has no callable `usage`, or the writer (judge, else executor) fails `implements_complete`.
- `SimulationError(code="judge_not_distinct")` from `Simulator.__init__`, `Simulator.roles` and `roles_of`. `synthesis.simulation.checked_roles` turns it into a synthesis refusal.
- `play` catches `Exception` from `make_api` and the conversation into `Trial.error`, and from `api.close()` into `Trial.close_error`. `BaseException` (for example `KeyboardInterrupt`) propagates. An exception raised by `stop` is also caught into `error`.
- After an error, `final_state`, `context` and `ended` may still hold their defaults.
- `write_scenarios` returns `[]` on `LLMResponseError`, a truncated reply, a reply whose `kind` is not `final`, or unparsable JSON. Other exceptions from `complete` propagate.
- `wilson_ci` and `pass_rate` raise `ValueError` when `k < 0`, `n < 0` or `k > n`. `below_percent` with `n == 0` returns `percent > 0`.

## Working here

- Read the comments beside the code in `simulator.py` and `roles.py` before editing nearby code.
- A change to a public name or signature needs `make api-snapshot` in the same commit and the diff reviewed.
- Use the project virtualenv and run from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_simulation_*.py
.venv/bin/python -m pytest tests/test_fsm_llm_synthesis/test_simulation.py tests/test_fsm_llm_synthesis/test_roles.py
make lint-imports
```

- Tests by file: `test_simulation_driver.py` (`play`), `test_simulation_simulator.py` (`Simulator`, `Budget`), `test_simulation_scenarios.py`, `test_simulation_roles.py`, `test_simulation_stats.py`, `test_simulation_layering.py` (import contract), all in `tests/test_fsm_llm/`. They run offline.
- A change to `play` or `Trial` also affects `fsm_llm.eval` case trials and the meta-builder design try; run `tests/test_fsm_llm_eval/` and `tests/test_fsm_llm_meta/` too.
