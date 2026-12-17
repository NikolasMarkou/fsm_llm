# handlers

Path: `src/fsm_llm/handlers`
Purpose: The handler layer of FSM-LLM: user functions run at fixed hook points of the conversation lifecycle and return context updates.

## Scope

- In: the hook-point and error-mode vocabularies, the handler protocol, the base class, the fluent builder, the lambda handler, the `clear_keys_on_entry` helper, and `HandlerSystem` (registration, ordering, execution, error mode, timeout, the `handler` event-log record).
- Not here: deciding when a timing fires and merging the returned delta into a conversation (`fsm_llm.engine`, mainly `MessagePipeline.execute_handlers` in `engine/turn/message_pipeline.py`), `API.register_handler` / `register_handlers` / `create_handler` (`engine/api/registration.py`), the body of `clear_keys_delta` (`fsm_llm/context/commit.py`), the event log itself (`fsm_llm.runtime`), the OKF handler (`engine/okf_bridge.py`), monitor handlers (`monitor/instance_manager/handlers.py`).
- This is a layer package that ships with the core (no extra). It sits directly below `engine` and above `policy` in the `.importlinter` layers contract: `engine` imports it, it never imports `engine` or a subpackage.

## Architecture

```mermaid
flowchart TD
    A[execute_handlers timing, state, target, context, updated_keys] --> B[handlers_at timing]
    B -->|empty| Z[return empty dict, no copy]
    B --> C[for each candidate in priority order]
    C --> D{should_execute}
    D -->|raises| E[log; raise if RAISE mode or critical, else next]
    D -->|False| C
    D -->|True| F[deepcopy context once, before the first handler that runs]
    F --> G[_execute_single_handler]
    G -->|handler_timeout is None| H[handler.execute inline]
    G -->|timeout set| I[private deepcopy, daemon thread in a copied contextvars Context, join with timeout]
    I -->|finished| J[adopt private copy back into context]
    I -->|still alive| K[record straggler, raise _HandlerTimedOut]
    H --> L[_record_handler on the calling thread]
    J --> L
    K --> L
    L -->|dict result| M[update running context and output dict]
    L -->|error| E
    M --> C
    C -->|done| N[return output dict]
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Re-export surface with a static `__all__` | Also re-binds `clear_keys_delta` from `fsm_llm.context.commit` |
| `protocol.py` | `HandlerTiming`, `HandlerErrorMode`, `FSMHandler`, `ExecutionLambda`, `ConditionLambda` | `HandlerErrorMode.from_string` delegates to `fsm_llm.core.codes._parse` |
| `errors.py` | `HandlerSystemError(FSMError)`, `HandlerExecutionError(HandlerSystemError)` | `HandlerExecutionError.__reduce__` keeps it picklable with its two-argument constructor |
| `base.py` | `BaseHandler` | Defaults: `should_execute` returns False, `execute` returns `{}` |
| `lambda_handler.py` | `LambdaHandler(BaseHandler)` | Evaluates the builder conditions; `_as_set` treats a bare `str` as one name |
| `builder.py` | `HandlerBuilder`, `create_handler` | `.do()` records the lambda and returns `build()`, that is a handler, not the builder |
| `helpers.py` | `clear_keys_on_entry` | Built on `create_handler(...).on_state_entry(state)` |
| `system.py` | `HandlerSystem`, `_record_handler`, `_HandlerTimedOut` | Holds most `# DECISION` anchors of the module |

## Public interface

Exported (`__all__`): `BaseHandler`, `ConditionLambda`, `ExecutionLambda`, `FSMHandler`, `HandlerBuilder`, `HandlerErrorMode`, `HandlerExecutionError`, `HandlerSystem`, `HandlerSystemError`, `HandlerTiming`, `LambdaHandler`, `clear_keys_delta`, `clear_keys_on_entry`, `create_handler`.

- `HandlerSystem(handler_error_mode: HandlerErrorMode | str = HandlerErrorMode.CONTINUE, handler_timeout: float | None = None)`; `ValueError` for any other mode value.
  - `register_handler(handler: FSMHandler) -> None`: `TypeError` for a priority that is a bool or not a real number, `ValueError` for NaN. A handler without `priority` sorts as 100.
  - `handlers_at(timing: HandlerTiming) -> list[FSMHandler]`: handlers with no `timings` attribute, `timings is None`, or `timing in timings`. Calls no `should_execute`.
  - `execute_handlers(timing, current_state: str, target_state: str | None, context: dict, updated_keys: set[str] | None = None) -> dict`: returns the merged dicts of the handlers that ran. Does not delete keys for `None` values itself.
- `BaseHandler(name: str | None = None, priority: int = 100, critical: bool = False)`; `name` defaults to the class name; `priority` is a read-only property over `_priority`.
- `LambdaHandler(name, condition_lambdas, execution_lambda, timings, states, target_states, required_keys, updated_keys, priority=100, not_states=None, not_target_states=None, critical=False)`.
- `create_handler(name: str = "LambdaHandler") -> HandlerBuilder`.
- `HandlerBuilder` chain methods (return the builder): `with_priority(int)`, `critical(value=True)`, `when(condition)`, `at(*timings)`, `on_state(*states)`, `not_on_state(*states)`, `on_target_state(*states)`, `not_on_target_state(*states)`, `when_context_has(*keys)`, `when_keys_updated(*keys)`, `on_state_entry(*states)` (= `POST_TRANSITION` + `on_target_state`), `on_state_exit(*states)` (= `PRE_TRANSITION` + `on_state`), `on_context_update(*keys)` (= `CONTEXT_UPDATE` + `when_keys_updated`).
- `HandlerBuilder.do(execution) -> BaseHandler` and `build() -> BaseHandler`: `BuildError` (from `fsm_llm.core.definitions`, a `ValueError`) when the lambda is unset or not callable.
- `clear_keys_on_entry(keys: Iterable[str], *, state: str, name: str | None = None, priority: int = 100) -> BaseHandler`: default name `clear_keys_on_<state>`; `ValueError` for empty keys, `None`, a bare `str`, or a non-str member.
- `clear_keys_delta(keys, context) -> dict`: `{key: None}` for each key whose value in `context` is not None.
- `HandlerErrorMode.from_string(value) -> HandlerErrorMode`: exact value match, no case folding.

## Data shapes

- `HandlerTiming` values: `start_conversation`, `pre_processing`, `post_processing`, `pre_transition`, `post_transition`, `context_update`, `end_conversation`, `error`.
- `HandlerErrorMode` values: `continue`, `raise`.
- `ConditionLambda`: `(timing, current_state, target_state, context, updated_keys) -> bool`.
- `ExecutionLambda`: `(context) -> dict` (`LambdaHandler.execute` also accepts `None`).
- `FSMHandler` protocol: `priority` property, `should_execute(...)`, `execute(context)`. `name`, `critical` and `timings` are read with `getattr`/`hasattr` and are optional.
- `LambdaHandler` condition semantics: all configured conditions are ANDed. Within `states` / `target_states` any member matches; `required_keys` needs all keys present; `updated_keys` needs any one key in the update; `target_states` fails when `target_state` is empty. `timings=None` means all timings, an empty set means none.
- `handler` event fields (only when a turn scope is bound): `name`, `timing`, `outcome` (`ok`, `error`, `timeout`), `error_type` on `error`, `keys` on `ok` with a dict result (sorted names from `visible_entries`).

## Invariants and constraints

- `self.handlers` is copy-on-write: `register_handler` builds a new sorted list under `_registration_lock` and rebinds it. Never sort or append in place; readers take one reference without the lock (D-019, plan `8a03483a`).
- `should_execute` is probed against the uncopied context until the first handler qualifies, so it and any condition lambda must not mutate `context` (D-020, plan `a8e47b88`).
- The first `copy.deepcopy(context)` stays outside the handler try/except: a non-copyable context value propagates raw and is not a handler failure (D-025, plan `a8e47b88`).
- `execute_handlers` is the one place a handler failure from `execute` is wrapped and logged with a traceback. Do not add a wrapper in `LambdaHandler.execute` (D-013). A condition lambda failure arrives already wrapped by `LambdaHandler.should_execute` and is not wrapped again.
- A timed handler runs on its own copy (deepcopy, or a shallow copy with a WARNING if that fails) in a per-call daemon thread. Its writes are adopted only after the join shows it finished. No `ThreadPoolExecutor` (its workers are non-daemon). The worker runs in `contextvars.copy_context()`.
- Straggler cap: `constants.MAX_TIMED_HANDLER_STRAGGLERS` (4) counts only timed-out threads still alive, per `HandlerSystem`, so it is shared by every conversation of one `API`. In-flight threads that have not timed out are not counted (D-049).
- The `handler` event is written by the calling thread, best effort (`warn_on_failure`), names only, never values, never from the worker thread (D-008, plan `3f4530d3`). A probe (`should_execute`) failure writes no event.
- Handlers are synchronous and run inline on the calling thread unless a timeout is set. A coroutine result is not awaited.

## Dependencies

- `fsm_llm.core.definitions`: `FSMError`, `BuildError`, `checked_key_names`.
- `fsm_llm.core.codes`: `_parse` for enum parsing.
- `fsm_llm.context.commit`: `clear_keys_delta`.
- `fsm_llm.runtime`: `EventType`, `current_scope`, `emit`, `visible_entries`, `warn_on_failure`.
- `fsm_llm.constants`: `MAX_TIMED_HANDLER_STRAGGLERS`. `fsm_llm.logging`: `logger`.
- No third-party imports; standard library otherwise.

## Failure modes

- Handler raises, `continue` mode, not critical: ERROR log with traceback, the next handler runs, that handler contributes nothing to the output.
- Handler raises in `raise` mode or with `critical=True`: `HandlerExecutionError` with `handler_name`, `original_error` and `partial_context` (updates from handlers that succeeded before it).
- `should_execute` raises: same error-mode path as an execution failure.
- Lambda returns a non-dict, non-None value: `TypeError` in `LambdaHandler.execute`, then the error-mode path. A non-`LambdaHandler` that returns a non-dict is logged at WARNING and ignored.
- Timeout or straggler cap hit: `_HandlerTimedOut` (a `TimeoutError`), then the error-mode path; recorded as outcome `timeout`. A `TimeoutError` raised by the handler itself is outcome `error`.
- A timed-out handler keeps running; its external side effects are not undone.

## Working here

- Read the `# DECISION` anchors in `system.py` and `lambda_handler.py` before editing near them. Anchor tokens in `src/` are pinned by `tests/test_fsm_llm_regression/test_decision_anchor_multiset.py`.
- New public name: add it to `__all__` in `__init__.py` and regenerate the API snapshot with `make api-snapshot`.
- New hook point: add the member to `HandlerTiming` in `protocol.py`, then add the dispatch in the engine; nothing here fires a timing by itself.
- New builder condition: add the field and method in `builder.py`, copy it in `build()`, and check it in `LambdaHandler.should_execute`.
- Keep the engine contract in mind: the engine merges the returned delta (`None` deletes a key) and does not merge an `ERROR` delta. It calls `handlers_at` only if the handler system has it, so a duck-typed system with just `execute_handlers` must keep working.
- Tests, from the repo root with the project venv:
  - `.venv/bin/python -m pytest tests/test_fsm_llm/test_handlers_unit.py tests/test_fsm_llm/test_handler_timeout.py`
  - `.venv/bin/python -m pytest tests/test_fsm_llm/test_event_log_handlers.py tests/test_fsm_llm/test_pipeline_handler_contract.py`
- Check import direction with `make lint-imports`.
