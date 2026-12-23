# handlers

Path: `src/fsm_llm/handlers`
Purpose: The handler layer: host functions that run at fixed hook points of a conversation and return context updates.

## Scope

- In: the hook-point and error-mode vocabularies, the handler protocol, the base class, the fluent builder, the lambda handler, `clear_keys_on_entry`, and `HandlerSystem` (registration, ordering, execution, error mode, timeout, the `handler` event record).
- Out: deciding when a timing fires and merging the returned delta into a conversation (`fsm_llm.engine`), `API.register_handler` (`engine/api/registration.py`), the body of `clear_keys_delta` (`context/commit.py`), the event log (`fsm_llm.runtime`).
- A layer package that ships with the core, directly below `engine`: it never imports `engine` or a subpackage.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`); re-binds `clear_keys_delta` from `fsm_llm.context.commit` |
| `protocol.py` | `HandlerTiming`, `HandlerErrorMode`, the `FSMHandler` protocol, `ExecutionLambda`, `ConditionLambda` |
| `errors.py` | `HandlerSystemError`, `HandlerExecutionError` |
| `base.py` | `BaseHandler` (by default `should_execute` is False and `execute` returns `{}`) |
| `lambda_handler.py` | `LambdaHandler`: the builder's conditions, all ANDed, and the execution lambda |
| `builder.py` | `HandlerBuilder`, `create_handler`; `.do()` returns the built handler, not the builder |
| `helpers.py` | `clear_keys_on_entry` |
| `system.py` | `HandlerSystem` (`register_handler`, `handlers_at`, `execute_handlers`) and the `handler` event writer |

## Rules

- A handler is synchronous and runs inline on the calling thread, which is the event loop in an async turn: a handler that blocks, blocks the loop. A coroutine a handler returns is never awaited.
- With `handler_timeout` set, a handler runs on its own deep copy of the context in a per-call daemon thread, in a copy of the caller's context variables. Never the shared context and never a `ThreadPoolExecutor` (its workers are not daemon).
- The private copy is adopted only after the join shows the thread finished: the writes of a handler that outlived its timeout must stay invisible. Such a handler keeps running and its outside effects are not undone.
- The cap `constants.MAX_TIMED_HANDLER_STRAGGLERS` counts only timed-out threads still alive, per `HandlerSystem`, so every conversation of one `API` shares it. Do not count threads that have not timed out.
- Error modes: in `continue` a failing handler is logged with its traceback and the next one runs; in `raise`, or for a handler with `critical=True`, `HandlerExecutionError` is raised. A failing `should_execute` takes the same path.
- `execute_handlers` is the one place a failure of `execute` is wrapped and logged. Do not wrap or log in `LambdaHandler.execute`; a condition failure arrives already wrapped and is not wrapped again.
- `HandlerSystem.handlers` is copy-on-write: `register_handler` rebinds a new sorted list under its lock. Never sort or append in place; readers take one reference without the lock.
- `should_execute` is probed on the uncopied context and the context is deep-copied once, before the first handler that runs. A `should_execute` or a condition lambda must not mutate the context.
- That deep copy stays outside the handler `try`: a context value that cannot be copied is a caller bug and propagates raw.
- The `handler` event is written by the calling thread, never by a timed worker, best effort: it carries the handler name, the timing, the outcome and key names, never a value, and never fails the turn. A failed probe writes no event.
- Lower `priority` numbers run first; a handler without `priority` sorts as 100.
- Nothing here fires a timing: a new `HandlerTiming` member also needs its dispatch in the engine.
- The engine merges the returned delta (`None` deletes a key) and merges nothing from an `ERROR` handler. It asks `handlers_at` only when the system has it, so a duck-typed system with only `execute_handlers` must keep working.
- `HandlerErrorMode.from_string` matches the value exactly, with no case folding.

## Failure modes

- `HandlerExecutionError(handler_name, original_error)` (a `HandlerSystemError`, an `FSMError`): a handler or its `should_execute` raised in `raise` mode or with `critical=True`; `partial_context` holds the updates of the handlers that ran before it.
- A timeout, or a spent straggler cap, is an internal `TimeoutError` on the same error-mode path, recorded as outcome `timeout`.
- `TypeError`: a `LambdaHandler` whose lambda returns a value that is neither `None` nor a dict (then the error-mode path); a priority that is a bool or not a real number at registration. `ValueError`: a NaN priority, an unknown error mode, bad keys for `clear_keys_on_entry`.
- `BuildError` (core, also a `ValueError`): `build()` or `do()` with no callable execution lambda.

## Testing

- `pytest tests/test_fsm_llm/test_handlers_unit.py tests/test_fsm_llm/test_handler_timeout.py`
- `pytest tests/test_fsm_llm/test_event_log_handlers.py tests/test_fsm_llm/test_pipeline_handler_contract.py`
