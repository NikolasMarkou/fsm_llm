# handlers

The handler system of FSM-LLM (`src/fsm_llm/handlers/`, import path `fsm_llm.handlers`). It runs your own Python functions at fixed points in the life of a conversation and hands back the changes they want to make to the conversation's data.

## What it is for

FSM-LLM drives a chatbot with a finite state machine: a set of named states with rules for moving between them. A conversation carries a dict of data called the context. Often you want code to run at a known moment, for example validate input before a turn, or clear a value when a state is entered. A handler is that code. It says when it wants to run, receives the context, and returns a dict of updates.

## How it works

```text
engine reaches a hook point (timing, current state, target state, context)
                              │
                              ▼
                 ┌─────────────────────────┐
                 │ HandlerSystem           │
                 │ handlers for the timing │
                 │ lowest priority first   │
                 └─────────────────────────┘
                              │
                              ▼
                 ┌─────────────────────────┐
                 │ should_execute(...)     │     False: skip
                 └─────────────────────────┘
                              │ True
                              ▼
                 ┌─────────────────────────┐
                 │ execute(context copy)   │     raises: log it, then
                 │ optional timeout        │     continue or raise
                 └─────────────────────────┘
                              │
                              ▼
          merge the returned dict; the next handler sees it
                              │
                              ▼
         execute_handlers returns all updates as one dict
```

The hook points are the eight values of `HandlerTiming`: `START_CONVERSATION`, `PRE_PROCESSING`, `POST_PROCESSING`, `PRE_TRANSITION`, `POST_TRANSITION`, `CONTEXT_UPDATE`, `END_CONVERSATION`, `ERROR`.

You write a handler in one of two ways: subclass `BaseHandler` and override `should_execute` and `execute`, or chain conditions on `create_handler(name)` and finish with `.do(function)`.

## Files

- `__init__.py` - re-exports the public names.
- `protocol.py` - `HandlerTiming`, `HandlerErrorMode`, the `FSMHandler` interface and the two callable type aliases.
- `errors.py` - `HandlerSystemError` and `HandlerExecutionError`.
- `base.py` - `BaseHandler`, the base class for handlers written as classes.
- `lambda_handler.py` - `LambdaHandler`, the handler the builder produces; evaluates the builder's conditions.
- `builder.py` - `HandlerBuilder` (the chained builder) and `create_handler`.
- `helpers.py` - `clear_keys_on_entry`, a ready-made handler that clears keys when a state is entered.
- `system.py` - `HandlerSystem`: registration, ordering, execution, error mode, timeout, event-log record.

## How to use it

This runs without an LLM:

```python
from fsm_llm.handlers import HandlerSystem, HandlerTiming, create_handler

system = HandlerSystem(handler_error_mode="raise")
system.register_handler(
    create_handler("greet")
    .at(HandlerTiming.PRE_PROCESSING)
    .when_context_has("name")
    .do(lambda ctx: {"greeting": "Hello " + ctx["name"]})
)
print(system.execute_handlers(HandlerTiming.PRE_PROCESSING, "start", None, {"name": "Ada"}))
# {'greeting': 'Hello Ada'}
```

In an application you normally do not create the `HandlerSystem`. `API` owns one: pass the handler to `api.register_handler(handler)`, and set `handler_error_mode` and `handler_timeout` on the `API` constructor.

## Things to know

- Lower `priority` runs first. The default is 100.
- A builder handler with no `.at(...)` runs at every timing, including `ERROR`.
- All builder conditions must hold together. `when_keys_updated` is the exception inside itself: one of the listed keys being updated is enough.
- The default error mode is `continue`: a failing handler is logged and the next one runs. `raise` mode, or a handler marked critical, raises `HandlerExecutionError`.
- Handlers are synchronous. An `async def` function is accepted by the builder and fails when it runs.
- A function given to `.do()` must return a dict or `None`.
- `HandlerSystem` only returns the updates. The engine merges them into the conversation; there a value of `None` deletes the key, and the dict returned by an `ERROR` handler is not merged.
- A timeout does not stop a handler. Its thread keeps running and its result is discarded, but side effects (an email sent) still happen. While 4 timed-out threads are still running, new timed handler calls on that system fail at once.
- With an event log active, each handler run is recorded by name, timing, outcome and the key names it wrote. Values are not recorded.
