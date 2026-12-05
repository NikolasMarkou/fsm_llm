# Handler Development Guide

> Covers FSM-LLM v0.15.0

Handlers extend FSM behavior with custom logic at the lifecycle points of a turn. They can validate data, call external APIs, log interactions, implement business rules, and trigger side effects.

## Basic Structure

```python
def my_handler(context: dict) -> dict:
    """Handlers receive context, return updates to merge back."""
    return {"new_key": "new_value"}
```

## Handler Timing Points

The timings fire in the same order on a `converse` turn and on a message-free step
(`API.advance`, and each step of `API.run_until_terminal`); a step only has no user message.
`run_until_terminal(..., before_step=fn)` also calls `fn(step_number)` before each step,
outside the turn: it may write context with `api.update_context`, and that step sees it.

### START_CONVERSATION -- Conversation begins
```python
def welcome(context):
    user_id = context.get("user_id")
    return {"preferences": load_prefs(user_id)} if user_id else {}

api.register_handler(
    api.create_handler("Welcome").at(HandlerTiming.START_CONVERSATION).do(welcome))
```

### PRE_PROCESSING -- Before LLM processes input
Good for input sanitization, PII detection, pre-validation.

### POST_PROCESSING -- After Pass 1 (extraction + transition), before Pass 2 (response)
Good for entity extraction, context enrichment, analytics. Note: the transition has already
fired, so `.on_state(X)` here matches the **destination** state, not the state that performed
the extraction. To react to a specific state's extraction, use `CONTEXT_UPDATE.on_state(X)`.

### CONTEXT_UPDATE -- When specific context keys change
```python
api.register_handler(
    api.create_handler("EmailValidator")
        .on_context_update("email")  # shorthand for .at(CONTEXT_UPDATE).when_keys_updated("email")
        .do(validate_email))
```

A CONTEXT_UPDATE handler dispatched by `API.update_context`, and an END_CONVERSATION handler,
run with no turn in flight. They may read the conversation and call `update_context`, but a
`converse`, `advance` or stream of the same frame raises `FSMError` (a nested turn would
run two model calls inside the call that is updating or ending it); a handler may start a turn of
another conversation. The refusal covers the frame whose handler runs: a nested `API.converse`
whose start settle first pushes a pending `call` child runs its turn on the child's own
conversation id, which is not refused. The END_CONVERSATION handlers of the cleanup of a failed start are covered too (a nested turn on the dying conversation is refused). START_CONVERSATION handlers are not covered by this refusal.

### PRE_TRANSITION / POST_TRANSITION -- Before/after state change
```python
api.register_handler(
    api.create_handler("OnCheckout")
        .on_state_entry("checkout")  # shorthand for .at(POST_TRANSITION).on_target_state("checkout")
        .do(check_inventory))
```

### END_CONVERSATION -- Conversation ends
Good for resource cleanup, saving summaries, releasing locks.

### ERROR -- On an exception while processing a message
Good for graceful recovery, fallback responses, error logging.

ERROR handlers fire on any `FSMError` (including `LLMResponseError`, the LLM-outage case)
raised while `converse` or `converse_stream` processes a message; the `FSMError` is still
re-raised to the caller. They do **not** fire for a failure inside `start_conversation`
(for example the LLM being down during the greeting). The handler context carries the
usual keys plus `_error` (the message) and `_traceback`. They run after
the turn has been rolled back, so:

- **The dict an ERROR handler returns is not merged** into the conversation (it is
  dropped and debug-logged). Use `api.update_context(conversation_id, {...})` to write
  context from an ERROR handler.
- **Re-entering the same conversation raises.** Calling `converse` or `converse_stream`
  on the conversation whose turn is in flight (from any handler timing, or between
  `next()` calls of an open stream) raises `FSMError` ("already being processed")
  instead of nesting. `update_context` and the read methods stay allowed.
- `KeyboardInterrupt`, `SystemExit`, `GeneratorExit` and `asyncio.CancelledError` run no handlers. A cancelled async turn (`aconverse` or `aadvance` under `task.cancel()`) is rolled back whole, Pass 1 included, and no ERROR handler fires.
- **Handlers run inline on the loop in an async turn.** `aconverse` does not move a handler to a worker thread: a handler that blocks blocks the loop for its duration, and an `async def` handler is built and never awaited (as before). Keep handlers short and sync; a handler that calls `api.get_data` for its own conversation from the turn's own task or a child task is allowed.

## HandlerBuilder Reference

The fluent API returned by `api.create_handler(name)`:

| Method | Description |
|--------|-------------|
| `.at(*timings)` | Specify one or more HandlerTiming values |
| `.on_state(*states)` | Execute only in these states |
| `.not_on_state(*states)` | Exclude these states |
| `.on_target_state(*states)` | Execute only when transitioning TO these states |
| `.not_on_target_state(*states)` | Exclude transitions TO these states |
| `.when_context_has(*keys)` | Require these context keys to exist |
| `.when_keys_updated(*keys)` | Execute when these keys change |
| `.on_state_entry(*states)` | Shorthand: `.at(POST_TRANSITION).on_target_state()` |
| `.on_state_exit(*states)` | Shorthand: `.at(PRE_TRANSITION).on_state()` |
| `.on_context_update(*keys)` | Shorthand: `.at(CONTEXT_UPDATE).when_keys_updated(*keys)` |
| `.when(condition)` | Custom lambda: `(timing, state, target, ctx, keys) -> bool` |
| `.with_priority(n)` | Execution priority (lower runs first, default 100) |
| `.critical(value=True)` | Mark the handler critical -- failures always raise (see Error Handling) |
| `.do(fn)` | Set handler function and build |

## Error Handling

The `HandlerSystem` takes a `handler_error_mode`, a `HandlerErrorMode` (importable from `fsm_llm`) or its string value. `API`, `FSMManager` and the builders' `set_handler_error_mode` take the same value under the same name, and an unknown value raises `ValueError` naming `handler_error_mode`. `FSMManager` takes `handler_error_mode=None` (its own system then runs in `continue`) and refuses a value beside a `handler_system`, because the system carries its own mode: set it on the `HandlerSystem`:
- **`HandlerErrorMode.CONTINUE`** / `"continue"` (default) -- Log error, skip failed handler, continue with others
- **`HandlerErrorMode.RAISE`** / `"raise"` -- Stop execution, propagate exception

When no handler subscribes to a timing, the pipeline skips that timing entirely (no
context deep-copy, no call), so an FSM without handlers pays nothing for the hook points.
The subscription check (`HandlerSystem.handlers_at`) is an optional fast-path hook: a
duck-typed `handler_system` that only implements `execute_handlers` still works, it just
skips the shortcut.

Handlers marked `critical=True` always raise regardless of error mode. `API.end_conversation` is no exception: an END handler error is raised after the teardown (every frame ended, the cache written, the event writer released), for one frame and for a stack. There are two ways to mark
one -- a `BaseHandler` subclass, or `.critical()` on the fluent builder:

```python
# Fluent builder
api.create_handler("audit").at(HandlerTiming.POST_TRANSITION).critical().do(write_audit_record)
```

```python
class PaymentHandler(BaseHandler):
    def __init__(self):
        super().__init__(name="PaymentHandler", critical=True)

    def should_execute(self, timing, current_state, target_state, context, updated_keys):
        return timing == HandlerTiming.POST_TRANSITION and current_state == "process_payment"

    def execute(self, context):
        return process_payment(context)  # failure always propagates
```

## Patterns

### External API Calls

Handlers execute synchronously. Use `requests` or `concurrent.futures` for I/O:

```python
def check_inventory(context):
    product_id = context.get("selected_product_id")
    if not product_id:
        return {}
    try:
        resp = requests.get(f"https://api.store.com/inventory/{product_id}", timeout=10)
        if resp.ok:
            data = resp.json()
            return {"in_stock": data["quantity"] > 0, "quantity": data["quantity"]}
    except requests.RequestException:
        pass
    return {"inventory_check_failed": True}

api.register_handler(
    api.create_handler("Inventory").on_state_entry("product_selection").do(check_inventory))
```

### Conditional Execution

```python
api.register_handler(
    api.create_handler("PremiumBenefits")
        .at(HandlerTiming.POST_TRANSITION)
        .when(lambda t, s, tgt, ctx, keys: ctx.get("user_tier") == "premium")
        .do(lambda ctx: {"discount_rate": 0.20, "free_shipping": True}))
```

### Validation Chain

```python
api.register_handler(
    api.create_handler("AgeValidator")
        .on_context_update("age")
        .with_priority(10)
        .do(validate_age))

api.register_handler(
    api.create_handler("ConsentValidator")
        .on_context_update("age_group", "parental_consent")
        .with_priority(20)
        .do(validate_consent))
```

### Exclusion Filters

```python
# Run on every state EXCEPT "error" and "done"
api.register_handler(
    api.create_handler("GlobalLogger")
        .at(HandlerTiming.POST_PROCESSING)
        .not_on_state("error", "done")
        .do(lambda ctx: {"logged": True}))
```

## Best Practices

1. **Keep handlers focused** -- One handler, one responsibility
2. **Handle errors gracefully** -- Always expect failures in external calls
3. **Choose the right timing** -- Use the most specific timing point
4. **Use priority for ordering** -- Lower numbers run first
5. **Avoid side effects in validators** -- Pure validation, no database writes
6. **Test handlers in isolation** -- They're just functions that take and return dicts

## Testing

```python
def test_email_validator():
    assert validate_email({"email": "user@example.com"})["email_valid"] is True
    assert validate_email({"email": "invalid"})["email_valid"] is False
    assert validate_email({})["email_valid"] is False

def test_handler_execution_order():
    order = []
    api.register_handler(api.create_handler("H1").at(HandlerTiming.PRE_PROCESSING)
        .with_priority(10).do(lambda ctx: order.append("H1") or {}))
    api.register_handler(api.create_handler("H2").at(HandlerTiming.PRE_PROCESSING)
        .with_priority(20).do(lambda ctx: order.append("H2") or {}))
    conv_id, _ = api.start_conversation()
    api.converse("test", conv_id)
    assert order == ["H1", "H2"]
```

## Handlers in Extension Packages

- **Agents**: POST_TRANSITION executes tools, PRE_TRANSITION enforces budgets, CONTEXT_UPDATE checks HITL approval
- **Reasoning**: Validation, tracing, context pruning, retry limiting handlers
- **Monitor**: Registers at every timing point but POST_TRANSITION (priority 9999) as pure observers -- returns `{}`, never modifies state
- **Workflows**: Manages step execution directly via async pipeline; ConversationStep has its own handler system

## Next steps

- [Testing](testing.md) shows how to test a handler with a scripted model.
- The [API Reference](api_reference.md) lists `HandlerBuilder`, `HandlerTiming` and `HandlerErrorMode`.
- [Architecture](architecture.md) shows where the handler points sit in a turn.
