# engine/fsm

This is `src/fsm_llm/engine/fsm/`, a part of the `fsm_llm` Python package. It holds `FSMManager`, the class that keeps track of running conversations with a finite state machine (FSM) and makes sure only one turn runs on a conversation at a time.

## What it is for

An FSM here is a JSON-defined set of states that an LLM conversation moves through. Many conversations can be open at once, from several threads or several asyncio tasks. This module owns the bookkeeping: which conversations exist, what state each is in, who may touch it right now, and how many turns it is still allowed. It also caches loaded FSM definitions. It does not do the LLM work itself: extraction, transitions and reply writing are done by `MessagePipeline` in `fsm_llm.engine.turn`, which this class creates and calls. Most applications use the higher-level `fsm_llm.API`, which wraps an `FSMManager`.

## How it works

A turn is one step of a conversation: either a user message (`process_message`) or a step with no message (`advance`). Each has a streaming form and an async form.

```text
         process_message(conversation_id, "hi")
                          │
                          ▼
             ┌─────────────────────────┐
             │ claim the conversation  │  already busy: FSMError
             │ TurnGate + turn budget  │  budget spent:
             └─────────────────────────┘  RunBudgetExceededError
                          │
                          ▼
             ┌─────────────────────────┐
             │ state is terminal?      │  yes: FSMError
             │ else add user message   │
             └─────────────────────────┘
                          │
                          ▼
             ┌─────────────────────────┐
             │ MessagePipeline         │  on an error: pop the user
             │ extract, move, reply    │  message, run ERROR handlers
             └─────────────────────────┘
                          │
                          ▼
             ┌─────────────────────────┐
             │ release the gate        │
             │ (always, in a finally)  │
             └─────────────────────────┘
                          │
                          ▼
                     reply (str)
```

The gate is a custom lock called `TurnGate`. A normal Python lock belongs to a thread, but all asyncio tasks of one event loop share a thread. `TurnGate` belongs to a "ticket" stored in a `ContextVar` instead. A sibling task (one the turn did not create) has no ticket, so it cannot slip into a running turn even though it shares the thread. A child task created inside the turn inherits the ticket and can re-enter the gate, for example to read the conversation.

## Files

- `__init__.py` - exports `FSMManager` and `with_conversation_context`.
- `manager.py` - `FSMManager` itself: constructor, definition cache (LRU), ending, detaching, context updates.
- `starts.py` - starting a conversation: register it, apply the initial state's arrival effects, run START handlers, write the greeting, clean up if any of that fails.
- `turns.py` - running a turn or a streamed turn: claim, event-log turn boundary, error handling, release.
- `snapshots.py` - reading a conversation safely: data, state, history, one-shot snapshots for saving, and seeding a restored conversation.
- `gate.py` - `TurnGate`, the per-conversation re-entrant lock.
- `budget.py` - the lifetime turn budget (`max_steps`, `max_seconds`) and the validators for limits.
- `helpers.py` - the filter that drops internal keys from returned data, the logger decorator, the mapping of an unexpected turn failure to `FSMError`, and the conversation lookup.

## How to use it

This runs offline, with a scripted stand-in for the model:

```python
from fsm_llm import FSMManager
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.testing import ScriptedLLM

definition = FSMDefinition.model_validate(
    {
        "name": "demo",
        "description": "Two-state demo",
        "initial_state": "start",
        "states": {
            "start": {
                "id": "start",
                "description": "Start",
                "purpose": "Say hello",
                "response_instructions": "Greet the user",
                "transitions": [{"target_state": "end", "description": "Finish"}],
            },
            "end": {
                "id": "end",
                "description": "End",
                "purpose": "Say goodbye",
                "response_instructions": "Say goodbye",
            },
        },
    }
)

manager = FSMManager(
    fsm_loader=lambda fsm_id: definition,
    llm_interface=ScriptedLLM(
        extraction_data={}, responses={"start": "Hello", "end": "Goodbye"}
    ),
)

conversation_id, greeting = manager.start_conversation("demo", max_steps=10)
print(greeting)                                            # Hello
print(manager.process_message(conversation_id, "hi"))      # Goodbye
print(manager.get_conversation_state(conversation_id))     # end
print(manager.has_conversation_ended(conversation_id))     # True
manager.end_conversation(conversation_id)
```

## Things to know

- `llm_interface` is required. `max_fsm_cache_size` must be at least 1 (default 64).
- A second turn on a busy conversation is refused with `FSMError`. It does not wait in line.
- A read such as `get_conversation_data` from an unrelated thread waits for the running turn. The same read from a sibling task on the turn's event loop raises `ConversationBusyError` at once. A child task of the turn (or a `to_thread` worker it starts) inherits the gate ticket and reads without waiting or raising.
- `end_conversation` waits at most 30 seconds for a running turn, then raises `ConversationBusyError` and ends nothing.
- A turn budget counts every claimed turn, including ones that later fail. The greeting is not counted. The count lives in memory only and `seed_restored_conversation` does not restore one.
- `get_conversation_data` drops keys with internal prefixes (such as `_`). `get_complete_conversation` and `copy_raw_context_data` do not, so their output is not safe to show to a user as it is.
- A stream claims its conversation at the first iteration, not when it is created, and holds it until the generator finishes or is closed.
