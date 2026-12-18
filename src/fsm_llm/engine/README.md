# engine

This folder (`src/fsm_llm/engine/`) is the runtime of the `fsm_llm` Python package. It takes an FSM definition (a JSON description of the states a conversation can be in and the rules for moving between them) and runs conversations on it with a language model.

## What it is for

A state machine on paper does nothing by itself. Something has to read the user's message, ask the model to extract data, pick the next state, write the reply, and undo all of it if the turn fails. Something also has to keep many conversations apart, stack one FSM on top of another, run tools, wait for outside events, and bring a conversation back after a restart. That is this folder. Most programs touch it through one class, `fsm_llm.API`. Schema models and validation live below it in `fsm_llm.core`, and model calls go through `fsm_llm.llm`.

## How it works

The work is split into layers. Each box is a subfolder.

```text
              your code: API.converse(message, conversation_id)
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │ api/                            │
                  │ FSM stack, run loops, sessions, │
                  │ fork and resume                 │
                  └─────────────────────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │ fsm/                            │
                  │ FSMManager: one turn at a time  │
                  │ per conversation, turn budgets  │
                  └─────────────────────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │ turn/ Pass 1, first half        │
                  │ asks kinds/ for the executor of │
                  │ the current state               │
                  └─────────────────────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │ kinds/                          │
                  │ extract data or write a record: │
                  │ conversation, llm, call,        │
                  │ parallel, wait                  │
                  └─────────────────────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │ turn/ Pass 1, second half       │
                  │ commit the data, pick a         │
                  │ transition, move; the new       │
                  │ state's executor runs again     │
                  └─────────────────────────────────┘
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │ turn/ Pass 2                    │
                  │ write the reply                 │
                  └─────────────────────────────────┘
                                   │
                                   ▼
                        the turn has committed
                                   │
                                   ▼
                  ┌─────────────────────────────────┐
                  │ api/ settle                     │
                  │ call: run a tool or a child FSM │
                  │ parallel: run and join branches │
                  │ wait: take a queued notice      │
                  └─────────────────────────────────┘
                                   │
                                   ▼
                                 reply
```

`call`, `parallel` and `wait` states work in two steps. During the turn they only write a record saying what should happen. The real work ("settle") runs after the turn has committed, so a failed turn leaves no tool call behind.

`executables/` sits on top of all of this. It wraps an FSM, or a piece of Python code, as something you run by id and get a result from, and its `Runner` hosts runs that stop, wait and continue later.

## Subfolders

- `api/` - the `API` class: conversations, `push_fsm`/`pop_fsm`, `run_until_terminal`, notices, approvals for gated tools, sessions, `fork`, `resume`.
- `fsm/` - `FSMManager`: which conversations exist, the per-conversation lock (`TurnGate`), lifetime turn budgets, the definition cache.
- `turn/` - `MessagePipeline`: the body of one turn, with its rollback rules and handler hooks.
- `kinds/` - one executor per state kind, plus the interfaces through which a state reaches tools and child FSMs.
- `executables/` - `ExecutableRegistry` (load and serve executables by id) and `Runner` (host resumable and background runs).

## Files

- `classification.py` - `Classifier` and `HierarchicalClassifier`: ask a model which of a fixed set of intents a message matches. The turn uses `Classifier` for ties between transitions; both also work on their own.
- `intent_router.py` - `IntentRouter`: maps a classification result to a handler function you register. The function takes the user message and the extracted entities (the type is `fsm_llm.HandlerFn`).
- `context.py` - `RunContext`, `RunBudget`, `CancelToken`: the model, log, limits and cancel switch of one run or a tree of runs.
- `events.py` - builds the state snapshots and the turn start and end records for the opt-in event log.
- `session.py` - `SessionState`, `SessionStore`, `FileSessionStore` (one JSON file per session) and `EventLogSessionStore` (read a session back from the event log).
- `roles.py` - `RoleCatalog`: the host's real model connections, tools and approvers behind the names a definition's roles use.
- `okf_bridge.py` - `create_okf_handler`: a handler that puts short summaries from an Open Knowledge Format bundle (a folder of knowledge documents) into a conversation's context.
- `__init__.py` - empty. Import names from their modules, or the common ones from `fsm_llm`.

## How to use it

This runs as is. Both states reply with fixed text (`say`), so no model is called, but `API` still needs a model name. It writes a `sessions/` folder in the working directory.

```python
from fsm_llm import API, FileSessionStore

definition = {
    "name": "hello",
    "description": "Two states with fixed replies",
    "initial_state": "start",
    "states": {
        "start": {
            "id": "start",
            "description": "Greet",
            "purpose": "Greet the user",
            "say": "Hi.",
            "transitions": [{"target_state": "done", "description": "Finish"}],
        },
        "done": {
            "id": "done",
            "description": "End",
            "purpose": "Say goodbye",
            "say": "Bye.",
        },
    },
}

store = FileSessionStore("./sessions")
with API.from_definition(
    definition, model="openai/gpt-4o-mini", session_store=store
) as api:
    conversation_id, greeting = api.start_conversation()
    print(greeting)                                   # Hi.
    print(api.converse("ok", conversation_id))        # Bye.
    print(api.get_current_state(conversation_id))     # done
    print(store.load(conversation_id).current_state)  # done
```

## Things to know

- There is no default model. Pass `model=`, set `LLM_MODEL`, or pass `llm_interface=`.
- One turn runs on a conversation at a time. A second turn on a busy conversation is refused with `FSMError`; it does not queue.
- How much a failure undoes depends on where it lands. An ordinary exception in Pass 1 keeps what Pass 1 had already committed. A failure in Pass 2, a cancel or a `KeyboardInterrupt` undoes the whole turn. Side effects of handlers that already ran are never undone.
- A tool that needs approval runs from a `call` state only if the host's approver lets it. A `parallel` state asks the approver about each such branch.
- A tool or fan-out that started and whose end was never recorded (crash, cancel) is not run again. It ends as `run_lost`.
- `FileSessionStore` saves the root FSM of a conversation only. `fork` and `resume` rebuild the whole stack and need `event_log=`.
- Session files hold the full context, including values that are hidden from prompts. Keep the session directory and the event log directory private.
- `RunContext`, `EventLogSessionStore`, the executables and `create_okf_handler` are imported by module name, for example `from fsm_llm.engine.context import RunContext`.
- The code has many `# DECISION` comments. They record what not to do. Read the ones near a line before you change it.
