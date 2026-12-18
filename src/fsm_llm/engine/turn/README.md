# engine/turn

This folder (`src/fsm_llm/engine/turn/`) runs one turn of a conversation in FSM-LLM, a framework where a JSON-defined finite state machine (a set of states and the allowed moves between them) is driven by a language model. It contains one public class, `MessagePipeline`.

## What it is for

A turn has two jobs: decide what the conversation learned and where it goes next, then say something. The first job is called Pass 1 (extract data, pick a transition, move). The second is Pass 2 (write the reply from the state the conversation is now in). This folder runs both in order, for a user message or for a step with no message, streamed or not. It also owns what happens when a turn fails halfway: it puts the conversation back the way it was. It holds no conversations and no conversation locks; the caller (`FSMManager`, in `src/fsm_llm/engine/fsm/`) passes the conversation in as an `FSMInstance` object.

## How it works

```text
        user message (str), or None for a step with no message
                                 │
                                 ▼
                      snapshot the instance
                                 │
                                 ▼
                      PRE_PROCESSING handlers
                                 │
                                 ▼
               ┌───────────────────────────────────┐
               │ Pass 1                            │
               │ state's executor extracts data    │
               │ commit data, CONTEXT_UPDATE hooks │
               └───────────────────────────────────┘
                                 │
                                 ▼
               ┌───────────────────────────────────┐
               │ evaluate transition rules         │
               │ one winner: take it               │
               │ a tie: ask the classifier         │
               │ none passes: stay                 │
               └───────────────────────────────────┘
                                 │
                                 ▼
               ┌───────────────────────────────────┐
               │ state transition, if any          │
               │ PRE_TRANSITION hooks, clear/set,  │
               │ POST_TRANSITION hooks, then       │
               │ extraction for the new state      │
               └───────────────────────────────────┘
                                 │
                                 ▼
                      POST_PROCESSING handlers
                                 │
                                 ▼
               ┌───────────────────────────────────┐
               │ Pass 2                            │
               │ `say` text: no model call         │
               │ silent state: no reply            │
               │ otherwise: one model reply        │
               └───────────────────────────────────┘
                                 │
                                 ▼
              reply text, AdvanceResult, or chunks
```

"Hooks" above are handlers: user code registered to run at a named point of the turn. A "silent" state is one whose `response_instructions` is the empty string. A "tie" is two or more passing transitions at the same lowest priority.

## Files

- `__init__.py` - exports `MessagePipeline`, nothing else.
- `message_pipeline.py` - the class itself: constructor, state lookup, which role and model interface a state uses, and the call into the handler system.
- `driver.py` - the turn bodies: normal and streamed, with or without a message, plus rollback on failure.
- `pass1.py` - Pass 1: run the extraction, commit the data, run the transition step.
- `transitions.py` - rule evaluation, the classifier that breaks ties, and the state change with its rollback.
- `arrival.py` - what happens on entering a state: `clear` keys, `set` keys, the visit counter, and resetting a stale `call`/`parallel`/`wait`/`llm` result.
- `pass2.py` - Pass 2: the reply, the greeting when a conversation starts, the streamed reply, and the context scope filter.
- `events.py` - writes executor, extraction and transition records to the event log when one is on.
- `records.py` - the snapshot used for rollback, the per-turn record and a few small helpers.
- `surface.py` - type declarations shared by the mixin classes, for mypy only.

## How to use it

You normally do not call this folder directly. `fsm_llm.API` builds the pipeline and calls it. This runs a greeting and one full turn, and makes no model call because both states reply with static `say` text:

```python
from fsm_llm import API

definition = {
    "name": "hello",
    "description": "Two states, static replies",
    "initial_state": "start",
    "states": {
        "start": {
            "id": "start",
            "description": "First state",
            "purpose": "Greet",
            "say": "Hi.",
            "transitions": [{"target_state": "end", "description": "Finish"}],
        },
        "end": {
            "id": "end",
            "description": "Last state",
            "purpose": "Say goodbye",
            "say": "Bye.",
        },
    },
}

api = API.from_definition(definition, model="openai/unused")
conversation_id, greeting = api.start_conversation()
print(greeting)  # Hi.
step = api.advance(conversation_id)
print(step.state_before, step.state_after, step.response)  # start end Bye.
```

Tests for this code are in `tests/test_fsm_llm/`, for example:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_pipeline.py tests/test_fsm_llm/test_advance.py
```

## Things to know

- The async method is the real code. Each sync method (`process`, `advance`, the streams) is a thin wrapper over its `a` twin (`aprocess`, `aadvance`, ...). Change the async one.
- Not every failure rolls back the same amount. A failure in Pass 2 or in POST_PROCESSING handlers undoes the whole turn. An ordinary exception in Pass 1 keeps what Pass 1 had already committed. A cancel, `KeyboardInterrupt` or `SystemExit` undoes the whole turn wherever it lands.
- If the reader of a stream stops early, the part of the reply already produced stays in the history. If the stream fails, the partial reply is dropped.
- Side effects of handlers that already ran (an email, a network call) are never undone.
- A tie between transitions that the classifier cannot settle (error, low confidence, "none of these") means the conversation stays in its state.
- A role (a named persona and model override in the FSM definition) can change the model used for extraction and replies. It never changes the model used by the tie-break classifier.
- The pipeline does not remove the user message of a failed turn from the history. The manager that calls it does.
- The code has many `# DECISION` comments. They record rules that were broken before and say what not to do. Read the ones near a line before you change it.
