# engine/api

This folder (`src/fsm_llm/engine/api/`) holds `API`, the main class a program uses to run a conversation with the FSM-LLM framework. An FSM (finite state machine) is a JSON description of the states a conversation can be in and the rules for moving between them.

## What it is for

The layers below this folder know how to run one turn: read the user's message, extract data, pick the next state and write a reply. This folder adds everything around that turn. It starts and ends conversations, runs several steps in a row, and stacks one FSM on top of another. It applies `call`, `parallel` and `wait` states after a turn has committed (running a tool, pushing a child FSM, starting a background run, taking a queued notice). It also saves sessions, and can fork or resume a conversation from an event log (an append-only file of what happened).

## How it works

`API` is a small shell class (`conversation.py`) built from mixins, one per concern. A normal turn goes like this:

```text
        api.converse(message, conversation_id)
                        │
                        ▼
             ┌────────────────────┐
             │ settle (start)     │
             │ finish work left   │
             │ by an earlier turn │
             └────────────────────┘
                        │
                        ▼
             ┌────────────────────┐
             │ FSMManager turn    │
             │ on the top frame   │
             │ of the FSM stack   │
             └────────────────────┘
                        │
                        ▼
             auto-save the session
                        │
                        ▼
             ┌────────────────────┐
             │ settle (end)       │
             │ apply the state's  │
             │ running record     │
             └────────────────────┘
                        │
       ┌────────────────┼────────────────┐
       ▼                ▼                ▼
 ┌────────────┐   ┌────────────┐   ┌────────────┐
 │ call       │   │ parallel   │   │ wait       │
 │ run a tool │   │ run tools  │   │ take a     │
 │ push FSM   │   │ or join    │   │ queued     │
 │ or spawn   │   │ child runs │   │ notice     │
 └────────────┘   └────────────┘   └────────────┘
       │                │                │
       └────────────────┼────────────────┘
                        ▼
         reply (plus greetings of pushed FSMs)
```

The state itself only decides what should happen and writes a "running" record into the context. `settle` does the work after the turn committed, so a turn that rolls back leaves no tool call or pushed FSM behind.

Each conversation has a stack of frames. The root FSM is at the bottom and a pushed FSM is on top. Messages always go to the top frame.

## Files

The class and its mixins:

- `conversation.py` - `API` itself: constructor, factories, `close`.
- `turn_entries.py` - `start_conversation`, `converse`, `advance`, their streams and async versions.
- `run.py` - `run_until_terminal` and its stream: steps with no user message, under step and time budgets.
- `suspension.py` - how a run loop notices it is waiting or standing still.
- `notices.py` - `notify`, `get_suspension`, the notice inbox and the work of a `wait` state.
- `notice_payload.py` - labels the text of a notice that another run sent as untrusted.
- `stack.py` - `push_fsm`, `pop_fsm`, `update_context`, the context merge on pop.
- `push_support.py` - depth check, a child's starting context, cleanup of a failed push.
- `lifecycle.py` - getters, `end_conversation`, `detach`, the idle sweep.
- `sessions.py` - `save_session`, `load_session`, `restore_session`.
- `forks.py` - `fork` and `resume` from the event log.
- `registration.py` - handler registration.

The work done by `settle`:

- `calls.py` - `settle` itself and the pop of a finished call child.
- `call_push.py` - decides how a running record is applied and pushes a call child.
- `pop_outcome.py` - what a finished child hands back to its parent.
- `primitive_run.py` - a tool applied in place by a `call` state.
- `primitive_approval.py` - asks the host's approver before a gated tool runs.
- `parallel_run.py` - a `parallel` state whose branches are tools.
- `parallel_spawn.py` - a `parallel` state whose branches are runs of their own.
- `spawn_run.py` - a `call` state with `spawn: true` (a background run hosted by a `Runner`).
- `eval_run.py` - a `call` state whose target graph is a value in the context.
- `frames.py` - child frames that carry their own tools and result logic, such as a configured agent.
- `role_frames.py` - the role (persona, tool limits, approver) a `call` state gives its child.
- `settle_site.py` - guarded writes for the records settle writes in place, and the checks that settle pushes or pops the frame it meant to.

Support:

- `events.py` - everything written to the opt-in event log.
- `team_memory.py` - memory shared by a tree of runs, stored in the event log.
- `frame_stacks.py` - locked reads and changes of the frame stacks.
- `ledger.py` - cleanup when frames are dropped, and the count of pushes in flight.
- `budget.py` - which lifetime turn limits a new conversation or frame gets.
- `helpers.py` - error wrapping, definition checks, run-context adoption.
- `chat_calls.py` - `finish_calls`, used by the `fsm-llm` CLI and the monitor to run call children inside a chat.
- `surface.py` - type declarations shared by the mixins (mypy only).
- `__init__.py` - re-exports `API`, `FSMStackFrame`, `ContextMergeStrategy` and a few helpers.

## How to use it

This runs as is. Both states reply with fixed text (`say`), so no model is called, but `API` still needs a model name to build its interface.

```python
from fsm_llm import API

definition = {
    "name": "Hello",
    "description": "Two scripted states, no model call",
    "initial_state": "start",
    "states": {
        "start": {
            "id": "start",
            "description": "Greet",
            "purpose": "Greet the user",
            "say": "Hi. Send anything to finish.",
            "transitions": [{"target_state": "done", "description": "Always"}],
        },
        "done": {
            "id": "done",
            "description": "End",
            "purpose": "Say goodbye",
            "say": "Goodbye.",
        },
    },
}

with API.from_definition(definition, model="openai/gpt-4o-mini") as api:
    conversation_id, greeting = api.start_conversation()
    print(greeting)                                   # Hi. Send anything to finish.
    print(api.converse("ok", conversation_id))        # Goodbye.
    print(api.get_current_state(conversation_id))     # done
    print(api.has_conversation_ended(conversation_id))  # True
```

## Things to know

- There is no default model. Pass `model=`, set `LLM_MODEL`, or pass `llm_interface=`. No LLM setting may be passed beside `llm_interface=`.
- Only these methods have an async twin (same name with an `a` prefix): `start_conversation`, `converse`, `advance`, `converse_stream`, `advance_stream`, `run_until_terminal`, `run_until_terminal_stream`, `push_fsm` and `notify`. For them the sync method is a thin wrapper over the async one. The rest (getters, `pop_fsm`, `update_context`, `end_conversation`, sessions, `fork`, `resume`) are sync only.
- A definition with `call` states needs `targets=` or `tools=` (or a `context=` that supplies them).
- For a tool that a `call` state applies in place: a tool marked as needing approval is refused when no approver covers the call. With an approver that has only a callback, the callback is asked and only `True` runs the tool. With an approver that has a policy, the policy decides whether to ask at all: if it says no ask is needed, that approver lets the flagged tool run without one. The approver is usually `API(approver=)`, but a child frame with its own program (such as a configured agent) uses its own, and a role on a `call` state can add one more that must also agree.
- A `parallel` state asks the approver about each tool branch, one after another. A branch it denies is its own failed entry and the other branches run; a pending answer suspends the state and the next entry asks again. The `aggregate` tool is not asked about: if it is flagged, or an approver with a policy applies, the state ends `failed/approval_required`. Branches that are runs are not asked.
- The stack depth is capped at 10 frames (`DEFAULT_MAX_STACK_DEPTH`).
- A tool or parallel fan-out that started and whose end was never recorded (crash, cancel) is ended as `run_lost`. It is not run again.
- `save_session` saves the root frame only. `fork` and `resume` rebuild the whole stack and need `event_log=`.
- `run_until_terminal` can return before the conversation ends: after 3 steps that change nothing (`dwell_steps`), or while it waits for a notice or an approval.
- Notices are JSON data, at most 100000 characters each and 100 queued per conversation.
- One `settle` call does at most 40 steps (4 times the stack depth cap), each step one push, one pop or one record written. A second caller that tries to settle the same conversation at the same moment gets an `FSMError`, except the end-of-turn settle, `notify` and the run loop's waiting check, which ask the holder to look again instead.
- A chat program that wants `call` children to run on their own after each message can call `finish_calls(api, conversation_id, reply)` from `chat_calls.py`: it runs a pushed child with `run_until_terminal` (up to 50 steps) and hands the turn back to the user when the child waits for them.
- `API(context=)` takes an object that supplies the model interface, event log, target resolver, cancel token and run budget. A value given both by keyword and by the context is a `ValueError`.
