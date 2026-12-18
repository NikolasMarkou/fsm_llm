# kinds

This package decides what a state of an FSM-LLM state machine does in Pass 1 of a turn. It lives in `src/fsm_llm/engine/kinds/`, below the turn pipeline (`engine/turn/`) and the public `API` (`engine/api/`).

## What it is for

FSM-LLM runs a conversation as a finite state machine. Each turn has two passes: Pass 1 gathers data and picks a transition, Pass 2 writes the reply. Not every state gathers data the same way, so each state has a kind, and each kind has an executor: an object that does that kind's Pass 1. The turn code asks this package for the executor and calls it, so it never has to know the kinds itself. The package also holds the interfaces through which a state reaches other graphs or tools without importing the packages that own them.

## How it works

There are five kinds:

- `conversation` (the default): model calls that extract fields, classify intents and pull out bulk data from the user's message.
- `llm`: one `complete` model call over a message list that the host keeps in the context.
- `call`: run one named target, either a child state machine (a "frame") or a tool (a "primitive"). No model call here.
- `parallel`: apply several tools at once, or start several runs, and join the results. No model call here.
- `wait`: stop until a notice (a message sent with `API.notify`) arrives. No model call here.

The last three work in two steps. Pass 1 only decides and writes a record into the context, marked `running` or `failed`. After the turn has committed, a step called `settle` in `engine/api/` does the real work. If the turn rolls back, the record rolls back with it and nothing has run.

```text
                 engine/turn/pass1.py
                 (current state of the conversation)
                                │
                                ▼
                    ┌──────────────────────┐
                    │ executor_for(state)  │
                    │ registry.py          │
                    └──────────────────────┘
                                │
          ┌─────────────────────┼─────────────────────┐
          ▼                     ▼                     ▼
 ┌─────────────────┐   ┌─────────────────┐   ┌─────────────────┐
 │ conversation    │   │ llm             │   │ call, parallel, │
 │ extraction      │   │ one complete()  │   │ wait            │
 │ model calls     │   │ model call      │   │ no model call   │
 └─────────────────┘   └─────────────────┘   └─────────────────┘
          │                     │                     │
          │                     │            running or failed
          │                     │                  record
          └─────────────────────┼─────────────────────┘
                                ▼
                    DataExtractionResponse
                    committed by the turn
                                │
                                ▼  call, parallel, wait only
                    ┌──────────────────────┐
                    │ settle, engine/api/  │
                    │ push, run or take a  │
                    │ notice               │
                    └──────────────────────┘
```

After a transition into a new state, the turn also calls `after_transition` on the new state's executor (not for agent-managed conversations, whose context holds `agent_trace`). A `conversation` state uses it to extract what it needs from the same message. A `call`, `parallel` or `wait` state uses it to write its record right away. An `llm` state does nothing until the next turn.

### The conversation kind

A `conversation` state can ask for data in three ways, called channels:

- Field extraction: one model call per named key, with type conversion and validation rules.
- Classification: one classifier call per `classification_extractions` entry, picking one intent from a fixed list.
- Bulk extraction: one model call that pulls out whatever the state's `extraction_instructions` describe.

With any field or classification to run, the order is: unset fields, then classifications, then a retry of missing required keys, then the bulk call if the state has instructions. With none, only the bulk call runs, and only for unset keys. A bulk value may replace an already stored one only outside agent-managed conversations, on a turn with a user message, for a key with a field config whose stored value still matches a short hash of what the engine itself extracted earlier. The executor object is shared by the whole process and holds no state: each call builds a short-lived `ConversationPass1` around the calling pipeline.

## Files

- `__init__.py` - package contract and the exported names (`executor_for`, `register_executor`, `check_executors`, `StateExecutor` and three executor classes).
- `base.py` - `StateExecutor`, its async-first bases and `RecordExecutor`, the shared logic of `call`, `parallel` and `wait`.
- `registry.py` - the table from kind name to executor, the `executors=` argument check and the lookup.
- `services.py` - the list of things an executor may ask of the turn pipeline, as a `Protocol`.
- `conversation/` - Pass 1 of the `conversation` kind. Its one export is `ConversationExecutor`. Inside: `executor.py` (the executor and `ConversationPass1`, which combines the mixins), `extraction.py` (the main flow and the overwrite rule), `fields.py` (field configs, per-field calls, validation), `bulk.py` (the bulk call), `classification.py`, `post_transition.py` (extraction in the new state after a transition) and `surface.py` (type declarations only).
- `llm.py` - `LLMExecutor`, the `llm` kind.
- `call.py` - `CallExecutor`, the `call` kind: picks and resolves the target, writes a request or a refusal.
- `call_records.py` - builds, checks, caps and commits the records of `call` and `parallel` states.
- `call_inputs.py` - reads the declared inputs of a call, and filters which keys a caller may hand to a child graph, an agent run or a remote agent.
- `parallel.py` - `ParallelExecutor`, plus `branch_plan`, which derives the branches of a `parallel` state.
- `wait.py` - `WaitExecutor`, plus the clock helpers for a wait with a timeout.
- `targets.py` - how a state names something to run by id: `TargetResolver`, `ResolvedTarget`, `ResolvedPrimitive`.
- `primitives.py` - tools as call targets: the `ToolSource` interface, name resolution, input schema check, narrowing to an allow-list.
- `frames.py` - types for a child frame that brings its own tools, budget and result logic (a configured agent, or the compile run of `fsm_llm.synthesis`).
- `bindings.py` - `FrameBindings`, what each open child frame carries: its program, its ambient role and its evaluated-graph bound.
- `records.py` - helpers shared with the turn code: value digests, classification records, the agent-managed test.

## How to use it

Most code never calls this package: `fsm_llm.API` does. To see which executor a state gets, with no model call:

```python
from fsm_llm.core.definitions import State
from fsm_llm.engine.kinds import executor_for

plain = State(id="ask", description="Ask for a name", purpose="Learn the name")
model = State(
    id="draft",
    description="Draft a line",
    purpose="One model call",
    llm={"plain": True},
    transitions=[{"target_state": "done", "description": "Drafted"}],
)
for state in (plain, model):
    print(state.id, type(executor_for(state)).__name__)
# ask ConversationExecutor
# draft LLMExecutor
```

To replace the executor of a kind for one engine, pass `executors={"conversation": my_executor}` to `API`, `FSMManager` or `MessagePipeline`. `register_executor(kind_name, executor)` changes it for the whole process.

To run some of the tests, from the git root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_executors.py \
  tests/test_fsm_llm/test_executor_map.py \
  tests/test_fsm_llm/test_required_executor.py \
  tests/test_fsm_llm/test_llm_state.py \
  tests/test_fsm_llm/test_call_executor.py \
  tests/test_fsm_llm/test_one_graph_parallel.py \
  tests/test_fsm_llm/test_wait_engine.py \
  tests/test_fsm_llm/test_bulk_extraction.py \
  tests/test_fsm_llm/test_classification_extractions.py
```

## Things to know

- Nothing here is exported from `import fsm_llm`. Import from `fsm_llm.engine.kinds` or from the module that defines a name.
- This package must not import `engine/turn/`, `engine/fsm/`, `engine/api/` or `engine/session.py`. Helpers that both sides need live here.
- A record left by a state is only reused by that same state. Records are stamped with the state id, so two `call` states can share one result key.
- `settle` does not take its instructions from the record. It derives the target and inputs again from the definition and the context.
- A `call` state cannot run a code-backed `pattern` directly. It fails with reason `push_failed`; a configured agent can be registered as a frame target instead.
- A tool that needs human approval is not judged in Pass 1. For a `call` state, the host's approver is asked in `settle`, before the tool starts. A `parallel` state asks the approver about each tool branch; a denied branch is its own failed entry. Only its `aggregate` tool is refused when flagged.
- A custom executor that only implements the sync `extract` works for async callers too, on a worker thread. A cancelled await does not stop that thread, and it may still write into the conversation.
- Conversation extraction does not fail the turn when one field or bulk call fails (a warning is logged). A classification that fails fails Pass 1 only when its entry is `required`.
- A classification entry runs on every Pass 1 and its result overwrites the stored value, even one set by a handler. Field extraction skips any key that already has a value.
