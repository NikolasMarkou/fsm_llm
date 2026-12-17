# conversation

This package is Pass 1 for the ordinary `conversation` state of an FSM-LLM state machine. It lives in `src/fsm_llm/engine/kinds/conversation/` and turns a user message into data values that the engine stores in the conversation's context (the key-value data of one conversation).

## What it is for

FSM-LLM runs a chatbot as a finite state machine: a set of states with rules for moving between them. A turn has two passes. Pass 1 reads data out of the user's message, and Pass 2 writes the reply. This package is the reading part for states of kind `conversation` (the default kind). It decides which keys to ask the model for, makes the model calls, checks and converts the answers, and decides which bulk answers may replace a value that is already stored. It also runs a second extraction right after a transition fires, for the state the transition leads to. That can be a new state or, on a self-loop (a transition from a state to itself), the same one.

## How it works

A state can ask for data in three ways, called channels here:

- Field extraction: one model call per named key, with type conversion and validation rules.
- Classification: one classifier call per entry that picks one intent from a fixed list.
- Bulk extraction: one model call that pulls out whatever the state's `extraction_instructions` describe.

```text
         user message (str, or None for a turn with no message)
                              │
                              ▼
               ┌────────────────────────────┐
               │ ConversationExecutor       │
               │ .extract / .aextract       │
               └────────────────────────────┘
                              │
          any field or classification to run?
              ┌───────────────┴───────────────┐
              ▼ yes                           ▼ no
 ┌─────────────────────────┐     ┌─────────────────────────┐
 │ 1. unset fields         │     │ one bulk call, only if  │
 │ 2. classifications,     │     │ the state has           │
 │    set or not           │     │ extraction_instructions │
 │ 3. retry missing        │     │ fills unset keys only   │
 │    required keys        │     └─────────────────────────┘
 │ 4. bulk call, if there  │                  │
 │    are instructions     │                  │
 └─────────────────────────┘                  │
              │                               │
              └───────────────┬───────────────┘
                              ▼
               DataExtractionResponse
               (the turn code commits it and picks a transition)
                              │  only if a transition fired
                              │  (a self-loop counts)
                              ▼
               ┌────────────────────────────┐
               │ .after_transition          │
               │ fill what the target state │
               │ needs from the same message│
               └────────────────────────────┘
```

The executor object is shared by the whole process and holds no state. Each call builds a short-lived `ConversationPass1` around the calling pipeline, which supplies the LLM interface, prompt builders, classifier and handlers.

## Files

- `__init__.py` - exports `ConversationExecutor` and nothing else.
- `executor.py` - `ConversationExecutor` (the registered executor) and `ConversationPass1` (all the mixins combined, bound to one pipeline).
- `extraction.py` - the main Pass 1 flow: field pass, classification, retries, additive bulk pass, and the rule for when a bulk value may overwrite a stored one.
- `bulk.py` - the single bulk model call and the filter on what it may return.
- `fields.py` - builds field configs from a state, makes the per-field calls, validates and converts the values.
- `classification.py` - runs a state's `classification_extractions` and records each result.
- `post_transition.py` - the extraction that runs in the new state after a transition.
- `surface.py` - type declarations shared by the mixins. Empty at run time.

## How to use it

Normally you do not call this package. `fsm_llm.API` runs it for every conversation state. To see which fields a state would extract, without any model call:

```python
from fsm_llm.core.definitions import State
from fsm_llm.engine.kinds.conversation.executor import ConversationPass1

state = State(
    id="ask",
    description="Collect the name",
    purpose="Learn who the user is",
    required_context_keys=["user_name"],
    extraction_instructions="The name the user gives.",
)
for config in ConversationPass1._build_field_configs_from_state(state):
    print(config.field_name, config.field_type, config.required)
# user_name any True
```

To run its main tests, from the git root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_bulk_extraction.py \
  tests/test_fsm_llm/test_bulk_verdict.py \
  tests/test_fsm_llm/test_multipass_extraction.py \
  tests/test_fsm_llm/test_typed_field_extraction.py \
  tests/test_fsm_llm/test_extraction_retry_seed.py \
  tests/test_fsm_llm/test_classification_extractions.py \
  tests/test_fsm_llm/test_executors.py
```

## Things to know

- Whether a stored value is safe from extraction depends on the channel:
  - Field extraction skips a key whose value is not `None`, no matter who set it. In an agent-managed conversation (context holds `agent_trace`) an empty `[]` or `{}` counts as unset, so even one seeded by a handler is extracted again.
  - A state's `classification_extractions` run on every Pass 1 and do not check whether the key is already set. A stored result overwrites the current value, including one set by a handler or by the host.
  - A bulk call fills unset keys. It may replace a set value only outside agent-managed conversations, on a turn with a user message, for a key that has a field config and whose value still matches the digest (a short hash) of what the engine itself extracted before.
- The pass after a transition asks for the target state's field keys that are absent or `None`, on a self-loop too. It classifies (again only absent or `None` keys) and re-runs a revisited state's whole extraction only when the state changed.
- Keys listed in the definition's `handler_only_keys` get no field or bulk extraction. A classification entry can still set such a key. A state's framework result key is closed to all three channels.
- A failed field call or bulk call does not fail the turn. During Pass 1, a `ClassificationError` fails the turn only when the entry is `required`. In the pass after a transition it is logged and swallowed either way.
- A non-fallback intent below its confidence threshold is discarded. The fallback intent is stored at any confidence.
- Agent-managed conversations skip the post-transition extraction.
- After a transition the new state is already committed. If a handler raises `HandlerExecutionError` there, the error propagates but the transition is not undone.
