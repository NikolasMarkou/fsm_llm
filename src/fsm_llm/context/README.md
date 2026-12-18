# context

`fsm_llm.context` (directory `src/fsm_llm/context/`) is the part of FSM-LLM that manages conversation data: it cleans it, clears it, writes it safely and turns it into prompt text. FSM-LLM is a framework for chatbots and agents driven by a finite state machine (FSM) and a language model.

## What it is for

A conversation keeps a dictionary called the context, holding values such as `name` or `order_id`, plus the chat history. Some of that data is private to the framework (keys starting with `_`, for example), some may look like a password, and some comes from users or models and cannot be trusted. It also grows over time. This package holds the shared rules for dropping or redacting such values, for clearing stale keys, and for undoing a write when a handler fails. A handler is host code that runs at set points of a turn. The `layout/` subpackage uses the context and history to build the prompts.

## How it works

One turn has two passes: Pass 1 extracts data from the user's message, and Pass 2 writes the reply. This package is called at several points by the engine in `src/fsm_llm/engine/`.

```text
          values extracted from the user's message (dict)
                               │
                               ▼
                 ┌──────────────────────────┐
                 │ clean_context_keys       │
                 │ compactor.py, walks the  │
                 │ data with filtering.py   │
                 └──────────────────────────┘
                               │
                               ▼
                 ┌──────────────────────────┐
                 │ commit_with_key_rollback │     handler raises:
                 │ commit.py, write keys,   │     restore those keys
                 │ then notify handlers     │     and re-raise
                 └──────────────────────────┘
                               │
                               ▼
                 ┌──────────────────────────┐
                 │ layout/ prompt builders  │
                 │ filter, escape, cap,     │
                 │ return prompt text       │
                 └──────────────────────────┘
                               │
                               ▼
                 model call, made by other code
```

There are three different filters, with different jobs:

- `clean_context_keys` cleans data that will be stored. It drops internal keys and `None` values, and only warns about secret-looking keys unless told to strip them.
- `filter_context_tree` is the generic recursive walker underneath it. The caller decides which keys go. It never cuts data short.
- The prompt filter in `layout/base.py` decides what a model may see. It drops internal keys and secret-looking entries, and may truncate very large data.

## Files

- `__init__.py` - re-exports `ContextCompactor`, `clean_context_keys`, `clear_keys_delta`, `commit_with_key_rollback`, `record_cut_off`, `was_cut_off`.
- `commit.py` - context writes: build a "clear these keys" delta, commit with rollback, record that a model reply was cut off at its token limit.
- `compactor.py` - `ContextCompactor` (clear keys every turn or on entering a state, summarize the history) and `clean_context_keys`.
- `filtering.py` - the depth-limited tree filter and the replacement of non-JSON values with `<redacted:TypeName>`. Imported as `fsm_llm.context.filtering`.
- `layout/` - subpackage with the prompt builders: `base.py` (sanitizer, security filter, history limits), `extraction.py` (Pass 1 field prompt and parts of the bulk prompt), `classification.py` (intent classifier prompt and JSON Schema), `response.py` (Pass 2 reply prompt). It only builds text and a schema dict and never calls a model.

## How to use it

From the repository root:

```bash
.venv/bin/python -c '
from fsm_llm.context import clean_context_keys, clear_keys_delta
data = {"name": "Ada", "_trace": 1, "note": None, "user": {"city": "Athens", "_id": 7}}
print(clean_context_keys(data, "demo"))
print(clear_keys_delta(["name", "missing"], data))
'
```

Output:

```text
{'name': 'Ada', 'user': {'city': 'Athens'}}
{'name': None}
```

A delta value of `None` tells the engine to delete that key.

To clear a key on every turn of a real conversation, register a compactor as a handler:

```python
from fsm_llm import ContextCompactor, HandlerTiming

compactor = ContextCompactor(transient_keys={"action_result"})
api.register_handler(  # api is an existing fsm_llm.API
    api.create_handler("compactor")
    .at(HandlerTiming.PRE_PROCESSING)
    .do(compactor.compact)
)
```

## Things to know

- `clean_context_keys` keeps secret-looking entries by default and logs a warning. Pass `strip_forbidden_keys=True` to remove them.
- Containers nested deeper than `MAX_CONTEXT_FILTER_DEPTH` (16) are dropped, and so are reference cycles.
- `commit_with_key_rollback` takes a shallow snapshot. If a handler mutates an existing list or dict in place and then fails, that mutation is not undone.
- `ContextCompactor.summarize` calls a model only if you pass it an `llm_interface`. Without one, or if the call fails, it joins short previews of the messages. It sets `conversation.summary` in place.
- In `layout/`, `user_message=None` (no message this step) and `""` (for example a greeting) select different prompt wording.
- Prompt text from `layout/` is pinned byte for byte by many tests. A small wording change can fail tests.
- This package imports nothing from the engine.
