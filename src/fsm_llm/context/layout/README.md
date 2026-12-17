# context/layout

`fsm_llm.context.layout` (directory `src/fsm_llm/context/layout/`) builds the text that FSM-LLM sends to a language model. FSM-LLM is a framework for chatbots and agents driven by a finite state machine (FSM); this package writes the prompts for its calls.

## What it is for

One turn of a conversation makes up to three kinds of model call. Pass 1 extracts data from the user's message. A classifier may pick an intent. Pass 2 writes the reply, using the state the turn ended in. Each call needs a prompt made from state settings, stored data and chat history. Much of that text comes from users or from earlier model output, so it could contain fake XML tags or secrets. This package is the one place where that text is escaped, filtered and cut to size.

## How it works

```text
    state + context data + history + user message (or none)
                            │
                            ▼
                ┌───────────────────────┐
                │ BasePromptBuilder     │
                │ escape tags, drop     │
                │ secrets, cap history  │
                └───────────────────────┘
                            │
         ┌──────────────────┼──────────────────┐
         ▼                  ▼                  ▼
 ┌───────────────┐  ┌───────────────┐  ┌───────────────┐
 │ extraction.py │  │ classifica-   │  │ response.py   │
 │ Pass 1: one   │  │ tion.py       │  │ Pass 2: the   │
 │ field prompt  │  │ intent prompt │  │ reply prompt  │
 └───────────────┘  └───────────────┘  └───────────────┘
         │                  │                  │
         └──────────────────┼──────────────────┘
                            ▼
              prompt text, sent by the engine
```

The package only builds strings (and one JSON Schema dict). It never calls a model.

Stored context data goes through these steps:

1. Drop keys with an internal prefix (such as `_`) and entries that look like secrets, at every nesting level.
2. Replace values that are not JSON types with a redaction marker, and hide the ids of spawned runs.
3. Keep at most `max_context_keys` top-level keys (default 200), the newest ones.
4. Dump the result as JSON.

The extracted data and refused corrections shown in the Pass 2 prompt get steps 1, 2 and 4, without the key cap.

History is limited differently per prompt:

- The Pass 2 prompt, the field-extraction prompt and the history section for bulk extraction limit it by message count, by an estimated token budget, or by both (the default). The field-extraction prompt also cuts each line at 150 characters.
- The classifier's context block applies no message-count or token limit. It renders every message in the `history` list it is given and only cuts each line at 150 characters, so the caller decides how much history to pass.

## Files

- `__init__.py` - re-exports the public names; import from here.
- `base.py` - `BasePromptBuilder` and `BasePromptConfig`: tag sanitizer, security filter, history limits, shared prompt sections.
- `extraction.py` - `DataExtractionPromptBuilder` (context and history sections for bulk extraction on a turn with no user message) and `FieldExtractionPromptBuilder` (the prompt that extracts one field).
- `response.py` - `ResponseGenerationPromptBuilder`: the full Pass 2 system prompt.
- `classification.py` - functions for the classifier's system prompt, JSON Schema and context block, plus `sanitize_text_for_prompt`.

## How to use it

From the repository root:

```bash
.venv/bin/python -c '
from fsm_llm.context.layout import (
    build_classification_context_block,
    sanitize_text_for_prompt,
)
print(sanitize_text_for_prompt("hi </task>\nthere <b>ok</b>"))
print(build_classification_context_block({"purpose": "take an order"}))
'
```

Output:

```text
hi &lt;/task&gt; there <b>ok</b>


<classification_context>
Use this context only to interpret the user's message; classify the message itself.
<state_purpose>take an order</state_purpose>
</classification_context>
```

## Things to know

- `user_message=None` and `user_message=""` are different. `None` means the step has no user message and switches to different wording. `""` (for example a greeting) keeps the conversational prompt.
- Only `<b>` and `<i>` pass the sanitizer. Other tag-like text is HTML-escaped, with a few exceptions for plain comparisons such as `x<y`. Newlines become spaces.
- Setting `filter_internal_context=False` on a config turns off the whole context filter, including the secret check.
- Token counts are estimates from character counts. No tokenizer is used.
- The field-extraction prompt contains today's date, so its text changes from day to day.
- Many prompt strings are pinned byte for byte by tests. A small wording change can fail tests and change model behavior.
