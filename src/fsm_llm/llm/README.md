# llm

This folder (`src/fsm_llm/llm/`) is the model-calling layer of FSM-LLM, a framework that runs conversations as finite state machines. It defines what a model client must look like (`LLMInterface`) and ships the implementation that talks to real providers through LiteLLM, a Python library with one API for OpenAI, Anthropic, Ollama and others.

## What it is for

A conversation turn needs a model twice: Pass 1 pulls data out of the user's message, and Pass 2 writes the reply. Tool calls, classification and structured output need a model too. The rest of the framework should not care which provider answers, or how messy the answer is. This folder gives it one interface to call, builds and sends the requests, counts them, and turns raw replies into typed responses. It also holds the helpers that deal with real model output: `<think>` blocks, code fences, broken JSON and replies cut off at `max_tokens`.

## How it works

```text
      engine, classifier, agents, other callers of a model
                              │
                              ▼
                  ┌───────────────────────┐
                  │ LLMInterface          │
                  │ interface.py          │
                  │ (abstract contract)   │
                  └───────────────────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │ LiteLLMInterface      │
                  │ providers/            │
                  │ build the request     │  call_types.py, ollama.py
                  └───────────────────────┘
                              │
                              ▼
                  ┌───────────────────────┐
                  │ send to litellm       │  usage.py counts the call
                  │ providers/litellm.py  │  observer.py shows it to
                  └───────────────────────┘  the event log
                              │
                              ▼
                  ┌───────────────────────┐
                  │ read the reply        │
                  │ parsing.py, text.py,  │
                  │ json_extraction.py,   │
                  │ providers/reply.py    │
                  └───────────────────────┘
                              │
                              ▼
           typed response, or LLMResponseError on failure
```

`LLMInterface` has five calls:

- `complete` sends a list of messages: tool calling, plain text or structured output.
- `extract_field` asks for one named value (Pass 1).
- `extract_bulk_data` asks for free-form key/value data (Pass 1).
- `generate_response` writes the reply for the user (Pass 2).
- `generate_response_stream` writes the same reply in chunks.

Each has an async twin with an `a` prefix (`acomplete`, `aextract_field`, and so on). In `LiteLLMInterface` the async method holds the real code and the sync method runs it through `run_sync` (or `iterate_sync` for the stream). In the base `LLMInterface` it goes the other way: the async defaults run the sync method on a worker thread.

All chat requests of `LiteLLMInterface` are built by one function and sent by one pair of methods (`_send` for sync mode, `_asend` for async mode). That is where each call is counted, shown to the request observer, and checked for a reply cut at `max_tokens`. `LiteLLMEmbedder` (text to vectors) is separate: it builds its own request from the same connection settings, counts it on its own meter and checks the vectors it gets back.

## Files

- `__init__.py` - the public names of the package, re-exported.
- `interface.py` - `LLMInterface`, `resolve_model`, `tool_exchange`, `check_tool_transcript` and the connection defaults.
- `call_types.py` - one table saying what each kind of call implies: usage counter, log label, JSON or free text, reply schema.
- `parsing.py` - turns raw provider replies into reply and field-value responses, with fallbacks when the JSON is bad.
- `json_extraction.py` - finds a JSON object inside model text (whole text, fenced block, balanced braces) and salvages known keys from text that does not parse.
- `text.py` - finds a model's reasoning trace, removes `<think>` blocks (also from a stream) and strips code fences.
- `ollama.py` - Ollama-only adjustments: thinking off, temperature 0 for structured calls, JSON schemas, `/nothink`.
- `usage.py` - per-instance counters of provider calls and tokens, plus the fold the event log reuses.
- `observer.py` - the hook that lets the event log see each provider request without this layer knowing about the log.
- `purpose.py` - context labels for the event log: why a call was made and which role made it.
- `failures.py` - maps a provider exception to a closed failure code, by exception class name.
- `similarity.py` - `cosine_similarity` and the `EmbedTextsFn` type for embedding functions.
- `providers/` - the LiteLLM implementation, and the only place that imports `litellm`:
  - `litellm.py` - `LiteLLMInterface` and the provider calls `completion` and `acompletion`.
  - `request.py` - builds the request arguments: connection settings, messages, temperature, tools or response format, Ollama adjustments.
  - `send.py` - usage counting, the request observer and the warning for a cut reply around each provider call.
  - `call.py` - the non-streaming call, recovery of an answer from a reasoning trace, and the warning for subclasses that override only a sync method.
  - `reply.py` - turns a raw reply into a `CompletionResponse` and recognizes a garbled tool call.
  - `embedder.py` - `LiteLLMEmbedder`.

## How to use it

This needs a running Ollama with the named models. For a hosted provider, change the model ids and set its API key.

```python
from fsm_llm.llm import CompletionRequest, LiteLLMEmbedder, LiteLLMInterface

llm = LiteLLMInterface("ollama_chat/qwen3.5:4b", temperature=0.2)
reply = llm.complete(
    CompletionRequest(messages=[{"role": "user", "content": "Say hello"}])
)
print(reply.kind, reply.text)  # kind is "final", "calls" or "malformed"
print(llm.usage())

embedder = LiteLLMEmbedder("ollama/embeddinggemma-2:740m")
vectors = embedder.embed(["first text", "second text"])
```

Tests are in `tests/test_fsm_llm/`, run from the repo root:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_llm_unit.py tests/test_fsm_llm/test_llm_complete.py
```

## Things to know

- There is no default chat model. `resolve_model(model)` uses the argument, then the `LLM_MODEL` environment variable, and otherwise raises `ModelNotConfiguredError`. A blank value counts as unset. `LiteLLMInterface` and `LiteLLMEmbedder` themselves need a non-blank `model` string and raise `ValueError` without one. `DEFAULT_EMBEDDING_MODEL` is a separate constant for embedding consumers.
- Defaults: `DEFAULT_MAX_TOKENS` is 1000 and `DEFAULT_LLM_TIMEOUT_SECONDS` is 120. `temperature` must be between 0.0 and 2.0 and `max_tokens` at least 1.
- Importing `fsm_llm.llm` imports litellm. That import is done with `LITELLM_MODE=PRODUCTION` unless you set the variable yourself, so it loads no `.env` file, and the variable is removed again afterwards. The import also turns off litellm's banner on provider errors (`suppress_debug_info`).
- `api_key` is kept in the client's `kwargs` and passed per request; it is never written to the process environment.
- Only model ids starting with `ollama/` or `ollama_chat/` get the Ollama adjustments. There, extraction and most structured calls run at temperature 0; a call that sends tools keeps your temperature.
- A request carries tools or a `response_format`, never both.
- A custom `LLMInterface` that only has sync methods works for async callers too: the async twins run it on a worker thread. A cancelled await does not stop that thread.
- If you subclass `LiteLLMInterface` and override a sync method such as `complete`, override `acomplete` too. Async callers would otherwise skip your override, and a `RuntimeWarning` says so.
- A tool conversation must be paired: every tool call followed by exactly one result. `tool_exchange` builds that shape and `check_tool_transcript` refuses anything else.
- `generate_response` retries once, and only when the reply parses to the generic fallback message (the built-in "no usable text" apology). `generate_response_stream` never retries.
- When a JSON reply is cut off at `max_tokens`, `generate_response` still returns the text of its `message` field if that field was finished before the cut. If no message can be read and the text does not parse, the user gets a "cut off" message instead. Cut prose is shown as is. All of these are flagged `truncated=True`. A non-streamed cut reply is also logged as a warning. A stream gets no warning and no cut-off flag.
- `LiteLLMInterface` wraps failures of its public methods in `LLMResponseError`. `LiteLLMEmbedder` lets provider errors through unchanged.
- In tests, patch a provider function where it is looked up: `fsm_llm.llm.providers.litellm.completion` or `fsm_llm.llm.providers.embedder.embedding`. They are not names of `fsm_llm.llm`.
