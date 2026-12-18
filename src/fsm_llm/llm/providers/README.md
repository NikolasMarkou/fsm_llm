# llm/providers

This folder (`src/fsm_llm/llm/providers/`) is where the FSM-LLM framework talks to a real model provider. It holds the chat client `LiteLLMInterface` and the embeddings client `LiteLLMEmbedder`, both built on LiteLLM, a Python library that exposes many providers (OpenAI, Anthropic, Ollama and others) through one API.

## What it is for

FSM-LLM runs conversations as state machines and asks a model to extract data from user text and to write replies. The rest of the framework only knows the abstract `LLMInterface`. This folder is the implementation of that interface for LiteLLM. It builds each request, sends it, counts it, lets the event log observe it, and turns the provider's answer into the framework's own response types. It is also the only place in the package that imports `litellm`.

## How it works

Every chat call is built by the same function and sent through the same pair of methods. How the answer is read depends on the method.

```text
   generate_response   extract_field   extract_bulk_data   complete
   and its stream      (one value)     (many values)       (tools, text,
   (Pass 2 reply)           │                │              structured)
           │                │                │                  │
           └────────────────┴───────┬────────┴──────────────────┘
                                    ▼
                        ┌───────────────────────┐
                        │ _build_call_params    │
                        │ request.py            │
                        └───────────────────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │ _send / _asend        │
                        │ litellm.py            │  meter, observer,
                        │ completion()          │  cut-off warning
                        │ acompletion()         │  (send.py)
                        └───────────────────────┘
                                    │
                                    ▼
                        ┌───────────────────────┐
                        │ read and parse reply  │
                        │ litellm.py, call.py,  │
                        │ reply.py,             │
                        │ ../parsing.py         │
                        └───────────────────────┘
```

Each public method has an async twin with an `a` prefix (`acomplete`, `agenerate_response`, `aextract_field`, and so on). The async method holds the real code. The sync method runs that same code through `run_sync` (or `iterate_sync` for the stream).

`LiteLLMEmbedder` is separate: it builds its own request from the same connection settings, calls `embedding` or `aembedding`, counts the request on its own meter and checks the returned vectors.

## Files

- `__init__.py` - docstring only, imports nothing.
- `litellm.py` - `LiteLLMInterface`, the one `import litellm`, and the provider calls `completion` and `acompletion` (plus the `embedding` and `aembedding` bindings the embedder uses).
- `request.py` - builds the request arguments: connection settings, messages, temperature, tools or response format, Ollama adjustments.
- `send.py` - what happens around a chat provider call: usage counting, the request observer, the warning for a non-streamed reply cut at `max_tokens`.
- `call.py` - the non-streaming call (`_make_llm_call`), recovery of an answer from a reasoning trace, and the warning for subclasses that override only a sync method.
- `reply.py` - turns a raw reply into a `CompletionResponse` and recognizes a garbled tool call.
- `embedder.py` - `LiteLLMEmbedder`, text to vectors, with its own usage counting and validation of the returned vectors.

## How to use it

Both classes are exported by `fsm_llm.llm`. This needs a running Ollama with the named models, or change the model ids and set the matching API key.

```python
from fsm_llm.llm import CompletionRequest, LiteLLMEmbedder, LiteLLMInterface

llm = LiteLLMInterface("ollama_chat/qwen3.5:4b", temperature=0.2)
reply = llm.complete(
    CompletionRequest(messages=[{"role": "user", "content": "Say hello"}])
)
print(reply.kind, reply.text)   # kind is "final", "calls" or "malformed"
print(llm.usage())

embedder = LiteLLMEmbedder("ollama/embeddinggemma-2:740m")
vectors = embedder.embed(["first text", "second text"])
```

Tests for this code are in `tests/test_fsm_llm/`, for example:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_llm_complete.py tests/test_fsm_llm/test_embedder.py
```

## Things to know

- There is no default model. `model` must be a non-blank string, else `ValueError`. `temperature` must be between 0.0 and 2.0 and `max_tokens` at least 1.
- `litellm` is imported with `LITELLM_MODE=PRODUCTION` (unless you set that variable yourself), so it does not load a `.env` file on import. The variable is removed again afterwards.
- Importing `litellm.py` sets `litellm.suppress_debug_info = True`, which hides litellm's banner on provider errors.
- `api_key` is kept in the client's `kwargs` and passed per request; it is not written to the process environment.
- `retries=0` leaves the provider SDK's own retry default in place. `retries` is silently ignored by Ollama.
- On Ollama, extraction and most structured calls run at temperature 0. A call that sends tools keeps your temperature.
- A request carries tools or a `response_format`, never both.
- `generate_response` retries once, and only when the reply parses to the generic fallback message (the built-in "no usable text" apology). A reply with empty content and nothing recoverable from the reasoning trace raises `LLMResponseError` without a retry. `generate_response_stream` never retries.
- A non-streamed reply cut at `max_tokens` is logged as a warning. `generate_response` and `extract_field` also set `truncated=True` on their response, and `complete` returns the `finish_reason`. `extract_bulk_data` does not flag a cut reply that still parses (one that does not parse raises an error naming the cut). A streamed reply gets no warning and no flag: the stream yields plain strings.
- `LiteLLMEmbedder` lets provider errors through unchanged. `LiteLLMInterface` wraps failures of its public methods in `LLMResponseError`.
- If you subclass `LiteLLMInterface` and override a sync method such as `complete`, override `acomplete` too. Async callers would otherwise skip your override, and a `RuntimeWarning` says so.
- In tests, patch a provider function where it is looked up: `fsm_llm.llm.providers.litellm.completion` or `fsm_llm.llm.providers.embedder.embedding`.
