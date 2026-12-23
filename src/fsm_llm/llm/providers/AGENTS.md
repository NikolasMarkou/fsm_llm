# llm/providers

Path: `src/fsm_llm/llm/providers`
Purpose: The LiteLLM-backed implementation of `fsm_llm.llm.interface.LLMInterface` (`LiteLLMInterface`) plus the embeddings client (`LiteLLMEmbedder`); the only place in `fsm_llm` that reaches litellm.

## Scope

In: the one `import litellm`, the one chat request builder, the chat send family (`_send`, `_asend`), reading of provider replies, the embedding call.

Not here (siblings in `src/fsm_llm/llm/`): the abstract interface and `resolve_model` (`interface.py`), reply parsing `ParseMixin` (`parsing.py`), think/fence stripping and reasoning-trace resolution (`text.py`), JSON recovery (`json_extraction.py`), call-type profiles (`call_types.py`), Ollama helpers (`ollama.py`), the usage meter (`usage.py`), the request observer (`observer.py`). Request/response models and `LLMResponseError` are in `fsm_llm.core.definitions`. Sync/async bridging is in `fsm_llm.aio`.

## Architecture

```mermaid
flowchart TD
    GR[agenerate_response] --> MK[_amake_llm_call<br/>call.py]
    EF[aextract_field] --> MK
    EB[aextract_bulk_data] --> MK
    MK --> B[_build_call_params<br/>request.py]
    ST[agenerate_response_stream] --> B
    AC[acomplete] --> B
    B --> S{acall self _send}
    S -->|sync mode| SY[_send: completion]
    S -->|async mode| AS[_asend: acompletion]
    SY --> H[_begin_send / _failed_send / _finished_send<br/>send.py]
    AS --> H
    AC --> N[_completion_response<br/>reply.py]
    E[LiteLLMEmbedder.aembed<br/>feeds its own meter, no observer] --> ES[_send: embedding<br/>_asend: aembedding]
    ES --> V[_embedding_vectors]
```

`LiteLLMInterface(RequestMixin, ParseMixin, CallMixin, SendMixin, LLMInterface, _Metered)`. Every sync public method is `run_sync` (stream: `iterate_sync`) over its `a` twin, which holds the one body. Inner calls go through `acall(self, "<name>", ...)`, which calls the sync name in sync mode and awaits the `a` name in async mode.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Docstring only | Imports nothing; never a patch target |
| `litellm.py` | `LiteLLMInterface`; `import litellm` with the `LITELLM_MODE` guard; `litellm.suppress_debug_info = True` | Holds the module-level lookups `completion`, `acompletion`, `get_supported_openai_params`; binds `embedding`, `aembedding` for `embedder.py`. `_send` and `_asend` must stay here |
| `request.py` | `RequestMixin` (`_build_call_params`, `_typed_field_format`, `_apply_model_specific_params`), `_connection_params`, `_fill_empty_user_turns`, `_checked_model`, `_warn_reserved_kwargs` | `_connection_params` and the checks are shared with the embedder |
| `send.py` | `SendMixin`: `_begin_send`/`_abegin_send`, `_failed_send`, `_finished_send`/`_afinished_send`, `_warn_if_cut` | Feeds the meter and the observer for chat requests of `LiteLLMInterface` only; `embedder.py` feeds its own meter. Imports no litellm |
| `call.py` | `CallMixin` (`_make_llm_call`, `_amake_llm_call`, `_extract_content_from_thinking`, `_find_nested_key`), `warn_bypassed_twins` | Imports neither litellm nor `litellm.py` |
| `reply.py` | `_completion_response`, `decode_tool_arguments`, `is_malformed_tool_call_error` | Imports no litellm. The last two are re-exported by `fsm_llm.llm` |
| `embedder.py` | `LiteLLMEmbedder`, `_embedding_vectors` | Takes `embedding`/`aembedding` from `.litellm`. Counts its own requests in `aembed` (`meter.record`, `meter.record_error` under `USAGE_KIND_EMBED`) and calls no observer |

## Public interface

Exported by `fsm_llm.llm`: `LiteLLMInterface`, `LiteLLMEmbedder`, `decode_tool_arguments`, `is_malformed_tool_call_error`.

```python
LiteLLMInterface(model: str, api_key: str | None = None,
                 temperature: float = DEFAULT_TEMPERATURE,      # must be in [0.0, 2.0]
                 max_tokens: int = DEFAULT_MAX_TOKENS,          # must be >= 1
                 timeout: float | None = DEFAULT_LLM_TIMEOUT_SECONDS,
                 retries: int = 0, **kwargs)
  .complete(request: CompletionRequest) -> CompletionResponse          # acomplete
  .generate_response(request: ResponseGenerationRequest) -> ResponseGenerationResponse  # agenerate_response
  .generate_response_stream(request: ResponseGenerationRequest) -> Iterator[str]  # agenerate_response_stream
  .extract_field(request: FieldExtractionRequest) -> FieldExtractionResponse      # aextract_field
  .extract_bulk_data(request: BulkExtractionRequest) -> DataExtractionResponse    # aextract_bulk_data
  .apology_retry_count: int       # times the fallback-message retry fired
  .observes_requests = True       # marker read by llm.observer.is_observed
  # usage counters come from _Metered (usage(), reset_usage())

LiteLLMEmbedder(model: str, *, api_key: str | None = None,
                timeout: float | None = DEFAULT_LLM_TIMEOUT_SECONDS,
                retries: int = 0, **kwargs)
  .embed(texts: Sequence[str]) -> list[list[float]]                    # aembed

decode_tool_arguments(raw: Any) -> dict[str, Any] | None               # never raises
is_malformed_tool_call_error(exc: BaseException, *, tools_sent: bool) -> bool  # never raises
```

A blank `model` raises `ValueError` in both constructors. `api_key` is stored in `self.kwargs`, never written to `os.environ`.

## Data shapes

- Request kwargs from `_build_call_params`: constructor kwargs minus `constants.RESERVED_LLM_CALL_KWARGS`, then `model`, `timeout` (if not None), `max_retries` (if `retries > 0`), `messages`, `temperature`, `max_tokens`, and optionally `stream`, `tools` + `tool_choice` (`"auto"` when None), `response_format`, plus Ollama parameters.
- Embedding kwargs: `_connection_params(..., reserved=RESERVED_EMBEDDING_CALL_KWARGS)` plus `input`.
- User turn filling: `user` content `None` becomes `NEUTRAL_USER_TURN`; `""` or whitespace becomes `EMPTY_USER_MESSAGE_TURN`; other messages are copied unchanged; the caller's list is not mutated.
- `_completion_response` result: `CompletionResponse(kind="calls"|"final"|"malformed", text, calls, finish_reason)`. Dict content becomes its JSON text. With no tool calls and empty content, text is recovered from the reasoning trace.
- Bulk extraction reply: `extracted_data` wrapper if present, else the flat object minus `confidence` and `reasoning`; `confidence` read via `coerce_confidence`, falling back to 1.0.

## Invariants and constraints

- litellm is imported only in `litellm.py` (import-linter contract `litellm-one-module` in `.importlinter`). No second builder, send path or provider call elsewhere.
- Keep the `LITELLM_MODE` guard around the single import: set to `PRODUCTION` only if unset, removed afterwards. Set `suppress_debug_info` only at import, in this module.
- Every provider chat request goes through `_send` or `_asend`, each counted once. Do not count chat requests in public methods and do not read usage off a stream.
- Every embedding request is counted once, in `LiteLLMEmbedder.aembed`. It does not pass through `send.py`.
- `_asend` also catches `asyncio.CancelledError` to record the error and call `fail_send`, then re-raises it. `_send` catches `Exception` only. The embedder counts a cancel as an error only when not in sync mode (`SYNC` unset).
- `begin_send` fails closed: a refusing observer stops the request before it is sent.
- `_send`, `_asend` and the `observes_requests` marker stay on `LiteLLMInterface`: `observer.is_observed` compares the MRO position of the classes that define them.
- Retries use `max_retries` (the SDK layer), never `num_retries`, and no hand-rolled retry loop. The only extra attempt is the single apology retry in `agenerate_response`, fired only when the parsed message equals `_GENERIC_FALLBACK_MESSAGE`; an exception on that retry keeps the first result. Empty content with nothing recoverable raises in `_amake_llm_call` before any retry, and `agenerate_response_stream` never retries.
- Tools and `response_format` never go in one request. A tool turn gets no forced extraction format and no structured temperature 0, whatever `call_type` says. Tools are not gated on litellm's supported-params list; `response_format` is.
- Forced `response_format` applies only when the call type's profile has a `schema` (`data_extraction`, `field_extraction`): the schema on Ollama, `{"type": "json_object"}` elsewhere. An explicit `response_format` overrides it when supported, else a WARNING is logged.
- `_supported_openai_params` memoises per model string and only on success.
- A tool turn with any invalid call (no id, repeated id, no name, arguments not a JSON object) is `kind="malformed"` with no calls at all. Never coerce bad arguments to `{}` or drop only the bad call.
- In `_amake_llm_call` the check `hasattr(message, "content")` is deliberate: `content=None` is a legitimate reasoning-only reply. Do not rewrite it as `getattr(..., None) is not None`.
- `None` and `""` user content are different facts; do not collapse them.
- `_APOLOGY_COUNT_LOCK` is module level on purpose: tests build the interface with `__new__`.
- `warn_bypassed_twins` only warns (sync override in `_SYNC_TWINS` without its `a` twin); it changes no dispatch and does not warn for an `a` twin overridden alone. `_SYNC_TWINS` is `generate_response`, `generate_response_stream`, `extract_field`, `extract_bulk_data`, `complete`, `_send`, `_make_llm_call`. `LiteLLMInterface.__init_subclass__` calls it.
- A flat bulk-extraction reply (no `extracted_data` wrapper) loses its top-level `confidence` and `reasoning` keys (`_BULK_ENVELOPE_KEYS`); they are metadata, not user data.
- Read the comments beside the code in a file before editing near them.

## Dependencies

- External: `litellm` (only in `litellm.py`).
- `fsm_llm.aio`: `run_sync`, `iterate_sync`, `aiterate`, `acall`, `async_name`, `SYNC`.
- `fsm_llm.constants`: reserved kwargs, default temperature, user-turn constants, `MALFORMED_TOOL_CALL_MARKERS`, `USAGE_KIND_EMBED`.
- `fsm_llm.core.definitions`: request/response models, `LLMResponseError`, `FINISH_REASON_LENGTH`; `fsm_llm.core.coerce.coerce_confidence`.
- `fsm_llm.llm` siblings: `interface`, `parsing`, `text`, `json_extraction`, `call_types.profile_of`, `ollama`, `observer`, `usage`.
- `fsm_llm.logging.logger`.

## Failure modes

- Public methods of `LiteLLMInterface` wrap provider, network and parse failures in `LLMResponseError`, chained from the cause (a `CancelledError` is not wrapped).
- `complete`: a provider error whose text contains a `MALFORMED_TOOL_CALL_MARKERS` marker, on a request with tools, returns `CompletionResponse(kind="malformed")` instead of raising. A request-building failure and an unreadable reply shape raise `LLMResponseError`.
- `_amake_llm_call`: no `choices`, no message content attribute, or empty content that cannot be recovered from the reasoning trace raises `LLMResponseError`.
- Stream: if every content delta is empty, the answer is recovered from the reasoning trace accumulated over all chunks, else `LLMResponseError("LLM returned empty content")`. Closing the iterator closes the provider stream. Leading inline think text is not yielded.
- `extract_bulk_data`: non-dict or non-object JSON gives an empty `DataExtractionResponse`; unparseable text (after one `recover_json_object` attempt) raises, naming the cut-off when `finish_reason` is `length`.
- Reply cut at `max_tokens` (`finish_reason == "length"`):
  - non-streamed: one WARNING in `_warn_if_cut`, the reply goes on to its caller.
  - `agenerate_response`, `aextract_field`: `_flag_cut_off` sets `truncated=True` on the response.
  - `acomplete`: `finish_reason` is carried on the `CompletionResponse`.
  - `aextract_bulk_data`: never calls `_flag_cut_off`; a cut reply that still parses (directly or through `recover_json_object`) is returned unflagged.
  - `agenerate_response_stream`: no WARNING and no flag (`_warn_if_cut` skips `stream`, the stream yields `str`).
- `LiteLLMEmbedder`: provider errors propagate unchanged; a string or non-string items raise `TypeError`; an empty batch returns `[]` with no request; wrong count, non-vector, empty, non-finite, mixed-dimension vectors or bad indexes raise `LLMResponseError`.

## Working here

- A test patches a provider call on the module that looks it up: `fsm_llm.llm.providers.litellm.completion` / `.acompletion` / `.get_supported_openai_params`, `fsm_llm.llm.providers.embedder.embedding` / `.aembedding`. Never patch the package.
- New request rule: add it to `RequestMixin._build_call_params`. New call-type behavior (schema, JSON reply, usage kind): add or change a `CallProfile` in `src/fsm_llm/llm/call_types.py`.
- New public method: write the async body first, make the sync name a `run_sync` wrapper, and add the sync name to `_SYNC_TWINS` in `call.py`.
- Change `_send` and `_asend` together, through the shared `send.py` helpers.
- Run from the repo root with the project venv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_llm_request_path.py tests/test_fsm_llm/test_llm_complete.py tests/test_fsm_llm/test_llm_async.py tests/test_fsm_llm/test_llm_usage.py tests/test_fsm_llm/test_llm_observer.py tests/test_fsm_llm/test_llm_finish_reason.py tests/test_fsm_llm/test_embedder.py
make lint-imports
make type-check
```
