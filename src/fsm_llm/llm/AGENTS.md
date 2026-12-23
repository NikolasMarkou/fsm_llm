# llm

Path: `src/fsm_llm/llm`
Purpose: The LLM layer of FSM-LLM (layer L1, above `core`; FSM-LLM runs JSON-defined finite state machines through a 2-pass LLM turn): the provider-neutral `LLMInterface`, its LiteLLM implementation (`providers/`), reply parsing, the usage meter, and the request observer and labels the event log reads.

## Scope

In: the interface and its async twins, model resolution, transcript validation, request building and sending (in `providers/`), reply parsing and recovery, usage counting, the observer seam, purpose/role labels, failure codes, cosine similarity, the embeddings client.

Not here: request/response models and `LLMResponseError` (`fsm_llm.core.definitions`), the `Purpose`, `LlmFailureCode` and `Reason` enums (`fsm_llm.core.codes`), sync/async bridging (`fsm_llm.aio`), the 2-pass pipeline and `Classifier` (`fsm_llm.engine`), the event log that implements the observer (`fsm_llm.runtime`), tool execution.

## Architecture

```mermaid
flowchart TD
    C[callers: engine, classifier, agents, ...] --> I[LLMInterface<br/>interface.py]
    I --> L[LiteLLMInterface<br/>providers/litellm.py]
    L --> B[_build_call_params<br/>providers/request.py]
    CT[call_types.profile_of] --> B
    OL[ollama.py helpers] --> B
    B --> S{sync or async mode}
    S -->|sync| SY[_send: completion]
    S -->|async| AS[_asend: acompletion]
    SY --> H[providers/send.py]
    AS --> H
    H --> U[usage.py meter]
    H --> O[observer.py begin / end / fail]
    O -.installed by.-> R[fsm_llm.runtime event log]
    L --> P[ParseMixin parsing.py<br/>text.py, json_extraction.py]
    L --> RP[providers/reply.py<br/>complete replies]
    E[LiteLLMEmbedder<br/>providers/embedder.py] --> U
```

- `LiteLLMInterface(RequestMixin, ParseMixin, CallMixin, SendMixin, LLMInterface, _Metered)`. Each sync public method is `run_sync` (stream: `iterate_sync`) over its `a` twin, which holds the one body. Inner calls go through `acall(self, "<name>", ...)`: the sync name in sync mode, the `a` name in async mode.
- The base `LLMInterface` goes the other way: its non-abstract `a*` defaults run the sync method through `aio.aoffload` (worker thread; inline in sync mode).
- `generate_response` is the only abstract method. `complete`, `extract_field`, `extract_bulk_data` raise `NotImplementedError` by default; `generate_response_stream` defaults to one chunk from `generate_response`.
- `generate_response`, `extract_field` and `extract_bulk_data` of `LiteLLMInterface` share the non-stream call `_amake_llm_call` (`providers/call.py`); the stream and `complete` call the request builder directly.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Static `__all__` of public names | Importing it imports litellm. `completion`, `embedding`, `get_supported_openai_params` are deliberately not names here |
| `interface.py` | `LLMInterface`, `resolve_model`, `tool_exchange`, `check_tool_transcript`, `implements_complete`, `interface_model`, defaults | Imports no litellm |
| `call_types.py` | `CallProfile` (frozen: `usage_kind`, `purpose`, `json_reply`, `free_text`, `schema`), `CALL_PROFILES`, `profile_of` | The one place a `call_type` string gets meaning |
| `parsing.py` | `ParseMixin` (reply-generation and field-extraction parsers), `_finish_reason`, `_flag_cut_off`, `cut_off_note`, fallback messages | Degradation ladders: JSON, embedded JSON, raw text. Dense with comments that state what not to do |
| `json_extraction.py` | `extract_json_from_text`, `recover_json_object`, `salvage_envelope`, `balanced_json_objects` | Linear brace matching; first-wins in `_recover`, last-wins in trace recovery (an open divergence, kept on purpose: see the comment at the loop) |
| `text.py` | `resolve_reasoning_trace`, `remove_think_blocks`, `LeadingThinkStripper`, `strip_think_and_fences` | `resolve_reasoning_trace` is the single reader of the trace field |
| `ollama.py` | `is_ollama_model`, `apply_ollama_params`, `prepare_ollama_messages`, `build_ollama_response_format`, extraction JSON schemas | `call_types` imports it at module level; it imports `profile_of` inside a function to avoid the cycle |
| `usage.py` | `UsageRecord`, `fold`, `add_usage`, `usage_counts`, `usage_kind`, `ledger_mark`, `ledger_since`; private `_UsageMeter`, `_Metered` | Shared by the interface, the embedder and `fsm_llm.runtime.usage` |
| `observer.py` | `RequestObserver` Protocol, `install_observer`, `reset_observer`, `begin_send`/`abegin_send`, `end_send`/`aend_send`, `fail_send`, `is_observed`, `OBSERVED_CALL_KEYS` | ContextVar seam; knows no consumer |
| `purpose.py` | `purpose_scope`, `current_purpose`, `purpose_of`, `resolve_purpose`, `role_scope`, `current_role`, `PURPOSE_BY_CALL_TYPE` | ContextVar labels only; never in a request |
| `failures.py` | `classify_failure(exc, *, tools_sent)`, `reason_of_llm_error(error)` | Matches class names in the MRO; imports no provider library (it imports `is_malformed_tool_call_error` from `providers/reply.py`) |
| `similarity.py` | `EmbedTextsFn`, `cosine_similarity` | Pure Python |
| `providers/__init__.py` | Docstring only | Imports nothing; never a patch target |
| `providers/litellm.py` | `LiteLLMInterface`; the one `import litellm` with the `LITELLM_MODE` guard; `litellm.suppress_debug_info = True` | Holds the module-level lookups `completion`, `acompletion`, `get_supported_openai_params`; binds `embedding`, `aembedding` for `embedder.py`. `_send` and `_asend` must stay here |
| `providers/request.py` | `RequestMixin` (`_build_call_params`, `_typed_field_format`, `_apply_model_specific_params`), `_connection_params`, `_fill_empty_user_turns`, `_checked_model`, `_warn_reserved_kwargs` | `_connection_params` and the checks are shared with the embedder |
| `providers/send.py` | `SendMixin`: `_begin_send`/`_abegin_send`, `_failed_send`, `_finished_send`/`_afinished_send`, `_warn_if_cut` | Feeds the meter and the observer for chat requests only. Imports no litellm |
| `providers/call.py` | `CallMixin` (`_make_llm_call`, `_amake_llm_call`, `_extract_content_from_thinking`, `_find_nested_key`), `_SYNC_TWINS`, `warn_bypassed_twins` | Imports neither litellm nor `litellm.py` |
| `providers/reply.py` | `_completion_response`, `decode_tool_arguments`, `is_malformed_tool_call_error` | Imports no litellm. The last two are re-exported by `fsm_llm.llm` |
| `providers/embedder.py` | `LiteLLMEmbedder`, `_embedding_vectors` | Takes `embedding`/`aembedding` from `.litellm`. Counts its own requests in `aembed` (`meter.record`, `meter.record_error` under `USAGE_KIND_EMBED`) and calls no observer |

## Public interface

Exported by `fsm_llm.llm`: `LLMInterface`, `LiteLLMInterface`, `LiteLLMEmbedder`, `CompletionRequest`, `CompletionResponse`, `ModelToolCall`, `LLMUsage`, `LLMResponseError`, `ModelNotConfiguredError`, `EmbedTextsFn`, `cosine_similarity`, `check_tool_transcript`, `tool_exchange`, `resolve_model`, `implements_complete`, `interface_model`, `cut_off_note`, `decode_tool_arguments`, `is_malformed_tool_call_error`, `DEFAULT_EMBEDDING_MODEL` (`"ollama/embeddinggemma-2:740m"`), `DEFAULT_LLM_TIMEOUT_SECONDS` (120.0), `DEFAULT_MAX_TOKENS` (1000), `PLACEHOLDER_MODEL` (`"unset/placeholder"`). Other names are imported from their defining module.

```python
class LLMInterface:
    complete(request: CompletionRequest) -> CompletionResponse                   # acomplete
    generate_response(request: ResponseGenerationRequest) -> ResponseGenerationResponse  # agenerate_response
    generate_response_stream(request: ResponseGenerationRequest) -> Iterator[str]        # agenerate_response_stream
    extract_field(request: FieldExtractionRequest) -> FieldExtractionResponse    # aextract_field
    extract_bulk_data(request: BulkExtractionRequest) -> DataExtractionResponse  # aextract_bulk_data

LiteLLMInterface(model: str, api_key: str | None = None,
                 temperature: float = DEFAULT_TEMPERATURE,      # in [0.0, 2.0]
                 max_tokens: int = DEFAULT_MAX_TOKENS,          # >= 1
                 timeout: float | None = DEFAULT_LLM_TIMEOUT_SECONDS,
                 retries: int = 0, **kwargs)
    .usage() -> LLMUsage; .reset_usage() -> LLMUsage
    .apology_retry_count: int       # times the fallback-message retry fired
    .observes_requests = True       # marker read by observer.is_observed
LiteLLMEmbedder(model: str, *, api_key: str | None = None,
                timeout: float | None = DEFAULT_LLM_TIMEOUT_SECONDS,
                retries: int = 0, **kwargs)
    .embed(texts: Sequence[str]) -> list[list[float]]                            # aembed

resolve_model(model: str | None = None) -> str
tool_exchange(content: str | None, calls, results: Sequence[str]) -> list[dict]
check_tool_transcript(messages: Sequence[Any]) -> None
implements_complete(llm: Any) -> bool
interface_model(llm: Any) -> str | None
cut_off_note(max_tokens: int | None) -> str
cosine_similarity(a: list[float], b: list[float]) -> float
decode_tool_arguments(raw: Any) -> dict[str, Any] | None                         # never raises
is_malformed_tool_call_error(exc: BaseException, *, tools_sent: bool) -> bool    # never raises
```

A blank `model` raises `ValueError` in both constructors. `api_key` is stored in `self.kwargs`, never written to `os.environ`.

## Data shapes

- `CompletionResponse.kind` is `"calls"`, `"final"` or `"malformed"` (a tool turn that cannot be run; no calls). It also carries `text` and `finish_reason`. Dict content becomes its JSON text. With no tool calls and empty content, the text is recovered from the reasoning trace.
- Tool round: `{"role": "assistant", "content", "tool_calls": [{"id", "type": "function", "function": {"name", "arguments": <JSON text>}}]}` then one `{"role": "tool", "tool_call_id", "content"}` per call.
- Call types in `CALL_PROFILES`: `data_extraction`, `field_extraction`, `classification`, `response_generation`, `response_stream`, `greeting`, `completion`. Only `data_extraction` and `field_extraction` have a `schema`. An unknown type gets the default profile (usage kind complete, `Purpose.COMPLETE`).
- Usage kind: a streamed call is `stream` whatever its type; otherwise `profile_of(call_type).usage_kind`.
- Request kwargs from `_build_call_params`: constructor kwargs minus `constants.RESERVED_LLM_CALL_KWARGS`, then `model`, `timeout` (if not None), `max_retries` (if `retries > 0`), `messages`, `temperature`, `max_tokens`, and optionally `stream`, `tools` + `tool_choice` (`"auto"` when None), `response_format`, plus Ollama parameters. Embedding kwargs: `_connection_params(..., reserved=RESERVED_EMBEDDING_CALL_KWARGS)` plus `input`.
- User turn filling: `user` content `None` becomes `NEUTRAL_USER_TURN`; `""` or whitespace becomes `EMPTY_USER_MESSAGE_TURN`; other messages are copied unchanged; the caller's list is not mutated.
- Keys an observer sees (`OBSERVED_CALL_KEYS`): `model`, `messages`, `temperature`, `max_tokens`, `stream`, `response_format`, `tools`, `tool_choice`, `reasoning_effort`, `seed`.
- Bulk extraction reply: `extracted_data` wrapper if present, else the flat object minus `confidence` and `reasoning` (`_BULK_ENVELOPE_KEYS`); `confidence` is read via `coerce_confidence`, falling back to 1.0.
- `salvage_envelope` keys: `message`, `intent`, `confidence`, `reasoning`, `selected_transition`, `extracted_data`.

## Invariants and constraints

- This layer imports only `core`, the kernel modules (`aio`, `constants`, `logging`, ...) and itself. Never import `fsm_llm.runtime`, `engine` or a subpackage; the event log reaches in through `observer.install_observer`. Enforced by `.importlinter`.
- litellm is imported in exactly one module, `providers/litellm.py` (contract `litellm-one-module`). Keep its `LITELLM_MODE` guard (set to `PRODUCTION` only if unset, removed afterwards) and set `suppress_debug_info` only at import there. No second request builder, send path or provider call.
- Every chat request goes through `_send` or `_asend` and is counted once there; do not count chat requests in public methods and do not read usage off a stream. Embedding requests are counted once, in `LiteLLMEmbedder.aembed`, not through `send.py`.
- `_asend` also catches `asyncio.CancelledError` to record the error and call `fail_send`, then re-raises it; `_send` catches `Exception` only. The embedder counts a cancel as an error only when not in sync mode.
- Change `_send` and `_asend` together, through the shared `send.py` helpers. `_send`, `_asend` and the `observes_requests` marker stay on `LiteLLMInterface`.
- `resolve_model` has no built-in default; blank values and `PLACEHOLDER_MODEL` count as unset. It reads `LLM_MODEL` at call time.
- `check_tool_transcript` refuses and never repairs: no dropping orphans, no `str()` coercion of ids, no pairing by position.
- A tool turn with any invalid call (no id, repeated id, no name, arguments not a JSON object) is `malformed` with no calls; bad arguments are never coerced to `{}`, and the bad call alone is never dropped.
- Tools and `response_format` never go in one request. A tool turn gets no forced extraction format and no structured temperature 0, whatever `call_type` says. Tools are not gated on litellm's supported-params list; `response_format` is.
- A forced `response_format` applies only when the call type's profile has a `schema`: the schema on Ollama, `{"type": "json_object"}` elsewhere. An explicit `response_format` overrides it when supported, else a WARNING is logged.
- Retries use `max_retries` (SDK layer), never `num_retries`, and no hand-rolled loop. The only extra attempt is the single apology retry in `agenerate_response`, fired only when the parsed message equals `_GENERIC_FALLBACK_MESSAGE`; an exception on that retry keeps the first result. Empty content with nothing recoverable raises in `_amake_llm_call` before any retry; the stream never retries.
- In `_amake_llm_call` the check `hasattr(message, "content")` is deliberate: `content=None` is a legitimate reasoning-only reply. `None` and `""` user content are different facts; do not collapse them.
- `_APOLOGY_COUNT_LOCK` is module level on purpose: tests build the interface with `__new__`. `_supported_openai_params` memoises per model string and only on success.
- `warn_bypassed_twins` (called from `LiteLLMInterface.__init_subclass__`) only warns when a sync name in `_SYNC_TWINS` is overridden without its `a` twin; it changes no dispatch and does not warn for an `a` twin overridden alone. `_SYNC_TWINS` is `generate_response`, `generate_response_stream`, `extract_field`, `extract_bulk_data`, `complete`, `_send`, `_make_llm_call`.
- Observer: allow-list only (never "copy all but secrets"), `begin_send` fails closed (a refusing observer stops the request), `end_send`/`fail_send` never raise. `is_observed` compares the MRO position of the classes defining `_send`, `_asend` and `observes_requests`.
- Purpose and role are ContextVars. Never make them a `CompletionRequest` field, read them in a request builder, or hold either scope across a `yield`.
- The usage ledger only grows; `reset_usage` moves a marker. `add_usage` drops `by_role` (per-role split comes from the event log). Never sum a meter with a log projection.
- `classify_failure` order is the mapping: cancel first, then per exception in the cause chain (depth 8) the garbled-tool-call marker, class names, then integer `status_code >= 400`. Do not test status first or match other message text.
- `is_ollama_model` is an exact provider-prefix test (`ollama/`, `ollama_chat/`), not a substring test.
- `FIELD_EXTRACTION_JSON_SCHEMA` `value` must carry a type; never restore `"value": {}`. Only the `dict` field type allows `object`.
- Parsing: `reasoning` is never used as the user-facing reply. The terminal raw-text rung must stay construct-safe (slice to `RESPONSE_TEXT_MAX_LENGTH`). Do not widen the envelope guard to JSON found inside prose.
- Bulk extraction must not accept regex salvage: it uses `recover_json_object`, not `extract_json_from_text`.
- Brace matching and `remove_think_blocks` are linear on purpose (provider text, per-conversation lock held). Do not replace them with per-start rescans, a lazy regex, or one global pass.
- `strip_think_and_fences` strips only a fence that starts the reply, and the closing fence only after a leading one was stripped.

## Dependencies

- External: `litellm` (only `providers/litellm.py`).
- `fsm_llm.aio`: `run_sync`, `iterate_sync`, `aiterate`, `acall`, `aoffload`, `async_name`, `SYNC`.
- `fsm_llm.constants`: `ENV_LLM_MODEL`, reserved kwargs, default temperature, usage kinds (`USAGE_KIND_EMBED`), user-turn constants, `TRUNCATED_SALVAGE_CONFIDENCE`, `MALFORMED_TOOL_CALL_MARKERS`.
- `fsm_llm.core.definitions` (request/response models, errors, `FINISH_REASON_LENGTH`, `RESPONSE_TEXT_MAX_LENGTH`), `fsm_llm.core.codes` (`Purpose`, `LlmFailureCode`, `Reason`), `fsm_llm.core.coerce`.
- `fsm_llm.logging.logger`.

## Failure modes

- `resolve_model` with nothing set: `ModelNotConfiguredError` (an `FSMError` and a `ValueError`).
- `check_tool_transcript`: `LLMResponseError` naming the first bad entry. `tool_exchange`: `ValueError` on empty calls, length mismatch or a non-str result.
- `LiteLLMInterface` public methods wrap provider, network and parse failures in `LLMResponseError`, chained from the cause; `CancelledError` is not wrapped.
- `complete`: a provider error whose text contains a `MALFORMED_TOOL_CALL_MARKERS` marker, on a request with tools, returns `kind="malformed"` instead of raising. A request-building failure and an unreadable reply shape raise `LLMResponseError`.
- `_amake_llm_call`: no `choices`, no message content attribute, or empty content that cannot be recovered from the reasoning trace raises `LLMResponseError`.
- Stream: if every content delta is empty, the answer is recovered from the reasoning trace accumulated over all chunks, else `LLMResponseError("LLM returned empty content")`. Closing the iterator closes the provider stream. Leading inline think text is not yielded.
- `extract_bulk_data`: non-dict or non-object JSON gives an empty `DataExtractionResponse`; unparseable text (after one `recover_json_object` attempt) raises, naming the cut-off when `finish_reason` is `length`.
- `LiteLLMEmbedder`: provider errors propagate unchanged; a string or non-string items raise `TypeError`; an empty batch returns `[]` with no request; wrong count, non-vector, empty, non-finite, mixed-dimension vectors or bad indexes raise `LLMResponseError`.
- Reply cut at `max_tokens` (`finish_reason == "length"`): one WARNING for a non-streamed call (`_warn_if_cut`); `truncated=True` on generation and field-extraction responses (`_flag_cut_off`); `finish_reason` on a `CompletionResponse`. A stream gets no WARNING or flag, and a cut bulk reply that still parses is unflagged.
- Cut reply generation: the embedded-JSON rung runs first (`_embedded_reply` -> `extract_json_from_text` -> `salvage_envelope`), so a cut envelope that does not parse but whose `message` string is closed before the cut is returned as that `message`, flagged `truncated` (`{"message": "Done.", "reasoning": "because the us` returns `Done.`). Only when no rung yields a message and the text opens with `{` or `[` and does not parse is it replaced by `_CUT_OFF_FALLBACK_MESSAGE` (for example `{"message": "Your booking is conf`). A cut prose reply is returned as is.
- Field extraction with no usable value returns `is_valid=False`, confidence 0.0 (the `validation_error` names the cut when there was one). A salvaged cut-off value is returned at `TRUNCATED_SALVAGE_CONFIDENCE`.
- `generate_response` retries once, only when the parsed message equals `_GENERIC_FALLBACK_MESSAGE`. The cut-off message is a different string so it does not trigger the retry.
- `classify_failure` never raises; an unplaced exception is `LlmFailureCode.UNKNOWN`. `reason_of_llm_error` gives `Reason.PROMPT_TOO_LARGE` for a `PromptTooLargeError`, else `Reason.PROVIDER_ERROR`.
- `cosine_similarity` on vectors of different length returns 0.0 with a WARNING.

## Working here

- Read the comments beside the code in a file before editing near them, especially `parsing.py` and `json_extraction.py`.
- New call type or changed call-type behavior: edit `CALL_PROFILES` in `call_types.py`; usage kind, log purpose and forced schema all read it.
- New request rule: `RequestMixin._build_call_params` in `providers/request.py`. A new key an event log may see must be added to `OBSERVED_CALL_KEYS` deliberately.
- New public interface method: add the sync method and its `a` default to `LLMInterface`; on `LiteLLMInterface` write the async body first, make the sync name a `run_sync` wrapper, and add the sync name to `_SYNC_TWINS` in `providers/call.py`.
- New public name: add it to `__init__.py` `__all__` and regenerate the API snapshot with `make api-snapshot`.
- Tests patch a provider call on the module that looks it up: `fsm_llm.llm.providers.litellm.completion` / `.acompletion` / `.get_supported_openai_params`, `fsm_llm.llm.providers.embedder.embedding` / `.aembedding`. Never patch the package.
- From the repo root, with the project venv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_llm_unit.py tests/test_fsm_llm/test_llm_request_path.py tests/test_fsm_llm/test_llm_complete.py tests/test_fsm_llm/test_llm_async.py tests/test_fsm_llm/test_llm_usage.py tests/test_fsm_llm/test_llm_observer.py tests/test_fsm_llm/test_llm_finish_reason.py tests/test_fsm_llm/test_llm_parse_fallback_seam.py tests/test_fsm_llm/test_llm_similarity.py tests/test_fsm_llm/test_ollama.py tests/test_fsm_llm/test_purpose.py tests/test_fsm_llm/test_failure_codes.py tests/test_fsm_llm/test_resolve_model.py tests/test_fsm_llm/test_embedder.py
make lint-imports
make type-check
```
