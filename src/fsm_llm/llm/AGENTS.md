# llm

Path: `src/fsm_llm/llm`
Purpose: The LLM layer of FSM-LLM (layer L1, above `core`): the provider-neutral `LLMInterface`, its LiteLLM implementation, reply parsing, the usage meter, and the request observer and labels the event log reads.

## Scope

In: the interface and its async twins, model resolution, transcript validation, request building and sending (in `providers/`), reply parsing and recovery, usage counting, the observer seam, purpose/role labels, failure codes, cosine similarity.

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

- `LiteLLMInterface(RequestMixin, ParseMixin, CallMixin, SendMixin, LLMInterface, _Metered)`. Each sync public method is `run_sync` (stream: `iterate_sync`) over its `a` twin, which holds the one body.
- The base `LLMInterface` goes the other way: its non-abstract `a*` defaults run the sync method through `aio.aoffload` (worker thread; inline in sync mode).
- `generate_response` is the only abstract method. `complete`, `extract_field`, `extract_bulk_data` raise `NotImplementedError` by default; `generate_response_stream` defaults to one chunk from `generate_response`.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Static `__all__` of public names | Importing it imports litellm. `completion`, `embedding`, `get_supported_openai_params` are deliberately not names here |
| `interface.py` | `LLMInterface`, `resolve_model`, `tool_exchange`, `check_tool_transcript`, `implements_complete`, `interface_model`, defaults | Imports no litellm |
| `call_types.py` | `CallProfile` (frozen: `usage_kind`, `purpose`, `json_reply`, `free_text`, `schema`), `CALL_PROFILES`, `profile_of` | The one place a `call_type` string gets meaning |
| `parsing.py` | `ParseMixin` (reply-generation and field-extraction parsers), `_finish_reason`, `_flag_cut_off`, `cut_off_note`, fallback messages | Degradation ladders: JSON, embedded JSON, raw text. Dense with `# DECISION` anchors |
| `json_extraction.py` | `extract_json_from_text`, `recover_json_object`, `salvage_envelope`, `balanced_json_objects` | Linear brace matching; first-wins in `_recover`, last-wins in trace recovery (open divergence, D-023) |
| `text.py` | `resolve_reasoning_trace`, `remove_think_blocks`, `LeadingThinkStripper`, `strip_think_and_fences` | `resolve_reasoning_trace` is the single reader of the trace field |
| `ollama.py` | `is_ollama_model`, `apply_ollama_params`, `prepare_ollama_messages`, `build_ollama_response_format`, extraction JSON schemas | `call_types` imports it at module level; it imports `profile_of` inside a function to avoid the cycle |
| `usage.py` | `UsageRecord`, `fold`, `add_usage`, `usage_counts`, `usage_kind`, `ledger_mark`, `ledger_since`; private `_UsageMeter`, `_Metered` | Shared by the interface, the embedder and `fsm_llm.runtime.usage` |
| `observer.py` | `RequestObserver` Protocol, `install_observer`, `reset_observer`, `begin_send`/`abegin_send`, `end_send`/`aend_send`, `fail_send`, `is_observed`, `OBSERVED_CALL_KEYS` | ContextVar seam; knows no consumer |
| `purpose.py` | `purpose_scope`, `current_purpose`, `purpose_of`, `resolve_purpose`, `role_scope`, `current_role`, `PURPOSE_BY_CALL_TYPE` | ContextVar labels only; never in a request |
| `failures.py` | `classify_failure(exc, *, tools_sent)`, `reason_of_llm_error(error)` | Matches class names in the MRO; imports no provider library |
| `similarity.py` | `EmbedTextsFn`, `cosine_similarity` | Pure Python |
| `providers/` | `LiteLLMInterface` (`litellm.py`, the one `import litellm`), request builder (`request.py`), send hooks (`send.py`), non-stream call (`call.py`), `complete` reply reader (`reply.py`), `LiteLLMEmbedder` (`embedder.py`) | `_send`/`_asend` are the only chat provider calls; the embedder counts its own requests and calls no observer |

## Public interface

Exported by `fsm_llm.llm`: `LLMInterface`, `LiteLLMInterface`, `LiteLLMEmbedder`, `CompletionRequest`, `CompletionResponse`, `ModelToolCall`, `LLMUsage`, `LLMResponseError`, `ModelNotConfiguredError`, `EmbedTextsFn`, `cosine_similarity`, `check_tool_transcript`, `tool_exchange`, `resolve_model`, `implements_complete`, `interface_model`, `cut_off_note`, `decode_tool_arguments`, `is_malformed_tool_call_error`, `DEFAULT_EMBEDDING_MODEL` (`"ollama/embeddinggemma-2:740m"`), `DEFAULT_LLM_TIMEOUT_SECONDS` (120.0), `DEFAULT_MAX_TOKENS` (1000), `PLACEHOLDER_MODEL` (`"unset/placeholder"`). Other names are imported from their defining module.

```python
class LLMInterface:
    complete(request: CompletionRequest) -> CompletionResponse                   # acomplete
    generate_response(request: ResponseGenerationRequest) -> ResponseGenerationResponse  # agenerate_response
    generate_response_stream(request: ResponseGenerationRequest) -> Iterator[str]        # agenerate_response_stream
    extract_field(request: FieldExtractionRequest) -> FieldExtractionResponse    # aextract_field
    extract_bulk_data(request: BulkExtractionRequest) -> DataExtractionResponse  # aextract_bulk_data

LiteLLMInterface(model, api_key=None, temperature=..., max_tokens=..., timeout=..., retries=0, **kwargs)
    .usage() -> LLMUsage; .reset_usage() -> LLMUsage; .apology_retry_count
LiteLLMEmbedder(model, *, api_key=None, timeout=..., retries=0, **kwargs)
    .embed(texts: Sequence[str]) -> list[list[float]]                            # aembed

resolve_model(model: str | None = None) -> str
tool_exchange(content: str | None, calls, results: Sequence[str]) -> list[dict]
check_tool_transcript(messages: Sequence[Any]) -> None
implements_complete(llm: Any) -> bool
interface_model(llm: Any) -> str | None
cut_off_note(max_tokens: int | None) -> str
cosine_similarity(a: list[float], b: list[float]) -> float
decode_tool_arguments(raw: Any) -> dict[str, Any] | None
is_malformed_tool_call_error(exc: BaseException, *, tools_sent: bool) -> bool
```

## Data shapes

- `CompletionResponse.kind` is `"calls"`, `"final"` or `"malformed"` (a tool turn that cannot be run; no calls). It also carries `text` and `finish_reason`.
- Tool round: `{"role": "assistant", "content", "tool_calls": [{"id", "type": "function", "function": {"name", "arguments": <JSON text>}}]}` then one `{"role": "tool", "tool_call_id", "content"}` per call.
- Call types in `CALL_PROFILES`: `data_extraction`, `field_extraction`, `classification`, `response_generation`, `response_stream`, `greeting`, `completion`. Only `data_extraction` and `field_extraction` have a `schema`. An unknown type gets the default profile (usage kind complete, `Purpose.COMPLETE`).
- Usage kind: a streamed call is `stream` whatever its type; otherwise `profile_of(call_type).usage_kind`.
- Keys an observer sees (`OBSERVED_CALL_KEYS`): `model`, `messages`, `temperature`, `max_tokens`, `stream`, `response_format`, `tools`, `tool_choice`, `reasoning_effort`, `seed`.
- `salvage_envelope` keys: `message`, `intent`, `confidence`, `reasoning`, `selected_transition`, `extracted_data`.

## Invariants and constraints

- This layer imports only `core`, the kernel modules (`aio`, `constants`, `logging`, ...) and itself. Never import `fsm_llm.runtime`, `engine` or a subpackage; the event log reaches in through `observer.install_observer`. Enforced by `.importlinter`.
- litellm is imported in exactly one module, `providers/litellm.py` (contract `litellm-one-module`). Keep its `LITELLM_MODE` guard. No second request builder, send path or provider call.
- Every chat request goes through `_send` or `_asend` and is counted once. Embedding requests are counted in `LiteLLMEmbedder.aembed`.
- `resolve_model` has no built-in default; blank values and `PLACEHOLDER_MODEL` count as unset. It reads `LLM_MODEL` at call time.
- `check_tool_transcript` refuses and never repairs: no dropping orphans, no `str()` coercion of ids, no pairing by position.
- A tool turn with any invalid call is `malformed` with no calls; bad arguments are never coerced to `{}`.
- Tools and `response_format` never go in one request.
- Observer: allow-list only (never "copy all but secrets"), `begin_send` fails closed, `end_send`/`fail_send` never raise. `is_observed` depends on `_send`, `_asend` and `observes_requests` being defined at the right MRO position on `LiteLLMInterface`.
- Purpose and role are ContextVars. Never make them a `CompletionRequest` field, read them in a request builder, or hold either scope across a `yield`.
- The usage ledger only grows; `reset_usage` moves a marker. `add_usage` drops `by_role` (per-role split comes from the event log). Never sum a meter with a log projection.
- `classify_failure` order is the mapping: cancel first, then per exception in the cause chain (depth 8) the garbled-tool-call marker, class names, then integer `status_code >= 400`. Do not test status first or match other message text.
- `is_ollama_model` is an exact provider-prefix test (`ollama/`, `ollama_chat/`), not a substring test.
- `FIELD_EXTRACTION_JSON_SCHEMA` `value` must carry a type; never restore `"value": {}`. Only the `dict` field type allows `object`.
- Parsing: `reasoning` is never used as the user-facing reply. The terminal raw-text rung must stay construct-safe (slice to `RESPONSE_TEXT_MAX_LENGTH`). Do not widen the envelope guard to JSON found inside prose.
- Bulk extraction must not accept regex salvage: it uses `recover_json_object`, not `extract_json_from_text`.
- Brace matching and `remove_think_blocks` are linear on purpose (provider text, per-conversation lock held). Do not replace them with per-start rescans or a lazy regex, and do not replace the per-start scan with one global pass.
- `strip_think_and_fences` strips only a fence that starts the reply, and the closing fence only after a leading one was stripped.

## Dependencies

- External: `litellm` (only `providers/litellm.py`).
- `fsm_llm.aio`: `run_sync`, `iterate_sync`, `aiterate`, `acall`, `aoffload`, `SYNC`.
- `fsm_llm.constants`: `ENV_LLM_MODEL`, reserved kwargs, usage kinds, user-turn constants, `TRUNCATED_SALVAGE_CONFIDENCE`, `MALFORMED_TOOL_CALL_MARKERS`.
- `fsm_llm.core.definitions` (models, errors, `FINISH_REASON_LENGTH`, `RESPONSE_TEXT_MAX_LENGTH`), `fsm_llm.core.codes` (`Purpose`, `LlmFailureCode`, `Reason`), `fsm_llm.core.coerce`.
- `fsm_llm.logging.logger`.

## Failure modes

- `resolve_model` with nothing set: `ModelNotConfiguredError` (an `FSMError` and a `ValueError`).
- `check_tool_transcript`: `LLMResponseError` naming the first bad entry. `tool_exchange`: `ValueError` on empty calls, length mismatch or a non-str result.
- `LiteLLMInterface` public methods wrap provider, network and parse failures in `LLMResponseError`; `CancelledError` is not wrapped. A garbled-tool-call provider error on a request with tools returns `kind="malformed"` from `complete`.
- `LiteLLMEmbedder`: provider errors propagate unchanged; invalid vectors raise `LLMResponseError`; bad input types raise `TypeError`.
- Reply cut at `max_tokens` (`finish_reason == "length"`): one WARNING for a non-streamed call; `truncated=True` on generation and field-extraction responses; `finish_reason` on a `CompletionResponse`. A stream gets no WARNING or flag, and a cut bulk reply that still parses is unflagged.
- Cut reply generation: the embedded-JSON rung runs first (`_embedded_reply` -> `extract_json_from_text` -> `salvage_envelope`), so a cut envelope that does not parse but whose `message` string is closed before the cut is returned as that `message`, flagged `truncated` (`{"message": "Done.", "reasoning": "because the us` returns `Done.`). Only when no rung yields a message and the text opens with `{` or `[` and does not parse is it replaced by `_CUT_OFF_FALLBACK_MESSAGE` (for example `{"message": "Your booking is conf`). A cut prose reply is returned as is.
- Field extraction with no usable value returns `is_valid=False`, confidence 0.0 (the `validation_error` names the cut when there was one). A salvaged cut-off value is returned at `TRUNCATED_SALVAGE_CONFIDENCE`.
- `generate_response` retries once, only when the parsed message equals `_GENERIC_FALLBACK_MESSAGE`. The cut-off message is a different string so it does not trigger the retry.
- `classify_failure` never raises; an unplaced exception is `LlmFailureCode.UNKNOWN`. `reason_of_llm_error` gives `Reason.PROMPT_TOO_LARGE` for a `PromptTooLargeError`, else `Reason.PROVIDER_ERROR`.
- `cosine_similarity` on vectors of different length returns 0.0 with a WARNING.

## Working here

- Read the `# DECISION` anchors in a file before editing near them, especially `parsing.py` and `json_extraction.py`.
- New call type or changed call-type behavior: edit `CALL_PROFILES` in `call_types.py`; usage kind, log purpose and forced schema all read it.
- New request rule: `RequestMixin._build_call_params` in `providers/request.py`. A new key an event log may see must be added to `OBSERVED_CALL_KEYS` deliberately.
- New public interface method: add the sync method and its `a` default to `LLMInterface`; on `LiteLLMInterface` write the async body first, wrap it with `run_sync`, and add the sync name to `_SYNC_TWINS` in `providers/call.py`.
- New public name: add it to `__init__.py` `__all__` and regenerate the API snapshot with `make api-snapshot`.
- Tests patch provider calls on the module that looks them up: `fsm_llm.llm.providers.litellm.completion` / `.acompletion` / `.get_supported_openai_params`, `fsm_llm.llm.providers.embedder.embedding` / `.aembedding`.
- From the repo root, with the project venv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_llm_unit.py tests/test_fsm_llm/test_llm_request_path.py tests/test_fsm_llm/test_llm_complete.py tests/test_fsm_llm/test_llm_async.py tests/test_fsm_llm/test_llm_usage.py tests/test_fsm_llm/test_llm_observer.py tests/test_fsm_llm/test_llm_finish_reason.py tests/test_fsm_llm/test_llm_parse_fallback_seam.py tests/test_fsm_llm/test_llm_similarity.py tests/test_fsm_llm/test_ollama.py tests/test_fsm_llm/test_purpose.py tests/test_fsm_llm/test_failure_codes.py tests/test_fsm_llm/test_resolve_model.py tests/test_fsm_llm/test_embedder.py
make lint-imports
make type-check
```
