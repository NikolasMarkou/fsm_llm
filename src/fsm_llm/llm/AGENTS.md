# llm

Path: `src/fsm_llm/llm`
Purpose: The one LLM layer: the provider-neutral `LLMInterface`, its LiteLLM implementation and embedder (`providers/`), reply parsing, the usage meter, and the request observer and labels the event log reads.

## Scope

- Here: the interface and its async twins, `resolve_model`, tool transcript checks, the one request builder and send family, reply parsing and recovery, usage counting, the observer seam, purpose and role labels, failure codes, cosine similarity.
- Not here: the request and response models and `LLMResponseError` (`fsm_llm.core.definitions`), the `Purpose`, `LlmFailureCode` and `Reason` enums (`fsm_llm.core.codes`), the sync and async bridge (`fsm_llm.aio`), the turn pipeline and `Classifier` (`fsm_llm.engine`), the event log that implements the observer (`fsm_llm.runtime`), tool execution.
- The layer imports `fsm_llm.core`, the kernel and itself only. `import fsm_llm.llm` imports litellm.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The public names, one static `__all__`. `completion`, `embedding` and `get_supported_openai_params` are not names of this package |
| `interface.py` | `LLMInterface` (sync methods and the `a*` defaults), `resolve_model`, `PLACEHOLDER_MODEL`, `tool_exchange`, `check_tool_transcript`, `implements_complete`, `interface_model`, the connection defaults |
| `call_types.py` | `CallProfile`, `CALL_PROFILES`, `profile_of`: the one place a `call_type` string gets a usage kind, a log purpose and a forced reply schema |
| `parsing.py` | `ParseMixin` (the reply and field-extraction parsers, each a ladder from JSON to raw text), `_flag_cut_off`, `cut_off_note`, the two fallback messages |
| `json_extraction.py` | `extract_json_from_text`, `recover_json_object`, `salvage_envelope`, `balanced_json_objects` |
| `text.py` | `resolve_reasoning_trace` (the one reader of the trace field), `remove_think_blocks`, `LeadingThinkStripper`, `strip_think_and_fences` |
| `ollama.py` | `is_ollama_model`, the Ollama request parameters and message preparation, the extraction JSON schemas |
| `usage.py` | `UsageRecord`, `fold`, `add_usage`, `usage_kind`, `ledger_mark`, `ledger_since`, the private per-instance meter (`_UsageMeter`, `_Metered`) |
| `observer.py` | `RequestObserver` Protocol, `install_observer`, `reset_observer`, the `begin_send`, `end_send`, `fail_send` helpers and their `a` twins, `is_observed`, `OBSERVED_CALL_KEYS` |
| `purpose.py` | `purpose_scope`, `current_purpose`, `resolve_purpose`, `role_scope`, `current_role`: ContextVar labels of a model call |
| `failures.py` | `classify_failure` (an exception to an `LlmFailureCode`), `reason_of_llm_error` |
| `similarity.py` | `EmbedTextsFn`, `cosine_similarity` |
| `providers/` | The LiteLLM implementation; its `__init__.py` imports nothing |
| `providers/litellm.py` | `LiteLLMInterface`, the one `import litellm` with its environment guard, the bindings `completion`, `acompletion`, `get_supported_openai_params`, and `_send` and `_asend` |
| `providers/request.py` | `RequestMixin._build_call_params` (the one request builder), `_connection_params` and the model checks shared with the embedder |
| `providers/send.py` | `SendMixin`: what surrounds one provider call (usage meter, observer, cut-off warning) |
| `providers/call.py` | `CallMixin._amake_llm_call` (the non-streaming call, recovery from a reasoning trace), `_SYNC_TWINS`, `warn_bypassed_twins` |
| `providers/reply.py` | `_completion_response` (the reader of a `complete` reply), `decode_tool_arguments`, `is_malformed_tool_call_error` |
| `providers/embedder.py` | `LiteLLMEmbedder` (`embed`, `aembed`), with its own usage counters and no observer |

## Rules

- litellm is imported in exactly one module, `providers/litellm.py` (contract `litellm-one-module` in `.importlinter`), so every chat request has one builder and one send family and is counted and observed once. Never add a second request builder, send path or provider call; the embedder takes `embedding` and `aembedding` from that module.
- That import runs with `LITELLM_MODE=PRODUCTION`, set only when the caller set none and removed afterwards, so litellm's import-time `load_dotenv()` is skipped. Keep the guard at the one import site and never leave the variable set.
- `litellm.suppress_debug_info = True` is set once, at import of that module. Never set it per call or in another module.
- The layer never imports `fsm_llm.runtime`, `fsm_llm.engine` or a subpackage. The event log reaches in only through `observer.install_observer`.
- On `LiteLLMInterface` the `a` method is the one body and the sync name is `run_sync` (a stream: `iterate_sync`) over it. Never write a second sync body.
- The base `LLMInterface` goes the other way: its `a*` defaults run the sync method through `aio.aoffload` (a worker thread, inline in sync mode). A cancelled await does not stop that thread, and concurrent awaits run the sync method on several threads at once.
- Inner calls go through `acall(self, "<name>", ...)`: in sync mode (`aio.SYNC` set by `run_sync`) it calls the sync name, so a patch of it still intercepts; in async mode it awaits the `a` name when the attribute exists, else runs the sync name on a worker thread.
- `acall` picks the twin by attribute presence, never by MRO. A subclass of `LiteLLMInterface` that overrides a name of `_SYNC_TWINS` without its `a` twin is bypassed by async callers and only gets a `RuntimeWarning` at its class statement; an `a` twin overridden alone is supported.
- A new public method: write the async body first, make the sync name the wrapper, add the sync name to `_SYNC_TWINS`.
- A test patches a provider call on the module that looks it up: `fsm_llm.llm.providers.litellm.completion`, `.acompletion`, `.get_supported_openai_params`, and `fsm_llm.llm.providers.embedder.embedding`, `.aembedding`. Never patch `fsm_llm.llm` or `fsm_llm.llm.providers`.
- Every chat request goes through `_send` or `_asend` and is counted there once. Never count in a public method and never read usage off a stream. Change the two together, through the `send.py` helpers.
- `_send`, `_asend` and the `observes_requests` marker stay on `LiteLLMInterface`: `observer.is_observed` compares the MRO position of the classes that define them. A subclass that replaces `_send` or `_asend` and calls the hooks restates the marker.
- `_asend` also catches `asyncio.CancelledError`: a cancelled request was already sent, so it is recorded as failed before the cancel goes on. Never narrow or swallow that arm.
- The observer gets an allow-listed copy of the request (`OBSERVED_CALL_KEYS`), never the whole `call_params`. `begin_send` fails closed (a raising observer stops the request); `end_send` and `fail_send` never raise.
- Purpose and role are ContextVars read where events are written. Never make either a `CompletionRequest` field, a request-builder input or a provider keyword, and never hold a scope across a `yield`.
- The usage ledger only grows and `reset_usage` moves a marker. Never sum a meter with a projection of the event log; `add_usage` drops `by_role`.
- A reply cut at `max_tokens` (`finish_reason == "length"`) is a value, never an exception: one WARNING per non-streamed reply (`_warn_if_cut`), `truncated=True` on the reply and field-extraction responses, `finish_reason` and the `truncated` property on a `CompletionResponse`. A stream gets no warning and no flag.
- A cut reply that opens as JSON, does not parse and yields no readable `message` becomes the cut-off message, a different string from the generic fallback, so the single apology retry of `agenerate_response` does not fire on it. Cut prose is returned as is.
- `resolve_model` has no built-in default: the argument, then `LLM_MODEL` read at call time, then `ModelNotConfiguredError`. A blank value and `PLACEHOLDER_MODEL` count as unset.
- `check_tool_transcript` refuses and never repairs: no dropped orphan, no coerced id, no pairing by position.
- A tool turn with one invalid call (no id, a repeated id, no name, arguments that are not a JSON object) is `malformed` with no calls. Never coerce bad arguments or drop only the bad call.
- Tools and a `response_format` never go in one request, and a tool turn never gets the forced extraction format or the structured temperature 0, whatever its `call_type`.
- Retries go to the provider SDK as `max_retries`, never `num_retries` and never a hand-rolled loop. The only extra attempt is the one apology retry.
- A user turn with content `None` and one with `""` are different facts and get different filler turns. Never collapse them.
- `api_key` is kept in the instance's `kwargs` and sent per request. Never write it to `os.environ`.
- `is_ollama_model` is an exact provider-prefix test (`ollama/`, `ollama_chat/`), never a substring test.
- Parsing: `reasoning` is never the user-facing reply, a serialized envelope is never shown as text, and bulk extraction uses `recover_json_object`, never the envelope salvage of `extract_json_from_text`.
- Brace matching and `remove_think_blocks` are linear on purpose (provider text of any size). Never replace them with a lazy regex or a rescan per start.
- `classify_failure` matches class names in the MRO and the cause chain, in table order, with the garbled-tool-call marker first. Never match by `isinstance`, by status first or by other message text; it imports no provider library.
- The many one-line comments in `parsing.py`, `json_extraction.py` and `providers/request.py` each guard one past defect. Read them before editing nearby.

## Failure modes

- `ModelNotConfiguredError` (an `FSMError` and a `ValueError`): `resolve_model` found no model.
- `ValueError`: a blank `model`, a temperature outside 0.0 to 2.0 or `max_tokens` below 1 in a constructor; `tool_exchange` given no call, unequal lengths or a non-string result.
- `LLMResponseError`: every provider, network and parse failure of a `LiteLLMInterface` public method, chained from its cause (a `CancelledError` is not wrapped); a transcript `check_tool_transcript` refuses; a reply with no choices, or with empty content that the reasoning trace cannot fill; a stream whose every delta is empty; bulk extraction text that is no JSON object (the message names the cut when there was one); an embedding reply with a wrong count, a non-vector, an empty or non-finite vector, mixed dimensions or bad indexes.
- Not an error: a provider error that names a garbled tool call, on a request with tools, is `CompletionResponse(kind="malformed")`; a bulk reply that is valid JSON but no object is an empty `DataExtractionResponse`; a field extraction with no usable value is `is_valid=False`.
- `NotImplementedError`: `complete`, `extract_field` or `extract_bulk_data` on an interface that does not implement it.
- `TypeError`: `LiteLLMEmbedder.embed` given one string or a non-string item. Provider errors of the embedder propagate unchanged.
- `classify_failure` never raises: what it cannot place is `LlmFailureCode.UNKNOWN`.

## Testing

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_llm_unit.py tests/test_fsm_llm/test_llm_request_path.py tests/test_fsm_llm/test_llm_complete.py tests/test_fsm_llm/test_llm_async.py tests/test_fsm_llm/test_llm_extract.py tests/test_fsm_llm/test_llm_usage.py tests/test_fsm_llm/test_llm_observer.py tests/test_fsm_llm/test_llm_finish_reason.py tests/test_fsm_llm/test_llm_parse_fallback_seam.py tests/test_fsm_llm/test_llm_similarity.py tests/test_fsm_llm/test_ollama.py tests/test_fsm_llm/test_purpose.py tests/test_fsm_llm/test_failure_codes.py tests/test_fsm_llm/test_resolve_model.py tests/test_fsm_llm/test_embedder.py
```

- `tests/test_fsm_llm/test_no_implicit_env.py` holds the `LITELLM_MODE` guard in a fresh process; `test_llm_provider_banner.py` holds `suppress_debug_info`.
- `tests/test_fsm_llm_regression/test_patch_targets.py` fails on a patch string aimed at a package that only re-exports the name; `test_import_contract.py` runs `.importlinter`.
- `tests/fixtures/role_overlay_request_bytes.json` (read by `tests/test_fsm_llm/test_role_overlay.py`) pins the sha256 of every request of a run with no role: a label must move no request byte.
- `tests/fixtures/api_snapshot.txt` pins the public names: regenerate with `make api-snapshot` after a change to `__all__`.
