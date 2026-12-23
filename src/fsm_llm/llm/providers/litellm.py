"""``LiteLLMInterface``: the provider implementation, and the ONE module of the package that
imports litellm.

It owns the ``import litellm`` line with its ``LITELLM_MODE`` guard, the ``suppress_debug_info``
setting and the provider bindings (``embedding`` and ``aembedding`` are bound here for
``providers/embedder.py``). A test that replaces a provider call patches the module that looks
it up.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
from typing import Any

# Import litellm with LITELLM_MODE=PRODUCTION (it loads a `.env` otherwise) and restore the environment after; keep this at the one import site.
_LITELLM_MODE_PREVIOUS = os.environ.get("LITELLM_MODE")
if _LITELLM_MODE_PREVIOUS is None:
    os.environ["LITELLM_MODE"] = "PRODUCTION"
try:
    import litellm

    # ``embedding`` and ``aembedding`` are not looked up in this module: they are bound
    # for ``providers/embedder.py``, which takes them from here.
    from litellm import (  # noqa: F401
        acompletion,
        aembedding,
        completion,
        embedding,
        get_supported_openai_params,
    )
finally:
    if _LITELLM_MODE_PREVIOUS is None:
        os.environ.pop("LITELLM_MODE", None)
del _LITELLM_MODE_PREVIOUS

from fsm_llm.aio import acall, aiterate, iterate_sync, run_sync
from fsm_llm.constants import (
    DEFAULT_TEMPERATURE,
    RESERVED_LLM_CALL_KWARGS,
)
from fsm_llm.core.coerce import coerce_confidence
from fsm_llm.core.definitions import (
    FINISH_REASON_LENGTH,
    BulkExtractionRequest,
    CompletionRequest,
    CompletionResponse,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    LLMResponseError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.llm.interface import (
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOKENS,
    LLMInterface,
)
from fsm_llm.llm.json_extraction import recover_json_object
from fsm_llm.llm.parsing import (
    _GENERIC_FALLBACK_MESSAGE,
    ParseMixin,
    _finish_reason,
    _flag_cut_off,
    cut_off_note,
)
from fsm_llm.llm.text import (
    LeadingThinkStripper,
    resolve_reasoning_trace,
    strip_think_and_fences,
)
from fsm_llm.llm.usage import _Metered
from fsm_llm.logging import logger

from .call import CallMixin, warn_bypassed_twins
from .reply import _completion_response, is_malformed_tool_call_error
from .request import RequestMixin, _checked_model, _warn_reserved_kwargs
from .send import SendMixin

# Guards apology_retry_count at module level, never in __init__: tests build LiteLLMInterface through __new__.
_APOLOGY_COUNT_LOCK = threading.Lock()


# Top-level keys of the bulk-extraction envelope the pipeline asks for
# (`{"extracted_data": {...}, "confidence": ..., "reasoning": ...}`). Dropped
# from a FLAT reply's data in `extract_bulk_data`.
_BULK_ENVELOPE_KEYS = frozenset({"confidence", "reasoning"})


# Silence litellm's stdout banner once here, the one place litellm is configured; never per call or in another module.
litellm.suppress_debug_info = True


class LiteLLMInterface(
    RequestMixin, ParseMixin, CallMixin, SendMixin, LLMInterface, _Metered
):
    """The LiteLLM implementation of ``LLMInterface``, for any provider litellm routes.

    Each ``a*`` method is the one body and the sync name is ``run_sync`` (a stream:
    ``iterate_sync``) over it. Every public method raises ``LLMResponseError`` for a
    provider, network or parse failure, chained from its cause. Each request is
    counted once on the instance's usage meter (``usage()``, ``reset_usage()``).
    """

    # (model, result) of the last successful get_supported_openai_params call.
    _supported_params_memo: tuple[str, list[str] | None] | None = None
    # Times the apology retry fired on this instance (read-only for callers).
    apology_retry_count: int = 0
    # Every request goes through ``_send`` or ``_asend`` (one send family), so the request
    # observer sees it.
    observes_requests = True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        warn_bypassed_twins(cls)

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        timeout: float | None = DEFAULT_LLM_TIMEOUT_SECONDS,
        retries: int = 0,
        **kwargs,
    ):
        """Configure the connection.

        Args:
            model: Model identifier as litellm names it (e.g. "gpt-4o").
            api_key: Optional API key, sent per request and never written to the
                environment; without it the provider's environment variable is used.
            temperature: Sampling temperature, 0.0 to 2.0.
            max_tokens: Maximum tokens of a reply, at least 1.
            timeout: Seconds one provider call may take (``None`` for no timeout).
            retries: ADDITIONAL attempts the provider SDK makes after a transient
                failure (connection error, timeout, 429, 5xx; never a 400 or 401).
                The value REPLACES the SDK's own retry count: at 0 or below nothing
                is sent and the SDK default applies, so a small positive value can
                lower resilience. Ignored by providers not routed through the
                OpenAI SDK (Ollama).
            **kwargs: Additional LiteLLM parameters, sent with every request.

        Raises ``ValueError`` for a blank *model*, a temperature outside the range
        or ``max_tokens`` below 1.
        """
        _checked_model(model)
        if not 0.0 <= temperature <= 2.0:
            raise ValueError(
                f"temperature must be between 0.0 and 2.0, got {temperature}"
            )
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be a positive integer, got {max_tokens}")

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.retries = retries
        self.kwargs = kwargs
        _warn_reserved_kwargs("LiteLLMInterface", kwargs, RESERVED_LLM_CALL_KWARGS)

        self._configure_api_keys(api_key)

        logger.info(f"Initialized LiteLLM interface with model: {model}")

    def _configure_api_keys(self, api_key: str | None) -> None:
        """Keep the API key in ``self.kwargs``; never write it to ``os.environ``."""
        if not api_key:
            logger.debug("No API key provided, using environment variables")
            return

        self.kwargs["api_key"] = api_key
        logger.debug("Set API key in kwargs")

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        """Generate the user-facing reply of Pass 2 (``run_sync`` over the twin).

        A reply with no usable text is retried once.
        """
        return run_sync(self.agenerate_response(request))

    async def agenerate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        """The async twin of ``generate_response`` and its one body (the apology retry too)."""
        try:
            start_time = time.time()

            logger.debug(f"Generating response with {self.model}")
            logger.debug(
                f"Final state context: current state, transition: {request.transition_occurred}"
            )

            messages: list[dict[str, str | None]] = [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_message},
            ]

            response = await acall(
                self,
                "_make_llm_call",
                messages,
                "response_generation",
                response_format=request.response_format,
                temperature=request.temperature,
            )
            response_time = time.time() - start_time

            logger.debug(f"Response generation completed in {response_time:.2f}s")

            parsed = _flag_cut_off(
                self._parse_response_generation_response(
                    response, structured=request.response_format is not None
                ),
                response,
            )
            # The apology means nothing usable came back: retry once and return that result, no loop, and never retry on any other outcome.
            if parsed.message == _GENERIC_FALLBACK_MESSAGE:
                logger.warning(
                    "Response generation yielded no usable text; retrying once"
                )
                with _APOLOGY_COUNT_LOCK:
                    self.apology_retry_count += 1
                try:
                    retried = await acall(
                        self,
                        "_make_llm_call",
                        messages,
                        "response_generation",
                        response_format=request.response_format,
                        temperature=request.temperature,
                    )
                    return _flag_cut_off(
                        self._parse_response_generation_response(
                            retried, structured=request.response_format is not None
                        ),
                        retried,
                    )
                except Exception as retry_error:
                    logger.warning(f"Response generation retry failed: {retry_error!s}")
            return parsed

        except LLMResponseError:
            raise
        except Exception as e:
            # Broad catch is intentional: wraps any litellm/network/parsing
            # error into LLMResponseError at the system boundary.
            error_msg = f"Response generation failed: {e!s}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg) from e

    def generate_response_stream(
        self, request: ResponseGenerationRequest
    ) -> Iterator[str]:
        """Stream the Pass 2 reply as text chunks.

        Lazy: nothing is sent before the first ``next``; closing the iterator
        closes the provider stream. Pass 1 is never streamed.
        """
        return iterate_sync(self.agenerate_response_stream(request))

    async def agenerate_response_stream(
        self, request: ResponseGenerationRequest
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``generate_response_stream`` and its one body.

        Closing it (``aclose``) closes the provider stream.
        """
        try:
            messages: list[dict[str, str | None]] = [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_message},
            ]

            # Build the call params through the shared builder, never a second copy; `stream=True` only adds `"stream": True`.
            call_params = self._build_call_params(
                messages,
                "response_generation",
                response_format=request.response_format,
                stream=True,
                temperature=request.temperature,
            )

            response = await acall(
                self, "_send", call_params, call_type="response_generation"
            )

            accumulated: list[str] = []
            reasoning_parts: list[str] = []
            # Inline reasoning in front of the reply is not shown (nor stored in
            # history), as in `_parse_response_generation_response`.
            shown = LeadingThinkStripper()
            async with aclosing(aiterate(response)) as chunks:
                async for chunk in chunks:
                    # `getattr(..., None)` is safe here: an absent and a present-but-falsy `choices` both skip the chunk.
                    choices = getattr(chunk, "choices", None)
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue
                    # Read a Delta through the shared resolver (the field precedence
                    # of a Message); never hand-roll the `thinking` lookup here.
                    frag = resolve_reasoning_trace(delta)
                    if frag:
                        reasoning_parts.append(frag)
                    content = getattr(delta, "content", None)
                    if content is not None:
                        accumulated.append(content)
                        for text in shown.feed(content):
                            yield text

            held = shown.close()
            if held:
                yield held

            # A stream whose every delta.content is "" is a FAILURE, never a silent
            # empty reply. Recover from the reasoning trace ACCUMULATED across all
            # chunks, never the final delta alone: a provider may stream the
            # reasoning one fragment per chunk.
            if not "".join(accumulated):
                full_trace = "".join(reasoning_parts)
                recovered = (
                    self._recover_content_from_trace(full_trace) if full_trace else None
                )
                if not recovered:
                    raise LLMResponseError("LLM returned empty content")
                yield recovered

        except LLMResponseError:
            raise
        except Exception as e:
            error_msg = f"Streaming response generation failed: {e!s}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg) from e

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        """Extract a single specific field from user input."""
        return run_sync(self.aextract_field(request))

    async def aextract_field(
        self, request: FieldExtractionRequest
    ) -> FieldExtractionResponse:
        """The async twin of ``extract_field`` and its one body."""
        try:
            start_time = time.time()

            logger.debug(
                f"Extracting field '{request.field_name}' "
                f"(type={request.field_type}) with {self.model}"
            )

            messages: list[dict[str, str | None]] = [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_message},
            ]

            response = await acall(
                self,
                "_make_llm_call",
                messages,
                "field_extraction",
                response_format=self._typed_field_format(request.field_type),
            )
            response_time = time.time() - start_time

            logger.debug(
                f"Field extraction for '{request.field_name}' "
                f"completed in {response_time:.2f}s"
            )

            return _flag_cut_off(
                self._parse_field_extraction_response(response, request), response
            )

        except LLMResponseError:
            raise
        except Exception as e:
            # Broad catch is intentional: wraps any litellm/network/parsing
            # error into LLMResponseError at the system boundary.
            error_msg = f"Field extraction failed for '{request.field_name}': {e!s}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg) from e

    def extract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        """Extract free-form key/value data per a state's extraction_instructions.

        - A reply that is no dict-shaped payload, non-object JSON included, is an
          EMPTY ``DataExtractionResponse`` ("the model found nothing"), never an
          error.
        - Text that is not JSON gets ``recover_json_object`` ONCE (prose around a
          JSON object), never envelope salvage; if that fails it is a failure.
        - A failure raises ``LLMResponseError``, chained from its cause.
        - A FLAT reply (no ``extracted_data`` wrapper) loses its top-level
          ``confidence`` and ``reasoning`` keys; the caller filters empty values.
        """
        return run_sync(self.aextract_bulk_data(request))

    async def aextract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        """The async twin of ``extract_bulk_data`` and its one body."""
        try:
            messages: list[dict[str, str | None]] = [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_message},
            ]

            response = await acall(self, "_make_llm_call", messages, "data_extraction")
            content = response.choices[0].message.content

            if isinstance(content, str):
                content = strip_think_and_fences(content)
                try:
                    data = json.loads(content)
                except json.JSONDecodeError as e:
                    # One recovery rung: prose around a JSON object.
                    # `recover_json_object`, not `extract_json_from_text`: the
                    # keys here are free, so keys the chat envelope salvage
                    # reads out of unparseable text are not an extraction.
                    # None means there is nothing parseable and the original
                    # decode error is raised below.
                    data = recover_json_object(content)
                    if data is None:
                        if _finish_reason(response) == FINISH_REASON_LENGTH:
                            raise LLMResponseError(
                                "Bulk data extraction failed: "
                                f"{cut_off_note(self.max_tokens)}; the cut text "
                                f"is not valid JSON ({e!s})"
                            ) from e
                        raise
            elif isinstance(content, dict):
                data = content
            else:
                return DataExtractionResponse(extracted_data={})

            if not isinstance(data, dict):
                # Valid JSON that is not an object (`[1,2]`, `null`, `42`):
                # "the model found nothing", per the contract above.
                return DataExtractionResponse(extracted_data={})

            # A flat reply's top-level `confidence` and `reasoning` are metadata and never enter context; never return the flat object verbatim.
            if "extracted_data" in data:
                extracted = data["extracted_data"]
            else:
                extracted = {
                    k: v for k, v in data.items() if k not in _BULK_ENVELOPE_KEYS
                }
            if not isinstance(extracted, dict):
                return DataExtractionResponse(extracted_data={})

            try:
                confidence = coerce_confidence(data.get("confidence", 1.0), 1.0)
            except (TypeError, ValueError):
                # An uncoercible score (`"high"`, `null`, `{...}`) must not
                # discard the extracted data: fall back to the field default.
                # The signal is lost, the data is not.
                confidence = 1.0
            return DataExtractionResponse(
                extracted_data=extracted, confidence=confidence
            )

        except LLMResponseError:
            raise
        except Exception as e:
            # Broad catch is intentional: wraps any litellm/network/parsing
            # error into LLMResponseError at the system boundary, matching
            # extract_field's error boundary above.
            error_msg = f"Bulk data extraction failed: {e!s}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg) from e

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Send one completion through the shared builder and read the reply.

        ``tools`` are sent as given; a ``response_format`` only when the model
        supports it (else a WARNING). A provider error that names a garbled tool
        call, on a request with tools, is a ``malformed`` reply, not an error.
        Raises ``LLMResponseError`` when the provider call fails or the reply
        cannot be read.
        """
        return run_sync(self.acomplete(request))

    async def acomplete(self, request: CompletionRequest) -> CompletionResponse:
        """The async twin of ``complete`` and its one body."""
        # One request primitive: no second builder, completion binding or per-kind method; building the request is inside the error boundary too.
        try:
            call_params = self._build_call_params(
                request.messages,
                request.call_type,
                response_format=request.response_format,
                tools=request.tools,
                tool_choice=request.tool_choice,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
            )
        except Exception as e:
            # Broad catch is intentional: the documented error of complete.
            error_msg = f"Completion request could not be built: {e!s}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg) from e
        try:
            response = await acall(
                self, "_send", call_params, call_type=request.call_type
            )
        except Exception as e:
            # Broad catch is intentional: the provider boundary. A garbled
            # tool call is a model behaviour, every other failure an outage.
            if is_malformed_tool_call_error(e, tools_sent=request.tools is not None):
                logger.warning(f"Provider rejected a garbled tool call: {e!s}")
                return CompletionResponse(kind="malformed")
            error_msg = f"Completion call failed: {e!s}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg) from e
        try:
            return _completion_response(response)
        except LLMResponseError:
            raise
        except Exception as e:
            # Broad catch is intentional: reading a reply is total;
            # a shape the normaliser did not foresee is a garbled reply.
            error_msg = f"Malformed LLM response shape: {e!s}"
            logger.error(error_msg)
            raise LLMResponseError(error_msg) from e

    def _send(self, call_params: dict[str, Any], *, call_type: str) -> Any:
        """Send one built request to the provider: the one ``completion`` call.

        Returns the raw provider reply (a stream iterator when streaming); errors
        propagate unchanged. The request is counted once on the usage meter under
        the kind of ``call_type`` (``stream`` for a streamed call): a raising one as a
        call and an error, a streamed one as a call with usage missing.
        """
        kind, meter, token = self._begin_send(call_params, call_type)
        try:
            response = completion(**call_params)
        except Exception as exc:
            # Broad catch is intentional: count the failed request, re-raise
            # it unchanged for the caller's own error boundary.
            self._failed_send(meter, kind, token, exc)
            raise
        return self._finished_send(meter, kind, token, call_params, call_type, response)

    async def _asend(self, call_params: dict[str, Any], *, call_type: str) -> Any:
        """The async twin of ``_send``: the one ``acompletion`` call.

        It feeds the meter and the observer through the same helpers in the same
        order, so a request counts once and is logged once on either transport.
        """
        # Two transports, one send family: `acompletion` uses the same builder and send helpers; never write a second send path or count in a public method.
        kind, meter, token = await self._abegin_send(call_params, call_type)
        try:
            response = await acompletion(**call_params)
        except (Exception, asyncio.CancelledError) as exc:
            # This arm also catches the cancel: a cancelled request was already sent, so it is recorded as failed before the cancel goes on; never narrow or swallow it.
            self._failed_send(meter, kind, token, exc)
            raise
        return await self._afinished_send(
            meter, kind, token, call_params, call_type, response
        )

    def _supported_openai_params(self) -> list[str] | None:
        """Return litellm's supported-param list for ``self.model``, memoised per model.

        Only a successful result is memoised (``None`` for an unknown model included);
        an exception propagates and the next call retries.
        """
        memo = self._supported_params_memo
        if memo is not None and memo[0] == self.model:
            return memo[1]
        result = get_supported_openai_params(model=self.model)
        self._supported_params_memo = (self.model, result)
        return result
