"""The provider-neutral LLM interface: ``LLMInterface``, ``tool_exchange``,
``check_tool_transcript`` and ``resolve_model`` (the one model resolver) and the connection
defaults.
"""

from __future__ import annotations

import abc
import json
import os
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import aclosing
from typing import Any

from fsm_llm.aio import aiterate, aoffload
from fsm_llm.constants import ENV_LLM_MODEL
from fsm_llm.core.definitions import (
    BulkExtractionRequest,
    CompletionRequest,
    CompletionResponse,
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    LLMResponseError,
    ModelNotConfiguredError,
    ModelToolCall,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)

# Defaults of the provider connection, defined once here (the one LLM layer) and
# read by the API, the classifier, the CLI runner and the agents.
DEFAULT_MAX_TOKENS = 1000


DEFAULT_LLM_TIMEOUT_SECONDS = 120.0


# The embedding model ``LiteLLMEmbedder`` consumers default to (a local Ollama
# model; no key needed).
DEFAULT_EMBEDDING_MODEL = "ollama/embeddinggemma-2:740m"


_TRANSCRIPT_ROLES = frozenset({"system", "user", "assistant", "tool"})


def tool_exchange(
    content: str | None,
    calls: Sequence[ModelToolCall | Mapping[str, Any]],
    results: Sequence[str],
) -> list[dict[str, Any]]:
    """The transcript messages of one tool round, paired.

    ``content`` is the text the model wrote beside its calls (empty or ``None``
    gives ``content: None``). ``calls`` are the round's calls, as ``ModelToolCall``
    or as its JSON dict ``{"id", "name", "arguments"}``, at least one; ``results``
    holds one tool-result text per call, in the same order.

    Returns new dicts: the assistant message with its ``tool_calls`` followed by
    one ``{"role": "tool", "tool_call_id", "content"}`` per call, the shape
    ``check_tool_transcript`` accepts. Raises ``ValueError`` when ``calls`` is
    empty, the lengths differ, a call is invalid or a result is not a ``str``.
    """
    if not calls:
        raise ValueError("tool_exchange needs at least one call")
    if len(calls) != len(results):
        raise ValueError(
            f"tool_exchange got {len(calls)} calls but {len(results)} results"
        )
    parsed = [
        call if isinstance(call, ModelToolCall) else ModelToolCall.model_validate(call)
        for call in calls
    ]
    for index, result in enumerate(results):
        if not isinstance(result, str):
            raise ValueError(
                f"tool_exchange results[{index}] is {type(result).__name__}, not str"
            )
    assistant: dict[str, Any] = {
        "role": "assistant",
        "content": content or None,
        "tool_calls": [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(call.arguments),
                },
            }
            for call in parsed
        ],
    }
    return [
        assistant,
        *(
            {"role": "tool", "tool_call_id": call.id, "content": result}
            for call, result in zip(parsed, results, strict=True)
        ),
    ]


def implements_complete(llm: Any) -> bool:
    """Whether ``llm`` is an ``LLMInterface`` whose ``complete`` is not the base one.

    True for a subclass override, a callable assigned on the instance and a
    ``Mock(spec=LLMInterface)`` attribute. Never raises.
    """
    if not isinstance(llm, LLMInterface):
        return False
    method = getattr(llm, "complete", None)
    return getattr(method, "__func__", None) is not LLMInterface.complete


PLACEHOLDER_MODEL = "unset/placeholder"
"""A model id that names nothing and is never sent to a provider.

A config that must hold a model string although an injected interface owns the
model (the settings of an agent given only ``llm_interface=``) holds
this one. :func:`resolve_model` counts it as unset, so a config that outlives its
interface fails with the no-model error where a model is needed, never with the
provider's "LLM Provider NOT provided"."""


def resolve_model(model: str | None = None) -> str:
    """The model name to use: *model*, else env ``LLM_MODEL``; never a default.

    Returns the first usable candidate, stripped. ``$LLM_MODEL`` is read now,
    never at import. A blank value and ``PLACEHOLDER_MODEL`` count as unset.
    Raises ``ModelNotConfiguredError`` (an ``FSMError`` and a ``ValueError``) when
    both are unset. A caller that holds an injected interface does not call this.
    """
    # Never fall back to a built-in model here: a silent default sent a fresh install to a model it never chose.
    # The placeholder is not a model: never send it to a provider and keep no second copy of the string in `agents`.
    for candidate in (model, os.environ.get(ENV_LLM_MODEL)):
        if candidate is not None:
            name = candidate.strip()
            if name and name != PLACEHOLDER_MODEL:
                return name
    raise ModelNotConfiguredError()


def interface_model(llm: Any) -> str | None:
    """``llm.model`` when it is a ``str``, else ``None``. Never raises."""
    model = getattr(llm, "model", None)
    return model if isinstance(model, str) else None


def _checked_call_id(call: dict[str, Any], position: int) -> str:
    """The ``id`` of one transcript tool call, after checking its shape.

    Raises ``LLMResponseError`` (naming transcript entry ``position``) when
    the id is not a non-empty ``str`` or the call has no ``function`` with a
    non-empty ``str`` name and ``str`` arguments.
    """
    call_id = call.get("id")
    function = call.get("function")
    if (
        not isinstance(call_id, str)
        or not call_id
        or not isinstance(function, dict)
        or not isinstance(function.get("name"), str)
        or not function["name"]
        or not isinstance(function.get("arguments"), str)
    ):
        raise LLMResponseError(
            f"Transcript entry {position} has a tool call without a non-empty "
            "str id and a function with a str name and str arguments"
        )
    return call_id


def check_tool_transcript(messages: Sequence[Any]) -> None:
    """Refuse a transcript a provider must not receive.

    - Every entry is a dict whose ``role`` is ``system``, ``user``, ``assistant`` or
      ``tool``; a ``user`` entry has non-``None`` content.
    - An assistant message with a non-empty ``tool_calls`` list is followed directly
      by exactly one ``tool`` message per call, matched by ``tool_call_id`` (any
      order); a ``tool`` message anywhere else is an orphan.
    - Every call has a non-empty ``str`` ``id``, unique within its turn, and a
      ``function`` with a non-empty ``str`` ``name`` and ``str`` ``arguments``; every
      result's ``tool_call_id`` equals one of them exactly and its ``content`` is a
      ``str``.

    Returns ``None`` for a valid transcript (an empty one included); raises
    ``LLMResponseError`` naming the first bad entry otherwise.
    """
    # Refuse, never repair: no dropping orphans, coercing ids, pairing by position or accepting an id-less call.
    index = 0
    while index < len(messages):
        message = messages[index]
        role = message.get("role") if isinstance(message, dict) else None
        if role not in _TRANSCRIPT_ROLES:
            raise LLMResponseError(
                f"Transcript entry {index} is not a chat message with a known role"
            )
        if role == "tool":
            raise LLMResponseError(
                f"Transcript entry {index} is a tool result with no assistant "
                "tool call before it"
            )
        if role == "user" and message.get("content") is None:
            raise LLMResponseError(
                f"Transcript entry {index} is a user message with no content"
            )
        calls = message.get("tool_calls") if role == "assistant" else None
        index += 1
        if not calls:
            continue
        if not isinstance(calls, list) or not all(isinstance(c, dict) for c in calls):
            raise LLMResponseError(
                f"Transcript entry {index - 1} has tool_calls that are not a list "
                "of call objects"
            )
        expected = [_checked_call_id(call, index - 1) for call in calls]
        if len(set(expected)) != len(expected):
            raise LLMResponseError(
                f"Transcript entry {index - 1} repeats a tool call id"
            )
        answered: list[str] = []
        while index < len(messages):
            following = messages[index]
            if not isinstance(following, dict) or following.get("role") != "tool":
                break
            call_id = following.get("tool_call_id")
            if not isinstance(call_id, str) or not isinstance(
                following.get("content"), str
            ):
                raise LLMResponseError(
                    f"Transcript entry {index} is a tool result without a str "
                    "tool_call_id and str content"
                )
            answered.append(call_id)
            index += 1
        if sorted(answered) != sorted(expected):
            raise LLMResponseError(
                f"Transcript entry {index - len(answered) - 1} is an assistant "
                f"tool-call message whose {len(expected)} call(s) are not each "
                f"answered by one tool result (got {len(answered)}); refusing to "
                "send an unpaired transcript"
            )


class LLMInterface(abc.ABC):
    """Abstract interface for LLM communication in the 2-pass pipeline.

    It defines data extraction, response generation and the ``complete`` request
    primitive. Transitions are decided by rules, never by a method here.

    The async twins (``acomplete``, ``agenerate_response``,
    ``agenerate_response_stream``, ``aextract_field``, ``aextract_bulk_data``) are not
    abstract: the default of each runs the sync method on a worker thread (inline in
    sync mode, inside ``run_sync`` or ``iterate_sync``).

    - A cancelled await returns at once but does NOT stop that thread, so a late
      result can land after the caller gave up.
    - Concurrent awaits on one instance run its sync method on several worker threads
      at once: a sync-only interface must tolerate that.
    - An interface that implements only the ``a*`` methods cannot serve sync callers.
    - A ``Mock(spec=LLMInterface)`` makes every ``a*`` an ``AsyncMock`` whose awaited
      result ignores ``complete.return_value``: set the return value of the ``a*``
      method you await, or use a double from ``fsm_llm.testing``.
    """

    @abc.abstractmethod
    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        """Generate the user-facing message from the final state context (Pass 2).

        Never called for a silent state (empty ``response_instructions``). A
        non-``None`` ``request.temperature`` replaces the interface's own for this
        request and must be honoured. Raises ``LLMResponseError`` on failure.
        """
        pass

    def generate_response_stream(
        self, request: ResponseGenerationRequest
    ) -> Iterator[str]:
        """Yield the Pass 2 reply as text chunks.

        The default calls ``generate_response`` and yields the whole message as
        one chunk.
        """
        response = self.generate_response(request)
        yield response.message

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        """Extract one named field from user input.

        ``request.context`` and ``request.validation_rules`` are filled by the
        pipeline for third-party interfaces; ``LiteLLMInterface`` does not read
        them. Raises ``LLMResponseError`` on failure; the default raises
        ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement extract_field. "
            "Override this method to support targeted field extraction."
        )

    def extract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        """Extract free-form key/value data per a state's ``extraction_instructions``.

        One prompt, no per-field schema. Raises ``LLMResponseError`` on failure;
        the default raises ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement extract_bulk_data. "
            "Override this method to support bulk data extraction."
        )

    def complete(self, request: CompletionRequest) -> CompletionResponse:
        """Send one completion: tool calling, plain text or structured output.

        The request holds the whole message list plus either ``tools`` (with
        ``tool_choice``) or a ``response_format``, and optional per-call
        ``temperature`` and ``max_tokens``. Returns ``kind="calls"`` with decoded
        calls, ``"final"`` with the reply text, or ``"malformed"`` (a tool-call
        turn that cannot be run; no calls).

        Raises ``LLMResponseError`` when the provider call fails (an outage is
        not a reply) or the reply cannot be read; the default raises
        ``NotImplementedError``.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement complete. "
            "Override this method to support completion requests."
        )

    async def acomplete(self, request: CompletionRequest) -> CompletionResponse:
        """The async twin of ``complete``: the default runs it on a worker thread."""
        return await aoffload(self.complete, request)

    async def agenerate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        """The async twin of ``generate_response``: the default runs it on a worker thread."""
        return await aoffload(self.generate_response, request)

    async def agenerate_response_stream(
        self, request: ResponseGenerationRequest
    ) -> AsyncGenerator[str, None]:
        """The async twin of ``generate_response_stream``.

        The default steps the sync generator one ``next`` per worker-thread call and
        closes it when the stream ends, fails or the consumer stops early (then once
        the step in flight ends).
        """
        chunks = await aoffload(self.generate_response_stream, request)
        async with aclosing(aiterate(chunks)) as steps:
            async for chunk in steps:
                yield chunk

    async def aextract_field(
        self, request: FieldExtractionRequest
    ) -> FieldExtractionResponse:
        """The async twin of ``extract_field``: the default runs it on a worker thread."""
        return await aoffload(self.extract_field, request)

    async def aextract_bulk_data(
        self, request: BulkExtractionRequest
    ) -> DataExtractionResponse:
        """The async twin of ``extract_bulk_data``: the default runs it on a worker thread."""
        return await aoffload(self.extract_bulk_data, request)
