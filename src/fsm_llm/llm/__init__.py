"""The LLM layer: the provider-neutral ``LLMInterface`` and its LiteLLM implementation.

``LLMInterface`` has one request primitive, ``complete`` (tool calling, plain and structured
completion), and the calls of the 2-pass pipeline: ``extract_field`` and ``extract_bulk_data``
(Pass 1, no user-facing text), ``generate_response`` and ``generate_response_stream`` (Pass 2,
written from the state after the transition). Each has an async twin (``acomplete`` and so on).
Transitions are decided by rules; a model is asked only to break a tie, through the
classifier. The layer imports only ``core`` and the kernel.

``__init__`` re-exports the public names with a static ``__all__``; a private helper is
imported from its defining module.

- ``interface``: ``LLMInterface``, ``tool_exchange``, ``check_tool_transcript``,
  ``resolve_model``, ``PLACEHOLDER_MODEL``, the connection defaults.
- ``providers.litellm``: ``LiteLLMInterface`` and the ONE ``import litellm`` of the package
  with its environment guard and banner setting; ``providers.request``: the one provider
  request builder; ``providers.call`` and ``providers.send``: the non-streaming call and what
  surrounds a send; ``providers.reply``: the reader of a ``complete`` reply and of a garbled
  tool-call error; ``providers.embedder``: ``LiteLLMEmbedder``.
- ``usage``: the per-instance provider-call meter.
- ``observer``, ``purpose``, ``failures``: the request seam and the labels of the event log.
- ``parsing``, ``text``, ``json_extraction``: reply parsing and reply text helpers.
- ``ollama``: Ollama parameter helpers; ``similarity``: ``EmbedTextsFn`` and
  ``cosine_similarity``.

``completion``, ``embedding`` and ``get_supported_openai_params`` are NOT names of this
package: a test replaces them on the module whose code looks them up
(``fsm_llm.llm.providers.litellm`` and ``fsm_llm.llm.providers.embedder``).
"""

from fsm_llm.core.definitions import (
    CompletionRequest,
    CompletionResponse,
    LLMResponseError,
    LLMUsage,
    ModelNotConfiguredError,
    ModelToolCall,
)

from .interface import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_LLM_TIMEOUT_SECONDS,
    DEFAULT_MAX_TOKENS,
    PLACEHOLDER_MODEL,
    LLMInterface,
    check_tool_transcript,
    implements_complete,
    interface_model,
    resolve_model,
    tool_exchange,
)
from .parsing import cut_off_note
from .providers.embedder import LiteLLMEmbedder
from .providers.litellm import LiteLLMInterface
from .providers.reply import decode_tool_arguments, is_malformed_tool_call_error
from .similarity import EmbedTextsFn, cosine_similarity

__all__ = [
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_LLM_TIMEOUT_SECONDS",
    "DEFAULT_MAX_TOKENS",
    "PLACEHOLDER_MODEL",
    "CompletionRequest",
    "CompletionResponse",
    "EmbedTextsFn",
    "LLMInterface",
    "LLMResponseError",
    "LLMUsage",
    "LiteLLMEmbedder",
    "LiteLLMInterface",
    "ModelNotConfiguredError",
    "ModelToolCall",
    "check_tool_transcript",
    "cosine_similarity",
    "cut_off_note",
    "decode_tool_arguments",
    "implements_complete",
    "interface_model",
    "is_malformed_tool_call_error",
    "resolve_model",
    "tool_exchange",
]
