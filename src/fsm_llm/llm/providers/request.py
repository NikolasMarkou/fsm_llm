"""The provider request builder: ``RequestMixin`` (``_build_call_params``), the connection
parameters shared with the embedder and the model checks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fsm_llm.constants import (
    EMPTY_USER_MESSAGE_TURN,
    NEUTRAL_USER_TURN,
    RESERVED_LLM_CALL_KWARGS,
)
from fsm_llm.llm.call_types import profile_of
from fsm_llm.llm.ollama import (
    apply_ollama_params,
    build_ollama_response_format,
    is_ollama_model,
    prepare_ollama_messages,
)
from fsm_llm.logging import logger


def _fill_empty_user_turns(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Give every user turn without text a provider-safe content.

    Args:
        messages: the provider message list of one request. A ``user``
            content of ``None`` means there is no user message; a string is
            the user's message, empty or not.

    Returns:
        A new list of new dicts. A ``user`` content of ``None`` becomes
        ``NEUTRAL_USER_TURN``, a ``""`` or whitespace-only one becomes
        ``EMPTY_USER_MESSAGE_TURN``; every other message is copied unchanged
        (an ``assistant`` tool-call message keeps ``content: None`` and its
        ``tool_calls``). The input is not mutated.

    Failure mode: none, never raises for a list of dicts.
    """
    # `None` and an empty string are different facts: never collapse them, a filler turn sent for a real empty message reads as the user's utterance.
    filled: list[dict[str, Any]] = []
    for message in messages:
        copy = dict(message)
        if message.get("role") == "user":
            content = message.get("content")
            if content is None:
                copy["content"] = NEUTRAL_USER_TURN
            elif isinstance(content, str) and not content.strip():
                copy["content"] = EMPTY_USER_MESSAGE_TURN
        filled.append(copy)
    return filled


def _checked_model(model: str) -> None:
    """Raise ``ValueError`` unless *model* is a non-blank string."""
    if not model or not model.strip():
        raise ValueError("model must be a non-empty string")


def _warn_reserved_kwargs(
    owner: str, kwargs: dict[str, Any], reserved: frozenset[str]
) -> None:
    """Warn that *owner* ignores the keys of *kwargs* the framework sets per call."""
    dropped = sorted(reserved.intersection(kwargs))
    if dropped:
        logger.warning(
            f"{owner} ignores reserved call kwargs {dropped}; "
            "the framework sets them per call"
        )


def _connection_params(
    model: str,
    kwargs: dict[str, Any],
    *,
    timeout: float | None,
    retries: int,
    reserved: frozenset[str],
) -> dict[str, Any]:
    """The connection part of a provider request: model, kwargs, timeout, retries.

    Interface contract (shared by ``LiteLLMInterface._build_call_params`` and
    ``LiteLLMEmbedder.embed``):
    - ``kwargs``: the owner's constructor kwargs (``api_key``, ``api_base``,
      ...); keys in ``reserved`` are dropped, the rest go first so the
      explicit params below cannot be overridden by them.
    - ``timeout``: sent when not ``None``. ``retries``: sent as the SDK's
      ``max_retries`` when above 0, otherwise omitted (SDK default).
    - Returns a new dict; the caller adds its call-specific params. Never
      raises.
    """
    params: dict[str, Any] = {
        **{k: v for k, v in kwargs.items() if k not in reserved},
        "model": model,
    }
    if timeout is not None:
        params["timeout"] = timeout

    # Retries go to the provider SDK through `max_retries`, never `num_retries` (a second layer that also retries 400/401) and never a hand-rolled loop.
    if retries > 0:
        params["max_retries"] = retries
    return params


class RequestMixin:
    """The provider request builder of ``LiteLLMInterface``: ``_build_call_params`` and
    the model-specific parameters.

    Mixed into ``LiteLLMInterface``; ``self`` is that interface.
    """

    if TYPE_CHECKING:
        # Provided by ``LiteLLMInterface`` (declared for mypy only).
        model: str
        temperature: float
        max_tokens: int
        timeout: float | None
        retries: int
        kwargs: dict[str, Any]

        def _supported_openai_params(self) -> list[str] | None: ...

    def _build_call_params(
        self,
        messages: list[dict[str, Any]],
        call_type: str,
        *,
        response_format: dict[str, Any] | None = None,
        stream: bool = False,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """
        Build the ``litellm.completion(**call_params)`` kwargs shared by
        ``_make_llm_call`` (non-streaming), ``generate_response_stream`` and
        ``complete``. A user turn without text is filled by
        ``_fill_empty_user_turns`` (``None``: the neutral instruction; empty
        string: the empty-message placeholder); no other message is touched
        and the caller's list is not mutated.

        This is the one request builder: do not split it per caller, do not change
        ``max_retries`` to ``num_retries``, and ``stream=True`` only adds
        ``"stream": True``.

        Args:
            messages: Message list for LLM
            call_type: Type of call for optimization
            response_format: Optional response format override for constrained
                decoding (e.g., JSON schema enforcement).
            stream: Whether this call is a streaming call (adds
                ``"stream": True``; never applies the forced-structured-output
                branch, though that branch's own ``call_type`` gate already
                makes it a no-op for the streaming caller's call_type).
            tools: OpenAI function schemas (``complete`` only). Sent as given,
                with ``tool_choice`` (``"auto"`` when ``None``), and never
                gated on litellm's supported-params list: it omits tools for
                models that call them natively (``ollama/``). The caller never
                passes ``response_format`` with tools (``CompletionRequest``
                refuses it).
            tool_choice: see ``tools``.
            temperature: per-call temperature; ``None`` keeps the interface's.
            max_tokens: per-call max tokens; ``None`` keeps the interface's.

        Returns:
            The kwargs dict ready to pass to ``litellm.completion(**...)``.
        """
        # Check for structured output support
        supported_params = self._supported_openai_params()

        # The connection part (kwargs first, then model, timeout, max_retries;
        # retry-layer rationale at _connection_params) is shared with
        # LiteLLMEmbedder.
        call_params = _connection_params(
            self.model,
            self.kwargs,
            timeout=self.timeout,
            retries=self.retries,
            reserved=RESERVED_LLM_CALL_KWARGS,
        )
        call_params["messages"] = _fill_empty_user_turns(messages)
        call_params["temperature"] = (
            self.temperature if temperature is None else temperature
        )
        call_params["max_tokens"] = (
            self.max_tokens if max_tokens is None else max_tokens
        )
        if stream:
            call_params["stream"] = True
        # The tool request rules live here, not in an agent: `tools` and `tool_choice` only with tools, never beside a `response_format`, `seed` only when set.
        # Both tool rules hold whatever `call_type` says: a tool turn never gets a `response_format` and never the structured temperature 0.
        if tools is not None:
            if response_format is not None:
                raise ValueError(
                    "A request sends tools or a response_format, never both"
                )
            call_params["tools"] = tools
            call_params["tool_choice"] = "auto" if tool_choice is None else tool_choice

        # Add structured output if supported and beneficial.
        # Do NOT force structured output for response_generation — the
        # response is user-facing natural language, not structured data
        # UNLESS an explicit response_format was provided (e.g., for
        # schema-enforced agent output). This branch never fires for a
        # streaming call: streaming's call_type is always
        # "response_generation", never "data_extraction"/"field_extraction".
        # It never fires for a tool turn either (see the tool rules above).
        if (
            tools is None
            and supported_params
            and "response_format" in supported_params
            and profile_of(call_type).schema is not None
        ):
            if is_ollama_model(self.model):
                # Ollama: use json_schema with explicit schema for
                # grammar-constrained output.
                ollama_fmt = build_ollama_response_format(call_type)
                if ollama_fmt is not None:
                    call_params["response_format"] = ollama_fmt
            else:
                call_params["response_format"] = {"type": "json_object"}

        # Apply explicit response_format override (e.g., from output_schema).
        # This allows schema-enforced output for response_generation calls
        # when the caller provides a JSON schema.
        if (
            response_format is not None
            and supported_params
            and "response_format" in supported_params
        ):
            call_params["response_format"] = response_format
        elif response_format is not None:
            logger.warning(
                f"response_format requested but not supported by "
                f"model '{self.model}'; output may not match schema"
            )

        self._apply_model_specific_params(
            call_params,
            call_type,
            response_format=response_format,
            tool_turn=tools is not None,
        )

        # Ollama: prepend /nothink and embed schema in prompt
        call_params["messages"] = prepare_ollama_messages(
            call_params["messages"],
            self.model,
            call_params.get("response_format"),
        )

        return call_params

    def _typed_field_format(self, field_type: str) -> dict[str, Any] | None:
        """The ``response_format`` of one field extraction, when its type decides it.

        Ollama only: a field-typed grammar, so the model cannot wrap the answer in an
        object (LV-01, ``llm/ollama.py``). ``None`` for every other provider, which
        keeps the builder's own ``json_object`` format.
        """
        if not is_ollama_model(self.model):
            return None
        return build_ollama_response_format("field_extraction", field_type)

    def _apply_model_specific_params(
        self,
        call_params: dict,
        call_type: str,
        *,
        response_format: dict[str, Any] | None = None,
        tool_turn: bool = False,
    ) -> None:
        """Apply model-specific parameters to the LLM call.

        Handles quirks of specific model providers (e.g. Ollama's thinking
        mode) by mutating *call_params* in place. A call is structured
        (temperature 0 on Ollama) when its call type parses JSON, or when it
        sends a ``response_format`` and its call type is not free text (Pass
        2 keeps the user's temperature with an ``output_schema``). A tool
        turn (``tool_turn``) is never structured, whatever its call type.
        """
        # On Ollama a response_format call runs at temperature 0 unless its call type is free text, and a tool turn keeps the caller's temperature.
        # Ollama: disable thinking mode and force deterministic output
        # for structured calls (data extraction, classification, a
        # response_format completion).
        profile = profile_of(call_type)
        is_structured = not tool_turn and (
            profile.json_reply
            or (response_format is not None and not profile.free_text)
        )
        apply_ollama_params(call_params, self.model, structured=is_structured)
