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

    Returns a new list of new dicts. A ``user`` content of ``None`` (no user message)
    becomes ``NEUTRAL_USER_TURN``, a blank one ``EMPTY_USER_MESSAGE_TURN``; every other
    message is copied unchanged (an assistant tool-call message keeps ``content: None``).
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

    ``kwargs`` are the owner's constructor kwargs; keys in ``reserved`` are dropped and
    the rest go first, so they cannot override the explicit params. ``timeout`` is sent
    when not ``None``; ``retries`` as the SDK's ``max_retries`` when above 0.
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
    """The provider request builder of ``LiteLLMInterface``, mixed into it."""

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
        """Build the ``litellm.completion(**call_params)`` kwargs of every request.

        This is the one request builder: do not split it per caller, do not change
        ``max_retries`` to ``num_retries``, and ``stream=True`` only adds
        ``"stream": True``. A user turn without text is filled by
        ``_fill_empty_user_turns``; the caller's list is not mutated.

        ``response_format`` is sent only when the model supports it (else a
        WARNING). ``tools`` are sent as given, with ``tool_choice`` (``"auto"`` when
        ``None``), and never gated on litellm's supported-params list: it omits
        tools for models that call them natively. ``temperature`` and
        ``max_tokens`` are per call; ``None`` keeps the interface's.

        Raises ``ValueError`` for ``tools`` and a ``response_format`` in one request.
        """
        supported_params = self._supported_openai_params()

        # The connection part is shared with LiteLLMEmbedder.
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

        # Do NOT force structured output for response_generation: the reply is
        # user-facing natural language unless an explicit response_format was
        # given. So this branch never fires for a streaming call (its call_type
        # is always "response_generation") and never for a tool turn.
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

        # An explicit response_format (e.g. from output_schema) overrides the
        # forced one, also for a response_generation call.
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

        Ollama only: a field-typed grammar, so the model cannot wrap the answer in
        an object. ``None`` for every other provider, which keeps the builder's own
        ``json_object`` format.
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
        """Apply provider quirks (Ollama's thinking mode) to *call_params* in place.

        A call is structured (temperature 0 on Ollama) when its call type parses
        JSON, or when it sends a ``response_format`` and its call type is not free
        text (Pass 2 keeps the user's temperature with an ``output_schema``). A
        tool turn (``tool_turn``) is never structured, whatever its call type.
        """
        # On Ollama a response_format call runs at temperature 0 unless its call type is free text, and a tool turn keeps the caller's temperature.
        profile = profile_of(call_type)
        is_structured = not tool_turn and (
            profile.json_reply
            or (response_format is not None and not profile.free_text)
        )
        apply_ollama_params(call_params, self.model, structured=is_structured)
