"""``CallMixin``: the non-streaming request of ``LiteLLMInterface`` (``_make_llm_call``, the
``run_sync`` wrapper of its one body ``_amake_llm_call``) and the reasoning-trace readers it
uses, plus ``warn_bypassed_twins``, the subclass guard for sync overrides.

Nothing here looks up a provider binding (``completion`` and the like stay in ``litellm.py``,
where a test patches them), so this module imports neither litellm nor
``providers/litellm.py``.
"""

from __future__ import annotations

import sys
import warnings
from collections.abc import Iterable
from types import FrameType
from typing import TYPE_CHECKING, Any

from fsm_llm.aio import acall, async_name, run_sync
from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.llm.parsing import ParseMixin
from fsm_llm.llm.text import resolve_reasoning_trace
from fsm_llm.logging import logger

# The sync names of ``LiteLLMInterface`` whose async twin a subclass must override with them.
_SYNC_TWINS = (
    "generate_response",
    "generate_response_stream",
    "extract_field",
    "extract_bulk_data",
    "complete",
    "_send",
    "_make_llm_call",
)


def _is_machinery(frame: FrameType) -> bool:
    """A frame of this package, of ``abc`` or of an ``__init_subclass__`` hook: never the
    class statement a user wrote."""
    name = frame.f_globals.get("__name__", "")
    return (
        name == "fsm_llm"
        or name.startswith("fsm_llm.")
        or name == "abc"
        or frame.f_code.co_name == "__init_subclass__"
    )


def warn_bypassed_twins(cls: type, twins: Iterable[str] = _SYNC_TWINS) -> None:
    """Warn once per sync twin that ``cls`` defines without its async twin.

    Interface contract: ``cls`` is a class being created (call it from ``__init_subclass__``:
    ``LiteLLMInterface`` with the default ``twins``); ``twins`` are the sync names to check. A name of ``twins`` defined in the body of
    ``cls`` and not its ``async_name`` gets one ``RuntimeWarning`` attributed to the first frame
    outside this package, ``abc`` and any ``__init_subclass__`` (the class statement, also
    through an intermediate class with its own hook); nothing else is read or changed.
    """
    # This only warns and changes no dispatch: never make `acall` MRO-aware, and an `a` twin overridden alone is supported and not warned.
    for name in twins:
        twin = async_name(name)
        if name in vars(cls) and twin not in vars(cls):
            frame: FrameType | None = sys._getframe()
            level = 1
            while frame is not None and _is_machinery(frame):
                frame, level = frame.f_back, level + 1
            warnings.warn(
                f"{cls.__name__} overrides {name} but not {twin}: async callers reach the "
                "inherited native twin and bypass the override",
                RuntimeWarning,
                stacklevel=level,
            )


class CallMixin:
    """``_make_llm_call`` and the thinking-trace helpers of ``LiteLLMInterface``.

    Mixed into ``LiteLLMInterface``; ``self`` is that interface.
    """

    if TYPE_CHECKING:
        # Provided by ``RequestMixin`` and ``LiteLLMInterface`` (declared for mypy only).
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
        ) -> dict[str, Any]: ...

    def _make_llm_call(
        self,
        messages: list[dict[str, str | None]],
        call_type: str,
        response_format: dict[str, Any] | None = None,
        *,
        temperature: float | None = None,
    ) -> Any:
        """
        Make LLM API call with appropriate configuration.

        Args:
            messages: Message list for LLM
            call_type: Type of call for optimization
            response_format: Optional response format override for constrained
                decoding (e.g., JSON schema enforcement).
            temperature: per-call temperature (a Pass-2 request's
                ``temperature``); ``None`` keeps the interface's.

        Returns:
            Raw LLM response
        """
        return run_sync(
            self._amake_llm_call(
                messages, call_type, response_format, temperature=temperature
            )
        )

    async def _amake_llm_call(
        self,
        messages: list[dict[str, str | None]],
        call_type: str,
        response_format: dict[str, Any] | None = None,
        *,
        temperature: float | None = None,
    ) -> Any:
        """The async twin of ``_make_llm_call`` and its one body: build, send, validate."""
        call_params = self._build_call_params(
            messages,
            call_type,
            response_format=response_format,
            temperature=temperature,
        )

        # Make the API call
        response = await acall(self, "_send", call_params, call_type=call_type)

        # Validate response structure. `getattr(response, "choices", None)`
        # replaces `hasattr(response, "choices") and response.choices` -- see the
        # comment of ``LiteLLMInterface.agenerate_response_stream`` for why this
        # "not falsy" shape is safe to convert.
        choices = getattr(response, "choices", None) if response else None
        if not choices:
            raise LLMResponseError("Invalid response structure from LLM")

        choice = choices[0]
        # `getattr(choice, "message", None) is not None` replaces
        # `hasattr(choice, "message")` -- safe, since a `message` attribute
        # present-but-`None` falls through to the SAME raise via the `content`
        # check below either way (`hasattr(None, "content")` is `False`).
        #
        # The SECOND check is deliberately LEFT as `hasattr()`, not converted.
        # `hasattr` is required: a real Message may carry `content=None` (a reasoning-only reply), which `getattr(..., None)` cannot tell from an absent attribute.
        message = getattr(choice, "message", None)
        if message is None or not hasattr(message, "content"):
            raise LLMResponseError("Response missing message content")

        content = message.content
        if not content:
            # H3: `content` is falsy — empty string OR None. Ollama reasoning-
            # only replies arrive as content=None (not ""), so this must fire
            # on None too, else C2 recovery never runs in production.
            content = self._extract_content_from_thinking(choice.message)
            if content is not None:
                choice.message.content = content

        if not content:
            raise LLMResponseError("LLM returned empty content")

        return response

    @staticmethod
    def _extract_content_from_thinking(message) -> str | None:
        """Extract structured content from a model's reasoning/thinking trace.

        Some models (e.g. Qwen 3.5 via Ollama) place the actual answer in a
        reasoning field and leave ``content`` empty or ``None``. This helper
        tries to recover the last JSON object from that trace, falling back to
        the last non-empty line.

        Returns the extracted content string, or ``None`` if no reasoning
        trace is present.
        """
        # The trace field is resolved by the one shared `resolve_reasoning_trace`; never read `.thinking` alone here (litellm renames it).
        trace = resolve_reasoning_trace(message)
        if not trace:
            return None
        logger.debug("Content empty but reasoning trace present, extracting from it")
        return ParseMixin._recover_content_from_trace(trace)

    @staticmethod
    def _find_nested_key(data: dict, key: str, max_depth: int = 3) -> Any:
        """Search nested dicts for a key, returning first match."""
        if max_depth <= 0:
            return None
        for v in data.values():
            if isinstance(v, dict):
                if key in v:
                    return v[key]
                found = CallMixin._find_nested_key(v, key, max_depth - 1)
                if found is not None:
                    return found
        return None
