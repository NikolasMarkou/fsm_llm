"""The ``llm`` state config (``LLMStateConfig``).

Moved out of ``kinds.py`` (plan 2026-12-18, the headroom split): the ``llm`` form
carries the widest field set of the kind configs. ``kinds`` defines
``check_result_key``, which this module reads; ``kinds`` never imports this one.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fsm_llm.constants import (
    COMPLETION_TOOL_CHOICE_KEYWORDS,
    DEFAULT_COMPLETION_MESSAGES_KEY,
    DEFAULT_COMPLETION_RESULT_KEY,
    has_internal_prefix,
)
from fsm_llm.core.codes import Purpose

from .kinds import check_result_key, checked_public_names

__all__ = ["LLMStateConfig"]


class LLMStateConfig(BaseModel):
    """The Pass-1 work of an llm state (``State.llm``).

    An llm state's Pass 1 is ONE ``LLMInterface.complete`` call over
    ``[system(instructions)] + context[messages_key]``: no prompt builder
    text, no conversation history and no neutral user turn. It is either a
    tool-calling turn (``tools``) or a structured turn (``response_format_key``
    names the context key holding a provider response format), never both.
    The reply is written to ``context[result_key]`` as
    ``{"kind": "calls" | "final" | "malformed", "text": str | None,
    "calls": [{"id", "name", "arguments"}]}`` followed by the uniform form record
    (``status``, ``state`` and, only when set, ``reason`` and ``value``; see
    ``engine/kinds/llm.py``); transitions read ``<result_key>.kind``. The call is made
    only while ``result_key`` is unset (skip-if-set): the consumer clears it once it has
    acted on the result, and a transition INTO the state blanks the record it wrote itself.

    The transcript under ``messages_key`` is owned by the consumer (handlers
    append to it, for example with ``fsm_llm.llm.tool_exchange``, or a ``call`` state
    writes it through ``returns``); an llm state never writes it and never runs a tool. A turn is refused with
    ``LLMResponseError`` and nothing is sent when:
      - the transcript is not a list, or ``fsm_llm.llm.check_tool_transcript``
        rejects it (an assistant tool-call message without exactly one tool
        result per call, an orphan tool result, a call without a non-empty
        ``str`` id or function name, a user message with ``None`` content);
      - it is a tool-calling turn (``tools``) and the transcript holds no
        ``user`` message: the task must be in the transcript, not only in
        ``instructions``. The transcript is an internal key that session
        files do not carry, so a session restored in the middle of a tool
        loop fails its next tool turn loudly instead of sending a request
        with no task;
      - a structured turn's response format is missing or not a dict.
    A reply whose tool call has no id, no tool name or arguments that are not
    a JSON object is ``kind: "malformed"`` with no calls (none of them runs).

    Fields:
      - ``tools``: OpenAI function schemas (``{"type": "function",
        "function": {"name", ...}}``), at least one, unique names.
      - ``functions``: executable ids offered to the model as native tool calls (a tool, a
        graph, an agent frame): the provider schema of each is built from its contract at run
        time through the pipeline's resolver and tool source. It is a closed list, or a
        JsonLogic expression evaluated over the state's scoped context that selects a list of
        ids at run time (semantic tool retrieval); a role's ``tools`` intersect either form.
        Exactly one of ``tools``, ``functions``, ``extract``, ``response_format_key`` and
        ``plain``.
      - ``extract``: public context keys the reply fills. The request adds one system section
        asking for ONE JSON object holding them; each key the reply holds is written to the
        context key of its name. A reply that is not a JSON object writes no key (the record
        still lands under ``result_key``, so a transition routes on it).
      - ``tool_choice``: ``"auto"`` (sent when ``None``), ``"required"``,
        ``"none"``, or the name of one of ``tools`` (sent as a named-function
        choice). Only with ``tools``.
      - ``response_format_key``: internal-prefixed context key holding the
        response format of a structured turn.
      - ``instructions``: the system message; ``None`` sends none.
      - ``messages_key``: internal-prefixed context key of the transcript
        (a list of OpenAI chat messages; absent means empty, which a
        tool-calling turn refuses).
      - ``result_key``: public context key of the result (not internal, not
        reserved); the pipeline treats it as handler-only for extraction.
      - ``plain`` (5.0): the third turn kind, a plain-text turn with no ``tools`` and no
        ``response_format_key`` (exactly one of the three kinds); the request then holds the
        transcript and nothing else.
      - ``max_tokens`` (5.0): the per-call completion token limit (``None`` keeps the
        interface's own).
      - ``purpose`` (5.0): the ``Purpose`` label the event log writes for the call (a label
        only, it never reaches a request).
      - ``say`` (5.0): the reply to the user is this state's OWN call text. Pass 2 of a turn
        that ends (stays) on the state speaks the record's ``final`` text with no model call,
        exactly as a state-level ``say`` does; a record that is not a ``final`` with text leaves
        Pass 2 as it was. A model never writes it.

    Frozen; unknown fields are refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tools: list[dict[str, Any]] | None = Field(
        default=None, min_length=1, description="OpenAI function schemas"
    )
    functions: list[str] | dict[str, Any] | None = Field(
        default=None,
        description=(
            "Executable ids offered to the model as native tool calls: a closed list, or a "
            "JsonLogic expression (evaluated over the state's scoped context) that selects a "
            "list of ids from it. The provider schema of each is built from its contract at "
            "run time (plan 2026-12-18 D-007/D-013)"
        ),
    )
    extract: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Public context keys the reply fills: the model is asked for ONE JSON object "
            "holding them and each is written to the context key of its name (plan "
            "2026-12-18 D-011)"
        ),
    )
    tool_choice: str | None = Field(
        default=None,
        min_length=1,
        description="auto, required, none, or the name of a declared tool",
    )
    response_format_key: str | None = Field(
        default=None,
        min_length=1,
        description="Internal context key holding a structured turn's response format",
    )
    instructions: str | None = Field(
        default=None, description="System message of the request (None: none)"
    )
    messages_key: str = Field(
        default=DEFAULT_COMPLETION_MESSAGES_KEY,
        min_length=1,
        description="Internal context key of the consumer-owned transcript",
    )
    result_key: str = Field(
        default=DEFAULT_COMPLETION_RESULT_KEY,
        min_length=1,
        description="Public context key the result {kind, text, calls} is written to",
    )
    plain: bool = Field(
        default=False,
        description="A plain-text turn: no tools and no response format",
    )
    max_tokens: int | None = Field(
        default=None, ge=1, description="Per-call completion token limit"
    )
    purpose: Purpose | None = Field(
        default=None, description="Event-log label of the call (never a request field)"
    )
    say: bool = Field(
        default=False,
        description=(
            "The reply to the user is this state's own call text: Pass 2 speaks the "
            "``final`` text of the record instead of making a model call (5.0)"
        ),
    )

    @model_validator(mode="after")
    def _validate_llm(self) -> LLMStateConfig:
        """Exactly one turn kind; declared, unique tools; owned keys well placed."""
        if self.plain:
            if (
                self.tools is not None
                or self.response_format_key is not None
                or self.functions is not None
                or self.extract is not None
            ):
                raise ValueError(
                    "a plain llm state declares no tools and no response_format_key"
                )
        elif self.functions is not None or self.extract is not None:
            if (self.tools is not None) + (self.functions is not None) + (
                self.extract is not None
            ) + (self.response_format_key is not None) != 1:
                raise ValueError(
                    "an llm state declares either non-empty tools, a functions list, an "
                    "extract list or a response_format_key, exactly one"
                )
        elif (self.tools is None) == (self.response_format_key is None):
            raise ValueError(
                "an llm state declares either non-empty tools or a "
                "response_format_key, exactly one"
            )
        if self.extract is not None:
            checked_public_names(self.extract, argument="llm extract")
            if self.result_key in self.extract:
                raise ValueError(
                    "llm extract may not name the state's own result_key "
                    f"({self.result_key!r})"
                )
        names: list[str] = []
        for index, schema in enumerate(self.tools or []):
            function = schema.get("function")
            name = function.get("name") if isinstance(function, dict) else None
            if (
                schema.get("type") != "function"
                or not isinstance(name, str)
                or not name
            ):
                raise ValueError(
                    f"llm tools[{index}] is not an OpenAI function schema "
                    '({"type": "function", "function": {"name": ...}})'
                )
            names.append(name)
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"llm tools declare {duplicates} more than once")
        if self.functions is not None:
            if isinstance(self.functions, list):
                if not self.functions:
                    raise ValueError("llm functions, when a list, must not be empty")
                repeated = sorted(
                    {name for name in self.functions if self.functions.count(name) > 1}
                )
                if repeated:
                    raise ValueError(f"llm functions name {repeated} more than once")
            else:
                # a run-time selection: a JsonLogic expression over the scoped context
                from .transition import check_logic_operators

                if not self.functions:
                    raise ValueError(
                        "llm functions, when an expression, must not be empty"
                    )
                try:
                    check_logic_operators(self.functions)
                except ValueError as error:
                    raise ValueError(
                        f"llm functions expression is invalid: {error}"
                    ) from error
        if self.tool_choice is not None:
            if self.tools is None and self.functions is None:
                raise ValueError("llm tool_choice requires tools")
            listed = self.functions if isinstance(self.functions, list) else ()
            if (
                self.tool_choice not in COMPLETION_TOOL_CHOICE_KEYWORDS
                and self.tool_choice not in names
                and self.tool_choice not in listed
            ):
                raise ValueError(
                    f"llm tool_choice {self.tool_choice!r} is neither one of "
                    f"{sorted(COMPLETION_TOOL_CHOICE_KEYWORDS)} nor a declared tool"
                )
        for field, key in (
            ("messages_key", self.messages_key),
            ("response_format_key", self.response_format_key),
        ):
            if key is not None and not has_internal_prefix(key):
                raise ValueError(
                    f"llm {field} {key!r} must be internal-prefixed so no "
                    "prompt, extraction or get_data reaches it"
                )
        check_result_key("llm", self.result_key, " (transitions read it)")
        return self
