"""Configuration models of the state kinds and of the synthesize form: context scope, llm and call states.

The ``parallel`` models are in ``parallel.py`` (they extend ``CallApplication`` of this module)."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from fsm_llm.constants import (
    COMPLETION_TOOL_CHOICE_KEYWORDS,
    CONTEXT_KEY_AGENT_TRACE,
    DEFAULT_COMPLETION_MESSAGES_KEY,
    DEFAULT_COMPLETION_RESULT_KEY,
    RESERVED_CONTEXT_KEYS,
    RESERVED_PUBLIC_CONTEXT_KEYS,
    has_internal_prefix,
    is_forbidden_context_entry,
)
from fsm_llm.core.codes import Purpose

from .call_eval import CallEval, eval_problem
from .extraction import checked_key_names
from .limits import (
    ARRIVAL_MAX_KEYS,
    ASCII_IDENTIFIER_PATTERN,
    DEFAULT_CALL_RESULT_KEY,
    DEFAULT_SYNTHESIS_RESULT_KEY,
    EXECUTABLE_ID_MAX_LENGTH,
    EXECUTABLE_ID_PATTERN,
    SPAWN_INBOX_PAYLOAD_MAX_CHARS,
    SPAWN_INBOX_PAYLOAD_MAX_DEPTH,
    SPAWN_MAX_INBOX,
    SYNTHESIZE_GOAL_MAX_LENGTH,
    SYNTHESIZE_KEY_MAX_LENGTH,
    WAIT_NOTICE_MAX_LENGTH,
)
from .transition import (
    check_logic_operators,
    logic_has_unresolvable_reads,
    logic_referenced_keys,
)


class ContextScope(BaseModel):
    """Which context keys a state's prompts see.

    # DECISION plan-2026-09-21T203800-8a03483a/D-015
    # A typed model with `extra="forbid"`, not a free-form dict. Do NOT loosen
    # it back to `dict[str, Any]` or to `extra="ignore"`: a bare-string
    # `read_keys` made scoping a substring test (`"u" in "username"`), and a
    # misspelt key (`read_key`) silently disabled scoping. `State.context_scope`
    # still accepts a plain dict, which pydantic validates into this model.
    # See decisions.md D-015.
    """

    model_config = ConfigDict(extra="forbid")

    read_keys: list[str] | None = Field(
        default=None,
        description=(
            "Keys included in this state's prompts; None or [] means all "
            "user-visible context"
        ),
    )
    write_keys: list[str] | None = Field(
        default=None,
        description="Keys this state is expected to produce (advisory, not enforced)",
    )


#: The framework names no result, `set`, `clear` or model-written key may use: the one set the
#: loader (``is_public_result_key``) and the model-origin gates (V7, G5) share.
RESERVED_KEY_NAMES = (
    frozenset(RESERVED_CONTEXT_KEYS)
    | RESERVED_PUBLIC_CONTEXT_KEYS
    | {CONTEXT_KEY_AGENT_TRACE}
)


def is_public_result_key(key: str) -> bool:
    """Whether ``key`` is a non-blank, public, non-reserved, non-``agent_trace`` name.

    Shared by the ``LLMStateConfig`` and ``SynthesizeConfig`` validators and by the
    ``set`` and ``clear`` keys of a state; ``visits`` is reserved (the visit counter).
    """
    return bool(
        key.strip() and not has_internal_prefix(key) and key not in RESERVED_KEY_NAMES
    )


# The record keys of a result-key form: the state its failure edge goes to and the key its
# record is written to. ``Annotated``, so a model adds only the default of its result key.
StateId = Annotated[
    str, Field(min_length=1, max_length=100, pattern=ASCII_IDENTIFIER_PATTERN)
]
ResultKey = Annotated[str, Field(min_length=1, max_length=SYNTHESIZE_KEY_MAX_LENGTH)]


def check_result_key(kind: str, result_key: str, note: str = "") -> None:
    """``ValueError`` unless *result_key* is a public, non-reserved context key. *kind* names
    the form in the message and *note* is appended to it."""
    if not is_public_result_key(result_key):
        raise ValueError(
            f"{kind} result_key {result_key!r} must be a public, "
            f"non-reserved context key{note}"
        )


def check_record_keys(
    kind: str, result_key: str, taken: Collection[object], what: str
) -> None:
    """``ValueError`` when *result_key* is one of *taken*, the keys the form reads or returns,
    which *what* names in the message."""
    if result_key in taken:
        raise ValueError(f"{kind} result_key cannot be {what}")


def checked_public_names(
    value: object, *, argument: str, secret_ok: bool = False
) -> tuple[str, ...]:
    """The names in *value* (a list or tuple), each a public key name; else ``ValueError``.

    Contract: *value* must be a ``list`` or ``tuple`` of ``str`` (``checked_key_names``
    drops duplicates and refuses a non-collection or a non-``str`` member); every name must
    be non-blank, at most ``SYNTHESIZE_KEY_MAX_LENGTH`` characters, not internal-prefixed or
    reserved, and not secret-looking (``is_forbidden_context_entry``). *argument* names the
    value in the message. The one rule of the host keys a ``synthesize`` or a ``call`` state
    takes or returns (census D2). ``secret_ok=True`` drops the secret-looking test and keeps
    the others: it is for names that are not host context keys, the PARAMETER names of the
    mapping form of ``call.inputs``.
    """
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{argument} must be a list, not {type(value).__name__}")
    names = checked_key_names(value, argument=argument)
    if not all(
        len(name) <= SYNTHESIZE_KEY_MAX_LENGTH
        and is_public_result_key(name)
        and (secret_ok or not is_forbidden_context_entry(name, ""))
        for name in names
    ):
        refused = (
            "internal or reserved"
            if secret_ok
            else "internal, reserved or secret-looking"
        )
        raise ValueError(
            f"{argument} may hold only public key names (no blank, {refused} "
            f"name, at most {SYNTHESIZE_KEY_MAX_LENGTH} characters)"
        )
    return names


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
        time through the pipeline's resolver and tool source. Exactly one of ``tools``,
        ``functions``, ``response_format_key`` and ``plain``.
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
    functions: list[str] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Executable ids offered to the model as native tool calls; the provider schema of "
            "each is built from its contract at run time (plan 2026-12-18 D-007)"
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
            ):
                raise ValueError(
                    "a plain llm state declares no tools and no response_format_key"
                )
        elif self.functions is not None:
            if self.tools is not None or self.response_format_key is not None:
                raise ValueError(
                    "an llm state declares either non-empty tools, a functions list or a "
                    "response_format_key, exactly one"
                )
        elif (self.tools is None) == (self.response_format_key is None):
            raise ValueError(
                "an llm state declares either non-empty tools or a "
                "response_format_key, exactly one"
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
            repeated = sorted(
                {name for name in self.functions if self.functions.count(name) > 1}
            )
            if repeated:
                raise ValueError(f"llm functions name {repeated} more than once")
        if self.tool_choice is not None:
            if self.tools is None and self.functions is None:
                raise ValueError("llm tool_choice requires tools")
            if (
                self.tool_choice not in COMPLETION_TOOL_CHOICE_KEYWORDS
                and self.tool_choice not in names
                and self.tool_choice not in (self.functions or ())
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


# DECISION plan-2026-12-08T081741-86494fb1/D-008
# The ONE internal key a `returns` may name is the transcript an llm state of the SAME definition
# declares. Do NOT widen it to other internal keys, to `set`, to a reserved name or to a value that
# is no list (the flags a prefix protects, the approval grant among them, are not lists), do NOT let
# a child FRAME write it (`engine/api/pop_outcome.py`) and do NOT allow it at model origin (V7).
def transcript_return_problem(states: Mapping[str, Any]) -> str | None:
    """The first ``call.returns`` key that is internal and no llm transcript of *states*, as a
    message; else ``None``. *states* are loaded ``State`` objects by id."""
    transcripts = {
        name
        for state in states.values()
        if (name := getattr(state.llm, "messages_key", None))
        and name not in RESERVED_CONTEXT_KEYS
    }
    for state_id, state in states.items():
        for key in state.call.returns if state.call is not None else ():
            if has_internal_prefix(key) and key not in transcripts:
                return (
                    f"State '{state_id}': call returns may hold only public key names, or the "
                    f"messages_key of an llm state of this definition, not {key[:60]!r}"
                )
    return None


class SynthesizeConfig(BaseModel):
    """The ``synthesize`` field of a state, as its author writes it.

    A derived form: ``synthesize_form`` expands such a state into ``call`` states before the
    definition is validated, so no loaded ``State`` holds this. A fixed ``goal`` (the author's
    text, not blank) becomes a procedure (a child FSM) that runs with ``inputs`` and returns
    ``return_keys`` (at least one); the outcome is written to ``result_key`` as ``{status,
    procedure_id, version, reason}``. Both lists hold public names only, never ``result_key``;
    ``on_failure`` is a state id one transition reaches, and the author's edges are run at load
    with the real evaluator on sample results: no edge may pass before a result was written (no
    result, or ``status`` ``running``), and an edge to ``on_failure`` must pass for ``status``
    ``failed`` and for ``aborted``, so write it as ``status in [failed, aborted]`` (a bare
    ``== "failed"`` is refused), and it must WIN there: the unique lowest priority number among
    the passing edges (an earlier edge that also passes and a tie are refused). Keep the failure
    edge to the result key and put a retry gate on an edge with a LOWER priority number.
    ``min_lifecycle`` is the least trusted stored procedure to run. Frozen, extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    goal: str = Field(min_length=1, max_length=SYNTHESIZE_GOAL_MAX_LENGTH)
    inputs: tuple[str, ...] = ()
    return_keys: tuple[str, ...] = Field(min_length=1)
    on_failure: StateId
    result_key: ResultKey = DEFAULT_SYNTHESIS_RESULT_KEY
    # A pattern, not a Literal: the validator sweep test reads Literal values as
    # annotation names (test_validator_unit.py `_nested_models`).
    min_lifecycle: str = Field(default="verified", pattern=r"^(verified|trusted)$")

    @field_validator("inputs", "return_keys", mode="before")
    @classmethod
    def _validate_key_names(cls, value: object, info: Any) -> tuple[str, ...]:
        return checked_public_names(value, argument=f"synthesize {info.field_name}")

    @model_validator(mode="after")
    def _validate_config(self) -> SynthesizeConfig:
        if not self.goal.strip():
            raise ValueError("synthesize goal must not be blank")
        check_result_key("synthesize", self.result_key)
        check_record_keys(
            "synthesize",
            self.result_key,
            self.inputs + self.return_keys,
            "an input or return key",
        )
        return self


_TargetId = Annotated[
    str,
    StringConstraints(
        pattern=EXECUTABLE_ID_PATTERN, min_length=1, max_length=EXECUTABLE_ID_MAX_LENGTH
    ),
]


def _positive_number(value: object) -> object:
    """A budget is a real number: a ``bool`` or a ``str`` is no count of steps or seconds."""
    if isinstance(value, (bool, str)):
        raise ValueError(f"a budget must be a number, not {value!r}")
    return value


class CallTargetsFrom(BaseModel):
    """The declaration that ``CallChoose.targets`` was resolved from a capability.

    Core has no registry and never resolves it: a caller that has one (the reasoning
    engine) re-resolves the closed ``targets`` at build time. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    capability: str = Field(pattern=r"^[a-z][a-z0-9_]*$", max_length=64)


class CallChoose(BaseModel):
    """Which target a call state calls, picked from a closed list by a context key.

    ``key`` names the context key whose value is a target id (it may be a handler-only
    key: a handler or an earlier state writes it, a call state declares no extraction).
    ``targets`` is the CLOSED list (at least one id): a value outside it is never called.
    ``targets_from`` is a declaration kept beside the resolved list (see
    ``CallTargetsFrom``). ``fallback``, when given, is one of ``targets`` and is called
    when the value is not in the list. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str = Field(min_length=1, max_length=SYNTHESIZE_KEY_MAX_LENGTH)
    targets: tuple[_TargetId, ...] = Field(min_length=1)
    targets_from: CallTargetsFrom | None = None
    fallback: _TargetId | None = None

    @field_validator("key", mode="before")
    @classmethod
    def _validate_key(cls, value: object) -> object:
        checked_public_names([value], argument="call choose key")
        return value

    @field_validator("targets", mode="before")
    @classmethod
    def _validate_targets(cls, value: object) -> tuple[str, ...]:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"call choose targets must be a list, not {value!r}")
        return checked_key_names(value, argument="call choose targets")

    @model_validator(mode="after")
    def _validate_choose(self) -> CallChoose:
        if self.fallback is not None and self.fallback not in self.targets:
            raise ValueError(
                f"call choose fallback {self.fallback!r} must be one of its targets"
            )
        return self


class CallApplication(BaseModel):
    """What one call applies: a ``target`` (an executable id) or a ``choose`` from a closed
    list, and the ``inputs`` handed to it. The part a ``call`` state and a branch of a
    ``parallel`` state share (``CallStateConfig`` documents the three forms of ``inputs``).
    Exactly one of ``target`` and ``choose``. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: _TargetId | None = None
    choose: CallChoose | None = None
    inputs: tuple[str, ...] | str | dict[str, Any] = ()

    @field_validator("inputs", mode="before")
    @classmethod
    def _validate_inputs(cls, value: object) -> tuple[str, ...] | str | dict[str, Any]:
        if isinstance(value, str):
            # the key of the argument object: the path and the key it starts at
            checked_public_names(
                list(dict.fromkeys((value, value.split(".", 1)[0]))),
                argument="call inputs",
            )
            return value
        if not isinstance(value, dict):
            return checked_public_names(value, argument="call inputs")
        if not value:
            raise ValueError(
                "call inputs is an empty mapping: use a list for no inputs"
            )
        if len(value) > ARRIVAL_MAX_KEYS:
            raise ValueError(
                f"call inputs may hold at most {ARRIVAL_MAX_KEYS} parameters, "
                f"got {len(value)}"
            )
        # Plan 791517ca D-004 (prose, no anchor token). Do NOT refuse a secret-looking PARAMETER
        # name here: `remember(key, value)` and a `password` parameter are real tool schemas, and
        # an expression can read any key under another name, so the test protected nothing. Do
        # NOT drop it for the list form (those names are host context keys) or at model origin
        # (G5 `secret-key`, V7), and keep the value out of the request record (`engine/kinds/call.py`).
        checked_public_names(list(value), argument="call inputs", secret_ok=True)
        for name, expression in value.items():
            try:
                check_logic_operators(expression)
                computed = logic_has_unresolvable_reads(expression)
            except ValueError as error:
                raise ValueError(
                    f"call input expression of {name!r} is not valid JsonLogic: {error}"
                ) from error
            if computed:
                raise ValueError(
                    f"call input expression of {name!r} reads a key by a computed or "
                    "empty name (the keys a call reads must be named in the expression)"
                )
        return dict(value)

    @property
    def input_names(self) -> tuple[str, ...]:
        """The names the target receives: the list form, or the parameters of the mapping.
        Empty for the string form: its names are those of the object, known when it runs."""
        return () if isinstance(self.inputs, str) else tuple(self.inputs)

    @property
    def input_reads(self) -> tuple[str, ...]:
        """The parent context keys the inputs read (``visits`` excluded: it is the engine's
        overlay): the list form names them, the mapping form reads them in its expressions,
        the string form reads the first segment of its path.
        Order of first appearance, no duplicates."""
        if isinstance(self.inputs, str):
            return (self.inputs.split(".", 1)[0],)
        if not isinstance(self.inputs, dict):
            return self.inputs
        keys: list[str] = []
        for expression in self.inputs.values():
            keys.extend(sorted(logic_referenced_keys(expression)))
        return tuple(
            dict.fromkeys(k for k in keys if k not in RESERVED_PUBLIC_CONTEXT_KEYS)
        )

    @model_validator(mode="after")
    def _validate_application(self) -> CallApplication:
        named = (self.target is not None) + (self.choose is not None)
        if getattr(self, "eval", None) is None:
            if named != 1:
                raise ValueError("a call declares exactly one of target or choose")
        elif named:
            raise ValueError("a call declares exactly one of target, choose or eval")
        return self


def _json_data_problem(value: object, depth: int = 0) -> str | None:
    """Why *value* is not plain JSON data (``None`` when it is): a leaf JSON cannot hold, a key
    that is no text, a float that is not finite, or nesting deeper than
    ``SPAWN_INBOX_PAYLOAD_MAX_DEPTH``."""
    if depth > SPAWN_INBOX_PAYLOAD_MAX_DEPTH:
        return f"nested deeper than {SPAWN_INBOX_PAYLOAD_MAX_DEPTH}"
    if value is None or isinstance(value, (bool, int, str)):
        return None
    if isinstance(value, float):
        return None if value == value and abs(value) != float("inf") else "not finite"
    if isinstance(value, list):
        items: list[object] = list(value)
    elif isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            return "a key that is not text"
        items = list(value.values())
    else:
        return f"a {type(value).__name__}"
    for item in items:
        found = _json_data_problem(item, depth + 1)
        if found is not None:
            return found
    return None


class SpawnInboxEntry(BaseModel):
    """One notice a spawning ``call`` state pre-loads into its child's inbox (``call.inbox``):
    a ``notice`` name (an ASCII identifier) and a static JSON ``payload``.

    The author writes it into the document: it is data, never read from the context and never
    an expression. The child receives it as a notice of source ``user`` before its first step,
    so a graph that waits for a go-ahead needs no outside sender. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    notice: str = Field(
        min_length=1,
        max_length=WAIT_NOTICE_MAX_LENGTH,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )
    payload: Any = None

    @field_validator("payload")
    @classmethod
    def _validate_payload(cls, value: object) -> object:
        problem = _json_data_problem(value)
        if problem is not None:
            raise ValueError(f"call inbox payload must be JSON data: {problem}")
        size = len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))
        if size > SPAWN_INBOX_PAYLOAD_MAX_CHARS:
            raise ValueError(
                f"call inbox payload is {size} characters of JSON; at most "
                f"{SPAWN_INBOX_PAYLOAD_MAX_CHARS}"
            )
        return value


class CallStateConfig(CallApplication):
    """The work of a call state (``State.call``): run one target and merge its outputs.

    Exactly one of ``target`` (an executable id), ``choose`` (see ``CallChoose``) or ``eval``
    (5.0; a graph value behind the policy gate, see ``call_eval.CallEval``).
    ``inputs`` are handed to the target (declared inputs only, never the whole context): a
    list of parent context key names (each is handed over under its own name, the shorthand),
    or, since definition version 5.0, a mapping ``{parameter: JsonLogic expression}``
    evaluated by the one evaluator over the context data plus the ``visits`` overlay when the
    call is decided (a parameter name is a public, non-reserved name; it MAY look like a
    secret, ``password`` or ``key``, because it names a parameter of the target and not a host
    context key; a model-written document may not use such a name, G5 and V7; an
    expression is well-formed JsonLogic over the gate allow-list that reads no key by a
    computed name), or a string: the key that holds the whole argument object, read as
    ``{"var": <string>}`` reads it (a dotted path reads a nested value; the string and its
    first segment are public, non-secret names). An absent or ``None`` object is no
    arguments; anything but an object of at most as many parameter names as the mapping form
    may declare fails the call with ``inputs_missing``. A listed or mapped value that is
    missing (``None``) fails the call closed with ``inputs_missing``. ``returns`` maps a
    parent key to a child output name (``{parent_key: child_output}``, empty is allowed; the
    outputs of a tool are ``value`` and ``value.<field>``, a field of a dict result),
    ``on_failure`` is a state id one transition reaches. The engine writes ``context[result_key]`` (a dict with a
    ``status`` and, once known, a ``reason``, the ``target`` and both identities), which the
    pipeline makes handler-only; the loader runs the state's edges on sample results
    (``kind_call.check_result_edges``): no edge may pass before the engine wrote a result
    and an edge to ``on_failure`` must pass for ``failed`` and for ``aborted``, so write it
    as ``status in [failed, aborted]``, and it must WIN there (the unique lowest priority
    number among the passing edges; an earlier edge that also passes and a tie are refused:
    keep it to the result key and put a retry gate on an edge with a LOWER number).
    ``max_steps`` and ``max_seconds`` bound the call
    (the budget of the pushed frame). ``preserve_history`` (5.0, default false) pushes the
    child frame as ``push_fsm(preserve_history=True)`` does: the child starts with the caller's
    exchanges as its conversation history and the pop adds a
    ``_sub_conversation_summary`` to the caller. It applies to a FRAME target (a ``choose``
    target included); a call that resolves to a tool has no history to give and ends
    ``failed/push_failed`` (the target is known only at run time, so the loader cannot say).
    ``spawn`` (5.0, default false; plan b437dce8 step 11) starts the target as a run of its OWN
    (its own conversation tree and event log, hosted by the ``Runner`` the run was started
    under) and lets the parent move on: the engine writes the final record
    ``{status: ok, mode: spawn, handle}`` once the Runner accepted the child, and the child's
    end reaches the parent as the notice ``call_done`` (source ``run``, correlation the child's
    handle), which a ``wait`` state joins. ``handle_key`` (spawn only) is the public key the
    engine writes the child's handle to, in the same write as the final record; list it in
    ``handler_only_keys`` and name it as the ``correlation_key`` of the joining wait. ``inbox``
    (spawn only, at most ``SPAWN_MAX_INBOX``) pre-loads static notices into the child's inbox.
    ``as`` (spawn only; the field is ``member``, an ASCII identifier that is not ``parent``)
    names the child in the roster of the tree. A spawn merges no ``returns`` (nothing exists
    yet: the join does), and takes no ``max_steps``, ``max_seconds`` or ``preserve_history``
    (the child is a root run under the Runner's own limits).
    Every key name is public and not secret-looking and
    ``result_key`` is none of the inputs, the parent return keys or the choose key.
    Core only loads it. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", serialize_by_alias=True)

    eval: CallEval | None = None
    returns: dict[str, str] = Field(default_factory=dict)
    on_failure: StateId
    result_key: ResultKey = DEFAULT_CALL_RESULT_KEY
    max_steps: int | None = Field(default=None, ge=1, strict=True)
    max_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    preserve_history: bool = Field(default=False, strict=True)
    spawn: bool = Field(default=False, strict=True)
    inbox: tuple[SpawnInboxEntry, ...] = Field(default=(), max_length=SPAWN_MAX_INBOX)
    member: str | None = Field(
        default=None,
        alias="as",
        min_length=1,
        max_length=WAIT_NOTICE_MAX_LENGTH,
        pattern=ASCII_IDENTIFIER_PATTERN,
    )
    handle_key: str | None = Field(
        default=None, min_length=1, max_length=SYNTHESIZE_KEY_MAX_LENGTH
    )

    @field_validator("returns", mode="before")
    @classmethod
    def _validate_returns(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise ValueError(
                f"call returns must be a mapping, not {type(value).__name__}"
            )
        # both sides are host or child key names: public, non-secret, bounded. An internal parent
        # key passes here and is judged by the definition (`transcript_return_problem`)
        checked_public_names(
            [
                key
                for key in value
                if not (isinstance(key, str) and has_internal_prefix(key))
            ],
            argument="call returns",
        )
        checked_public_names(list(value.values()), argument="call returns")
        return value

    @field_validator("max_steps", "max_seconds", mode="before")
    @classmethod
    def _validate_budget(cls, value: object) -> object:
        return _positive_number(value)

    @model_validator(mode="after")
    def _validate_config(self) -> CallStateConfig:
        check_result_key("call", self.result_key)
        self._check_spawn()
        if self.eval is not None and (problem := eval_problem(self)):
            raise ValueError(problem)
        # the keys the inputs READ: a parameter name of the mapping form is the target's
        taken = {
            *self.returns,
            *self.input_reads,
            *(self.eval.reads if self.eval else ()),
        }
        if self.choose is not None:
            taken.add(self.choose.key)
        check_record_keys(
            "call", self.result_key, taken, "an input, a return key or the choose key"
        )
        if self.handle_key is not None and (
            self.handle_key in taken or self.handle_key == self.result_key
        ):
            raise ValueError(
                "call handle_key cannot be an input, the choose key or the result_key"
            )
        return self

    def _check_spawn(self) -> None:
        """The rules of the spawn fields: each is spawn-only, and a spawn takes no budget, no
        history and no returns (nothing has run yet when the parent moves on)."""
        if not self.spawn:
            for name in ("inbox", "member", "handle_key"):
                if getattr(self, name):
                    label = "as" if name == "member" else name
                    raise ValueError(f"call {label} needs spawn: true")
            return
        for name in ("returns", "max_steps", "max_seconds", "preserve_history"):
            if getattr(self, name):
                raise ValueError(
                    f"a spawning call takes no {name} (the child is a run of its own: "
                    "join it with a wait state)"
                )
        if self.member == "parent":
            raise ValueError("call as cannot be 'parent': that name is the spawner's")
        if self.member in ("current_agent", "handoff_count"):
            raise ValueError(
                f"call as cannot be {self.member!r}: the roster shares its buffer with that key"
            )
        if self.handle_key is not None:
            checked_public_names([self.handle_key], argument="call handle_key")
