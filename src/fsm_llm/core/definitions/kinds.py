"""Configuration models of the state kinds: context scope, llm, synthesize, call and parallel states."""

from __future__ import annotations

from collections.abc import Mapping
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

from .extraction import checked_key_names
from .limits import (
    ARRIVAL_MAX_KEYS,
    ASCII_IDENTIFIER_PATTERN,
    DEFAULT_CALL_RESULT_KEY,
    DEFAULT_PARALLEL_CONCURRENCY,
    DEFAULT_PARALLEL_RESULT_KEY,
    DEFAULT_SYNTHESIS_RESULT_KEY,
    EXECUTABLE_ID_MAX_LENGTH,
    EXECUTABLE_ID_PATTERN,
    PARALLEL_ITEM_NAME,
    PARALLEL_MAX_BRANCHES,
    PARALLEL_MAX_CONCURRENCY,
    SYNTHESIZE_GOAL_MAX_LENGTH,
    SYNTHESIZE_KEY_MAX_LENGTH,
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

    Frozen; unknown fields are refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tools: list[dict[str, Any]] | None = Field(
        default=None, min_length=1, description="OpenAI function schemas"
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

    @model_validator(mode="after")
    def _validate_llm(self) -> LLMStateConfig:
        """Exactly one turn kind; declared, unique tools; owned keys well placed."""
        if (self.tools is None) == (self.response_format_key is None):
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
        if self.tool_choice is not None:
            if self.tools is None:
                raise ValueError("llm tool_choice requires tools")
            if (
                self.tool_choice not in COMPLETION_TOOL_CHOICE_KEYWORDS
                and self.tool_choice not in names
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
        if not is_public_result_key(self.result_key):
            raise ValueError(
                f"llm result_key {self.result_key!r} must be a public, "
                "non-reserved context key (transitions read it)"
            )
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
    """The work of a synthesize state (``State.synthesize``).

    A fixed ``goal`` (the author's text, not blank) an executor turns into a
    procedure (a child FSM), runs on the host conversation's model and merges
    back. Core only loads it: an engine with no executor of the kind refuses a
    definition holding such a state (``MissingExecutorError``, plan baa37f40
    D-041), and ``fsm_llm.synthesis.SynthesizeExecutor`` writes
    ``context[result_key]`` (a dict with a ``status``), which the pipeline
    makes handler-only. ``inputs`` and ``return_keys`` (at least one) hold
    public names only, never ``result_key``; ``on_failure`` is a state id one
    transition reaches, and the whole FSM is checked with the real evaluator on
    sample results (``_check_synthesize_states``): no edge of the state may pass
    before the executor wrote a result (no result, or ``status`` ``running``), and
    an edge to ``on_failure`` must pass for ``status`` ``failed`` and for
    ``aborted``, so write it as ``status in [failed, aborted]`` (a bare
    ``== "failed"`` is refused), and it must WIN there: the unique lowest
    priority number among the passing edges (an earlier edge that also passes
    and a tie are refused). Keep the failure edge to the result key and put a
    retry gate on an edge with a LOWER priority number. ``min_lifecycle`` is the least trusted stored
    procedure to run. Frozen, extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    goal: str = Field(min_length=1, max_length=SYNTHESIZE_GOAL_MAX_LENGTH)
    inputs: tuple[str, ...] = ()
    return_keys: tuple[str, ...] = Field(min_length=1)
    on_failure: str = Field(
        min_length=1, max_length=100, pattern=ASCII_IDENTIFIER_PATTERN
    )
    result_key: str = Field(
        default=DEFAULT_SYNTHESIS_RESULT_KEY,
        min_length=1,
        max_length=SYNTHESIZE_KEY_MAX_LENGTH,
    )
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
        if not is_public_result_key(self.result_key):
            raise ValueError(
                f"synthesize result_key {self.result_key!r} must be a public, "
                "non-reserved context key"
            )
        if self.result_key in self.inputs + self.return_keys:
            raise ValueError("synthesize result_key cannot be an input or return key")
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
        if (self.target is None) == (self.choose is None):
            raise ValueError("a call declares exactly one of target or choose")
        return self


class CallStateConfig(CallApplication):
    """The work of a call state (``State.call``): run one target and merge its outputs.

    Exactly one of ``target`` (an executable id) or ``choose`` (see ``CallChoose``).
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
    (the budget of the pushed frame). Every key name is public and not secret-looking and
    ``result_key`` is none of the inputs, the parent return keys or the choose key.
    Core only loads it. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    returns: dict[str, str] = Field(default_factory=dict)
    on_failure: str = Field(
        min_length=1, max_length=100, pattern=ASCII_IDENTIFIER_PATTERN
    )
    result_key: str = Field(
        default=DEFAULT_CALL_RESULT_KEY,
        min_length=1,
        max_length=SYNTHESIZE_KEY_MAX_LENGTH,
    )
    max_steps: int | None = Field(default=None, ge=1, strict=True)
    max_seconds: float | None = Field(default=None, gt=0, allow_inf_nan=False)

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
        if not is_public_result_key(self.result_key):
            raise ValueError(
                f"call result_key {self.result_key!r} must be a public, "
                "non-reserved context key"
            )
        taken = {*self.returns}
        # the string form is one key: iterating it would take its characters as names
        taken.update(
            self.input_reads if isinstance(self.inputs, str) else tuple(self.inputs)
        )
        if self.choose is not None:
            taken.add(self.choose.key)
        if self.result_key in taken:
            raise ValueError(
                "call result_key cannot be an input, a return key or the choose key"
            )
        return self


class ParallelMap(CallApplication):
    """The ``map`` of a ``parallel`` state: one call per item of a list in the context.

    ``over`` names the context key that holds the list. Each item is read as ``item`` by the
    ``inputs`` expressions (the way ``visits`` is read: ``{"var": "item.query"}``), and a
    ``choose`` reads its ``key`` from the item itself (a field of an item that is an object),
    never from the context. Frozen; extras refused.
    """

    over: str = Field(min_length=1, max_length=SYNTHESIZE_KEY_MAX_LENGTH)

    @field_validator("over", mode="before")
    @classmethod
    def _validate_over(cls, value: object) -> object:
        checked_public_names([value], argument="parallel map over")
        return value


class ParallelStateConfig(BaseModel):
    """The work of a ``parallel`` state (``State.parallel``): apply many tools, join once.

    Exactly one of ``branches`` (a fixed list of calls, at most ``PARALLEL_MAX_BRANCHES``) or
    ``map`` (one call per item of a context list, see ``ParallelMap``; a longer list fails the
    state ``inputs_missing``). Every branch is ONE primitive call (a tool of ``API(tools=)``)
    with the targets and inputs a ``call`` state reads, and a tool that needs approval is
    refused. ``max_concurrency`` (1 to ``PARALLEL_MAX_CONCURRENCY``) bounds how many run at
    once. The engine writes ``context[result_key]``: ``status`` ``ok`` only when every branch is
    ``ok``, else ``failed`` with reason ``branch_failed``, and ``value``, one entry
    ``{status, reason, value}`` per branch in order. ``returns`` maps a parent key to the output
    ``value`` (the whole list of entries). ``on_failure`` is a state id one transition reaches;
    the loader runs the edges on sample results as it does for a ``call`` state. Every key name
    is public and not secret-looking, and ``result_key`` is none of the keys the state reads or
    returns. Core only loads it. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    branches: tuple[CallApplication, ...] | None = Field(
        default=None, min_length=1, max_length=PARALLEL_MAX_BRANCHES
    )
    map: ParallelMap | None = None
    max_concurrency: int = Field(
        default=DEFAULT_PARALLEL_CONCURRENCY,
        ge=1,
        le=PARALLEL_MAX_CONCURRENCY,
        strict=True,
    )
    returns: dict[str, str] = Field(default_factory=dict)
    on_failure: str = Field(
        min_length=1, max_length=100, pattern=ASCII_IDENTIFIER_PATTERN
    )
    result_key: str = Field(
        default=DEFAULT_PARALLEL_RESULT_KEY,
        min_length=1,
        max_length=SYNTHESIZE_KEY_MAX_LENGTH,
    )

    @field_validator("returns", mode="before")
    @classmethod
    def _validate_returns(cls, value: object) -> object:
        if not isinstance(value, dict):
            raise ValueError(
                f"parallel returns must be a mapping, not {type(value).__name__}"
            )
        checked_public_names(list(value), argument="parallel returns")
        checked_public_names(list(value.values()), argument="parallel returns")
        if any(output != "value" for output in value.values()):
            raise ValueError(
                "parallel returns may name only the output 'value' (the list of entries)"
            )
        return value

    @property
    def reads(self) -> tuple[str, ...]:
        """The context keys read when the branches are derived: the key of a ``map`` and what
        its ``inputs`` read (``item`` is the engine's overlay, not a key), or what each branch's
        ``inputs`` and ``choose`` read. First appearance, no duplicates."""
        if self.map is not None:
            keys = [
                self.map.over,
                *(k for k in self.map.input_reads if k != PARALLEL_ITEM_NAME),
            ]
        else:
            keys = [
                key
                for branch in self.branches or ()
                for key in (
                    *branch.input_reads,
                    *((branch.choose.key,) if branch.choose is not None else ()),
                )
            ]
        return tuple(dict.fromkeys(keys))

    @model_validator(mode="after")
    def _validate_config(self) -> ParallelStateConfig:
        if (self.branches is None) == (self.map is None):
            raise ValueError("a parallel state declares exactly one of branches or map")
        if not is_public_result_key(self.result_key):
            raise ValueError(
                f"parallel result_key {self.result_key!r} must be a public, "
                "non-reserved context key"
            )
        if self.result_key in {*self.returns, *self.reads}:
            raise ValueError(
                "parallel result_key cannot be a key the state reads or a return key"
            )
        return self
