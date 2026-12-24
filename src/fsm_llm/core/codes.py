"""The shared vocabulary of run statuses, reason codes and completion kinds.

Each vocabulary is a closed ``str`` enum whose values are the strings on the wire, in
the executable envelope and in the event log, so a member and its string are
interchangeable for ``==``, hashing, ``in``, ``json.dumps`` and pydantic. Never
rename a value with its identifier.

Do not format a member with an f-string or ``str()``: that differs between Python
versions for a ``str`` mixin enum. Use ``.value``.

The mapper takes plain strings, so this module depends on neither agents nor
synthesis. Standard library only; imported by name.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum
from typing import Self, TypeVar

__all__ = [
    "CompletionKind",
    "Lifecycle",
    "LlmFailureCode",
    "MessageSource",
    "Purpose",
    "Reason",
    "SUSPENSION_REASONS",
    "Status",
    "ToolErrorCode",
    "current_message_source",
    "message_source",
    "status_of_stop_reason",
]

_E = TypeVar("_E", bound=Enum)


def _parse(cls: type[_E], value: object, name: str) -> _E:
    """The member of ``cls`` for a member or an exact value string.

    ``ValueError`` naming ``name`` and the valid values for anything else.
    """
    try:
        return cls(value)
    except ValueError:
        valid_values = [member.value for member in cls]
        raise ValueError(
            f"Invalid {name}: {value!r}. Must be one of {valid_values}"
        ) from None


class _Vocabulary(str, Enum):
    """The base of the closed vocabularies: ``from_string`` and no member."""

    @classmethod
    def from_string(cls, value: str) -> Self:
        """The member for a member or an exact value; ``ValueError`` otherwise."""
        return _parse(cls, value, re.sub(r"(?<!^)(?=[A-Z])", " ", cls.__name__).lower())


class Status(_Vocabulary):
    """How a run, a step or a tool call ended.

    ``ABSTAINED`` is a deliberate non-action (a skipped tool call); it is not a
    failure. ``RUNNING`` means no outcome yet.
    """

    OK = "ok"
    FAILED = "failed"
    ABORTED = "aborted"
    RUNNING = "running"
    ABSTAINED = "abstained"


class Reason(_Vocabulary):
    """Why a status is not ``ok``: the fixed reason codes.

    Beyond the plain ones: ``NEEDS_USER_INPUT`` is what the dwell rule of the run loops writes.
    ``CANCELLED``: a run ended from outside (``aborted`` with this reason). ``UNKNOWN_TARGET``:
    a ``call`` state named a target that is not resolvable or not in its closed list (``failed``
    with this reason). ``RUN_LOST``: a primitive ``call`` whose tool was started and never ended
    (a crash, a fork inside the running window), or a frame that can no
    longer be proved or run; nothing is re-run. ``PROMPT_TOO_LARGE``: a run ended because a
    request was refused for a system prompt or user message over the cap
    (``PromptTooLargeError``); no request was sent and no provider was involved (plan 276ef57a
    D-048). ``MALFORMED_OUTPUT``: a model reply that carried a tool call the provider could not
    read, which no provider outage and no unexpected error describes. ``TOOL_TIMEOUT``: a
    primitive (a tool applied in place by a ``call`` state) stopped waiting past the tool's own
    timeout. The outcome is UNKNOWN: the tool may still run and its side effect may still land,
    so a host must not assume it did not happen. The record's status is ``failed`` (so the
    ``on_failure`` edge fires), the reason says the outcome is not known. ``BRANCH_FAILED``: a
    ``parallel`` state in which at least one branch did not end ``ok``; the record keeps one
    entry, with its own status and reason, per branch. ``AWAITING_NOTICE``: a run that stopped
    without ending because it waits for a notice the host sends. ``AWAITING_APPROVAL``: a run
    that stopped without ending because the host's approver has not answered a pending approval
    yet; it is never an answer. With ``NEEDS_USER_INPUT`` (a run that waits for a user message)
    they are the suspension reasons, ``SUSPENSION_REASONS``: a suspended run has not ended, so a
    suspension is no outcome.
    """

    INPUTS_MISSING = "inputs_missing"
    RETURN_KEYS_MISSING = "return_keys_missing"
    PROVIDER_ERROR = "provider_error"
    LIBRARY_ERROR = "library_error"
    COMPILE_FAILED = "compile_failed"
    PUSH_FAILED = "push_failed"
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_DENIED = "approval_denied"
    DEPTH_REFUSED = "depth_refused"
    COMPLETION_UNSUPPORTED = "completion_unsupported"
    LIFECYCLE_TOO_LOW = "lifecycle_too_low"
    NOT_SIMULATED = "not_simulated"
    BUDGET_SPENT = "budget_spent"
    UNEXPECTED_ERROR = "unexpected_error"
    NEEDS_USER_INPUT = "needs_user_input"
    CANCELLED = "cancelled"
    UNKNOWN_TARGET = "unknown_target"
    RUN_LOST = "run_lost"
    PROMPT_TOO_LARGE = "prompt_too_large"
    MALFORMED_OUTPUT = "malformed_output"
    TOOL_TIMEOUT = "tool_timeout"
    BRANCH_FAILED = "branch_failed"
    AWAITING_NOTICE = "awaiting_notice"
    AWAITING_APPROVAL = "awaiting_approval"


# The reasons a run may stop on without ending: it waits for something from outside (a user
# message, a notice, the answer of the host's approver). ``AdvanceResult.suspended`` accepts only
# these. A set has no order: where the members are shown, list them in ``Reason`` order.
SUSPENSION_REASONS: frozenset[Reason] = frozenset(
    {Reason.NEEDS_USER_INPUT, Reason.AWAITING_NOTICE, Reason.AWAITING_APPROVAL}
)


class CompletionKind(_Vocabulary):
    """The ``kind`` of a ``CompletionResponse``."""

    CALLS = "calls"
    FINAL = "final"
    MALFORMED = "malformed"


class Lifecycle(_Vocabulary):
    """The lifecycle claim of an executable or a library procedure.

    The first four members equal ``fsm_llm.synthesis.constants.LIFECYCLES`` in
    order (``draft`` to ``deprecated``); ``BUILTIN`` is the fifth: a built-in
    executable that ships in code. It is a claim of its source, never an
    authorization.
    """

    DRAFT = "draft"
    VERIFIED = "verified"
    TRUSTED = "trusted"
    DEPRECATED = "deprecated"
    BUILTIN = "builtin"


class MessageSource(_Vocabulary):
    """Who sent a message or an input to a run (roadmap C4 and 1.17).

    ``run/start`` records it (``run``) and so does ``turn/start`` of a turn with a user
    message (``message_source``; ``user`` when no scope is set). ``RUN`` is a parent run
    that derived the context, ``REMOTE_CLIENT`` a caller over a protocol, ``SIMULATOR`` the
    user simulator. A record only: nothing decides on it, except the notice rule of
    ``engine/api/notices.py`` (plan b437dce8 D-016): a ``run`` notice is labelled untrusted data and
    refused while a conversation waits for an approval.
    """

    USER = "user"
    RUN = "run"
    REMOTE_CLIENT = "remote_client"
    SIMULATOR = "simulator"


# The message source is a `turn/start` record with one reader (`engine/events.open_turn`): never read it in policy or a prompt.
_MESSAGE_SOURCE: ContextVar[MessageSource] = ContextVar(
    "fsm_llm_message_source", default=MessageSource.USER
)


@contextmanager
def message_source(source: MessageSource | str) -> Iterator[MessageSource]:
    """Label the user messages of the ``with`` body.

    Wrap one ``converse`` call, never a ``yield``. *source* is a ``MessageSource``
    or its exact value (``ValueError`` otherwise); the scope resets on exit.
    """
    token = _MESSAGE_SOURCE.set(MessageSource.from_string(source))
    try:
        yield _MESSAGE_SOURCE.get()
    finally:
        _MESSAGE_SOURCE.reset(token)


def current_message_source() -> MessageSource:
    """The source in this context, ``MessageSource.USER`` when no scope is set."""
    return _MESSAGE_SOURCE.get()


class ToolErrorCode(_Vocabulary):
    """Why a tool call did not return a value (roadmap row 1.16).

    Set where the cause is known, never by matching message text:
    ``UNKNOWN_TOOL`` (the name is not registered), ``INVALID_ARGS`` (the arguments
    did not bind to the function), ``EXECUTION_FAILED`` (the body raised, or the
    call could not be logged), ``TIMEOUT`` (the call stopped waiting; the outcome
    is unknown, never failed). ``DENIED`` and ``SANDBOX_VIOLATION`` are members
    with no producer yet.
    """

    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGS = "invalid_args"
    EXECUTION_FAILED = "execution_failed"
    TIMEOUT = "timeout"
    DENIED = "denied"
    SANDBOX_VIOLATION = "sandbox_violation"


class Purpose(_Vocabulary):
    """Why a model call was made (roadmap row 1.15): the label of an LLM event.

    Written on ``llm/request``, ``llm/response`` and ``provider/error`` from a ContextVar
    scope (``fsm_llm.llm.purpose``), never from a request field: a purpose moves no request
    byte. ``TIE_BREAK`` is the classifier call that settles an AMBIGUOUS transition;
    ``CLASSIFY`` the one of ``classification_extractions``. Embedding is not logged.
    """

    EXTRACT = "extract"
    CLASSIFY = "classify"
    TIE_BREAK = "tie_break"
    REPLY = "reply"
    COMPLETE = "complete"
    COMPILE = "compile"
    SIMULATE = "simulate"
    JUDGE = "judge"
    SUMMARIZE = "summarize"


class LlmFailureCode(_Vocabulary):
    """Why a model call failed (roadmap row 1.15): the ``failure_code`` of ``provider/error``.

    Set from the exception class, never from message text, except the one existing
    garbled-tool-call marker (``MALFORMED_RESPONSE``). ``HTTP_ERROR`` is any other HTTP
    status of 400 or more (the number is the event's ``status_code``), ``CANCELLED`` a call
    cancelled by its caller, ``UNKNOWN`` the fail-closed fallback.
    """

    TIMEOUT = "timeout"
    RATE_LIMITED = "rate_limited"
    AUTH = "auth"
    CONTEXT_OVERFLOW = "context_overflow"
    CONTENT_REFUSED = "content_refused"
    MALFORMED_RESPONSE = "malformed_response"
    TRANSPORT = "transport"
    HTTP_ERROR = "http_error"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


_STOP_REASON_CODES: dict[str, tuple[Status, Reason | None]] = {
    "answered": (Status.OK, None),
    "evidence": (Status.OK, None),
    "max_iterations": (Status.ABORTED, Reason.BUDGET_SPENT),
    "ended": (Status.ABORTED, None),
    "forced_pass": (Status.FAILED, None),
    "stalled": (Status.FAILED, None),
    "verification_failed": (Status.FAILED, None),
    "no_result": (Status.FAILED, None),
    "gate_failed": (Status.FAILED, None),
    "truncated": (Status.FAILED, None),
}


def status_of_stop_reason(stop_reason: str) -> tuple[Status, Reason | None]:
    """Map an agent run's ``detail["stop_reason"]`` to a status and a reason.

    Lossy: only a spent ``max_iterations`` budget gets a reason (``budget_spent``).
    The other forced stops map to ``failed`` and ``ended`` to ``aborted``, with no
    reason; ``stop_reason`` stays the wire field and carries the detail. Raises
    ``ValueError`` for a value it does not know.
    """
    try:
        return _STOP_REASON_CODES[stop_reason]
    except (KeyError, TypeError):
        raise ValueError(
            f"Invalid stop_reason: {stop_reason!r}. "
            f"Must be one of {list(_STOP_REASON_CODES)}"
        ) from None
