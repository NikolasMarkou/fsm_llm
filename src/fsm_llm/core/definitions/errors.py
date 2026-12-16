"""The exception hierarchy of the core: ``FSMError`` and its subclasses."""

from __future__ import annotations

from typing import Any, ClassVar, Literal


class FSMError(Exception):
    """Base exception for FSM-related errors."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.details = details or {}


class ConversationBusyError(FSMError):
    """The conversation's turn gate is held and the caller cannot wait for it.

    Two cases, both leave the conversation unchanged: a turn held the gate past
    ``END_CONVERSATION_LOCK_TIMEOUT_SECONDS``, so ending it was refused; or a reader
    (``get_data``, ``end_conversation`` and the like) was called from a SIBLING task of the
    event loop during an async turn, where waiting could never end, so it fails at once.
    Retry after the turn completes. (A second TURN is refused with ``FSMError``, not this.)"""

    def __init__(self, message: str, conversation_id: str | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.conversation_id = conversation_id


class RunBudgetExceededError(FSMError):
    """A bounded run (``API.run_until_terminal`` or its stream form) spent a
    budget before the conversation ended.

    Raised before the step that would exceed the budget, so every step already
    run is kept (nothing is rolled back) and the conversation stays usable.
    A state that stays BLOCKED on every step ends here too. The error does not
    carry the ``AdvanceResult`` of the completed steps: read their replies from
    ``API.get_conversation_history`` and the position from
    ``API.get_current_state`` / ``API.get_data``.

    Attributes:
        budget: ``"steps"`` (``max_steps``), ``"seconds"`` (``max_seconds``) or, for the
            ledger of a ``RunContext`` only, ``"runs"`` (``max_runs``).
        limit: the value of the budget that was spent.
        steps_done: steps the run completed before it stopped.
    """

    def __init__(
        self,
        budget: Literal["steps", "seconds", "runs"],
        limit: float,
        steps_done: int,
    ):
        super().__init__(
            f"Run stopped before the conversation ended: {budget} budget of "
            f"{limit} spent after {steps_done} step(s)",
            details={"budget": budget, "limit": limit, "steps_done": steps_done},
        )
        self.budget = budget
        self.limit = limit
        self.steps_done = steps_done

    def __reduce__(self):
        # Pickling replays ``cls(*self.args)``; ``args`` holds the formatted
        # message, not the three arguments. Rebuild from the real ones.
        return (self.__class__, (self.budget, self.limit, self.steps_done))


class BuildError(FSMError, ValueError):
    """A builder's ``build()`` refused its accumulated configuration.

    Interface contract: ``BuildError(message, errors=None, **kwargs)``.
    ``errors`` is the list of problem strings (defaults to ``[message]``);
    ``kwargs`` (e.g. ``details``) go to ``FSMError``. A domain or constructor
    error that caused the failure is chained as ``__cause__``.
    """

    # DECISION plan-2026-10-02T052921-89b03f61/D-003
    # Do NOT make this a separate error family per subpackage, and do NOT drop
    # the ValueError base: existing ``pytest.raises(ValueError, match=...)`` and
    # ``except ValueError`` on builders must keep passing. One class, one
    # ``except BuildError`` for every builder. See decisions.md D-003.
    def __init__(self, message: str, errors: list[str] | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.errors = list(errors) if errors is not None else [message]


class MissingExecutorError(FSMError, ValueError):
    """A state's kind needs an executor and none is registered for it.

    Interface contract: ``MissingExecutorError(message, *, state_id=None, kind=None,
    details=None)``; ``state_id`` and ``kind`` are the state that was refused and the name of
    its kind (``None`` when the raiser has no state). Raised, once, where a definition enters
    an ``API`` (construction, ``push_fsm``, the frame of ``fork`` and ``resume``) and at the
    first Pass 1 of a bare ``FSMManager``, for a kind whose ``KindSpec.requires_executor`` is
    set and which the per-instance ``executors`` map and the module table do not hold. It is
    also raised, at the same sites, for a state of a kind whose ``KindSpec.requires_targets``
    is set (``call``) on an ``API`` with no ``targets=`` resolver; the message names the
    resolver. It is a ``ValueError`` too, so a caller that maps ``ValueError`` to a refusal
    shows the message.
    """

    def __init__(
        self,
        message: str,
        *,
        state_id: str | None = None,
        kind: str | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details)
        self.state_id = state_id
        self.kind = kind


class ModelNotConfiguredError(FSMError, ValueError):
    """No LLM model was named anywhere: not by argument, not by ``LLM_MODEL``.

    Interface contract: ``ModelNotConfiguredError(message=None, details=None)``.
    ``message`` defaults to ``ModelNotConfiguredError.DEFAULT_MESSAGE`` (one
    line, names the three ways to set a model, names no concrete model), so
    every raiser shares one text. Raised by ``llm.resolve_model`` and so by every constructor that
    builds a real interface (``API``, ``Agent``, ...); an injected
    ``llm_interface`` needs no model and never raises it. It is a
    ``ValueError`` too, so a REST layer that maps ``ValueError`` to a 400 shows
    the message as is.
    """

    # DECISION plan-2026-11-12T073150-d454fd62/D-005
    # Do NOT replace this error with a built-in default model: a fresh install
    # must fail with a clear message, never download or call a model nobody
    # chose. Do NOT drop the ValueError base (the monitor maps it to a 400).
    DEFAULT_MESSAGE: ClassVar[str] = (
        'No LLM model is set. Pass model="provider/name", or set the LLM_MODEL '
        "environment variable, or call fsm_llm.load_env() (CLI: --env-file PATH) "
        "to read LLM_MODEL from a .env file."
    )

    def __init__(
        self, message: str | None = None, details: dict[str, Any] | None = None
    ):
        super().__init__(self.DEFAULT_MESSAGE if message is None else message, details)


class OKFError(FSMError):
    """An Open Knowledge Format operation was refused (``fsm_llm.okf``).

    Raised for a missing or unreadable bundle root and for a write that would
    leave the target directory or replace a file unasked. Bundle content never
    raises it: a malformed concept becomes an ``OKFIssue`` instead.
    """


class SkillError(FSMError):
    """An Agent Skills operation was refused (``fsm_llm.skills``).

    Raised for caller misuse: a missing or non-directory skills root, no path
    given, an unknown skill name, or a body or resource read that is refused
    (a path that leaves the skill folder, a binary or oversize file). Skill
    content never raises it: a malformed skill becomes a ``SkillIssue`` instead.
    """


class AgentError(FSMError):
    """Base exception for all agent-related errors."""


class FSMDefinitionNotFoundError(FSMError, ValueError):
    """No FSM definition is resolvable for a non-path id.

    Raised by ``core.loaders.load_fsm_definition`` (and so by the ``API`` loader
    fallback) for an id that is neither a file path nor cached: there is no
    FSM registry. Also a ``ValueError`` so existing handlers keep catching it.
    """

    def __init__(self, fsm_id: str):
        super().__init__(
            f"Unknown FSM ID '{fsm_id}': no FSM registry: only file paths are "
            f"loadable; id '{fsm_id}' is not cached",
            details={"fsm_id": fsm_id},
        )
        self.fsm_id = fsm_id

    def __reduce__(self):
        # Pickling replays ``cls(*self.args)``; ``args`` holds the formatted
        # message, not ``fsm_id``. Rebuild from the real argument.
        return (self.__class__, (self.fsm_id,), self.__dict__.copy())


class StateNotFoundError(FSMError):
    """Exception for non-existent state references."""

    def __init__(self, message: str, state_id: str | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.state_id = state_id


class InvalidTransitionError(FSMError):
    """Exception for invalid state transitions."""

    def __init__(
        self,
        message: str,
        source_state: str | None = None,
        target_state: str | None = None,
        **kwargs,
    ):
        super().__init__(message, **kwargs)
        self.source_state = source_state
        self.target_state = target_state


class LLMResponseError(FSMError):
    """Exception for LLM response processing errors."""

    pass


# DECISION plan-2026-11-28T175224-276ef57a/D-048
# A request the engine refuses to send because its system prompt or user message is over the
# cap is not a provider failure: no request exists, and a run that ended on it reported
# `failed/provider_error` with only the class name kept, so a 27b strategy run looked like an
# outage. It stays an `LLMResponseError` (every `except` and `raises` keeps working) and
# `llm.failures.reason_of_llm_error` maps it to `Reason.PROMPT_TOO_LARGE`. Do NOT raise the
# cap (it protects the local server context), do NOT truncate, and do NOT fold it back into
# `provider_error`. See decisions.md D-048.
class PromptTooLargeError(LLMResponseError):
    """A Pass 1 or Pass 2 request was refused for an over-cap system prompt or user message."""


class TransitionEvaluationError(FSMError):
    """Exception for transition evaluation errors."""

    def __init__(self, message: str, state_id: str | None = None, **kwargs):
        super().__init__(message, **kwargs)
        self.state_id = state_id


class ClassificationError(FSMError):
    """Base exception for classification operations."""

    pass


class ClassificationResponseError(ClassificationError):
    """Raised when the LLM returns an unparseable classification."""

    pass
