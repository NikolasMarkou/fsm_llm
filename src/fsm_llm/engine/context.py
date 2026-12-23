"""The run context: ``RunContext``, ``RunBudget`` and ``CancelToken``.

A ``RunContext`` is one frozen value that a runner takes for a run: which model to call, where
to log, how long to run, how to stop it, which host objects a code-backed pattern may use, and
which run asked. Runners that take it: the executables of ``fsm_llm.engine.executables``,
``Agent(context=)``, ``reasoning.solve(context=)`` and ``API(context=)``, which reads it by
attribute only (it imports nothing of this module). A context holds no approver and no approval
grant.

Imported by name (``from fsm_llm.engine.context import RunContext``); ``fsm_llm/__init__.py``
and ``engine/__init__.py`` import nothing of it.
"""

from __future__ import annotations

import dataclasses
import math
import os
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

from fsm_llm.core.definitions.errors import FSMError, RunBudgetExceededError
from fsm_llm.core.names import NameRegistry
from fsm_llm.core.transition_evaluator import TransitionEvaluatorConfig
from fsm_llm.engine.fsm.budget import EndedFrameOffer, TurnBudget, check_turn_limits
from fsm_llm.engine.kinds.primitives import check_tools
from fsm_llm.llm.interface import LLMInterface
from fsm_llm.memory import WorkingMemory

if TYPE_CHECKING:
    from fsm_llm.engine.kinds.primitives import ToolSource
    from fsm_llm.engine.kinds.targets import TargetResolver
    from fsm_llm.runtime import EventLog

__all__ = ["CancelToken", "RunBudget", "RunCancelledError", "RunContext"]


class RunCancelledError(FSMError):
    """A run's ``CancelToken`` was set. Not an ``asyncio.CancelledError``."""

    def __init__(
        self,
        message: str = "the run was cancelled",
        *,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message, details)


class CancelToken:
    """A thread-safe, set-once cancel request, checked BETWEEN the steps of a run.

    With a ``parent`` the token reads cancelled when it or any ancestor is set; ``cancel()``
    on a child never sets the parent. The parent is fixed at construction, so a cycle cannot
    be built (``TypeError`` for a ``parent`` that is not a ``CancelToken``). A token never
    interrupts a model call, an approval wait or a step that never yields, and it is not an
    ``asyncio`` cancel."""

    def __init__(self, parent: CancelToken | None = None) -> None:
        if parent is not None and not isinstance(parent, CancelToken):
            raise TypeError(
                f"parent must be a CancelToken or None, got {type(parent).__name__}"
            )
        self._event = threading.Event()
        self._parent = parent

    def cancel(self) -> None:
        """Request the cancel. Idempotent; a set token is never cleared."""
        self._event.set()

    @property
    def cancelled(self) -> bool:
        """True once ``cancel`` was called on this token or on an ancestor."""
        token: CancelToken | None = self
        while token is not None:
            if token._event.is_set():
                return True
            token = token._parent
        return False

    def raise_if_cancelled(self) -> None:
        """Raise ``RunCancelledError`` when the token is set; return ``None`` otherwise."""
        if self.cancelled:
            raise RunCancelledError()

    def __repr__(self) -> str:
        return f"CancelToken(cancelled={self.cancelled})"


# The shared run budget is one ledger, a declared field of RunContext carried by reference, charged once per distinct step number under one leaf lock never held across a hook.
class LedgerRefusal(RunBudgetExceededError):
    """The refusal of ONE ``RunBudget`` (``ledger``): what tells a ledger stop from a run's own."""

    ledger: RunBudget | None = None


class RunBudget:
    """ONE ledger of the steps, seconds and child runs of every run under one context.

    Shared by reference through ``RunContext.derive``. The unit is the loop step of the
    runner that charges it. ``max_seconds`` counts from the FIRST charge, never from
    construction; ``max_runs`` is an ``int`` of at least 1 or ``None``. A leaf lock guards
    the arithmetic only. It is not the engine's ``TurnBudget``.
    """

    def __init__(
        self,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        max_runs: int | None = None,
    ) -> None:
        check_turn_limits(max_steps, max_seconds)
        if max_runs is not None and (
            isinstance(max_runs, bool) or not isinstance(max_runs, int) or max_runs < 1
        ):
            raise ValueError(f"max_runs must be an integer >= 1, got {max_runs!r}")
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.max_runs = max_runs
        self._lock = threading.Lock()
        self._record: TurnBudget | None = None
        self._runs = 0

    @property
    def runs_started(self) -> int:
        with self._lock:
            return self._runs

    @property
    def steps_taken(self) -> int:
        with self._lock:
            return self._record.steps_taken if self._record else 0

    def spent(self) -> Literal["steps", "seconds"] | None:
        """The budget that forbids the next charge (seconds first), or ``None``.

        Never ``"runs"``: a spent ``max_runs`` forbids no step.
        """
        with self._lock:
            return self._record.spent() if self._record else None

    def charge(self) -> None:
        """Count one step, or raise ``RunBudgetExceededError`` (the count is unchanged)."""
        with self._lock:
            if self._record is None:
                self._record = TurnBudget(self.max_steps, self.max_seconds)
            try:
                self._record.charge()
            except RunBudgetExceededError as refused:
                error = LedgerRefusal(refused.budget, refused.limit, refused.steps_done)
                error.ledger = self
                raise error from None

    def charge_run(self) -> None:
        """Count one child run started, or raise ``LedgerRefusal`` (``budget="runs"``) when
        ``max_runs`` runs were already counted (the count is unchanged). It never reads the
        steps or the clock: only the next ``charge`` does."""
        with self._lock:
            if self.max_runs is not None and self._runs >= self.max_runs:
                steps = self._record.steps_taken if self._record else 0
                error = LedgerRefusal("runs", self.max_runs, steps)
                error.ledger = self
                raise error
            self._runs += 1


@dataclass(frozen=True, eq=False)
class RunContext:
    """The frozen value a runner takes for one run, compared by identity.

    A violation raises ``ValueError`` or ``TypeError`` at construction.

    - ``llm_interface`` or ``llm_factory`` (a zero-argument callable returning an
      ``LLMInterface``), never both. With neither the run resolves a model as ``API`` does.
    - ``event_log``: what ``API(event_log=)`` takes (an ``EventLog`` or a path). With
      ``None`` each ``API`` of the run keeps its own log in memory.
    - ``max_steps``, ``max_seconds``: the limits of ONE run (``None``: no limit), an ``int``
      of at least 1 and a number above 0. A child's steps are not subtracted from them.
    - ``cancel``: the ``CancelToken`` of the run.
    - ``callables``: a ``NameRegistry`` of the host objects of code-backed patterns.
    - ``parent``: the reference (a conversation or instance id) of the run that asked.
    - ``registry``: the ``TargetResolver`` the run's ``API`` gets as ``targets=``.
    - ``budget``: a ``RunBudget``, one ledger for a whole tree of runs.
    - ``instructions``: operator text a pattern applies as a PREFIX of its own
      instructions. A host sets it, never a caller or a model.
    - ``tools``: a tool source for the ``call`` states of the run.
    - ``api_settings``: a mapping of ``API_SETTINGS`` names only, kept as a read-only copy.
      Any other key is a ``ValueError``: ``tools``, ``approver``, ``llm_interface``,
      ``event_log`` and ``targets`` are never taken from it.
    - ``depth``: the ``derive`` steps between this context and the root one. The context
      only carries the count; a cap on it is the caller's to enforce.
    - ``memory``: a ``WorkingMemory`` for a whole tree of runs.
    - ``runner``: the host object that runs the children of this run, never checked (the
      duck type is ``Runner``, which this module must not import). A run whose context
      holds none refuses a spawn.
    """

    llm_interface: LLMInterface | None = None
    llm_factory: Callable[[], LLMInterface] | None = None
    event_log: EventLog | str | os.PathLike[str] | None = None
    max_steps: int | None = None
    max_seconds: float | None = None
    cancel: CancelToken = field(default_factory=CancelToken)
    callables: NameRegistry[Any] | None = None
    parent: str | None = None
    registry: TargetResolver | None = None
    budget: RunBudget | None = None
    instructions: str | None = None
    tools: ToolSource | None = None
    api_settings: Mapping[str, Any] | None = None
    depth: int = 0
    memory: WorkingMemory | None = None
    runner: Any = None

    def __post_init__(self) -> None:
        if self.llm_interface is not None and self.llm_factory is not None:
            raise ValueError(
                "RunContext takes llm_interface or llm_factory, not both: an injected "
                "interface refuses every other LLM setting beside it"
            )
        if self.llm_interface is not None and not isinstance(
            self.llm_interface, LLMInterface
        ):
            raise ValueError("llm_interface must be an instance of LLMInterface")
        if self.llm_factory is not None and not callable(self.llm_factory):
            raise ValueError("llm_factory must be a callable returning an LLMInterface")
        if not isinstance(self.cancel, CancelToken):
            raise TypeError(
                f"cancel must be a CancelToken, got {type(self.cancel).__name__}"
            )
        if self.callables is not None and not isinstance(self.callables, NameRegistry):
            raise TypeError(
                f"callables must be a NameRegistry, got {type(self.callables).__name__}"
            )
        _check_parent(self.parent)
        if self.registry is not None and not callable(
            getattr(self.registry, "resolve_target", None)
        ):
            raise TypeError(
                "registry must provide resolve_target(target_id, *, conversation_id=None) "
                f"(a TargetResolver), got {type(self.registry).__name__}"
            )
        if self.budget is not None and not isinstance(self.budget, RunBudget):
            raise TypeError(
                f"budget must be a RunBudget, got {type(self.budget).__name__}"
            )
        _check_instructions(self.instructions)
        check_tools(self.tools)
        check_turn_limits(self.max_steps, self.max_seconds)
        if (
            isinstance(self.depth, bool)
            or not isinstance(self.depth, int)
            or self.depth < 0
        ):
            raise ValueError(f"depth must be an int of at least 0, got {self.depth!r}")
        if self.memory is not None and not isinstance(self.memory, WorkingMemory):
            raise TypeError(
                f"memory must be a WorkingMemory, got {type(self.memory).__name__}"
            )
        if self.api_settings is not None:
            # a frozen dataclass: the one write is the frozen copy of the checked mapping
            object.__setattr__(
                self, "api_settings", _checked_api_settings(self.api_settings)
            )

    def resolve_llm(self) -> LLMInterface | None:
        """The interface, or one fresh ``llm_factory()`` call (nothing is cached), or ``None``."""
        if self.llm_interface is not None:
            return self.llm_interface
        if self.llm_factory is not None:
            return self.llm_factory()
        return None

    def adopt_into(self, kwargs: dict[str, Any]) -> None:
        """Put the interface (one ``resolve_llm()`` call) and the log into *kwargs* where the
        caller's own ``llm_interface`` or ``event_log`` is unset; an explicit keyword wins."""
        if kwargs.get("llm_interface") is None:
            llm = self.resolve_llm()
            if llm is not None:
                kwargs["llm_interface"] = llm
        if kwargs.get("event_log") is None and self.event_log is not None:
            kwargs["event_log"] = self.event_log

    def step_hook(self) -> Callable[[int], None]:
        """A fresh ``before_step`` for ONE run: the cancel check, then one charge per distinct
        step number (never for an ``EndedFrameOffer``, which only checks the token)."""
        last = 0

        def hook(step: int) -> None:
            nonlocal last
            self.cancel.raise_if_cancelled()
            if self.budget is not None and step > last:
                if isinstance(step, EndedFrameOffer):
                    return  # an offer is no step: charged when the pop makes it one
                self.budget.charge()
                last = step

        return hook

    def raise_if_stopped(self) -> None:
        """Raise what the next ``step_hook()`` call would raise, charging nothing.

        ``RunCancelledError`` when the token is set, then THIS ledger's ``LedgerRefusal`` when
        it is spent. For a caller whose run loop returned without ending: the loop's dwell
        rule returns before the hooks run, so the caller asks here before it reports a
        suspension. A cancel or a spent ledger outranks it.
        """
        self.cancel.raise_if_cancelled()
        if self.budget is not None and self.budget.spent() is not None:
            self.budget.charge()

    def budget_spent(self) -> Literal["steps", "seconds"] | None:
        """The shared budget that is spent (a fact for a caller after a catch), or ``None``."""
        return self.budget.spent() if self.budget is not None else None

    def stopped_by_ledger(self, error: BaseException | None) -> LedgerRefusal | None:
        """THIS ledger's own refusal that is *error* or one of its causes, else ``None``.

        The one test of a ledger stop: a run's own limit never reads as one, and it is never
        read from ``budget_spent()`` or from error text.
        """
        for _ in range(9):
            if error is None or self.budget is None:
                return None
            if isinstance(error, LedgerRefusal) and error.ledger is self.budget:
                return error
            error = error.__cause__
        return None

    def ledger_detail(self, error: BaseException | None = None) -> dict[str, str]:
        """``{"shared_budget": <budget>}`` when *error* is this ledger's refusal or, with no
        error, when the ledger is spent now; else ``{}``."""
        if error is not None:
            refusal = self.stopped_by_ledger(error)
            return {"shared_budget": refusal.budget} if refusal else {}
        spent = self.budget_spent()
        return {"shared_budget": spent} if spent else {}

    def derive(
        self,
        *,
        parent: str,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        cancel: CancelToken | None = None,
        instructions: str | None = None,
    ) -> RunContext:
        """A child context: same members, ``parent`` set, each given limit narrowed.

        ``None`` keeps the parent's limit (it never removes one), its token and its
        instructions; a given ``instructions`` is appended to the parent's. A given ``cancel``
        is the child's OWN token: cancelling it leaves the parent's untouched. ``budget``,
        ``memory`` and ``runner`` are shared by reference; ``depth`` is the parent's plus one.

        Raises ``ValueError`` for a blank ``parent``, an invalid limit, or a limit above the
        parent's own, ``TypeError`` for a ``cancel`` that is not a ``CancelToken`` or an
        ``instructions`` that is not a ``str``.
        """
        if parent is None:
            raise ValueError("parent must name the run that is asking, not None")
        _check_parent(parent)
        check_turn_limits(max_steps, max_seconds)
        _check_instructions(instructions)
        for name, mine, new in (
            ("max_steps", self.max_steps, max_steps),
            ("max_seconds", self.max_seconds, max_seconds),
        ):
            if new is not None and mine is not None and new > mine:
                raise ValueError(
                    f"derive cannot widen {name}: {new!r} is above the parent's {mine!r}"
                )
        return dataclasses.replace(
            self,
            parent=parent,
            max_steps=self.max_steps if max_steps is None else max_steps,
            max_seconds=self.max_seconds if max_seconds is None else max_seconds,
            cancel=self.cancel if cancel is None else cancel,
            instructions=_appended(self.instructions, instructions),
            depth=self.depth + 1,
        )


#: The settings of the run's own ``API`` a context may carry. Everything else an ``API`` takes
#: is either another field of the context or host authority (``tools``, ``approver``), never a
#: context's.
API_SETTINGS = ("max_history_size", "transition_config", "handler_timeout")


def _checked_api_settings(settings: Mapping[str, Any]) -> Mapping[str, Any]:
    """A read-only copy of *settings* when only ``API_SETTINGS`` are named and each value is valid."""
    if not isinstance(settings, Mapping):
        raise TypeError(
            f"api_settings must be a mapping, got {type(settings).__name__}"
        )
    # Copy first, then check the names of the copy: a Mapping whose `__iter__` and `keys()` disagree passed a check of the original.
    copy = dict(settings)
    unknown = sorted(str(name) for name in copy if name not in API_SETTINGS)
    if unknown:
        raise ValueError(
            f"api_settings takes only {list(API_SETTINGS)}, got {unknown}: the tools, the "
            "approver, the interface, the log and the targets of a run are never a context's"
        )
    size = copy.get("max_history_size")
    if "max_history_size" in copy and (
        isinstance(size, bool) or not isinstance(size, int) or size < 1
    ):
        raise ValueError(
            f"api_settings max_history_size must be an int of at least 1, got {size!r}"
        )
    if "handler_timeout" in copy:
        seconds = copy["handler_timeout"]
        if (
            isinstance(seconds, bool)
            or not isinstance(seconds, (int, float))
            or not math.isfinite(seconds)
            or seconds <= 0
        ):
            raise ValueError(
                f"api_settings handler_timeout must be finite seconds above 0, got {seconds!r}"
            )
    if "transition_config" in copy and not isinstance(
        copy["transition_config"], TransitionEvaluatorConfig
    ):
        raise ValueError(
            "api_settings transition_config must be a TransitionEvaluatorConfig, got "
            f"{type(copy['transition_config']).__name__}"
        )
    return MappingProxyType(copy)


def _check_parent(parent: str | None) -> None:
    if parent is not None and (not isinstance(parent, str) or not parent.strip()):
        raise ValueError(f"parent must be a non-blank str or None, got {parent!r}")


def _check_instructions(instructions: str | None) -> None:
    if instructions is not None and not isinstance(instructions, str):
        raise TypeError(
            f"instructions must be a str or None, got {type(instructions).__name__}"
        )


def _appended(base: str | None, extra: str | None) -> str | None:
    """*extra* after *base* (a blank line between); either alone when the other is empty."""
    if not extra or not extra.strip():
        return base
    if not base or not base.strip():
        return extra
    return f"{base}\n\n{extra}"
