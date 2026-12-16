"""Configuration models of the ``parallel`` state kind: ``ParallelStateConfig``, its
``ParallelBranch`` (with an optional ``InlineGraph``) and its ``ParallelMap``.

Moved out of ``kinds.py`` (plan b437dce8 step 2, a pure move: no body changed) for headroom under
the module size cap. ``fsm_llm.core.definitions`` is the one import surface (its static
``__all__`` re-exports both names); the branch model ``CallApplication`` and the name checks stay
in ``kinds.py``, which imports nothing from this module.
"""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from .kinds import CallApplication, checked_public_names, is_public_result_key
from .limits import (
    ASCII_IDENTIFIER_PATTERN,
    DEFAULT_PARALLEL_CONCURRENCY,
    DEFAULT_PARALLEL_RESULT_KEY,
    EXECUTABLE_ID_MAX_LENGTH,
    EXECUTABLE_ID_PATTERN,
    PARALLEL_ITEM_NAME,
    PARALLEL_MAX_BRANCHES,
    PARALLEL_MAX_CONCURRENCY,
    SYNTHESIZE_KEY_MAX_LENGTH,
)
from .role import ROLE_ID_MAX_LENGTH

_AGGREGATE = "aggregate"

_AggregateTarget = Annotated[
    str,
    StringConstraints(
        pattern=EXECUTABLE_ID_PATTERN, min_length=1, max_length=EXECUTABLE_ID_MAX_LENGTH
    ),
]


def _is_output(name: str) -> bool:
    """``value``, ``aggregate``, or ``aggregate.<field>`` with a field that is not empty."""
    head, dot, field = name.partition(".")
    if head == "value":
        return not dot
    return head == _AGGREGATE and (not dot or bool(field))


class InlineGraph(BaseModel):
    """A child graph written into the document that holds it (``ParallelBranch.graph``).

    ``fsm`` is an FSM definition of its own, loaded with the document that holds it (the loader
    validates it, ``kind_call.parallel_check_definition``), and ``outputs`` are the public keys
    the run returns. Its inputs are the parameters of the branch that holds it. Frozen; extras
    refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    fsm: dict[str, Any]
    outputs: tuple[str, ...] = ()

    @field_validator("outputs", mode="before")
    @classmethod
    def _validate_outputs(cls, value: object) -> tuple[str, ...]:
        return checked_public_names(value, argument="parallel graph outputs")


class ParallelBranch(CallApplication):
    """One branch of ``ParallelStateConfig.branches``.

    Exactly one of ``target``, ``choose`` and ``graph`` (an ``InlineGraph``). A name that resolves
    to a tool is applied in place; a name that resolves to a graph executable, and a ``graph``,
    start as a run of their own under the ``Runner``. ``role`` names an entry of the definition's
    roles table: the run of the branch wears it, as the frame of a ``call`` state does (the same
    fields; a tool branch takes none). Frozen; extras refused.
    """

    graph: InlineGraph | None = None
    role: str | None = Field(default=None, min_length=1, max_length=ROLE_ID_MAX_LENGTH)

    @model_validator(mode="after")
    def _validate_application(self) -> ParallelBranch:
        named = [self.target, self.choose, self.graph]
        if sum(value is not None for value in named) != 1:
            raise ValueError(
                "a parallel branch declares exactly one of target, choose or graph"
            )
        if self.graph is not None and isinstance(self.inputs, str):
            raise ValueError(
                "a parallel branch with a graph names its inputs as a list or a mapping "
                "(the names are the inputs the graph declares)"
            )
        return self


class ParallelMap(CallApplication):
    """The ``map`` of a ``parallel`` state: one call per item of a list in the context.

    ``over`` names the context key that holds the list. Each item is read as ``item`` by the
    ``inputs`` expressions (the way ``visits`` is read: ``{"var": "item.query"}``), and a
    ``choose`` reads its ``key`` from the item itself (a field of an item that is an object),
    never from the context. ``role`` is worn by the run of every item, as for a
    ``ParallelBranch``. Frozen; extras refused.
    """

    over: str = Field(min_length=1, max_length=SYNTHESIZE_KEY_MAX_LENGTH)
    role: str | None = Field(default=None, min_length=1, max_length=ROLE_ID_MAX_LENGTH)

    @field_validator("over", mode="before")
    @classmethod
    def _validate_over(cls, value: object) -> object:
        checked_public_names([value], argument="parallel map over")
        return value


class ParallelStateConfig(BaseModel):
    """The work of a ``parallel`` state (``State.parallel``): apply many branches, join once.

    Exactly one of ``branches`` (a fixed list, at most ``PARALLEL_MAX_BRANCHES``, see
    ``ParallelBranch``) or ``map`` (one call per item of a context list, see ``ParallelMap``; a
    longer list fails the state ``inputs_missing``). The branches of one state are all tools
    or all runs. A tool branch is ONE primitive call (a tool of ``API(tools=)``)
    with the targets and inputs a ``call`` state reads, and a tool that needs approval is
    refused; ``max_concurrency`` (1 to ``PARALLEL_MAX_CONCURRENCY``) bounds how many run at
    once. A branch that is a run (a graph target or an inline ``graph``) is spawned under the
    ``Runner`` of the run and the state waits for its ``call_done`` notice; runs all start at
    once (``Runner(max_live=)`` and ``RunBudget.max_runs`` bound them). The engine writes ``context[result_key]``: ``status`` ``ok`` only when the join is met
    (by default every branch ``ok``), else ``failed`` with reason ``branch_failed``, and
    ``value``, one entry ``{status, reason, value}`` per branch in order. ``returns`` maps a parent
    key to the output ``value`` (the whole list of entries), or to ``aggregate`` and
    ``aggregate.<field>`` (the value of the ``aggregate`` tool, a key of it).

    ``join`` (plan b437dce8 step 8, roadmap 3B.2, 4.5; ``None`` is ``"all"``): ``"all"`` is met by
    every branch ``ok`` and always runs every branch; ``"any"`` is met by one ``ok`` and
    ``{"quorum": n}`` by ``n`` (at most the number of branches of a fixed list). Once an
    ``any`` or a ``quorum`` join is met no branch starts: a branch that never started is
    ``aborted/cancelled`` in the entries, a branch that had started runs to its end (a thread is
    never interrupted) and its entry is recorded as it came. ``aggregate`` names a tool of
    ``API(tools=)`` that runs ONCE after the join, with the whole list of entries as its one
    parameter ``entries``; the record gets ``aggregate``, an entry ``{status, reason, value}``,
    and a failed aggregate fails the state. ``on_failure`` is a state id one transition reaches;
    the loader runs the edges on sample results as it does for a ``call`` state. Every key name
    is public and not secret-looking, and ``result_key`` is none of the keys the state reads or
    returns. Core only loads it. Frozen; extras refused.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    branches: tuple[ParallelBranch, ...] | None = Field(
        default=None, min_length=1, max_length=PARALLEL_MAX_BRANCHES
    )
    map: ParallelMap | None = None
    max_concurrency: int = Field(
        default=DEFAULT_PARALLEL_CONCURRENCY,
        ge=1,
        le=PARALLEL_MAX_CONCURRENCY,
        strict=True,
    )
    join: str | dict[str, int] | None = None
    aggregate: _AggregateTarget | None = None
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
        if not all(_is_output(output) for output in value.values()):
            raise ValueError(
                "parallel returns may name only the outputs 'value' (the list of entries), "
                "'aggregate' and 'aggregate.<field>' (the value of the aggregate tool)"
            )
        return value

    @field_validator("join", mode="before")
    @classmethod
    def _validate_join(cls, value: object) -> object:
        if value is None or value in ("all", "any"):
            return value
        quorum = value.get("quorum") if isinstance(value, dict) else None
        if isinstance(value, dict) and set(value) == {"quorum"} and type(quorum) is int:
            return value
        raise ValueError(
            "parallel join must be 'all', 'any' or {'quorum': n} with a whole number n"
        )

    @property
    def stops_early(self) -> bool:
        """Whether a met join stops the launching of branches (``any`` and a ``quorum``)."""
        return self.join is not None and self.join != "all"

    def needed(self, total: int) -> int:
        """How many ``ok`` branches meet the join of *total* branches."""
        if self.join == "any":
            return 1
        if isinstance(self.join, dict):
            return self.join["quorum"]
        return total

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
        if isinstance(self.join, dict):
            quorum = self.join["quorum"]
            limit = (
                PARALLEL_MAX_BRANCHES if self.branches is None else len(self.branches)
            )
            if not 1 <= quorum <= limit:
                raise ValueError(
                    f"parallel join quorum must be from 1 to {limit} (the most branches)"
                )
        if self.aggregate is None and any(
            output.startswith(_AGGREGATE) for output in self.returns.values()
        ):
            raise ValueError("parallel returns of the aggregate need an aggregate tool")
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
