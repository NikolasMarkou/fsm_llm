"""Which strategies a reasoning solve may choose.

One function decides it for every consumer: the closed ``choose.targets`` list of the orchestrator's
``execute_reasoning`` call, the classifier's closed intents, the spellings of a preferred
strategy and the solution keys of the final answer. A second filter
on any of those paths is a defect: the lists would drift apart and a model could be shown a strategy
the call refuses.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions import (
    ASCII_IDENTIFIER_PATTERN,
    MAX_CLASSIFICATION_INTENTS,
)
from fsm_llm.logging import logger
from fsm_llm.text import capped_line

from .constants import ContextKeys, Defaults, ReasoningType
from .exceptions import ReasoningRegistryError
from .strategy_files import STRATEGY_ORDER, strategy_id

if TYPE_CHECKING:
    from fsm_llm.engine.executables import ExecutableRegistry

__all__ = [
    "builtin_choices",
    "ANALYTICAL",
    "PROBLEM_KEYS",
    "StrategyChoice",
    "classification_intents",
    "find_choice",
    "get_available_reasoning_types",
    "strategy_choices",
]

#: The name of the strategy every solve falls back to.
ANALYTICAL = ReasoningType.ANALYTICAL.value

#: The keys a strategy may declare as inputs: the four a solve has (the orchestrator hands a pushed
#: strategy exactly these, whichever it reads).
PROBLEM_KEYS = frozenset(
    {
        ContextKeys.PROBLEM_STATEMENT,
        ContextKeys.PROBLEM_COMPONENTS,
        ContextKeys.CONSTRAINTS,
        ContextKeys.PROBLEM_TYPE,
    }
)

_IDENTIFIER = re.compile(ASCII_IDENTIFIER_PATTERN)


@dataclass(frozen=True)
class StrategyChoice:
    """One strategy a solve may choose. ``aliases`` are lowercase and already deduplicated."""

    name: str
    target_id: str
    description: str
    aliases: tuple[str, ...]
    solution_key: str


# The ONE eligibility rule of a solve: no second filter, no string import of a target, no `procedure` kind, and lifecycle refuses only `deprecated`.
def strategy_choices(registry: ExecutableRegistry) -> list[StrategyChoice]:
    """The eligible strategies of *registry*: the built-ins first in
    ``STRATEGY_ORDER``, the rest by id.

    Eligible: kind and capability ``strategy``, the latest version of its id, a
    document with a strategy declaration, lifecycle not ``deprecated``,
    ``contract.inputs`` within ``PROBLEM_KEYS``, a ``name`` that is an ASCII
    identifier and unique (case-insensitively). One that fails a rule is skipped
    with one WARNING naming its id and why. An alias that equals a name or an
    earlier alias is dropped with a WARNING (names win). Never raises for a
    registry it can read.
    """
    rank = {strategy_id(name): index for index, name in enumerate(STRATEGY_ORDER)}
    listed: list[Any] = [
        executable
        for executable in registry.list(kind="strategy", capability="strategy")
        if registry.get(executable.id) is executable
    ]
    listed.sort(
        key=lambda executable: (rank.get(executable.id, len(rank)), executable.id)
    )
    owners: dict[
        str, str
    ] = {}  # lowercase name or alias -> id of the strategy that owns it
    eligible: list[Any] = []
    seeded = False
    for executable in listed:
        if executable.id not in rank and not seeded:
            # the built-ins are judged (they sort first): their aliases are taken before any
            # other name is, so a user strategy named `math` cannot take the alias
            seeded = True
            for built_in in eligible:
                for alias in built_in.envelope.body.strategy.aliases:
                    owners.setdefault(alias.lower().strip(), built_in.id)
        reason = _skip_reason(executable, owners)
        if reason is None:
            eligible.append(executable)
            owners[executable.envelope.name.lower()] = executable.id
        else:
            logger.warning(f"strategy {executable.id!r} is not selectable: {reason}")
    choices: list[StrategyChoice] = []
    for executable in eligible:  # a second pass: a name always beats an alias
        envelope = executable.envelope
        aliases: list[str] = []
        for alias in envelope.body.strategy.aliases:
            key = alias.lower().strip()
            if not key or key == envelope.name.lower() or key in aliases:
                continue
            if owners.get(key, executable.id) != executable.id:
                logger.warning(
                    f"alias {alias!r} of strategy {executable.id!r} is dropped: "
                    f"it already names {owners[key]!r}"
                )
                continue
            owners[key] = executable.id
            aliases.append(key)
        choices.append(
            StrategyChoice(
                name=envelope.name,
                target_id=executable.id,
                description=capped_line(
                    envelope.description, Defaults.STRATEGY_DESCRIPTION_CHARS
                )
                or envelope.name,
                aliases=tuple(aliases),
                solution_key=envelope.body.strategy.solution_key,
            )
        )
    return choices


def _skip_reason(executable: Any, owners: dict[str, str]) -> str | None:
    """Why *executable* is not a selectable strategy, or ``None`` when it is."""
    envelope = getattr(executable, "envelope", None)
    if (
        envelope is None
        or getattr(getattr(envelope, "body", None), "strategy", None) is None
    ):
        return "it has no strategy declaration (only a document strategy can be chosen)"
    if executable.lifecycle is Lifecycle.DEPRECATED:
        return "it is deprecated"
    outside = sorted(set(executable.contract.inputs) - PROBLEM_KEYS)
    if outside:
        return f"its contract asks for inputs outside the problem keys: {outside}"
    name = envelope.name
    if not _IDENTIFIER.fullmatch(name):
        return f"its name {name!r} is not an ASCII identifier"
    if name.lower() in owners:
        return f"its name {name!r} is already taken by {owners[name.lower()]!r}"
    return None


def find_choice(choices: list[StrategyChoice], text: str) -> StrategyChoice | None:
    """The choice a spelling names: a name or an alias, case and padding ignored.

    A name beats an alias; ``None`` for an unknown spelling.
    """
    key = text.lower().strip()
    for choice in choices:
        if choice.name.lower() == key:
            return choice
    for choice in choices:
        if key in choice.aliases:
            return choice
    return None


def eligible_choices(
    registry: ExecutableRegistry,
) -> tuple[list[StrategyChoice], StrategyChoice]:
    """The strategies of *registry* a solve may choose and the one it falls back to.

    Raises ``ReasoningRegistryError`` when no eligible strategy is named ``analytical``
    (the fallback) or fewer than two are eligible (a closed classification needs two
    intents).
    """
    choices = strategy_choices(registry)
    analytical = find_choice(choices, ANALYTICAL)
    if analytical is None or analytical.name != ANALYTICAL:
        raise ReasoningRegistryError(
            f"the registry has no eligible strategy named {ANALYTICAL!r} (the fallback of "
            f"every solve); eligible: {[choice.name for choice in choices]}"
        )
    if len(choices) < 2:
        raise ReasoningRegistryError(
            "the registry has fewer than two eligible strategies: the choice is a closed "
            f"classification of at least two; eligible: {[c.name for c in choices]}"
        )
    return choices, analytical


def classification_intents(choices: list[StrategyChoice]) -> list[dict[str, str]]:
    """The classifier's closed intents as ``{name, description}`` dicts.

    Derived from the SAME *choices* the call's ``choose.targets`` came from, in
    list order, at most ``MAX_CLASSIFICATION_INTENTS``; when more are eligible
    and ``analytical`` is not among the kept ones, the last is replaced by it.
    ``ValueError`` when no choice is named ``analytical``.
    """
    kept = choices[:MAX_CLASSIFICATION_INTENTS]
    if not any(choice.name == ANALYTICAL for choice in kept):
        analytical = next((c for c in choices if c.name == ANALYTICAL), None)
        if analytical is None:
            raise ValueError(
                f"no strategy named {ANALYTICAL!r}: the fallback intent must be in the list"
            )
        kept = [*choices[: MAX_CLASSIFICATION_INTENTS - 1], analytical]
    return [{"name": c.name, "description": c.description} for c in kept]


@cache
def _builtin() -> tuple[StrategyChoice, ...]:
    # lazy: `executables` imports the engine, which imports this module
    from .executables import strategy_registry

    return tuple(strategy_choices(strategy_registry()))


def builtin_choices() -> list[StrategyChoice]:
    """The built-in strategies as choices, in ``STRATEGY_ORDER`` (a fresh list)."""
    return list(_builtin())


def get_available_reasoning_types(
    *, registry: ExecutableRegistry | None = None
) -> dict[str, str]:
    """The strategies a solve may choose: name -> one-line description (a new dict).

    The built-ins, or the eligible strategies of *registry* (the built-ins first).
    """
    choices = builtin_choices() if registry is None else strategy_choices(registry)
    return {choice.name: choice.description for choice in choices}
