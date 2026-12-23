"""The reasoning FSMs as package data.

The strategies, the classifier and the orchestrator are JSON envelopes under
``reasoning/strategies/<name>.json``: ``body.fsm`` is the FSM the engine runs, and a
strategy also holds ``description`` and ``body.strategy`` (``aliases``, ``results``,
``solution_key``). Every file is canonical text, read here as UTF-8 through
``importlib.resources`` and never imported as code. A name is checked against
``FSM_NAMES`` before it is joined into a path, and only deep copies are handed out. A file
that is missing or unparsable raises its own error: a packaging bug, not an input. This
module imports nothing else of the package, so any module of it may import this one.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from importlib import resources
from typing import Any

FSM_NAMES: tuple[str, ...] = (
    "orchestrator",
    "classifier",
    "simple_calculator",
    "analytical",
    "deductive",
    "inductive",
    "creative",
    "critical",
    "abductive",
    "analogical",
    "hybrid",
)

# The solution keys of the final answer are read in this order (the directory's glob order is alphabetical, so the order is written here).
STRATEGY_ORDER: tuple[str, ...] = (
    "simple_calculator",
    "analytical",
    "deductive",
    "inductive",
    "creative",
    "critical",
    "hybrid",
    "abductive",
    "analogical",
)


#: The prefix of a built-in strategy's executable id.
_ID_PREFIX = "reasoning."


def strategy_id(name: str) -> str:
    """The executable id of the strategy *name*: the one spelling of the id."""
    return f"{_ID_PREFIX}{name}"


@cache
def _document(name: str) -> dict[str, Any]:
    """The parsed envelope of *name*, shared: never hand it out, copy it."""
    path = resources.files("fsm_llm.reasoning").joinpath("strategies", f"{name}.json")
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def load_document(name: str) -> dict[str, Any]:
    """The envelope of the FSM *name* as a deep copy (``KeyError`` when unknown)."""
    if name not in FSM_NAMES:
        raise KeyError(name)
    return copy.deepcopy(_document(name))


# Keep ``context_scope.read_keys`` on every chat strategy state: do NOT strip or widen it or raise ``PROMPT_MAX_CHARS`` (unscoped prompts exceed the cap).
# The orchestrator's verdict, retry counters, confidence and strategy choice stay in ``handler_only_keys``: a model reply could otherwise open the gate.
# ``record_calculation`` sets the calculator keys from ``call_result`` with ``set``, never through ``returns``; a call that did not run is a refused one.
# The orchestrator has no handler: no model key picks the strategy, ``execute_reasoning`` clears on every entry, a failed primitive ends in ``solve_failed``.
# A refused calculation is NO solution: ``final_answer`` sets the fixed refusal or the numeric result over the model's text; both keys stay handler-only.
# ``identify_components`` of ``hybrid`` clears its keys on EVERY entry and the back edge is bounded by ``visits``; do NOT ask the model to count.
def load_fsm(name: str) -> dict[str, Any]:
    """The FSM definition dict of *name* as a deep copy (``KeyError`` when unknown)."""
    if name not in FSM_NAMES:
        raise KeyError(name)
    fsm: dict[str, Any] = copy.deepcopy(_document(name)["body"]["fsm"])
    return fsm


def strategy_facts(name: str) -> dict[str, Any]:
    """``{description, aliases, results, solution_key}`` of the strategy *name*,
    fresh on every call (``KeyError`` when not a strategy)."""
    if name not in STRATEGY_ORDER:
        raise KeyError(name)
    document = _document(name)
    facts: dict[str, Any] = copy.deepcopy(document["body"]["strategy"])
    facts["description"] = document["description"]
    return facts


def solution_keys() -> tuple[str, ...]:
    """Each strategy's ``solution_key``, in ``STRATEGY_ORDER``."""
    return tuple(
        _document(name)["body"]["strategy"]["solution_key"] for name in STRATEGY_ORDER
    )
