"""The reasoning FSMs as package data.

The nine strategies, the classifier and the orchestrator are JSON envelopes under
``reasoning/strategies/<name>.json`` (the ``fsm-llm/executable`` format of
``fsm_llm.core.definitions.executable``): ``body.fsm`` is the FSM the engine runs, and a
strategy also holds ``description`` and ``body.strategy`` (``aliases``, ``results``,
``solution_key``). Every file is canonical text (``json.dumps(indent=2,
ensure_ascii=True)``, one final newline, LF), read here as UTF-8 through
``importlib.resources`` and never imported as code. This module imports nothing else of the
package, so any module of it may import this one.

Interface contract:

- ``FSM_NAMES``: every FSM name.
- ``STRATEGY_ORDER``: the nine strategy names. The solution keys of the final answer are read
  in this order, and the glob order of the directory is alphabetical, so the order is written
  here and a test pins it.
- ``load_document(name)``: a deep copy of the envelope; ``KeyError`` for a name not in
  ``FSM_NAMES`` (a name is never joined into a path unchecked). ``load_fsm(name)`` is the deep
  copy of its ``body.fsm``. A file that is missing or unparsable raises its own error: it is a
  packaging bug, not an input.
- ``strategy_facts(name)``: ``{description, aliases, results, solution_key}`` of a strategy,
  fresh on every call (a caller may mutate it); ``KeyError`` for a name not in
  ``STRATEGY_ORDER``.
- ``solution_keys()``: the ``solution_key`` of every strategy, in ``STRATEGY_ORDER``.
- ``strategy_id(name)``: the executable id of a strategy (``reasoning.<name>``, the target id a
  ``call`` state names). The one spelling of the id.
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
    """The executable id of the strategy *name* (a ``ReasoningType`` value)."""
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


# DECISION plan-2026-11-28T175224-276ef57a/D-048: every state of the eight chat strategy files
# declares ``context_scope.read_keys``: the four problem keys plus the declared keys of the two
# states before it, never its own (they reach Pass 2 through ``<extracted_data>``, so a text is no
# longer shown twice), and ``hybrid`` has its own windows. Without it every prompt of a seven
# state run carried every earlier key and a 27b (2300 character answers) hit the 30000 character
# prompt cap (34605 characters at the last state; 6 of 8 chat strategies failed a scripted run
# at that size). Do NOT strip the scopes, do NOT add a key a state does not build on, do NOT
# raise ``PROMPT_MAX_CHARS`` or truncate, and do NOT dedupe ``<extracted_data>`` in the engine
# (it is the "new information" marker of every conversation). The rule moved here with the file:
# a JSON file cannot hold the comment. Pinned by ``test_strategy_scopes.py``.
#
# DECISION plan-2026-10-01T093600-944e2692/D-054: the orchestrator's validation verdict,
# retry counters, confidence and strategy choice are handler-owned (the
# ``handler_only_keys`` of ``strategies/orchestrator.json``, written from
# ``ORCHESTRATOR_HANDLER_ONLY_KEYS``). Do NOT take a key out of that list to let the
# model "help" (a bulk reply with validation_result: true would open the gate) and do
# NOT list them in a state's required_context_keys (never extracted, the validator
# warns). The rule moved here with the file from ``reasoning_modes/orchestrator.py``
# (D-009 of plan baa37f40): a JSON file cannot hold the comment.
#
# DECISION plan-2026-12-08T223831-e2f26d0e/D-015
# The calculator is a ``call`` state applying a private primitive, and ``record_calculation``
# writes the two handler-only keys from the handler-only ``call_result`` with ``set``. A call that
# did not run is a refused calculation. Do NOT write them through the call's ``returns`` (a
# handler-only return is refused, and an extractable key would take model arithmetic), do NOT let
# a failed call leave both keys unset (the model's own arithmetic would then be accepted), do NOT
# gate the edge on the expression (a model that leaves it out spends every sub-step), and do NOT
# bring the handlers back: a strategy runs wherever its primitive is served. See decisions.md D-015.
#
# DECISION plan-2026-12-08T223831-e2f26d0e/D-017
# The orchestrator is a graph with no handler. ``classified_problem_type`` is set only from the
# record of the ``select`` primitive and the verdict only from ``validation_record``, the record of
# ``validate``; ``execute_reasoning`` clears the rejected solution on EVERY entry; a failed
# ``classify``, ``select`` or ``validate`` ends in ``solve_failed``; a caller's call records are
# dropped (``SOLVE_DRIVER_KEYS``). Do NOT let a model key (``reasoning_strategy``) reach the
# choice, do NOT clear on entry to ``synthesize_solution`` (a retry would judge the old answer),
# do NOT route a failed ``validate`` to ``validate_refine`` (no verdict would loop or pass), and
# do NOT register a handler to patch a step. See decisions.md D-017.
#
# DECISION plan-2026-11-19T025425-51fde95b/D-052
# A refused calculation (``calculation_error_details``) is NO solution: ``final_answer`` of the
# orchestrator sets the fixed refusal over whatever the model wrote, and a numeric result over
# the model's copy of it (``0`` included; the model cut ``2 ** 100`` to 15 digits). The two keys
# are orchestrator handler-only keys, cleared on every attempt. Do NOT accept
# ``proposed_solution`` or ``final_solution`` text beside an error and do NOT make the keys
# claimable again.
#
# DECISION plan-2026-11-05T134105-5ed71cf2/D-016: ``identify_components`` of ``hybrid`` clears the
# body keys and ``needs_refinement`` on EVERY entry, so the ``critical_evaluation`` back edge
# re-runs the analysis (core extracts only unset keys; without the clear the loop is a no-op and
# the flag stays True). The back edge is bounded by ``visits.critical_evaluation`` (two loops). Do
# NOT ask the model to count (plan 944e2692 D-054: a message-free bulk fills unset keys only, so a
# model-written count never moves) and do NOT clear the keys built after the loop.
def load_fsm(name: str) -> dict[str, Any]:
    """The FSM definition dict of *name* as a deep copy (``KeyError`` when unknown)."""
    if name not in FSM_NAMES:
        raise KeyError(name)
    fsm: dict[str, Any] = copy.deepcopy(_document(name)["body"]["fsm"])
    return fsm


def strategy_facts(name: str) -> dict[str, Any]:
    """The four facts of the strategy *name*, fresh (``KeyError`` when not a strategy)."""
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
