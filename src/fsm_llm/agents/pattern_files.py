"""The shipped pattern files (``agents/patterns/<name>.json``), loaded once.

``PATTERN_ORDER`` is the one id list of the built-in patterns, presets included. The
directory is read by name from this tuple, never listed, so a stray file is not
served. The files are package data, never imported as code.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from importlib import resources
from typing import Any

from fsm_llm.core.definitions.executable import (
    ExecutableEnvelope,
    ExecutableError,
    adapter_label,
    parse_executable,
)
from fsm_llm.core.verify.executable import load_executable

__all__ = ["PATTERN_ORDER", "load_document", "load_envelope"]

PATTERN_ORDER: tuple[str, ...] = (
    "react",
    "reflexion",
    "prompt_chain",
    "native_fc",
    "orchestrator",
    "adapt",
    "self_consistency",
    "parallel_react",
    "rewoo",
    "plan_execute",
    "maker_checker",
    "debate",
    "evaluator_optimizer",
    "verified_react",
    "auto_memory",
    "code-review",
    "summarize",
    "data-extraction",
    "swarm",
)


# The shape rules of the shipped pattern files are held by tests/test_fsm_llm_agents/test_pattern_shapes.py: never edit a file so a rule stops holding, and no option selects the `approval` variant.
# react.json writes its loop edges once through a one-item `$each`, and reflexion.json is a preset that takes its `reflexion` variant: never move the edges into the pattern options, read `body.fsm["states"]` of the file or copy the react states into a second file.
@cache
def _document(name: str) -> dict[str, Any]:
    """The parsed document of *name*, shared: never hand it out, copy it."""
    path = resources.files("fsm_llm.agents").joinpath("patterns", f"{name}.json")
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def load_document(name: str) -> dict[str, Any]:
    """A deep copy of the shipped pattern document *name*; ``KeyError`` if unknown."""
    if name not in PATTERN_ORDER:
        raise KeyError(name)
    return copy.deepcopy(_document(name))


def _as_written(name: str) -> ExecutableEnvelope | None:
    """The shipped file *name* parsed as written, ``None`` for a name not shipped."""
    if name not in PATTERN_ORDER:
        return None
    found = parse_executable(_document(name))
    return found if adapter_label(found) == "pattern" else None


@cache
def load_envelope(name: str) -> ExecutableEnvelope:
    """The loaded envelope of the shipped pattern *name*; ``KeyError`` if unknown.

    A preset is returned flat. Cached and shared: read it, never mutate it.
    """
    document = load_document(name)
    envelope, report = load_executable(document, bases=_as_written)
    if envelope is None or adapter_label(envelope) != "pattern" or not report.is_valid:
        raise ExecutableError(
            f"the shipped pattern file {name}.json does not load: "
            + "; ".join(report.errors[:5])
        )
    return envelope
