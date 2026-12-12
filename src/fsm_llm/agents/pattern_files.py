"""The shipped pattern files (``agents/patterns/<name>.json``), loaded once.

A pattern is an executable document of kind ``pattern`` (``fsm_llm.core.definitions.executable``,
``executable_pattern``): a static FSM template with typed options, named variants and a run block.
This module reads the shipped ones as package data (``importlib.resources``, UTF-8, never imported
as code) and hands out what an agent and a registry need.

Interface contract:

- ``PATTERN_ORDER``: the names of the shipped files, in the order the registry sources serve them.
  A PRESET (a file whose body ``extends`` another) sits in the same directory and tuple; a name with
  no agent class is served by the ``agent_presets`` source. The directory is read by name from this
  tuple, never listed, so a stray file is not served; a test holds the tuple equal to the files on
  disk.
- ``load_document(name)``: a deep copy of the parsed document (``KeyError`` for a name not in the
  tuple; a name is never joined into a path unchecked). The text of every file is canonical
  (``json.dumps(indent=2, ensure_ascii=True)``, LF, one final newline).
- ``load_envelope(name)``: the parsed, LOADED ``ExecutableEnvelope`` (``load_executable`` with the
  handler resolver, so the default instance and the every-variant instance are checked as FSMs; a
  preset is returned FLAT, its base read from the shipped files), cached for the process and shared:
  read it, never mutate it. A shipped file that does not load raises ``ExecutableError`` naming the
  file and its first problems: that is a packaging bug, not an input.

Lazy: ``import fsm_llm.agents`` does not import this module, so the packaged files cost nothing
until a pattern is built.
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
from fsm_llm.engine.executables.namespaces import namespace_resolver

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
)


# DECISION plan-2026-11-24T043150-a555dcfe/D-015
# The shape rules of the shipped pattern files are held by tests/test_fsm_llm_agents/
# test_pattern_shapes.py and a JSON file carries no anchor. Do NOT edit a file so that a rule stops
# holding (an unconditional lowest-priority fallback edge, conclude on evidence, strict === flags,
# `any` for artifact fields, no None context_keys, no state-level bulk call: the classification
# variant of `think` keeps its bulk fill, because tool_name is classification-owned there and relies
# on it when the classifier declines), do NOT drop the shape test when a file replaces a builder, and
# do NOT let an option select the `approval` variant: the agent selects it from its one HITL
# predicate (`Agent._hitl_active`). See decisions.md D-015.
# DECISION plan-2026-12-08T223831-e2f26d0e/D-009
# react.json and reflexion.json write the loop edges their record states share once: a one-item
# `$each` in `body.fsm` binds the literal list as `loop_edges` and produces the `states` key. Do NOT
# move the edges into the options of the pattern (a caller could then rewrite the graph) and do NOT
# read `body.fsm["states"]` of these files: the states exist only in an instance, and a variant op
# addresses `/$each/do/$value/<state>`. See decisions.md D-009.
@cache
def _document(name: str) -> dict[str, Any]:
    """The parsed document of *name*, shared: never hand it out, copy it."""
    path = resources.files("fsm_llm.agents").joinpath("patterns", f"{name}.json")
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def load_document(name: str) -> dict[str, Any]:
    """The document of the shipped pattern *name* as a deep copy (``KeyError`` when unknown)."""
    if name not in PATTERN_ORDER:
        raise KeyError(name)
    return copy.deepcopy(_document(name))


def _as_written(name: str) -> ExecutableEnvelope | None:
    """The shipped file *name* parsed as written (a preset stays a preset, so the chain walker counts
    its links): the ``bases`` of a preset's ``extends``. ``None`` for a name not shipped.
    """
    if name not in PATTERN_ORDER:
        return None
    found = parse_executable(_document(name))
    return found if adapter_label(found) == "pattern" else None


@cache
def load_envelope(name: str) -> ExecutableEnvelope:
    """The loaded envelope of the shipped pattern *name* (cached; ``KeyError`` when unknown)."""
    document = load_document(name)
    envelope, report = load_executable(
        document,
        resolver=namespace_resolver(),
        bases=_as_written,
    )
    if envelope is None or adapter_label(envelope) != "pattern" or not report.is_valid:
        raise ExecutableError(
            f"the shipped pattern file {name}.json does not load: "
            + "; ".join(report.errors[:5])
        )
    return envelope
