"""
The design session of the meta-builder: edit a draft by talking (plan 030aea07).

A NEW sibling package of ``agents.meta_builder``, not a part of it (D-002 of plan
030aea07): ``DesignSession`` is a consumer of ``MetaBuilderAgent``, and the contract
``agents-meta-builder-imports-no-pattern`` keeps that package free of its consumers. The
direction is design imports builder, never the reverse; ``meta_cli`` and the monitor import
this package, no ``meta_builder`` or ``meta_builders`` module does (the contracts
``agents-meta-design-imports-no-pattern`` and the four forbidden lists of ``.importlinter``).

Modules so far:

- ``history`` - ``DraftVersion`` and ``DraftHistory``: a capped, undoable list of draft
  versions (pure Python, no model call)
- ``diff`` - ``diff_artifacts`` and ``ArtifactDiff``: what changed between two drafts of one
  kind, as data and as bounded plain text (pure Python, no model call)

- ``checks`` - ``check_draft`` and ``DraftCheck``: the one place a draft is judged, with the
  allow-list a library save uses (``check_fsm`` or ``check_executable`` at origin ``model``)
- ``suggest`` - ``suggestions_from`` and ``change_for``: numbered suggestions derived by code from
  the findings, and one change text for ``fix N`` or ``fix all`` (no model call)

- ``tryrun`` - ``RunReport``, ``RunPort`` and ``FsmTryPort``: run feedback of a draft, an FSM in
  process over typed messages (``simulation.play``), never raising
- ``run_port`` - ``SubprocessRunPort``: a workflow or an agent through ``fsm-llm-run --json`` in a
  killable child process against a temporary library

- ``decompile`` - ``decompile`` and ``Decompiled`` (with ``decompile_read``): a saved FSM, workflow or
  agent read back as the builder's compact spec, editable only when the spec compiles back to
  the document through the real assembly (pure Python, no model call)

Later steps add the session, the suggestions, the run ports and the chat loop here and extend
the static ``__all__``.
"""

from __future__ import annotations

from .checks import DraftCheck, DraftFinding, check_draft, save_policy
from .decompile import Decompiled, decompile
from .diff import ArtifactDiff, Change, FieldChange, diff_artifacts
from .history import (
    HISTORY_CAP,
    DraftHistory,
    DraftVersion,
    VersionEntry,
)
from .run_port import SubprocessRunPort
from .suggest import Suggestion, change_for, suggestions_from
from .tryrun import FsmTryPort, RunPort, RunReport, TurnRecord

__all__ = [
    "HISTORY_CAP",
    "ArtifactDiff",
    "Change",
    "Decompiled",
    "DraftCheck",
    "DraftFinding",
    "DraftHistory",
    "DraftVersion",
    "FieldChange",
    "FsmTryPort",
    "RunPort",
    "RunReport",
    "SubprocessRunPort",
    "Suggestion",
    "TurnRecord",
    "VersionEntry",
    "change_for",
    "check_draft",
    "decompile",
    "diff_artifacts",
    "save_policy",
    "suggestions_from",
]
