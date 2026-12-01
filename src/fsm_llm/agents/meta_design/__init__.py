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

Later steps add the session, the suggestions, the run ports and the chat loop here and extend
the static ``__all__``.
"""

from __future__ import annotations

from .diff import ArtifactDiff, Change, FieldChange, diff_artifacts
from .history import (
    HISTORY_CAP,
    DraftHistory,
    DraftVersion,
    VersionEntry,
)

__all__ = [
    "HISTORY_CAP",
    "ArtifactDiff",
    "Change",
    "DraftHistory",
    "DraftVersion",
    "FieldChange",
    "VersionEntry",
    "diff_artifacts",
]
