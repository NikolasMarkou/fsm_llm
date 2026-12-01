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

- ``ops`` and ``editlane`` - ``apply_ops``, ``ApplyResult``, ``EditLane``, ``EditResult`` and
  ``EditOutcome``: the op lane, the way an FSM is edited (D-017 of plan 030aea07): the model writes a
  closed list of operations against the decompiled spec, code applies them, the real assembly and
  ``check_fsm`` judge the result, at most two repair rounds (one model call per round)

- ``session``, ``reply`` and ``show`` - ``DesignSession`` (step 10): the design chat over one
  ``MetaBuilderAgent``: collect before the first build, one change per message after it (the op
  lane for an FSM, ``refine`` for a workflow or agent), versions with undo, redo and goto, and the
  commands ``show``, ``diff``, ``check`` and ``versions`` that make no model call;
  ``DesignReply``, ``DesignSnapshot`` (the ``design`` object of the monitor contract) and
  ``ReplyKind`` are its data; ``show_draft`` draws a draft as text

Later steps add the suggestions and fix, load, the run and save wiring and the chat loop here
and extend the static ``__all__``.
"""

from __future__ import annotations

from .checks import DraftCheck, DraftFinding, check_draft, save_policy
from .decompile import Decompiled, decompile
from .diff import ArtifactDiff, Change, FieldChange, diff_artifacts
from .editlane import EditLane, EditOutcome, EditResult
from .history import (
    HISTORY_CAP,
    DraftHistory,
    DraftVersion,
    VersionEntry,
)
from .ops import ApplyResult, apply_ops
from .reply import DesignReply, DesignSnapshot, ReplyKind
from .run_port import SubprocessRunPort
from .session import DesignSession
from .show import show_draft
from .suggest import Suggestion, change_for, suggestions_from
from .tryrun import FsmTryPort, RunPort, RunReport, TurnRecord

__all__ = [
    "HISTORY_CAP",
    "ApplyResult",
    "ArtifactDiff",
    "Change",
    "Decompiled",
    "DesignReply",
    "DesignSession",
    "DesignSnapshot",
    "DraftCheck",
    "DraftFinding",
    "DraftHistory",
    "DraftVersion",
    "EditLane",
    "EditOutcome",
    "EditResult",
    "FieldChange",
    "FsmTryPort",
    "ReplyKind",
    "RunPort",
    "RunReport",
    "SubprocessRunPort",
    "Suggestion",
    "TurnRecord",
    "VersionEntry",
    "apply_ops",
    "change_for",
    "check_draft",
    "decompile",
    "diff_artifacts",
    "save_policy",
    "show_draft",
    "suggestions_from",
]
