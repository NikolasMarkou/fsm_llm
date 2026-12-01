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

- ``session_fix``, ``session_run``, ``session_library``, ``session_save`` and ``save_port`` (step 11):
  the rest of ``DesignSession`` as mixins over ``session_surface``: ``suggestions``, ``fix`` and
  ``fix_run`` (one edit whose change text code composes, with the check result re-stated after it),
  ``try_run`` through the ``RunPort`` seam, ``load`` of a saved FSM, workflow or agent (read-only when
  the builder cannot write it again), ``library_entries``, ``adopt_document`` (a hand edit becomes a
  version) and ``save`` through the ``SavePort`` seam with the overwrite rule (``LibrarySavePort`` is
  the default); no module here but ``save_port`` writes a file

- ``chat`` (step 12): ``run_chat``, the slash-command loop over a ``DesignSession`` with injected input
  and output (``fsm-llm-meta --chat`` and ``--edit NAME``)

- ``auto`` and ``session_auto`` (step 20): ``DesignSession.try_auto``, ``/try auto``: model-simulated users for an
  FSM try. One call to ``fsm_llm.simulation.write_scenarios`` (a second only when the first gave no usable
  script) writes up to five short user scripts, each is played through the run port a typed ``/try`` uses, and
  ``AutoReport`` (a ``RunReport`` with ``scripts`` and a summary computed by code) is kept with its version;
  no model judges a script (D-027)

- ``ideas`` and ``session_ideas`` (step 18): ``DesignSession.suggest_more`` and ``apply_idea``: one model
  call for ideas beyond the checker's list, labelled the model's opinion with the measured rate, filtered by
  code, and an idea becomes a change only when the user chooses it (D-024, D-025)

- ``ask`` and ``session_ask`` (step 19): ``DesignSession.ask``: one model call that answers a question about the
  draft, labelled the model's reading, never a change and never a version (D-026)

- ``progress`` (step 21): ``Progress``, the stage of the call in flight (a closed vocabulary and a detail of two
  whole numbers, never model text), read by the monitor route and the CLI chat (D-030)

- monitor seam (step 14): ``DesignSession(agent=)``, ``get_internal_state()``, ``find_saved`` and
  ``open_saved``: what ``fsm_llm.monitor`` needs to hold a session per builder id and to open a saved
  artifact with an HTTP status for each refusal

- durable sessions (step 22): ``DesignSession.save_session`` and ``resume`` keep and reopen a session in
  ``<library>/design/NAME.json`` (``store`` is the format: ``find_design``, ``list_saved_sessions``,
  ``SavedDesign``; the monitor lists the files and resumes through them)

"""

from __future__ import annotations

from .chat import run_chat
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
from .save_port import LibrarySavePort, SavePort, SaveResult, library_folder
from .session import DesignSession
from .session_fix import run_change
from .session_library import (
    MAX_ADOPT_CHARS,
    MAX_LIBRARY_ENTRIES,
    SavedDocument,
    find_saved,
)
from .session_run import TRY_SECONDS
from .show import show_draft
from .store import SavedDesign, find_design, list_saved_sessions
from .suggest import Suggestion, change_for, suggestions_from
from .tryrun import FsmTryPort, RunPort, RunReport, TurnRecord

__all__ = [
    "HISTORY_CAP",
    "MAX_ADOPT_CHARS",
    "MAX_LIBRARY_ENTRIES",
    "TRY_SECONDS",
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
    "LibrarySavePort",
    "ReplyKind",
    "RunPort",
    "RunReport",
    "SavePort",
    "SaveResult",
    "SavedDesign",
    "SavedDocument",
    "SubprocessRunPort",
    "Suggestion",
    "TurnRecord",
    "VersionEntry",
    "apply_ops",
    "change_for",
    "check_draft",
    "decompile",
    "diff_artifacts",
    "find_design",
    "find_saved",
    "library_folder",
    "list_saved_sessions",
    "run_change",
    "run_chat",
    "save_policy",
    "show_draft",
    "suggestions_from",
]
