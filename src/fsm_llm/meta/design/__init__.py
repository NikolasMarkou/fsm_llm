"""The design session of the meta-builder: edit a draft by talking.

A sibling of ``meta.builder`` and a consumer of ``MetaBuilderAgent``. The direction is
design imports builder, never the reverse: ``meta.cli`` and the monitor import this package and no
``meta.builder`` or ``meta.builders`` module does (import contracts of ``.importlinter``).

The session:

- ``session``, ``reply``, ``show``: ``DesignSession``, the design chat over one
  ``MetaBuilderAgent`` (collect before the first build, then one change per message: the op lane
  for an FSM, a workflow or an agent; versions with undo, redo and goto; commands that
  make no model call); its data ``DesignReply``, ``DesignSnapshot`` (the ``design`` object of the
  monitor) and ``ReplyKind``; ``show_draft`` draws a draft as text. ``DesignSession(agent=)``,
  ``get_internal_state``, ``find_saved`` and ``open_saved`` are what the monitor needs to hold one
  session per builder id and to open a saved artifact.
- ``session_*``: the rest of ``DesignSession`` as mixins over ``session_surface``.
- ``chat``: ``run_chat``, the slash-command loop of ``fsm-llm-meta --chat``, ``--edit`` and
  ``--resume``, with injected input and output.
- ``progress``: ``Progress``, the stage of the call in flight (a closed vocabulary and two whole
  numbers, never model text), read by the monitor route and the chat.

Drafts and changes:

- ``history``: ``DraftVersion`` and ``DraftHistory``, a capped, undoable list of draft versions
- ``diff``: ``diff_artifacts``, what changed between two drafts of one kind
- ``checks``: ``check_draft``, the one place a draft is judged, with the allow-list a library save
  uses (``check_fsm`` or ``check_executable`` at origin ``model``)
- ``suggest``: numbered suggestions derived by code from the findings, and the change text of
  ``fix N`` and ``fix all``
- ``decompile``, ``decompile_read``: a saved FSM, workflow or agent read back as the builder's
  compact spec, editable only when the spec compiles back to the document
- ``ops``, ``ops_fsm``, ``ops_roles``, ``ops_documents``, ``editlane``: how a draft is edited. The
  model writes a closed list of operations against the spec (one ``OpDialect`` per kind of list),
  code applies them, and the real assembly and checker judge the result

Running and keeping:

- ``tryrun``: ``RunReport``, ``RunPort`` and ``FsmTryPort`` (an FSM played in process)
- ``run_port``: ``SubprocessRunPort`` (a workflow or agent in a killable child process)
- ``save_port``: ``SavePort`` and ``LibrarySavePort``; of the library, only this seam writes
  artifacts
- ``store`` and ``session_durable``: a session kept in ``<library>/design/NAME.json``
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
