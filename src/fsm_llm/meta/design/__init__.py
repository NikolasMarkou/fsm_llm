"""The design session of the meta-builder: edit a draft by talking.

A sibling of ``meta.builder`` and a consumer of ``MetaBuilderAgent``. The direction is
design imports builder, never the reverse: ``meta.cli`` and the monitor import this package and no
``meta.builder`` or ``meta.builders`` module does (import contracts of ``.importlinter``).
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
