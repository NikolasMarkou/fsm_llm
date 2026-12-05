"""
The declarations the mixins of ``DesignSession`` share (mypy only; plan 030aea07, step 11).

What a mixin of ``DesignSession`` may rely on: the attributes its constructor sets and the methods
``session.py`` defines, declared for mypy only (a runtime no-op, like
``agents/meta_builder/surface.py``). ``canon`` is the one canonical-JSON form two documents are
compared by (the no-change rule), shared by the session and its mixins.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from fsm_llm.agents.meta_builder import MetaBuilderAgent
    from fsm_llm.core.verify.roles import RoleFacts
    from fsm_llm.engine.executables import ExecutableRegistry
    from fsm_llm.llm import LLMInterface

    from .checks import DraftCheck
    from .editlane import EditLane
    from .history import DraftHistory, DraftVersion
    from .ideas import Idea
    from .progress import Progress
    from .reply import DesignReply, ReplyKind
    from .save_port import SavePort
    from .tryrun import RunPort, RunReport

__all__ = ["NO_DRAFT", "canon", "count"]

NO_DRAFT = "There is no draft yet: finish the build first."


def canon(document: Any) -> str:
    """``document`` as canonical JSON text (sorted keys): equal text is an equal document."""
    return json.dumps(document, sort_keys=True, default=str)


def count(number: int, noun: str) -> str:
    """``1 error``, ``2 errors``: the noun with its plural for a count."""
    return f"{number} {noun}" + ("" if number == 1 else "s")


class _SessionSurface:
    """What every mixin of ``DesignSession`` may rely on, declared for mypy only."""

    if TYPE_CHECKING:
        _agent: MetaBuilderAgent
        _llm: LLMInterface | None
        _registry: ExecutableRegistry | None
        _roles: RoleFacts | None
        _only: tuple[str, ...]
        _adapter: Callable[[Any], Iterable[str]] | None
        _history: DraftHistory
        _library_dir: Path | None
        _env_file: str | Path | None
        _overwrite_names: frozenset[str]
        _loaded_name: str | None
        _last_saved: str | None
        _owned: set[tuple[str, str]]
        _run: tuple[DraftVersion, RunReport] | None
        _try_seconds: float | None
        _default_ports: dict[str, RunPort]
        executables_dir: str | Path | None
        run_ports: dict[str, RunPort]
        save_port: SavePort | None
        _ideas: tuple[DraftVersion, tuple[Idea, ...]] | None
        _refused: tuple[DraftVersion, tuple[str, ...]] | None
        progress: Progress
        _owned_digest: dict[tuple[str, str], str]
        _design_name: str | None
        _design_owned: set[str]
        _design_written: tuple[Any, ...] | None
        _design_notice: str

        def _reply(
            self,
            text: str,
            kind: ReplyKind,
            *,
            diff: dict[str, Any] | None = None,
            reason: str = "",
        ) -> DesignReply: ...

        def _edit(
            self, message: str, *, source: str = "refine", carry: str | None = None
        ) -> DesignReply: ...

        def _no_change(self) -> DesignReply: ...

        def _edit_lane(self) -> EditLane: ...

        def _model(self) -> LLMInterface: ...

        def _fsm_spec(
            self, version: DraftVersion
        ) -> tuple[dict[str, Any] | None, str]: ...

        def _seed_text(self, version: DraftVersion) -> tuple[str | None, str]: ...

        def _ask_draft(self, version: DraftVersion) -> str: ...

        def _port(self, kind: str) -> RunPort: ...

        def _unrunnable(self, current: DraftVersion) -> DesignReply | None: ...

        def _judge(self, kind: str, document: Any) -> DraftCheck: ...

        def _check_of(self, version: DraftVersion) -> DraftCheck: ...

        def _editable_of(self, version: DraftVersion) -> tuple[bool, str]: ...

        def _remember_check(self, version: DraftVersion, check: DraftCheck) -> None: ...

        def _carry_lines(self, lines: Iterable[str]) -> tuple[str, ...]: ...

        def _own_entry(self, folder: str, name: str, document: Any = None) -> None: ...

        def _keep(self, text: str) -> str: ...
