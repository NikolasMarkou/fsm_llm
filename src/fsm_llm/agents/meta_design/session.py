"""
``DesignSession``: talk to the builder after the first build (plan 030aea07, steps 10 and 11).

The meta-builder agent is a chat up to the first accepted build; after that only ``refine``
continued, and nothing kept the drafts. A ``DesignSession`` wraps one ``MetaBuilderAgent`` and
adds what the agent deliberately does not own: a capped list of versions with undo and redo, a
way to show, compare and check a draft, and ONE rule for what a free-text message is after a
build: a change request (D-004 of plan 030aea07). Everything that is not a change is a method
(``show``, ``diff``, ``check``, ``undo``, ``redo``, ``goto``, ``versions``) and makes NO model
call.

Interface contract
------------------
``DesignSession(llm_interface=None, *, config=None, registry=None, allow_executables=(),
executables_dir=None, adapter=None, banner="", run_ports=None, save_port=None, library_dir=None,
env_file=None, overwrite_names=(), try_seconds=None, history_cap=20, clock=time.time, agent=None)``
  The construction inputs are those the CLI gives ``MetaBuilderAgent`` (``config``,
  ``registry``, ``allow_executables``, an injected ``llm_interface``; with none the agent and the
  edit lane build ``LiteLLMInterface`` for the configured model, and no model means
  ``ModelNotConfiguredError`` at the first model call, as for the agent). ``adapter`` is the
  registry's structure check of a document (``None`` is what a save passes). ``library_dir`` is the
  library ``load``, ``library_entries`` and the default save port use; ``executables_dir`` and
  ``env_file`` go to the default child-process run port; ``run_ports`` (``{kind: RunPort}``) and
  ``save_port`` inject the seams; ``overwrite_names`` are the names a save may replace though this
  session did not create them (the ``--overwrite`` of the command line); ``try_seconds`` overrides the
  bound of a try. ``banner`` is the measured-limit sentence of the design object. ``agent`` is an
  already built ``MetaBuilderAgent`` the session wraps (the monitor builds its own from its request
  config and its attached registry); with it ``config``, ``allow_executables`` and ``llm_interface``
  are not used to build one.
``start(first_message="", *, artifact_type=None) -> DesignReply`` and ``send(message) -> DesignReply``
  Before the first accepted build a message goes to the agent unchanged (collect, the 'build it'
  trigger, a type switch, the repair loop): the reply kind is ``collect`` until the build is
  accepted (valid, or valid with warnings), which becomes version 1 (kind ``build``). After it,
  every message is ONE change (``edit``): an FSM through ``EditLane`` (the op lane, D-017) on the
  spec of the current version (the spec the build kept, else the decompiled document), a
  workflow or agent through ``MetaBuilderAgent.refine`` on an agent re-seeded with the current
  version (``adopt``) so undo, redo and goto cannot leave it on another draft. An accepted change
  adds a version; a result equal to the current draft (canonical JSON) adds none (``no_change``);
  a refused, invalid or failed change, a draft the builder cannot edit and an outage leave
  everything as it was (``not_applied``), with the first problems in plain words. An empty
  message after a build is refused with no model call. ``MetaBuilderError`` of the agent
  (unstarted, turn budget spent) propagates; nothing else raises for what a model writes.
``show()``, ``diff(a=None, b=None)``, ``check()``, ``undo()``, ``redo()``, ``goto(number)``,
``versions()``
  ``DesignReply`` each, kind ``command`` (``refused`` when they cannot: no draft, nothing to
  undo, no such version). ``diff`` with no numbers compares the version before the current one in
  the list with the current one. None makes a model call (the tests count the calls).
``suggest_more()``, ``apply_idea(number)``
  step 18 (``session_ideas``): ONE model call for ideas beyond the checker's list, labelled the
  model's opinion and filtered by code, and the idea the user chose as ONE change (source ``idea``,
  carried as code's own line, D-024); ``snapshot().ideas`` holds them for the version they are for.
``ask(question)``
  step 19 (``session_ask``): ONE model call that answers a question about the current draft as the
  model's reading (labelled, never the checker's verdict, never a change, D-026); it adds no version.
``try_auto(count=3)``
  step 20 (``session_auto``): ONE scenario-writer call for up to ``count`` user scripts, each played on
  an FSM draft through the typed try's port, one ``AutoReport`` kept with its version (D-027).
``save_session(name=None, *, overwrite=False)``, ``resume(name)``, ``session_name``
  step 22 (``session_durable``): keep the session in ``<library>/design/NAME.json`` after the user asks,
  written again inside the reply of every change, and reopen it later (D-034 to D-036).
``progress``
  step 21 (``progress``): the ``Progress`` holder of the stage of the call in flight (collect, build,
  repair round k of n, edit, judge, run, write, ask, ideas). The session sets it around each model
  call and hands the agent and the op lane the hooks that move it; a reader (the monitor route,
  the CLI chat) calls ``progress.current()`` or ``progress.listen`` and never the session.
``suggestions()``, ``fix(numbers=None, all=False)``, ``fix_run()``, ``try_run(messages=(), inputs=None)``,
``load(name, kind=None)``, ``library_entries()``, ``adopt_document(document)``, ``save(name=None, *, allow_invalid=False)``
  step 11, as mixins (``session_fix``, ``session_run``, ``session_library``, ``session_save``); the
  contract of each is in its module. A change that code composes from a finding or a test run is one
  edit through the same path as free text (source ``fix``) and is carried as a requirement only as
  code's own line (D-018).
``snapshot() -> DesignSnapshot``
  the ``design`` object of the monitor contract, with no diff. ``is_complete()`` is true once a
  version exists; ``current`` and ``history`` read the version records (immutable).
``get_internal_state() -> dict``
  the wrapped agent's own ``get_internal_state()`` (phase, turns, build progress of the LAST agent
  build; an edit through the op lane does not move it): what the monitor's side panel reads.

Requirements carried (D-011): the request lines kept for a later change are the FIRST request
(cut at ``FIRST_REQUEST_CHARS``) and the last ``KEPT_CHANGES`` changes (each cut at
``CHANGE_CARRY_CHARS``), so the text a prompt carries for them is at most
``MAX_REQUIREMENT_CHARS`` however long the chat; a change itself is shown in full (one line,
``[ ] < >`` defanged, ``MetaDefaults.REFINE_CHANGE_CHARS``). A prompt is then at most the draft
(cut at ``REFINE_ARTIFACT_CHARS``), that change, those lines and the fixed instructions.

Not re-entrant: one call at a time (the monitor serialises with its busy slot). Text that came
from a document, a model reply or a check reaches a reply only through ``plain``/``safe_text``.
The session writes no file but through ``save`` and its ``SavePort``; no model has a path.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.core.fsm_library import LibraryError, safe_name
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm import LiteLLMInterface, LLMInterface, resolve_model
from fsm_llm.text import safe_text

from .checks import DraftCheck, check_draft, plain
from .decompile import decompile, spec_text
from .diff import NO_CHANGE_TEXT, diff_artifacts
from .editlane import EditLane, EditOutcome
from .history import HISTORY_CAP, DraftHistory, DraftVersion
from .ideas import IDEAS_NOTE
from .ops import apply_ops
from .progress import Progress
from .reply import DesignReply, DesignSnapshot, ReplyKind
from .save_port import SavePort
from .session_ask import AskMixin
from .session_auto import AutoMixin
from .session_durable import DurableMixin
from .session_ideas import IdeasMixin
from .session_library import LibraryMixin
from .session_run import TryMixin
from .session_save import SaveMixin
from .session_surface import NO_DRAFT as _NO_DRAFT
from .session_surface import canon as _canon
from .show import show_draft
from .suggest import suggestions_from
from .tryrun import RunPort

__all__ = [
    "CHANGE_CARRY_CHARS",
    "FIRST_REQUEST_CHARS",
    "KEPT_CHANGES",
    "MAX_REQUIREMENT_CHARS",
    "DesignSession",
]

FIRST_REQUEST_CHARS = 600
CHANGE_CARRY_CHARS = 190
KEPT_CHANGES = 7
_JOIN = " ; "
# what the carried lines add to a prompt, at most: the lane joins them into one requirement of
# at most REFINE_CHANGE_CHARS (a test holds the sum below that cap)
MAX_REQUIREMENT_CHARS = (
    FIRST_REQUEST_CHARS + KEPT_CHANGES * CHANGE_CARRY_CHARS + KEPT_CHANGES * len(_JOIN)
)
_PROBLEMS = 3
_PROBLEM_CHARS = 300
# the paragraph ``meta_prompts`` ends a finished build with, and what a design session says instead
_AGENT_CLOSING = "This build is finished."
_CHAT_CLOSING = (
    "This is version 1. Say what to change, or use /show, /check, /try and /save."
)
_UNREADABLE = "the draft cannot be read as the builder's own spec"


def _safe_names(names: Iterable[str]) -> list[str]:
    """The library names among ``names`` (a name the library would refuse is dropped)."""
    kept: list[str] = []
    for name in names:
        try:
            kept.append(safe_name(name))
        except LibraryError:
            continue
    return kept


def _build_text(text: str) -> str:
    """The agent's build reply for a chat that goes on: its closing paragraph (a finished build is
    changed "as a refine in the monitor, or a new build") is not true here, so it is replaced."""
    cut = text.find(_AGENT_CLOSING)
    body = text if cut < 0 else text[:cut]
    return f"{body.rstrip()}\n\n{_CHAT_CLOSING}"


def _carry(lines: Iterable[str]) -> tuple[str, ...]:
    """The request lines a later change carries: the first, then the last ``KEPT_CHANGES``."""
    items = [str(x) for x in lines if str(x).strip()]
    if not items:
        return ()
    first, rest = items[0], items[1:][-KEPT_CHANGES:]
    return (
        first[:FIRST_REQUEST_CHARS],
        *(line[:CHANGE_CARRY_CHARS] for line in rest),
    )


class DesignSession(
    DurableMixin, AutoMixin, AskMixin, IdeasMixin, TryMixin, LibraryMixin, SaveMixin
):
    """A design chat over one ``MetaBuilderAgent``; see the module contract."""

    def __init__(
        self,
        llm_interface: LLMInterface | None = None,
        *,
        config: AgentConfig | None = None,
        registry: ExecutableRegistry | None = None,
        allow_executables: Iterable[str] = (),
        executables_dir: str | Path | None = None,
        adapter: Callable[[Any], Iterable[str]] | None = None,
        banner: str = "",
        run_ports: Mapping[str, RunPort] | None = None,
        save_port: SavePort | None = None,
        library_dir: str | Path | None = None,
        env_file: str | Path | None = None,
        overwrite_names: Iterable[str] = (),
        try_seconds: float | None = None,
        history_cap: int = HISTORY_CAP,
        clock: Callable[[], float] = time.time,
        agent: MetaBuilderAgent | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if llm_interface is not None:
            kwargs["llm_interface"] = llm_interface
        self._only = tuple(dict.fromkeys(allow_executables))
        self._agent = (
            agent
            if agent is not None
            else MetaBuilderAgent(
                config, registry=registry, allow_executables=self._only, **kwargs
            )
        )
        self.progress = Progress()
        self._agent.stage_hook = self.progress.agent_round
        self._llm = llm_interface
        self._registry = registry
        self._adapter = adapter
        self._banner = plain(banner, 300)
        self.executables_dir = executables_dir
        self.run_ports = dict(run_ports or {})
        self.save_port = save_port
        self._library_dir = Path(library_dir) if library_dir is not None else None
        self._env_file = env_file
        self._overwrite_names = frozenset(_safe_names(overwrite_names))
        self._try_seconds = try_seconds
        self._loaded_name = None
        self._last_saved = None
        # the (folder, name) files this session loaded or created: the only ones a save replaces
        self._owned = set()
        # the digest each owned library file had when this session loaded or saved it
        self._owned_digest = {}
        # the name the session is kept under (``save_session``), the names it created or resumed,
        # the state last written and the last failure line shown
        self._design_name = None
        self._design_owned = set()
        self._design_written = None
        self._design_notice = ""
        # the last try and the version OBJECT it ran (a report of another version is not shown)
        self._run = None
        # the ideas of the last /suggest more and the version OBJECT they were made for
        self._ideas = None
        self._default_ports = {}
        self._history = DraftHistory(history_cap, clock)
        self._lane: EditLane | None = None
        self._model_built: LLMInterface | None = None
        # per version OBJECT (a number is reused after undo and a new edit): the verdict and
        # whether the builder can edit it; the object is held so its id cannot be reused
        self._checks: dict[int, tuple[DraftVersion, DraftCheck]] = {}
        self._editable: dict[int, tuple[DraftVersion, tuple[bool, str]]] = {}

    # ------------------------------------------------------------------ talking

    def start(
        self, first_message: str = "", *, artifact_type: str | None = None
    ) -> DesignReply:
        """Open the session; with a message it is the first turn (never a build).

        ``artifact_type`` (``fsm``, ``workflow`` or ``agent``) fixes the type of the first build, as
        ``--type`` does for ``run``; ``MetaBuilderError`` for another value.
        """
        with self.progress.call("collect"):
            text = self._agent.start(first_message, artifact_type=artifact_type)
        return self._reply(text, ReplyKind.COLLECT)

    def send(self, message: str) -> DesignReply:
        """One user turn: collect before the first build, one change after it."""
        if self._history.current is None:
            return self._collect(message)
        return self._edit(message)

    def is_complete(self) -> bool:
        """True once a build was accepted (a version exists)."""
        return self._history.current is not None

    def get_internal_state(self) -> dict[str, Any]:
        """The wrapped agent's own state report; see the module contract."""
        state: dict[str, Any] = self._agent.get_internal_state()
        return state

    @property
    def current(self) -> DraftVersion | None:
        """The current version (immutable; its ``artifact`` is a copy), ``None`` before a build."""
        return self._history.current

    @property
    def history(self) -> tuple[DraftVersion, ...]:
        """Every kept version, oldest first (the redo branch included)."""
        return self._history.versions

    def _collect(self, message: str) -> DesignReply:
        with self.progress.call("collect"):
            text = self._agent.send(message)
        draft = self._agent.get_draft() if self._agent.is_complete() else None
        if draft is None:
            return self._reply(text, ReplyKind.COLLECT)
        lines = _carry(draft.requirements)
        self._history.append(
            kind=draft.artifact_type.value,
            artifact=draft.artifact,
            spec=draft.spec or None,
            requirements=lines,
            change=lines[0] if lines else "",
            source="build",
            warnings=[plain(w) for w in draft.warnings],
            is_valid=draft.is_valid,
        )
        return self._reply(_build_text(text), ReplyKind.BUILD)

    # ------------------------------------------------------------------ one change

    def _edit(
        self, message: str, *, source: str = "refine", carry: str | None = None
    ) -> DesignReply:
        # DECISION plan-2026-11-30T235344-030aea07/D-004
        # After a build every free-text message is ONE change request, never guessed to be a
        # question or a command (a regex router already had negation bugs, D-044 of plan
        # 944e2692, and a per-turn classifier costs a model call): what is not a change is a
        # method of this class. Do NOT add intent routing here, and do NOT let a message that
        # looks like a question skip the edit; a wrong guess costs only a visible "No change".
        current = self._history.current
        assert current is not None
        change = safe_text(message, MetaDefaults.REFINE_CHANGE_CHARS)
        if not change.strip():
            return self._reply("Say what to change.", ReplyKind.NOT_APPLIED)
        with self.progress.call("edit"):
            if current.kind == "fsm":
                return self._edit_fsm(current, change, source, carry)
            return self._edit_refine(current, change, source, carry)

    def _edit_fsm(
        self, current: DraftVersion, change: str, source: str, carry: str | None
    ) -> DesignReply:
        spec, why = self._fsm_spec(current)
        if spec is None:
            return self._not_applied([why])
        config = self._agent.meta_config
        result = self._edit_lane().edit(
            spec,
            change,
            requirement=_JOIN.join(current.requirements),
            max_rounds=config.max_repair_rounds,
            max_seconds=config.max_repair_seconds,
        )
        if result.outcome is EditOutcome.UNCHANGED:
            return self._no_change()
        if result.outcome is EditOutcome.OUTAGE:
            return self._not_applied(list(result.errors), model_down=True)
        if result.outcome is not EditOutcome.APPLIED:
            return self._not_applied(list(result.errors))
        assert result.artifact is not None and result.spec is not None
        if _canon(result.artifact) == _canon(current.artifact):
            return self._no_change()
        return self._accept(
            current,
            change,
            result.artifact,
            spec_text(result.spec),
            result.warnings,
            True,
            result.note,
            source,
            carry,
        )

    def _edit_refine(
        self, current: DraftVersion, change: str, source: str, carry: str | None
    ) -> DesignReply:
        seed, why = self._seed_text(current)
        if seed is None:
            return self._not_applied([why])
        agent = self._agent
        try:
            agent.adopt(
                current.artifact,
                artifact_type=current.kind,
                spec=seed,
                requirements=current.requirements,
                warnings=current.warnings,
                is_valid=current.is_valid,
            )
            stored = agent.get_draft()
            assert stored is not None
            text = agent.refine(change)
        except MetaBuilderError as e:
            return self._not_applied([str(e)])
        draft = agent.get_draft()
        assert draft is not None
        if len(draft.requirements) != len(stored.requirements) + 1:
            # refine keeps the session and adds the change to the requirements only when it
            # applied: the lines after its first one are the problems it found
            return self._not_applied(text.splitlines()[1:])
        if _canon(draft.artifact) == _canon(current.artifact):
            return self._no_change()
        return self._accept(
            current,
            change,
            draft.artifact,
            draft.spec or None,
            draft.warnings,
            draft.is_valid,
            "",
            source,
            carry,
        )

    def _accept(
        self,
        current: DraftVersion,
        change: str,
        artifact: dict[str, Any],
        spec: str | None,
        warnings: Iterable[str],
        is_valid: bool,
        note: str,
        source: str,
        carry: str | None,
    ) -> DesignReply:
        # DECISION plan-2026-11-30T235344-030aea07/D-018
        # A change that code composed from a finding or from a test run (``fix``, ``fix_run``)
        # is NEVER carried as a requirement: it quotes text of a document or of a model reply, and
        # ``<requirement>`` sits outside the data fences of every later prompt. ``carry`` is code's
        # own line for it. Do NOT carry ``change`` for a fix "like any other change", and do NOT
        # drop the version's own ``change`` (the user reads it in /versions, defanged).
        version = self._history.append(
            kind=current.kind,
            artifact=artifact,
            spec=spec,
            requirements=_carry([*current.requirements, carry or change]),
            change=change,
            source=source,
            warnings=[plain(w) for w in warnings],
            is_valid=is_valid,
        )
        said = f" {plain(note)}" if plain(note) else ""
        text = f"Version {version.number} is the draft now.{said}"
        if version.warnings:
            text += f"\n{len(version.warnings)} warning(s); /check lists them."
        return self._reply(text, ReplyKind.EDIT)

    def _no_change(self) -> DesignReply:
        return self._reply(
            "No change: that gives the draft it already is.", ReplyKind.NO_CHANGE
        )

    def _not_applied(
        self, problems: list[str], *, model_down: bool = False
    ) -> DesignReply:
        lines = [
            f"- {plain(p.strip().removeprefix('- '), _PROBLEM_CHARS)}"
            for p in problems
            if p.strip()
        ][:_PROBLEMS]
        head = (
            "The model could not be reached; the draft is unchanged."
            if model_down
            else "The change was not applied; the draft is unchanged."
        )
        return self._reply("\n".join([head, *lines]), ReplyKind.NOT_APPLIED)

    def _carry_lines(self, lines: Iterable[str]) -> tuple[str, ...]:
        """The request lines a restored version carries (see ``_carry``)."""
        return _carry(lines)

    def _model(self) -> LLMInterface:
        """The interface of the model calls this session makes itself (the op lane, the ideas): the
        injected one, else one built once for the configured model (``ModelNotConfiguredError``
        when there is none)."""
        if self._llm is not None:
            return self._llm
        if self._model_built is None:
            config = self._agent.meta_config
            self._model_built = LiteLLMInterface(
                model=resolve_model(config.model), timeout=config.timeout_seconds
            )
        return self._model_built

    def _edit_lane(self) -> EditLane:
        if self._lane is None:
            config = self._agent.meta_config
            self._lane = EditLane(
                self._model(),
                temperature=config.temperature,
                max_tokens=config.max_tokens,
                on_stage=self.progress.lane,
            )
        return self._lane

    def _fsm_spec(self, version: DraftVersion) -> tuple[dict[str, Any] | None, str]:
        """The compact spec an FSM edit starts from: the one the build kept when the op lane
        reads it, else the document decompiled; ``(None, reason)`` when neither is editable."""
        if version.spec:
            try:
                kept = json.loads(version.spec)
                if isinstance(kept, dict):
                    apply_ops(kept, [])
                    return kept, ""
            except (ValueError, TypeError):
                pass
        read = decompile("fsm", version.artifact)
        if read.editable:
            return read.spec, ""
        return None, plain(read.editable_reason or _UNREADABLE, _PROBLEM_CHARS)

    def _seed_text(self, version: DraftVersion) -> tuple[str | None, str]:
        """The spec text a refine of a workflow or agent starts from (``adopt(spec=)``)."""
        if version.spec:
            return version.spec, ""
        read = decompile(version.kind, version.artifact, registry=self._registry)
        if read.editable:
            return read.spec_text, ""
        return None, plain(read.editable_reason or _UNREADABLE, _PROBLEM_CHARS)

    # ------------------------------------------------------------------ commands (no model)

    def show(self) -> DesignReply:
        """The current draft drawn as text."""
        current = self._history.current
        if current is None:
            return self._reply(_NO_DRAFT, ReplyKind.REFUSED)
        return self._reply(
            show_draft(current.kind, current.artifact), ReplyKind.COMMAND
        )

    def check(self) -> DesignReply:
        """The checker's verdict on the current draft."""
        current = self._history.current
        if current is None:
            return self._reply(_NO_DRAFT, ReplyKind.REFUSED)
        return self._reply(self._check_of(current).render(), ReplyKind.COMMAND)

    def diff(self, a: int | None = None, b: int | None = None) -> DesignReply:
        """What changed from version ``a`` to ``b`` (default: the version before the current
        one, then the current one; with only ``b`` the version before ``b``)."""
        current = self._history.current
        if current is None:
            return self._reply(_NO_DRAFT, ReplyKind.REFUSED)
        pair = self._pair(current, a, b)
        if isinstance(pair, str):
            return self._reply(pair, ReplyKind.REFUSED)
        old, new = pair
        found = diff_artifacts(new.kind, old.artifact, new.artifact)
        text = found.render()
        shown = {"from": old.number, "to": new.number, "text": text, **found.as_dict()}
        sep = " " if text == NO_CHANGE_TEXT else "\n"
        head = f"Version {old.number} to version {new.number}:{sep}{text}"
        return self._reply(head, ReplyKind.COMMAND, diff=shown)

    def _pair(
        self, current: DraftVersion, a: object, b: object
    ) -> tuple[DraftVersion, DraftVersion] | str:
        """The two versions of a diff, or the plain refusal."""
        newer = current if b is None else self._version(b)
        if newer is None:
            return self._missing(b)
        if a is not None:
            older = self._version(a)
            return (older, newer) if older is not None else self._missing(a)
        kept = self._history.versions
        index = kept.index(newer)
        if index == 0:
            return "There is no earlier version to compare with."
        return kept[index - 1], newer

    def _version(self, number: object) -> DraftVersion | None:
        """The kept version numbered ``number``; a bool or a non-int is none."""
        if isinstance(number, bool) or not isinstance(number, int):
            return None
        return self._history.get(number)

    def _missing(self, number: object) -> str:
        have = self._history.versions
        return (
            f"There is no version {plain(str(number), 20)}; "
            f"the versions are {have[0].number} to {have[-1].number}."
        )

    def undo(self) -> DesignReply:
        """Move to the previous version."""
        if self._history.current is None:
            return self._reply(_NO_DRAFT, ReplyKind.REFUSED)
        moved = self._history.undo()
        if moved is None:
            return self._reply(
                "Nothing to undo: this is the oldest version.", ReplyKind.REFUSED
            )
        return self._reply(f"Back to version {moved.number}.", ReplyKind.COMMAND)

    def redo(self) -> DesignReply:
        """Move to the next version."""
        if self._history.current is None:
            return self._reply(_NO_DRAFT, ReplyKind.REFUSED)
        moved = self._history.redo()
        if moved is None:
            return self._reply(
                "Nothing to redo: this is the newest version.", ReplyKind.REFUSED
            )
        return self._reply(f"Forward to version {moved.number}.", ReplyKind.COMMAND)

    def goto(self, number: int) -> DesignReply:
        """Move to version ``number``; the versions are never rewritten."""
        if self._history.current is None:
            return self._reply(_NO_DRAFT, ReplyKind.REFUSED)
        moved = self._history.goto(number)
        if moved is None:
            return self._reply(self._missing(number), ReplyKind.REFUSED)
        return self._reply(f"Now at version {moved.number}.", ReplyKind.COMMAND)

    def versions(self) -> DesignReply:
        """The version list, the current one starred."""
        return self._reply(self._history.render(), ReplyKind.COMMAND)

    # ------------------------------------------------------------------ the design object

    def snapshot(self) -> DesignSnapshot:
        """The ``design`` object of the monitor contract, with no diff."""
        return self._snapshot(None)

    def _memo(
        self,
        store: dict[int, tuple[DraftVersion, Any]],
        version: DraftVersion,
        make: Any,
    ) -> Any:
        hit = store.get(id(version))
        if hit is not None and hit[0] is version:
            return hit[1]
        value = make()
        live = {id(v) for v in self._history.versions}
        for key in [k for k in store if k not in live]:
            del store[key]
        store[id(version)] = (version, value)
        return value

    def _judge(self, kind: str, document: Any) -> DraftCheck:
        """The checker's verdict on ``document`` as a draft of ``kind`` (the one call site)."""
        return check_draft(
            kind,
            document,
            registry=self._registry,
            only=self._only,
            adapter=self._adapter,
        )

    def _check_of(self, version: DraftVersion) -> DraftCheck:
        check: DraftCheck = self._memo(
            self._checks, version, lambda: self._judge(version.kind, version.artifact)
        )
        return check

    def _remember_check(self, version: DraftVersion, check: DraftCheck) -> None:
        """Keep a verdict already computed for ``version`` (a load or an adopt judged it)."""
        self._memo(self._checks, version, lambda: check)

    def _editable_of(self, version: DraftVersion) -> tuple[bool, str]:
        def make() -> tuple[bool, str]:
            found = (
                self._fsm_spec(version)
                if version.kind == "fsm"
                else self._seed_text(version)
            )
            return found[0] is not None, found[1]

        editable: tuple[bool, str] = self._memo(self._editable, version, make)
        return editable

    def _snapshot(self, diff: dict[str, Any] | None) -> DesignSnapshot:
        label = safe_text(self._agent.meta_config.model, 80)
        current = self._history.current
        if current is None:
            return DesignSnapshot(model_label=label, banner=self._banner)
        check = self._check_of(current)
        editable, why = self._editable_of(current)
        rows = []
        for entry in self._history.entries():
            kept = self._history.get(entry.number)
            rows.append(
                {
                    "number": entry.number,
                    "source": entry.source,
                    "change": entry.change,
                    "is_valid": entry.is_valid,
                    "warning_count": len(kept.warnings) if kept else 0,
                    "current": entry.is_current,
                }
            )
        tried = self._run
        ideas = self.ideas_of(current)
        return DesignSnapshot(
            active=True,
            kind=current.kind,
            loaded_name=self._loaded_name,
            editable=editable,
            editable_reason=why,
            model_label=label,
            banner=self._banner,
            versions=rows,
            can_undo=self._history.can_undo,
            can_redo=self._history.can_redo,
            session_name=self._design_name,
            suggestions=[s.as_dict() for s in suggestions_from(check)],
            ideas=ideas,
            ideas_note=IDEAS_NOTE if ideas else "",
            check=check.as_dict(),
            diff=copy.deepcopy(diff),
            run=tried[1].as_dict() if tried and tried[0] is current else None,
        )

    def _reply(
        self, text: str, kind: ReplyKind, *, diff: dict[str, Any] | None = None
    ) -> DesignReply:
        text = self._keep(text)
        current = self._history.current
        return DesignReply(
            text=text,
            kind=kind,
            design=self._snapshot(diff).as_dict(),
            version=current.number if current else None,
        )
