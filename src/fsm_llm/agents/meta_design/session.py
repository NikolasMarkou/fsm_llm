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
env_file=None, overwrite_names=(), try_seconds=None, history_cap=20, clock=time.time, agent=None,
roles=None)``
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
  are not used to build one. ``roles`` is the operator's names-only ``RoleFacts`` (plan 32019baf
  step 31, D-018; never a reply or a request field): with it the agent it builds may write roles,
  the op lane gains the role ops, a saved FSM that wears roles opens editable, and the checker, the
  save and every decompile judge roles against those names; with ``None`` every prompt, schema, op
  list and output is what it was and such an FSM opens read-only. A wrapped ``agent`` is given its
  own ``roles=`` by its builder; pass the same facts here.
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
  everything as it was (``not_applied``): every problem line the lane kept (at most its own cap of 20),
  for a refused or invalid lane edit also how many repair rounds ran and one next step. A change the
  USER typed and the lane (or a refine) refused is held in memory (the last ``KEPT_REFUSALS``, 3,
  oldest dropped) with the version object they were refused against, and they are added, in order,
  to the prompt of the NEXT change the user types on that same version, once: that attempt spends
  them (accepted, or no change), a refused attempt adds its own words to the list, and one
  exception: when words were held and the model answers with a NON-EMPTY list that changes nothing
  (edges the draft already has, a state restated with the values it has) the reply is
  ``not_applied`` ("the request was not done"), the held words stay and the new ones are added (at
  most three); an empty list, or a no-op list when no words were held, is a no-change. They are
  never stored in the accepted version's requirement lines (plan fbd481b2 D-003; user words only,
  never a refusal line, a check finding or the model's note; a change code composed, ``/fix``,
  ``/fixrun`` and ``/apply``, neither reads nor changes them; ``undo``, ``redo`` and ``goto``
  clear them). An empty
  message after a build is refused with no model call. ``MetaBuilderError`` of the agent
  propagates only from ``start`` and from a ``send`` BEFORE the first build (an unknown artifact
  type, an agent that is not started); an edit after the build never raises it: a refine that the
  agent refuses is a ``not_applied`` reply with its words. The agent's ``max_turns`` is not met
  by a design chat (``adopt`` starts the count again before every refine, D-043). Nothing raises
  for what a model writes.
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
``load(name, kind=None)``, ``library_entries()``, ``adopt_document(document)``, ``save(name=None, *, allow_invalid=False, overwrite=False)``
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
(cut at ``FIRST_REQUEST_CHARS``) and the last ``KEPT_CHANGES`` MESSAGES (each cut at
``CHANGE_CARRY_CHARS``; the messages of the collect phase count, as a change does, and a message
that only asks for the build, such as ``build it``, is not carried: D-047), so the text a prompt carries for them is at most
``MAX_REQUIREMENT_CHARS`` however long the chat; a change itself is shown in full (one line,
``[ ] < >`` defanged, ``MetaDefaults.REFINE_CHANGE_CHARS``). A prompt is then at most the draft
(cut at ``REFINE_ARTIFACT_CHARS``), that change, those lines and the fixed instructions.

Not re-entrant: one call at a time (the monitor serialises with its busy slot). Text that came
from a document, a model reply or a check reaches a reply only through ``plain``/``safe_text``.
The session writes no file but through ``save`` and its ``SavePort``; no model has a path.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

from fsm_llm.agents.constants import META_BUILD_TRIGGERS
from fsm_llm.agents.definitions import AgentConfig
from fsm_llm.agents.meta_builder import MetaBuilderAgent
from fsm_llm.core.fsm_library import LibraryError, safe_name
from fsm_llm.core.verify.roles import RoleFacts, read_facts
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm import LiteLLMInterface, LLMInterface, resolve_model
from fsm_llm.text import safe_text

from .checks import DraftCheck, check_draft, plain
from .diff import NO_CHANGE_TEXT, diff_artifacts
from .editlane import EditLane
from .history import HISTORY_CAP, DraftHistory, DraftVersion
from .ideas import IDEAS_NOTE
from .progress import Progress
from .reply import DesignReply, DesignSnapshot, ReplyKind
from .save_port import SavePort
from .session_ask import AskMixin
from .session_auto import AutoMixin
from .session_durable import DurableMixin
from .session_edit import (
    CHANGE_CARRY_CHARS,
    FIRST_REQUEST_CHARS,
    KEPT_CHANGES,
    MAX_REQUIREMENT_CHARS,
    EditMixin,
    _carry,
)
from .session_ideas import IdeasMixin
from .session_library import LibraryMixin
from .session_run import TryMixin
from .session_save import SaveMixin
from .session_surface import NO_DRAFT as _NO_DRAFT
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

# the paragraph ``meta_prompts`` ends a finished build with, and what a design session says instead
_AGENT_CLOSING = "This build is finished."
_TRIGGER_TAIL = ".,;:!? "
_CHAT_CLOSING = (
    "This is version 1. Say what to change, or use /show, /check, /try and /save."
)


def _safe_names(names: Iterable[str]) -> list[str]:
    """The library names among ``names`` (a name the library would refuse is dropped)."""
    kept: list[str] = []
    for name in names:
        try:
            kept.append(safe_name(name))
        except LibraryError:
            continue
    return kept


def _is_build_message(line: str) -> bool:
    """True when ``line`` is only the words that ask for the build (``META_BUILD_TRIGGERS``)."""
    return str(line).strip().lower().rstrip(_TRIGGER_TAIL) in META_BUILD_TRIGGERS


def _build_text(text: str) -> str:
    """The agent's build reply for a chat that goes on: its closing paragraph (a finished build is
    changed "as a refine in the monitor, or a new build") is not true here, so it is replaced."""
    cut = text.find(_AGENT_CLOSING)
    body = text if cut < 0 else text[:cut]
    return f"{body.rstrip()}\n\n{_CHAT_CLOSING}"


class DesignSession(
    DurableMixin,
    EditMixin,
    AutoMixin,
    AskMixin,
    IdeasMixin,
    TryMixin,
    LibraryMixin,
    SaveMixin,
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
        roles: RoleFacts | None = None,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if llm_interface is not None:
            kwargs["llm_interface"] = llm_interface
        self._roles = None if roles is None else read_facts(roles)
        if self._roles is not None:
            kwargs["roles"] = self._roles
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
        # the last changes the user typed and the lane refused, with the version OBJECT they were
        # refused against (plan fbd481b2 D-003; see ``session_edit.EditMixin._hold``)
        self._refused = None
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
        # the message that asked for the build ("build it", "ok") says nothing to carry and took
        # one of the seven slots (L6); every other collect message counts, as a change does
        asked = [r for r in draft.requirements if not _is_build_message(r)]
        lines = _carry(asked or draft.requirements)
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
                roles=self._roles,
            )
        return self._lane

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
        self._refused = None  # D-003 of plan fbd481b2: a moved version forgets them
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
        self._refused = None  # D-003 of plan fbd481b2: a moved version forgets them
        return self._reply(f"Forward to version {moved.number}.", ReplyKind.COMMAND)

    def goto(self, number: int) -> DesignReply:
        """Move to version ``number``; the versions are never rewritten."""
        if self._history.current is None:
            return self._reply(_NO_DRAFT, ReplyKind.REFUSED)
        moved = self._history.goto(number)
        if moved is None:
            return self._reply(self._missing(number), ReplyKind.REFUSED)
        self._refused = None  # D-003 of plan fbd481b2: a moved version forgets them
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
            roles=self._roles,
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
        self,
        text: str,
        kind: ReplyKind,
        *,
        diff: dict[str, Any] | None = None,
        reason: str = "",
    ) -> DesignReply:
        text = self._keep(text)
        current = self._history.current
        return DesignReply(
            text=text,
            kind=kind,
            design=self._snapshot(diff).as_dict(),
            version=current.number if current else None,
            reason=reason,
        )
