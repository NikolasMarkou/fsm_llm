"""
The edit path of a design session (plan 030aea07, steps 10 and 11): ``EditMixin``.

One free-text message after the first build is ONE change request (D-004): an FSM goes through the op
lane (``EditLane``) on the spec of the current version, a workflow or an agent through
``MetaBuilderAgent.refine`` on an agent re-seeded with the current version (``adopt``). This module
holds that path, the request lines a version carries (``_carry``) and the two readers of the spec an
edit starts from (``_fsm_spec``, ``_seed_text``); ``session.py`` holds the rest of ``DesignSession``
and its contract (a pure move out of it, ``ast.dump`` equal, so the module stays under the size cap).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.core.verify.check import CheckFinding
from fsm_llm.text import safe_text

from .checks import DraftCheck, plain, where_of
from .decompile import decompile, spec_text
from .editlane import MAX_ERRORS, EditOutcome, finding_key
from .history import DraftVersion
from .ops import apply_ops
from .reply import DesignReply, ReplyKind
from .session_surface import _SessionSurface, count
from .session_surface import canon as _canon
from .suggest import suggestions_from

__all__ = [
    "CHANGE_CARRY_CHARS",
    "FIRST_REQUEST_CHARS",
    "KEPT_CHANGES",
    "KEPT_REFUSALS",
    "MAX_REQUIREMENT_CHARS",
    "EditMixin",
]

FIRST_REQUEST_CHARS = 600
CHANGE_CARRY_CHARS = 190
KEPT_CHANGES = 7
# the refused changes of the user kept for the next change of the same version (oldest dropped)
KEPT_REFUSALS = 3
_JOIN = " ; "
# what the carried lines add to a prompt, at most: the lane joins them into one requirement of
# at most REFINE_CHANGE_CHARS (a test holds the sum below that cap)
MAX_REQUIREMENT_CHARS = (
    FIRST_REQUEST_CHARS + KEPT_CHANGES * CHANGE_CARRY_CHARS + KEPT_CHANGES * len(_JOIN)
)
# every refusal line the lane kept is shown (plan fbd481b2 D-003): one cap, the lane's own, so the
# two cannot drift
_PROBLEMS = MAX_ERRORS
_PROBLEM_CHARS = 300
_NEXT_STEP = "Next: say the change again in other words or in smaller parts; /show prints the draft."

# What a user is told when an accepted edit leaves a state that moves on at every message (plan
# fbd481b2 step 8.1, pass 3 concern 5), by check code: the owner's original complaint, in words.
_STILL_MOVES_ON = {
    "redundant-gate": (
        "state '{where}' still moves on at every message, whatever the user says: the edge "
        "with no condition is still there beside the one with a condition"
    ),
    "narration-state": (
        "state '{where}' only narrates and still moves on at every message, so the user "
        "cannot discuss it first"
    ),
}
# the same for a gated edge back to its own state beside an open one (a retry loop): the state
# stays either way, so "moves on" would say the opposite (plan fbd481b2 step 9.1, pass 4 concern 4)
_STILL_ITSELF = (
    "state '{where}' still has an edge back to itself with a condition beside one with none, "
    "so the condition decides nothing"
)
_STILL_OPEN_SHOWN = 3

_UNREADABLE = "the draft cannot be read as the builder's own spec"
# the line of a change whose first reply listed ops that change nothing, after a refusal
_RESTATED = (
    "the model only restated what the draft already has, so the request was not done; "
    "your earlier words stay in view of your next change"
)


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


def _requirements(current: DraftVersion, held: tuple[str, ...]) -> tuple[str, ...]:
    """The request lines of ``current`` and the refused changes held for it, carried by the one
    rule (first request, last ``KEPT_CHANGES``) so the ceiling ``MAX_REQUIREMENT_CHARS`` holds."""
    return _carry([*current.requirements, *held]) if held else current.requirements


def _already_text(lines: tuple[str, ...]) -> str:
    """The reply lines for the edges an edit asked to add that the draft already had (D-001 of
    plan fbd481b2): the lines are the lane's own, already defanged and capped."""
    if not lines:
        return ""
    return "\nAlready in the draft, not added again:\n" + "\n".join(
        f"- {line}" for line in lines
    )


def _loops_to_itself(finding: CheckFinding) -> bool:
    """True for a ``redundant-gate`` whose target is its own state (a retry loop: the message
    names the target as ``edges to 'T'``)."""
    return f"edges to '{finding.state}' with" in finding.message


def _still_moves_on(before: DraftCheck, after: DraftCheck) -> str:
    """The reply lines for the states a change leaves moving on at every message (a
    ``redundant-gate`` the repair rounds did not clear, a ``narration-state``): only a finding
    ``before`` did not already have (``finding_key``: by code and state, and for a
    ``redundant-gate`` by target too), so a draft is told once and an unrelated change, or an edit
    that only moves a narration state's open edge to a new target, stays quiet.
    ``Still open: ...`` lines in the style of ``/fix``, each with the number to ``/fix``; at most
    ``_STILL_OPEN_SHOWN``, then a count. A ``redundant-gate`` of which every new finding is an edge
    back to its own state says what is true there (the condition decides nothing; the state does
    not move on). ``""`` when there is none."""
    had = {finding_key(f) for f in before.report.findings}
    new: dict[tuple[str, str], list[CheckFinding]] = {}
    for f in after.report.findings:
        if f.code in _STILL_MOVES_ON and finding_key(f) not in had:
            # keyed as the suggestions are: a state id past the `where` cap would never match them
            new.setdefault((f.code, where_of(f.state)), []).append(f)
    rows = [s for s in suggestions_from(after) if (s.code, s.where) in new]
    if not rows:
        return ""
    lines = []
    for s in rows[:_STILL_OPEN_SHOWN]:
        loop = s.code == "redundant-gate" and all(
            _loops_to_itself(f) for f in new[(s.code, s.where)]
        )
        text = _STILL_ITSELF if loop else _STILL_MOVES_ON[s.code]
        lines.append(f"Still open: {text.format(where=s.where)} (/fix {s.number}).")
    if len(rows) > _STILL_OPEN_SHOWN:
        lines.append(f"{len(rows) - _STILL_OPEN_SHOWN} more state(s) do the same.")
    return "\n" + "\n".join(lines)


def _drop_blank_whens(spec: dict[str, Any]) -> None:
    """Drop the ``when`` of an edge that is null or has no key, op and value: the assembly reads
    that as NO gate (``_FSMWhen.is_blank``), the op lane tests ``"when" in edge``, and a kept spec
    is the model's raw JSON, which may hold the empty object the schema asked for (L8)."""
    for edge in spec.get("transitions") or []:
        if not isinstance(edge, dict) or "when" not in edge:
            continue
        when = edge["when"]
        if when is None or (
            isinstance(when, dict) and not any(str(v).strip() for v in when.values())
        ):
            del edge["when"]


class EditMixin(_SessionSurface):
    """The edit path of ``DesignSession``; see the module contract."""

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
        held = self._held(current, change, carry)
        result = self._edit_lane().edit(
            spec,
            change,
            requirement=_JOIN.join(_requirements(current, held)),
            max_rounds=config.max_repair_rounds,
            max_seconds=config.max_repair_seconds,
        )
        if result.outcome is EditOutcome.OUTAGE:
            return self._not_applied(list(result.errors), model_down=True)
        if result.outcome not in (EditOutcome.APPLIED, EditOutcome.UNCHANGED):
            self._hold(current, change, carry)
            return self._not_applied(
                list(result.errors), rounds=result.rounds_used, already=result.already
            )
        same = (
            result.outcome is EditOutcome.APPLIED
            and result.artifact is not None
            and _canon(result.artifact) == _canon(current.artifact)
        )
        if (
            (result.outcome is EditOutcome.UNCHANGED and result.ops_listed) or same
        ) and self._held_for(current, carry):
            # Plan fbd481b2 steps 7.1 and 8.1 (pass 2 concern 1, pass 3 concern 2): words of a
            # refused change were sent and the model answered with a NON-EMPTY list that changes
            # nothing (edges the draft already has, or a state restated with the values it has):
            # the same failure as a repair round of such a list (it did not do what was asked),
            # one message later, so it is not a settled "No change" and it does not spend the
            # held words. An EMPTY list stays a no-change (the model says nothing is needed),
            # and so does a no-op list when no words were held (the user asked for what the draft
            # already is). Plan fbd481b2 step 9.1 (pass 4, concern 2): a list that changes the
            # spec and not the document (`same`: a trailing space, a repeated required key) is
            # that case too, and the artifact compare happens BEFORE `_spend`, so the words are
            # never spent on an outcome that is then a no-change. Do NOT report this as a
            # no-change, do NOT key it on `already` alone (edges only), do NOT drop the words,
            # and do NOT compare the artifacts after `_spend`.
            self._hold(current, change, carry)
            return self._not_applied(
                [_RESTATED], rounds=result.rounds_used, already=result.already
            )
        self._spend(carry)
        if result.outcome is EditOutcome.UNCHANGED or same:
            return self._no_change(result.already)
        assert result.artifact is not None and result.spec is not None
        return self._accept(
            current,
            change,
            result.artifact,
            spec_text(result.spec),
            result.warnings,
            not result.inherited_errors,
            result.note,
            source,
            carry,
            result.already,
        )

    def _edit_refine(
        self, current: DraftVersion, change: str, source: str, carry: str | None
    ) -> DesignReply:
        seed, why = self._seed_text(current)
        if seed is None:
            return self._not_applied([why])
        agent = self._agent
        held = self._held(current, change, carry)
        try:
            agent.adopt(
                current.artifact,
                artifact_type=current.kind,
                spec=seed,
                requirements=_requirements(current, held),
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
            self._hold(current, change, carry)
            return self._not_applied(text.splitlines()[1:])
        self._spend(carry)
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

    def _held(
        self, current: DraftVersion, change: str, carry: str | None
    ) -> tuple[str, ...]:
        """The refused changes of the user held for ``current`` (this very version object), oldest
        first, for the prompt of ``change``: none for a change code composed (``carry`` is not
        None) and not the words of ``change`` itself (the same change again is not carried twice)."""
        pending = self._refused
        if carry is not None or pending is None or pending[0] is not current:
            return ()
        return tuple(words for words in pending[1] if words != change)

    def _held_for(self, current: DraftVersion, carry: str | None) -> bool:
        """True when refused words of the user are held for ``current`` and a change of the user
        (``carry`` is None) read them: the words ``_held`` sends, or the very same message again."""
        pending = self._refused
        return carry is None and pending is not None and pending[0] is current

    def _hold(self, current: DraftVersion, change: str, carry: str | None) -> None:
        # DECISION plan-2026-12-02T201646-fbd481b2/D-003
        # A change the USER typed and the lane (or a refine) refused stays in view of the next
        # change of the SAME version as that user's own words: the last KEPT_REFUSALS of them,
        # oldest dropped, in order, so a refused "yes, do that" does not hide the request it
        # answers. The list is one shot: the next user-typed change reads it, and an accepted or
        # no-change attempt spends it (`_spend`); it is NEVER stored in the accepted version's
        # requirement lines (only that change is), so a dropped request is not a standing
        # requirement. Keyed by the version object, and /undo, /redo and /goto clear it (the same
        # object comes back on a redo); held in memory only (the design file format is unchanged).
        # Do NOT carry a refusal line, a check finding or the model's note (D-018 of plan
        # 030aea07: ``<requirement>`` sits outside the data fences), do NOT hold or send these
        # words for a change code composed (``carry`` is not None: /fix, /fixrun, /apply), and do
        # NOT keep only the newest refusal.
        if carry is not None:
            return
        pending = self._refused
        kept = pending[1] if pending is not None and pending[0] is current else ()
        words = (*(w for w in kept if w != change), change)
        self._refused = (current, words[-KEPT_REFUSALS:])

    def _spend(self, carry: str | None) -> None:
        """The held words were read by a change of the user that the model answered (applied or
        no change): forget them. A change code composed leaves them alone."""
        if carry is None:
            self._refused = None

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
        already: tuple[str, ...] = (),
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
        if not is_valid:
            text += (
                "\nThe draft still has the check errors it had before this change "
                "(the change added none); /check lists them and /save refuses it until "
                "they are fixed."
            )
        if version.warnings:
            text += f"\n{len(version.warnings)} warning(s); /check lists them."
        if carry is None and current.kind == "fsm" and version.kind == "fsm":
            # a change code composed is told with `Still open` by `_after`
            text += _still_moves_on(self._check_of(current), self._check_of(version))
        text += _already_text(already)
        return self._reply(text, ReplyKind.EDIT)

    def _no_change(self, already: tuple[str, ...] = ()) -> DesignReply:
        return self._reply(
            "No change: that gives the draft it already is." + _already_text(already),
            ReplyKind.NO_CHANGE,
        )

    def _not_applied(
        self,
        problems: list[str],
        *,
        model_down: bool = False,
        rounds: int | None = None,
        already: tuple[str, ...] = (),
    ) -> DesignReply:
        """The reply of a change that was not applied: the head line, the problem lines (at most
        ``_PROBLEMS``), the edges the last repair round restated that the draft had (``already``),
        and, for a lane outcome (``rounds`` is the repair rounds that ran), that count and one
        next step. A read-only draft and an outage pass no ``rounds``."""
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
        text = "\n".join([head, *lines]) + _already_text(already)
        if rounds is not None:
            text += f"\n{count(rounds, 'repair round')} ran.\n{_NEXT_STEP}"
        return self._reply(text, ReplyKind.NOT_APPLIED)

    def _carry_lines(self, lines: Iterable[str]) -> tuple[str, ...]:
        """The request lines a restored version carries (see ``_carry``)."""
        return _carry(lines)

    def _fsm_spec(self, version: DraftVersion) -> tuple[dict[str, Any] | None, str]:
        """The compact spec an FSM edit starts from: the one the build kept when the op lane
        reads it, else the document decompiled; ``(None, reason)`` when neither is editable."""
        if version.spec:
            try:
                kept = json.loads(version.spec)
                if isinstance(kept, dict):
                    apply_ops(kept, [], self._roles)
                    _drop_blank_whens(kept)
                    return kept, ""
            except (ValueError, TypeError):
                pass
        read = decompile("fsm", version.artifact, roles=self._roles)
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
