"""``EditLane``: change a saved FSM, workflow or agent by a closed list of operations the model writes.

The lane asks for operations only (``ops.py``, and ``ops_documents.py`` for a workflow or agent),
so the model never rewrites a whole spec and cannot touch what it was not asked to touch. Code
applies them to the decompiled spec, and the result is judged exactly as a build is: the real
assembly compiles the spec and ``check_fsm`` (an FSM) or the check of the compiled document (a
workflow or agent) judges it, through the build judge of
``MetaBuilderAgent`` (``HandlersMixin._judge_build_reply``, no copy of it). A refused list or a
failed check gets at most ``max_rounds`` repair rounds, each re-sending the SAME edit prompt with
the model's last reply and the ``repair_message`` of the findings. The loop contract is that of
``MetaBuilderAgent._build_loop`` (rounds and seconds decided BEFORE each call, a warning-only build
takes a round while one is open, a round that ends worse than an earlier valid build leaves that
build, an outage keeps the last result), with one model call per round and no meta FSM or
conversation.

Interface contract
------------------
``EditLane(llm, *, temperature=None, max_tokens=None, clock=time.monotonic, on_stage=None, roles=None)``
  ``llm`` is any ``LLMInterface``: the one call is ``llm.complete(CompletionRequest)`` with the
  structured op schema and no tools (``None`` keeps the interface's own temperature and token
  limit). ``clock`` is read for the seconds bound. ``on_stage(stage, round, rounds)`` is an
  observer (``progress.Progress.lane``), called with ``edit`` or ``repair`` before each model call
  and ``judge`` before the checker reads a reply; it decides nothing and its failure is not caught.
  ``roles`` is the operator's names-only ``RoleFacts``: with it every ``check_fsm(catalog=)`` of
  the lane gets the facts and the model is also offered the four role ops of ``ops_roles.py``; with
  ``None`` the request is byte for byte the six-op one.
``edit(spec, change, *, kind="fsm", max_rounds=..., max_seconds=..., registry=None, only=(), requirement="")
-> EditResult``
  ``spec`` is a compact spec of ``kind`` (``decompile(...).spec`` of an ``editable`` document); it is never
  changed. ``change`` is the user's words (untrusted: one line, ``[ ] < >`` defanged, capped at
  ``MetaDefaults.EDIT_CHANGE_CHARS``). ``requirement`` is the optional original request (same
  treatment). ``registry`` (``None``: the built-ins) and ``only`` give the executables a workflow
  step may run or the patterns an agent may extend; an FSM reads neither. Never raises for what a
  model writes. ``ValueError`` for a programmer error: a ``kind`` other than ``fsm``, ``workflow``
  or ``agent`` or a ``spec`` that is not a compact spec of it.
``EditResult``
  frozen. ``outcome`` (``EditOutcome``): ``applied`` (``artifact`` is the compiled document,
  ``spec`` the new spec), ``unchanged`` (the ops changed nothing, or nothing the assembly keeps: no
  new version), ``refused`` (no op list was ever applied: an unreadable reply, an op outside the
  list, an empty change or a spec too long to show), ``invalid`` (the ops applied but the result
  does not assemble or check), ``outage`` (the first call failed and nothing changed; a later
  outage keeps the last result). ``artifact`` and ``spec`` are None unless ``applied``. ``note`` is
  the model's one line, defanged; ``ops_applied`` the ops of the result; ``errors`` the findings
  that ended a refused or invalid edit; ``warnings`` those of the check of an applied one;
  ``inherited_errors`` the check errors an APPLIED result still has that its input already had;
  ``rounds_used`` the repair rounds; ``seconds`` the wall time.
  ``already`` lists the edges the standing round asked to add that the FSM already had: a reported
  no-op, never a refusal. It is set for ``applied`` and ``unchanged``, and beside the errors of a
  ``refused`` or ``invalid`` edit whose last repair round listed ops that changed nothing: that
  edit did not do what was asked, so it is the refusal of the round before it and never
  ``unchanged`` (a FIRST reply of such ops, and a repair round with an empty list, are
  ``unchanged``). ``ops_listed`` is the number of ops of the reply an ``unchanged`` edit came from
  (0 otherwise): a non-zero value means the model answered and did nothing.

An input that does not check (a saved or hand-edited FSM with errors) is still editable, and an
edit is not refused for errors it did not cause: a result is APPLIED when every error it has was
already in the input (same text, the names it quotes a subset of the input's), so an unrelated edit
or a partial fix goes through and the version is kept flagged invalid. An error the edit ADDS is
judged as ever: a repair round while one is open, else ``invalid``.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, NamedTuple

from fsm_llm.agents.constants import MetaBuildOutcome, MetaContextKeys, MetaDefaults
from fsm_llm.agents.meta_builder.assembly import AssemblyMixin
from fsm_llm.agents.meta_builder.handlers import HandlersMixin
from fsm_llm.agents.meta_builder.runs import RunMixin
from fsm_llm.agents.meta_builders.executables import (
    Target,
    agent_bases,
    bases_lookup,
    default_registry,
    workflow_targets,
)
from fsm_llm.agents.meta_prompts import repair_message
from fsm_llm.core.definitions import CompletionRequest, LLMResponseError
from fsm_llm.core.verify.check import CheckFinding, CheckReport, check_fsm
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm import LLMInterface

from .checks import KINDS, plain
from .decompile import spec_text
from .ops import RESPONSE_FORMAT, apply_ops, edit_prompt, parse_reply
from .ops_documents import response_format as document_response_format
from .ops_roles import response_format as role_response_format
from .session_surface import canon

__all__ = ["MAX_ERRORS", "EditLane", "EditOutcome", "EditResult", "finding_key"]

_K = MetaContextKeys


class _BuildJudge(HandlersMixin, AssemblyMixin, RunMixin):
    """The three mixins of ``MetaBuilderAgent`` the lane reads (the build judge, the assembly it
    calls and the repair text of a verdict), without the agent: ``meta_design`` imports the
    submodules and never the ``meta_builder`` package, whose shell reaches the agent patterns
    (contract ``agents-meta-design-imports-no-pattern``)."""


_NOTE_CHARS = 300
_ERROR_CHARS = 300
# the most refusal or finding lines a round keeps (and the reply of a refused edit shows)
MAX_ERRORS = 20
_WORSE = (MetaBuildOutcome.INVALID, MetaBuildOutcome.MALFORMED)
# what a round that never reached the judge is called (the op list or the reply was refused)
_REFUSED = "refused"
_UNCHANGED = "unchanged"
# The closing instruction of a repair turn. Every round re-applies the model's list to the ORIGINAL
# spec, so nothing of the last list was kept: say so, and ask for the whole list again, not for the
# build path's "complete corrected JSON object" (the build path's own default text is unchanged).
_REPAIR_ENDING = (
    "Nothing of your last list was kept: the FSM is still the one above. Answer with the "
    "whole corrected list of operations, every operation the change needs and not only the "
    "ones the lines name, as one JSON object with note and ops."
)


def _noun(kind: str) -> str:
    """What an edit message calls the draft of ``kind``."""
    return "FSM" if kind == "fsm" else kind


class EditOutcome(str, Enum):
    """How one edit ended; the wire strings are the values."""

    APPLIED = "applied"
    UNCHANGED = "unchanged"
    REFUSED = "refused"
    INVALID = "invalid"
    OUTAGE = "outage"

    @classmethod
    def from_string(cls, value: str) -> EditOutcome:
        """The member named ``value`` (exact match); ``ValueError`` for anything else."""
        try:
            return cls(value)
        except ValueError:
            raise ValueError(
                f"unknown edit outcome {value!r}; expected one of "
                f"{', '.join(m.value for m in cls)}"
            ) from None


@dataclass(frozen=True)
class EditResult:
    """The outcome of one ``EditLane.edit``; see the module contract."""

    outcome: EditOutcome
    artifact: dict[str, Any] | None
    spec: dict[str, Any] | None
    note: str
    ops_applied: int
    errors: tuple[str, ...]
    rounds_used: int
    seconds: float
    warnings: tuple[str, ...]
    inherited_errors: tuple[str, ...] = ()
    already: tuple[str, ...] = ()
    ops_listed: int = 0

    @property
    def applied(self) -> bool:
        """True when ``artifact`` and ``spec`` hold a new draft."""
        return self.outcome is EditOutcome.APPLIED


@dataclass(frozen=True)
class _Round:
    """What one model reply came to: ``kind`` is a ``MetaBuildOutcome`` (``valid``, ``repair``,
    ``invalid``, ``malformed``), ``refused`` or ``unchanged``; ``data`` is the dict the repair
    text is read from (the judge's own, or a refusal in its shape); ``repair`` is the repair text
    of a ``repair`` round when only the findings the edit introduced are to be asked for."""

    kind: str
    data: dict[str, Any]
    spec: dict[str, Any] | None
    note: str
    ops_applied: int
    reply: str
    repair: str | None = None
    inherited: tuple[str, ...] = ()
    already: tuple[str, ...] = ()
    ops_listed: int = 0


# the codes a state can carry once per TARGET: a finding of one is told apart from another of the
# same state by its message (which names the target), so an edit that moves it to another
# target is introduced, not inherited (plan fbd481b2 step 7.1, pass 2 concern 5)
_PER_TARGET = frozenset({"redundant-gate"})


def finding_key(finding: CheckFinding) -> tuple[str, str, str]:
    """What a finding is called when two versions are compared (the lane's baseline and the
    ``Still open`` lines of the session): its code and state, and for a code of ``_PER_TARGET``
    its message too (it names the target). Every other code is told once per state, so an edit
    that only moves its open edge to a new target does not make it new."""
    return (
        finding.code,
        finding.state,
        finding.message if finding.code in _PER_TARGET else "",
    )


class _Baseline(NamedTuple):
    """What the input spec already had: the ``_key`` of each finding of its compiled document
    and the error texts of its build verdict."""

    keys: frozenset[tuple[str, str, str]]
    errors: tuple[str, ...]
    document: str | None = (
        None  # ``canon`` of the compiled document, None when it does not assemble
    )


_QUOTED = re.compile(r"'[^']*'")
# a list of quoted names as the loader prints it: ``['a', 'b']`` for several, ``('a')`` for one
_NAME_LIST = re.compile(r"[\[(]\s*(?:'[^']*'\s*,?\s*)+[\])]")


def _skeleton(message: str) -> str:
    """``message`` with every list of quoted names and every quoted name blanked: what an error
    says apart from the names."""
    return _QUOTED.sub("''", _NAME_LIST.sub("<names>", message))


def _quoted(message: str) -> frozenset[str]:
    """The quoted names of ``message``."""
    return frozenset(m[1:-1] for m in _QUOTED.findall(message))


def _inherits(errors: list[str], old: tuple[str, ...]) -> bool:
    """True when every error of ``errors`` was already in ``old``: the same text apart from the
    names, and the names it quotes a subset of the names the old one quoted (so a list of orphan
    states may shrink and never grow). An empty ``errors`` is not an inheritance."""
    if not errors:
        return False
    return all(
        any(_skeleton(e) == _skeleton(o) and _quoted(e) <= _quoted(o) for o in old)
        for e in errors
    )


def _lines(items: Any) -> tuple[str, ...]:
    """Findings as defanged lines, at most ``MAX_ERRORS``."""
    return tuple(
        plain(str(x), _ERROR_CHARS)
        for x in list(dict.fromkeys(items or ()))[:MAX_ERRORS]
    )


class _Scope(NamedTuple):
    """What one edit is judged against: the ``kind`` of the draft and, for a workflow or an agent,
    the executables its steps may run or the patterns it may extend (``targets``) and the
    envelopes of those patterns (``lookup``)."""

    kind: str
    targets: tuple[Target, ...] = ()
    lookup: Callable[[], Callable[[str], Any]] | None = None


_FSM_SCOPE = _Scope("fsm")


def _failed(outcome: str, errors: list[str], kind: str) -> dict[str, Any]:
    """The judge's dict shape for a reply that never reached the judge."""
    return {
        _K.BUILD_OUTCOME: outcome,
        _K.VALIDATION_ERRORS: errors,
        _K.ARTIFACT_TYPE: kind,
    }


class EditLane:
    """The op lane over one ``LLMInterface``; see the module contract."""

    def __init__(
        self,
        llm: LLMInterface,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        clock: Any = time.monotonic,
        on_stage: Callable[[str, int, int], None] | None = None,
        roles: RoleFacts | None = None,
    ) -> None:
        self._roles = roles
        self._format = RESPONSE_FORMAT if roles is None else role_response_format(roles)
        self._on_stage = on_stage
        self._llm = llm
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._clock = clock
        self._builtins: ExecutableRegistry | None = None

    # ------------------------------------------------------------------ one reply

    @staticmethod
    def _judge(
        spec: dict[str, Any],
        repair_open: bool,
        roles: RoleFacts | None = None,
        scope: _Scope = _FSM_SCOPE,
    ) -> dict[str, Any]:
        """The build judge on ``spec`` as a reply text: assembly, then ``check_fsm`` (an FSM) or
        the check of the compiled document (a workflow or agent)."""
        context = {
            _K.BUILD_REPLY: {
                "kind": "final",
                "text": json.dumps(spec, ensure_ascii=False),
                "calls": [],
            },
            _K.ARTIFACT_TYPE: scope.kind,
            _K.REPAIR_OPEN: repair_open,
        }
        data = _BuildJudge._judge_build_reply(
            context, lambda _: scope.targets, scope.lookup, roles
        )
        # the judge does not write the type, and ``_BuildJudge._repair_text`` reads it
        data[_K.ARTIFACT_TYPE] = scope.kind
        return data

    @classmethod
    def _baseline(
        cls,
        spec: dict[str, Any],
        roles: RoleFacts | None = None,
        scope: _Scope = _FSM_SCOPE,
    ) -> _Baseline:
        """The findings and the error texts of the document compiled from ``spec``: what the
        input already had (empty when it does not assemble)."""
        data = cls._judge(spec, False, roles, scope)
        artifact = data.get(_K.ARTIFACT)
        if not isinstance(artifact, dict):
            return _Baseline(frozenset(), ())
        keys = (
            frozenset(
                finding_key(f) for f in check_fsm(artifact, catalog=roles).findings
            )
            if scope.kind == "fsm"
            else frozenset()
        )
        errors = tuple(str(e) for e in data.get(_K.VALIDATION_ERRORS) or ())
        return _Baseline(keys, errors, canon(artifact))

    @staticmethod
    def _introduced(
        artifact: Any,
        baseline: frozenset[tuple[str, str, str]],
        roles: RoleFacts | None = None,
    ) -> CheckReport | None:
        """The check of ``artifact`` cut to the findings the input did not have, ``None`` when
        it holds no finding worth a repair round."""
        report = check_fsm(artifact, catalog=roles)
        new = tuple(f for f in report.findings if finding_key(f) not in baseline)
        fresh = CheckReport(report.fsm_name, new, report.info)
        return fresh if fresh.needs_repair else None

    def _round(
        self,
        base: dict[str, Any],
        text: str,
        truncated: bool,
        repair_open: bool,
        baseline: Callable[[], _Baseline],
        scope: _Scope,
    ) -> _Round:
        """Parse, apply and judge one reply text over ``base``."""
        note, ops, error = parse_reply(text)
        note = plain(note, _NOTE_CHARS)
        if error is not None:
            if truncated:
                error += "; it was cut off at the token limit, so answer with fewer operations"
            return _Round(
                _REFUSED,
                _failed(MetaBuildOutcome.MALFORMED, [error], scope.kind),
                None,
                note,
                0,
                text,
            )
        applied = apply_ops(base, ops, self._roles, scope.kind)
        if applied.errors:
            data = _failed(MetaBuildOutcome.INVALID, list(applied.errors), scope.kind)
            return _Round(_REFUSED, data, None, note, 0, text)
        if applied.spec == base:
            return _Round(
                _UNCHANGED,
                {},
                None,
                note,
                0,
                text,
                already=applied.already,
                ops_listed=len(ops),
            )
        shown = len(spec_text(applied.spec))
        if shown > MetaDefaults.EDIT_ARTIFACT_CHARS:
            data = _failed(
                MetaBuildOutcome.INVALID,
                [
                    f"the edited {_noun(scope.kind)} would be {shown} characters; at most "
                    f"{MetaDefaults.EDIT_ARTIFACT_CHARS} can be edited again: make it smaller"
                ],
                scope.kind,
            )
            return _Round(_REFUSED, data, None, note, 0, text)
        data = self._judge(applied.spec, repair_open, self._roles, scope)
        compiled = data.get(_K.ARTIFACT)
        if isinstance(compiled, dict) and canon(compiled) == baseline().document:
            # Plan fbd481b2 step 9.1 (pass 4, concern 2): ops that change the spec and not the
            # document (a trailing space the assembly strips, a repeated required key) did
            # nothing: the same outcome as a list that changes the spec not at all, so the
            # caller's held-words and repair-round rules see it. Do NOT report it applied.
            return _Round(
                _UNCHANGED,
                {},
                None,
                note,
                0,
                text,
                already=applied.already,
                ops_listed=len(ops),
            )
        kind = str(data.get(_K.BUILD_OUTCOME))
        spec = applied.spec if isinstance(data.get(_K.ARTIFACT), dict) else None
        repair: str | None = None
        inherited: tuple[str, ...] = ()
        if kind == MetaBuildOutcome.INVALID and spec is not None:
            # DECISION plan-2026-11-30T235344-030aea07/D-044
            # An input that already has errors takes an edit that ADDS none: every error of the
            # result must be one the input had (same text apart from the names, the names a
            # subset), so an unrelated change and a partial fix are applied and the version is
            # kept flagged invalid (``save`` still refuses it, D-020). Do NOT compare by
            # (code, state) alone (the loader's one ``schema`` error holds a LIST of names, so a
            # new orphan state would pass), do NOT accept any result "because the input was
            # invalid", and do NOT ask the model to fix errors nobody asked about.
            errors = [str(e) for e in data.get(_K.VALIDATION_ERRORS) or ()]
            old = baseline()
            if _inherits(errors, old.errors):
                inherited = tuple(errors)
                kind = MetaBuildOutcome.VALID
                data = {**data, _K.BUILD_OUTCOME: kind}
                if repair_open and scope.kind == "fsm":
                    fresh = self._introduced(data[_K.ARTIFACT], old.keys, self._roles)
                    if fresh is not None:
                        kind = MetaBuildOutcome.REPAIR
                        data = {**data, _K.BUILD_OUTCOME: kind}
                        repair = fresh.repair_text()
        if kind == MetaBuildOutcome.REPAIR and not inherited:
            # a warning only: a round is worth it only for what the edit introduced
            fresh = self._introduced(data[_K.ARTIFACT], baseline().keys, self._roles)
            if fresh is None:
                kind = MetaBuildOutcome.VALID
                data = {**data, _K.BUILD_OUTCOME: kind}
            else:
                repair = fresh.repair_text()
        return _Round(
            kind,
            data,
            spec,
            note,
            applied.applied,
            text,
            repair,
            inherited,
            applied.already,
        )

    # ------------------------------------------------------------------ the loop

    def edit(
        self,
        spec: dict[str, Any],
        change: str,
        *,
        kind: str = "fsm",
        max_rounds: int = MetaDefaults.MAX_REPAIR_ROUNDS,
        max_seconds: float = MetaDefaults.MAX_REPAIR_SECONDS,
        registry: ExecutableRegistry | None = None,
        only: Iterable[str] = (),
        requirement: str = "",
    ) -> EditResult:
        """Change ``spec`` as ``change`` asks; see the module contract."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
        # a spec that is not a compact spec of ``kind`` raises ValueError here
        apply_ops(spec, [], self._roles, kind)
        scope = self._scope(kind, registry, only)
        started = self._clock()

        def early(why: str) -> EditResult:
            return self._result(EditOutcome.REFUSED, None, 0, (why,), 0, started)

        wanted = plain(change, MetaDefaults.EDIT_CHANGE_CHARS)
        if not wanted.strip():
            return early("the change request is empty")
        shown = spec_text(spec)
        if len(shown) > MetaDefaults.EDIT_ARTIFACT_CHARS:
            return early(
                f"the {_noun(kind)} is {len(shown)} characters and an edit shows at most "
                f"{MetaDefaults.EDIT_ARTIFACT_CHARS}"
            )
        prompt = edit_prompt(
            shown, change, requirement, self._roles, kind, scope.targets
        )
        fmt = (
            self._format
            if kind == "fsm"
            else document_response_format(kind, scope.targets)
        )
        memo: list[_Baseline] = []

        def baseline() -> _Baseline:
            if not memo:
                memo.append(self._baseline(spec, self._roles, scope))
            return memo[0]

        history: list[dict[str, str]] = []
        previous: _Round | None = None
        best: _Round | None = None
        last_call = 0.0
        while True:
            rounds = len(history) // 2
            more = (
                rounds < max_rounds
                and self._clock() - started + last_call < max_seconds
            )
            if self._on_stage is not None:
                self._on_stage("repair" if rounds else "edit", rounds, max_rounds)
            called = self._clock()
            try:
                reply = self._llm.complete(
                    CompletionRequest(
                        messages=[{"role": "user", "content": prompt}, *history],
                        response_format=fmt,
                        temperature=self._temperature,
                        max_tokens=self._max_tokens,
                    )
                )
            except LLMResponseError as e:
                if previous is None:
                    return self._result(
                        EditOutcome.OUTAGE,
                        None,
                        0,
                        (plain(f"the model call failed: {e}", _ERROR_CHARS),),
                        0,
                        started,
                    )
                current = previous  # an outage in a round keeps the last result
                break
            last_call = self._clock() - called
            text = reply.text or ""
            if self._on_stage is not None:
                self._on_stage("judge", rounds, max_rounds)
            current = self._round(spec, text, reply.truncated, more, baseline, scope)
            if current.kind == MetaBuildOutcome.REPAIR:
                best = current
            if not more or current.kind in (MetaBuildOutcome.VALID, _UNCHANGED):
                break
            history = [
                *history,
                {
                    "role": "assistant",
                    "content": text[: MetaDefaults.REPAIR_REPLY_CHARS] or "(no reply)",
                },
                {
                    "role": "user",
                    "content": repair_message(
                        current.repair
                        if current.repair is not None
                        else _BuildJudge._repair_text(current.data, self._roles),
                        ending=_REPAIR_ENDING,
                    ),
                },
            ]
            previous = current
        if best is not None and (
            current.kind in _WORSE or current.kind in (_REFUSED, _UNCHANGED)
        ):
            current = best  # the last round broke the build: the earlier one stands
        elif current.kind == _UNCHANGED and previous is not None and current.ops_listed:
            # a repair round that listed ops and changed nothing (edges the FSM has, a state
            # restated with the values it has) did not do the request: the refusal of the round
            # before it stands, with the already lines beside it (never "no change"). An EMPTY
            # list after a refusal stays unchanged: the model says nothing is needed.
            current = replace(previous, already=current.already)
        return self._finish(current, len(history) // 2, started)

    def _scope(
        self, kind: str, registry: ExecutableRegistry | None, only: Iterable[str]
    ) -> _Scope:
        """What an edit of ``kind`` is judged against: the targets and bases of ``registry`` (the
        built-ins when ``None``); nothing for an FSM."""
        if kind == "fsm":
            return _Scope(kind)
        if registry is None:
            self._builtins = self._builtins or default_registry()
            registry = self._builtins
        targets = (
            workflow_targets(registry, only)
            if kind == "workflow"
            else agent_bases(registry)
        )
        return _Scope(kind, targets, lambda: bases_lookup(registry))

    def _finish(self, final: _Round, rounds: int, started: float) -> EditResult:
        """The ``EditResult`` of the round that stands."""
        if final.kind in (MetaBuildOutcome.VALID, MetaBuildOutcome.REPAIR):
            artifact = final.data.get(_K.ARTIFACT)
            progress = final.data.get(_K.BUILD_PROGRESS)
            warned = progress.get("warnings") if isinstance(progress, dict) else ()
            return self._result(
                EditOutcome.APPLIED,
                final,
                final.ops_applied,
                (),
                rounds,
                started,
                artifact=artifact,
                warnings=_lines(warned),
                inherited=_lines(final.inherited),
            )
        if final.kind == _UNCHANGED:
            return self._result(EditOutcome.UNCHANGED, final, 0, (), rounds, started)
        outcome = EditOutcome.REFUSED if final.kind == _REFUSED else EditOutcome.INVALID
        return self._result(
            outcome,
            final,
            0,
            _lines(final.data.get(_K.VALIDATION_ERRORS)),
            rounds,
            started,
        )

    def _result(
        self,
        outcome: EditOutcome,
        final: _Round | None,
        ops_applied: int,
        errors: tuple[str, ...],
        rounds: int,
        started: float,
        *,
        artifact: Any = None,
        warnings: tuple[str, ...] = (),
        inherited: tuple[str, ...] = (),
    ) -> EditResult:
        applied = outcome is EditOutcome.APPLIED and final is not None
        return EditResult(
            outcome=outcome,
            artifact=artifact if applied and isinstance(artifact, dict) else None,
            spec=final.spec if applied and final is not None else None,
            note=final.note if final is not None else "",
            ops_applied=ops_applied,
            errors=errors,
            rounds_used=rounds,
            seconds=round(self._clock() - started, 1),
            warnings=warnings,
            inherited_errors=inherited if applied else (),
            already=_lines(final.already) if final is not None else (),
            ops_listed=final.ops_listed if final is not None else 0,
        )
