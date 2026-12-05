"""
Run feedback of a draft: ``RunReport``, the ``RunPort`` protocol and ``FsmTryPort`` (plan 030aea07).

``/try`` runs the draft and tells the user what happened. An FSM runs IN PROCESS here over messages
the user typed (``fsm_llm.simulation.play``, each turn under message source ``simulator``); a
workflow or an agent runs in a child process (``run_port.SubprocessRunPort``). Both return one
``RunReport`` and neither raises: every failure is a report with status ``error``, ``refused`` or
``timeout`` (D-006).

Interface contract
------------------
``RunReport``
  a frozen record. ``kind`` (``fsm``, ``workflow``, ``agent``), ``status`` (``ok``, ``failed``,
  ``error``, ``timeout``, ``refused``), ``seconds``, ``reason`` (a plain clause), ``error`` (plain
  text, set for ``error``, ``timeout`` and ``refused``), ``model``, and then, for an FSM, ``greeting``,
  ``turns`` (``TurnRecord(message, reply, state, keys)``: what the user typed, what came back, the
  state after the turn and the NAMES of the public data keys the turn wrote), ``states`` (visited, in
  order), ``final_state``, ``terminal`` (the conversation ended) and ``data`` (the final public
  data as ``(key, text)`` pairs); for an executable, ``outputs`` (public ``(key, text)`` pairs)
  and ``answer``. Every text field is control-stripped, defanged (``[ ] < >`` and backticks) and
  capped when the report is built, so a report built by hand is as safe as one a port built, and a
  key that is internal-prefixed or secret-looking is dropped by ``public_data``.
  ``render(cap)`` is the plain text of the chat (a cut drops turn lines into one ``and K more`` line and
  keeps the ``States`` and ``Data`` lines), ``digest(cap)`` one paragraph for ``/fix run``
  (still data: the caller fences it), ``as_dict()`` is JSON-ready for the monitor.
``RunPort``
  ``run(kind, document, *, name, messages=(), inputs=None, max_seconds) -> RunReport``. NEVER raises
  an ``Exception`` (a ``KeyboardInterrupt`` passes after the port cleaned up). ``name`` is for
  display; ``messages`` are the typed turns of an FSM (at most ``MAX_MESSAGES``); ``inputs`` are
  the ``KEY=VALUE`` texts of a workflow or an agent (data, never instructions).
``FsmTryPort(llm_interface=None, model=None)``
  runs an FSM definition in process. ``llm_interface`` is used as given (tests pass a scripted double);
  without one a ``LiteLLMInterface`` is built for ``llm.resolve_model(model)`` (no built-in model:
  a missing one is an ``error`` report). A definition holding a ``call`` or a ``synthesize`` state
  is refused up front (the engine has no executor for it here, as for ``fsm-llm``, D-034 and D-035
  of plan 276ef57a), and so is one whose role names a connection (a try has no role catalog: it
  runs with the one model it was given, so a role with only a persona, instructions or a scope
  runs and shows its persona, and a role with a ``model`` is refused with the role and the
  connection named; plan 32019baf step 31). The bound ``max_seconds`` is read between turns: a model call in flight is not
  cut (a limit of running in process; a workflow or an agent runs killable, in a child).

``validate_request`` is the one rule both ports apply to a request, so they refuse the same things.
"""

from __future__ import annotations

import copy
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from fsm_llm.constants import has_internal_prefix, is_forbidden_context_entry
from fsm_llm.core.definitions import MissingExecutorError
from fsm_llm.engine.api.conversation import API
from fsm_llm.llm import LiteLLMInterface, LLMInterface, resolve_model
from fsm_llm.simulation import play

from .checks import KINDS, plain

__all__ = [
    "MAX_MESSAGES",
    "STATUSES",
    "FsmTryPort",
    "RunPort",
    "RunReport",
    "TurnRecord",
    "public_data",
    "validate_request",
]

STATUSES = ("ok", "failed", "error", "timeout", "refused")
MAX_MESSAGES = 12
MAX_MESSAGE_CHARS = 2000
MAX_INPUTS = 20
MAX_INPUT_CHARS = 4000
MAX_SECONDS = 3600.0

_TEXT = 300
_ANSWER = 600
_ERROR = 400
_KEY = 60
_VALUE = 200
_ENTRIES = 30
_STATES = MAX_MESSAGES + 1
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")

_NO_EXECUTOR = {
    "call": (
        "a call state hands the conversation to another executable, so the typed messages "
        "would drive it; run that executable with fsm-llm-run"
    ),
    "synthesize": (
        "a synthesize state needs a SynthesizeExecutor that a design session does not have; "
        "run it from Python with API(executors=...) or in the monitor with a library"
    ),
    "role": (
        "a try has no role catalog and runs with the base model only; run the FSM where "
        "the catalog is (the monitor started with --roles FILE, or API(roles=) from Python), "
        "or take the model off the role to try its persona here"
    ),
}


def _value_text(value: object) -> str:
    """One value as a short plain text: a string as it is, anything else as compact JSON."""
    if isinstance(value, str):
        return plain(value, _VALUE)
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError, RecursionError):
        text = repr(value)[: _VALUE * 2]
    return plain(text, _VALUE)


def public_data(data: object) -> tuple[tuple[str, str], ...]:
    """The public entries of a context as ``(key, text)`` pairs, capped.

    A key that is internal-prefixed (``fsm_llm.constants.has_internal_prefix``) or an entry that is
    secret-looking (``is_forbidden_context_entry``, key AND value) is dropped, never shown masked.
    A non-mapping gives ``()``.
    """
    if not isinstance(data, Mapping):
        return ()
    out: list[tuple[str, str]] = []
    for key, value in data.items():
        if not isinstance(key, str) or has_internal_prefix(key):
            continue
        if is_forbidden_context_entry(key, value):
            continue
        out.append((plain(key, _KEY), _value_text(value)))
        if len(out) >= _ENTRIES:
            break
    return tuple(out)


def _written(before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[str, ...]:
    """The public key NAMES that are new or changed from ``before`` to ``after``."""
    names: list[str] = []
    for key, value in after.items():
        if not isinstance(key, str):
            continue
        try:
            changed = key not in before or bool(before[key] != value)
        except Exception:  # an object with a broken ``!=`` counts as changed
            changed = True
        if changed and public_data({key: value}):
            names.append(plain(key, _KEY))
    return tuple(names[:_ENTRIES])


@dataclass(frozen=True)
class TurnRecord:
    """One played turn: what was typed, the reply, the state after it, the data keys it wrote."""

    message: str
    reply: str
    state: str
    keys: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "message", plain(self.message, _TEXT))
        object.__setattr__(self, "reply", plain(self.reply, _TEXT))
        object.__setattr__(self, "state", plain(self.state, _KEY))
        object.__setattr__(
            self, "keys", tuple(plain(k, _KEY) for k in self.keys[:_ENTRIES])
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "message": self.message,
            "reply": self.reply,
            "state": self.state,
            "keys": list(self.keys),
        }


def _pairs(rows: object, value_cap: int) -> tuple[tuple[str, str], ...]:
    out: list[tuple[str, str]] = []
    for row in rows if isinstance(rows, (tuple, list)) else ():
        if isinstance(row, (tuple, list)) and len(row) == 2:
            out.append((plain(row[0], _KEY), plain(row[1], value_cap)))
        if len(out) >= _ENTRIES:
            break
    return tuple(out)


@dataclass(frozen=True)
class RunReport:
    """What one try showed; see the module contract. Text fields are plain by construction."""

    kind: str
    status: str
    seconds: float = 0.0
    reason: str = ""
    error: str = ""
    model: str = ""
    greeting: str = ""
    turns: tuple[TurnRecord, ...] = ()
    states: tuple[str, ...] = ()
    final_state: str = ""
    terminal: bool = False
    data: tuple[tuple[str, str], ...] = ()
    outputs: tuple[tuple[str, str], ...] = ()
    answer: str = ""
    # a plain flag the child's output was cut at the cap (executables only)
    cut: bool = field(default=False, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {self.status!r}")
        seconds = self.seconds if isinstance(self.seconds, (int, float)) else 0.0
        if not math.isfinite(seconds) or seconds < 0:
            seconds = 0.0
        object.__setattr__(self, "seconds", round(float(seconds), 1))
        for name, cap in (
            ("reason", _TEXT),
            ("error", _ERROR),
            ("model", 80),
            ("greeting", _TEXT),
            ("final_state", _KEY),
            ("answer", _ANSWER),
        ):
            object.__setattr__(self, name, plain(getattr(self, name), cap))
        object.__setattr__(self, "turns", tuple(self.turns[:MAX_MESSAGES]))
        object.__setattr__(
            self, "states", tuple(plain(s, _KEY) for s in self.states[:_STATES])
        )
        object.__setattr__(self, "data", _pairs(self.data, _VALUE))
        object.__setattr__(self, "outputs", _pairs(self.outputs, _VALUE))

    # -- builders --------------------------------------------------------------------------

    @classmethod
    def refused(cls, kind: str, reason: str) -> RunReport:
        """A request that was not run, with the plain reason."""
        return cls(kind=kind, status="refused", error=reason)

    @classmethod
    def errored(
        cls, kind: str, error: str, seconds: float = 0.0, *, status: str = "error"
    ) -> RunReport:
        """A run that could not give a result (``error``, or ``timeout`` when ``status`` says so)."""
        return cls(kind=kind, status=status, seconds=seconds, error=error)

    # -- views -----------------------------------------------------------------------------

    @property
    def is_ok(self) -> bool:
        return self.status == "ok"

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready: every field, the pairs as ``{key: text}`` objects."""
        return {
            "kind": self.kind,
            "status": self.status,
            "seconds": self.seconds,
            "reason": self.reason,
            "error": self.error,
            "model": self.model,
            "greeting": self.greeting,
            "turns": [t.as_dict() for t in self.turns],
            "states": list(self.states),
            "final_state": self.final_state,
            "terminal": self.terminal,
            "data": dict(self.data),
            "outputs": dict(self.outputs),
            "answer": self.answer,
        }

    def _headline(self) -> str:
        what = {"ok": "ran", "failed": "ended failed"}.get(self.status, self.status)
        text = f"The {self.kind} try {what}"
        if self.reason:
            text += f" ({self.reason})"
        if self.seconds:
            text += f" in {self.seconds} s"
        if self.model:
            text += f" with {self.model}"
        return text + "."

    def render(self, cap: int = 2000) -> str:
        """The report as plain text for the chat, at most ``cap`` characters; extra lines become
        one ``and K more`` line. Every line is already defanged."""
        head: list[str] = [self._headline()]
        if self.error:
            head.append(f"Problem: {self.error}")
        body: list[str] = []
        tail: list[
            str
        ] = []  # what a cut keeps: the states and the data are what a reader needs most
        if self.kind == "fsm":
            if self.greeting:
                body.append(f"Greeting: {self.greeting}")
            for i, t in enumerate(self.turns, 1):
                wrote = f" (wrote {', '.join(t.keys)})" if t.keys else ""
                body.append(f"{i}. you: {t.message}")
                body.append(f"   reply: {t.reply or '(no reply)'}")
                body.append(f"   state: {t.state}{wrote}")
            if self.states:
                end = "ended" if self.terminal else "not ended"
                tail.append(
                    f"States: {' -> '.join(self.states)} (final {self.final_state or '?'}, {end})"
                )
            if self.data:
                tail.append("Data: " + "; ".join(f"{k}={v}" for k, v in self.data))
        else:
            for k, v in self.outputs:
                body.append(f"Output {k}: {v}")
            if self.answer:
                body.append(f"Answer: {self.answer}")
        lines = list(head)
        used = sum(len(x) + 1 for x in lines)
        room = cap - 40 - sum(len(x) + 1 for x in tail)
        for i, line in enumerate(body):
            if used + len(line) + 1 > room:
                lines.append(f"and {len(body) - i} more")
                break
            lines.append(line)
            used += len(line) + 1
        lines.extend(tail)
        return "\n".join(lines)[:cap]

    def digest(self, cap: int = 600) -> str:
        """One plain paragraph of the report, at most ``cap`` characters, for ``/fix run``.

        It is DATA that a caller puts inside its own fence; it holds no instruction of ours and
        every text in it passed through ``plain``."""
        parts = [self._headline()]
        if self.error:
            parts.append(f"Problem: {self.error}")
        if self.kind == "fsm":
            if self.states:
                end = "ended" if self.terminal else "did not end"
                parts.append(
                    f"States visited: {', '.join(self.states)}; final {self.final_state or '?'}, {end}."
                )
            if self.data:
                parts.append(
                    "Data: " + "; ".join(f"{k}={v}" for k, v in self.data) + "."
                )
            last = next((t.reply for t in reversed(self.turns) if t.reply), "")
            if last:
                parts.append(f"Last reply: {last}")
        else:
            if self.outputs:
                parts.append(
                    "Outputs: " + "; ".join(f"{k}={v}" for k, v in self.outputs) + "."
                )
            if self.answer:
                parts.append(f"Answer: {self.answer}")
        return plain(" ".join(parts), cap)


class RunPort(Protocol):
    """The seam a design session runs a draft through; see the module contract."""

    def run(
        self,
        kind: str,
        document: Any,
        *,
        name: str,
        messages: Sequence[str] = (),
        inputs: Mapping[str, str] | None = None,
        max_seconds: float,
    ) -> RunReport: ...


def validate_request(
    kind: str,
    document: object,
    *,
    messages: object = (),
    inputs: object = None,
    max_seconds: object = 1.0,
) -> str:
    """The plain reason a request is refused, ``""`` when it is acceptable. Never raises.

    ``kind`` is one of ``KINDS``; ``document`` a JSON object; ``max_seconds`` a finite number in
    ``(0, MAX_SECONDS]``; ``messages`` (an FSM) at most ``MAX_MESSAGES`` non-blank strings of at most
    ``MAX_MESSAGE_CHARS``; ``inputs`` at most ``MAX_INPUTS`` entries with identifier keys that are not
    internal-prefixed and string values of at most ``MAX_INPUT_CHARS``.
    """
    if kind not in KINDS:
        return f"unknown kind {plain(kind, 40)!r}"
    if not isinstance(document, dict):
        return "the draft is not a JSON object"
    if (
        isinstance(max_seconds, bool)
        or not isinstance(max_seconds, (int, float))
        or not math.isfinite(max_seconds)
        or not 0 < max_seconds <= MAX_SECONDS
    ):
        return f"max_seconds must be a number above 0 and at most {int(MAX_SECONDS)}"
    if kind == "fsm":
        if not isinstance(messages, (list, tuple)):
            return "the messages are not a list"
        if len(messages) > MAX_MESSAGES:
            return f"at most {MAX_MESSAGES} messages can be played, got {len(messages)}"
        for m in messages:
            if not isinstance(m, str) or not m.strip():
                return "every message must be a non-blank string"
            if len(m) > MAX_MESSAGE_CHARS:
                return f"a message is over {MAX_MESSAGE_CHARS} characters"
    if inputs is None:
        return ""
    if not isinstance(inputs, Mapping):
        return "the inputs are not a mapping"
    if len(inputs) > MAX_INPUTS:
        return f"at most {MAX_INPUTS} inputs are accepted"
    for key, value in inputs.items():
        if not isinstance(key, str) or not _KEY_RE.fullmatch(key):
            return "an input name is a letter or underscore followed by letters, digits or underscores"
        if has_internal_prefix(key):
            return f"input {plain(key, _KEY)!r} is an internal name"
        if not isinstance(value, str) or len(value) > MAX_INPUT_CHARS:
            return f"input {plain(key, _KEY)!r} must be a text of at most {MAX_INPUT_CHARS} characters"
    return ""


class FsmTryPort:
    """Run an FSM definition in process over typed messages; see the module contract."""

    def __init__(
        self,
        llm_interface: LLMInterface | None = None,
        *,
        model: str | None = None,
    ) -> None:
        self._llm = llm_interface
        self._model = model

    def run(
        self,
        kind: str,
        document: Any,
        *,
        name: str = "",
        messages: Sequence[str] = (),
        inputs: Mapping[str, str] | None = None,
        max_seconds: float,
    ) -> RunReport:
        """Run the draft; see the module contract. Never raises an ``Exception``."""
        started = time.monotonic()
        try:
            return self._run(kind, document, messages, inputs, max_seconds, started)
        except Exception as exc:
            shown = kind if kind in KINDS else "fsm"
            return RunReport.errored(
                shown,
                f"{type(exc).__name__}: {exc}",
                time.monotonic() - started,
            )

    def _run(
        self,
        kind: str,
        document: Any,
        messages: Sequence[str],
        inputs: Mapping[str, str] | None,
        max_seconds: float,
        started: float,
    ) -> RunReport:
        refusal = validate_request(
            kind, document, messages=messages, inputs=inputs, max_seconds=max_seconds
        )
        if kind != "fsm" and not refusal:
            refusal = f"a {kind} runs in a child process, not in process"
        if refusal:
            return RunReport.refused(kind if kind in KINDS else "fsm", refusal)
        llm = self._llm
        if llm is None:
            llm = LiteLLMInterface(model=resolve_model(self._model))
        model = plain(getattr(llm, "model", "") or "", 80)
        definition = copy.deepcopy(document)
        context = dict(inputs or {})
        held: list[MissingExecutorError] = []
        api_box: list[API] = []
        snapshots: list[dict[str, Any]] = []
        timed_out: list[bool] = []

        def make_api() -> API:
            try:
                api = API.from_definition(definition, llm_interface=llm)
            except MissingExecutorError as exc:
                held.append(exc)
                raise
            api_box.append(api)
            return api

        def stop() -> bool:
            # ``play`` calls this before each turn, so the data now is the data AFTER the last one
            try:
                api = api_box[0]
                ids = api.list_active_conversations()
                snapshots.append(dict(api.get_data(ids[0])) if len(ids) == 1 else {})
            except Exception:
                snapshots.append(dict(snapshots[-1]) if snapshots else {})
            if time.monotonic() - started > max_seconds:
                timed_out.append(True)
                return True
            return False

        trial = play(make_api, context, list(messages), stop=stop)
        seconds = time.monotonic() - started
        # DECISION plan-2026-12-04T145454-32019baf/D-018
        # a try has no role catalog, so a design whose role names a connection is
        # REFUSED here, naming the role and what it needs, never run on the base model as if the role
        # held. Do NOT build a catalog for a try and do NOT drop the refusal to "try anyway": the result
        # would show the behaviour of the wrong model.
        if held and (role := (held[0].details or {}).get("role")) is not None:
            needs = held[0].details.get("needs", "a name")
            name = held[0].details.get("name", "?")
            return RunReport.refused(
                "fsm",
                f"this design has role '{plain(role, _KEY)}' that names {plain(needs, _KEY)} "
                f"'{plain(name, _KEY)}': {_NO_EXECUTOR['role']}",
            )
        if held:
            exc = held[0]
            why = _NO_EXECUTOR.get(exc.kind or "", "it has no executor here")
            where = f" ('{plain(exc.state_id, _KEY)}')" if exc.state_id else ""
            return RunReport.refused(
                "fsm", f"this FSM has a '{exc.kind}' state{where}: {why}"
            )
        if trial.error:
            # A turn that failed was rolled back and ``trial.context`` was never read: the data
            # the run had is the snapshot ``stop`` took before the turn that failed (L5), so the
            # turns before it keep the keys they wrote and the report holds their data.
            sequence = [dict(s) for s in snapshots[: trial.turns_sent + 1]]
            final = dict(sequence[-1]) if sequence else {}
        else:
            sequence = [*snapshots[: trial.turns_sent], dict(trial.context)]
            final = dict(trial.context)
        turns: list[TurnRecord] = []
        for t in range(1, trial.turns_sent + 1):
            turns.append(
                TurnRecord(
                    message=messages[t - 1],
                    reply=trial.responses[t] if t < len(trial.responses) else "",
                    state=trial.visited_states[t]
                    if t < len(trial.visited_states)
                    else "",
                    keys=_written(sequence[t - 1], sequence[t])
                    if t < len(sequence)
                    else (),
                )
            )
        if trial.error:
            status, error = "error", trial.error
        elif timed_out:
            status = "timeout"
            error = f"the time bound of {max_seconds:g} s was spent between turns"
        else:
            status, error = "ok", ""
        return RunReport(
            kind="fsm",
            status=status,
            seconds=seconds,
            reason=trial.close_error or "",
            error=error,
            model=model,
            greeting=trial.responses[0] if trial.responses else "",
            turns=tuple(turns),
            states=tuple(trial.visited_states),
            final_state=trial.final_state
            or (trial.visited_states[-1] if trial.visited_states else ""),
            terminal=trial.ended,
            data=public_data(final),
        )
