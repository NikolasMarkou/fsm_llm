"""
``try_auto`` of a design session (plan 030aea07, step 20): ``AutoMixin``.

``/try auto`` runs the current FSM against model-simulated users: ONE call to the scenario writer
(``fsm_llm.simulation.write_scenarios``, purpose ``simulate``; a second one only when the first gave
no usable script and came back within 45 s) for up to ``count`` short user scripts,
then each script played on the draft through the SAME run port a typed ``/try`` uses (``FsmTryPort``:
``fsm_llm.simulation.play``, each turn under message source ``simulator``). The result is one
``AutoReport`` kept with its version like a typed try's report. No model judges a script: the summary
is computed by code (``auto.build_report``).

Interface contract
------------------
``try_auto(count=AUTO_DEFAULT) -> DesignReply``
  FSM drafts only (a workflow or an agent has no user to simulate: ``refused`` with a plain line). No
  draft, a draft the checker finds errors in, a ``count`` outside 1 to ``AUTO_MAX``, a scenario writer
  that gave no usable script in either call (an outage or an unreadable answer: ``write_scenarios`` cannot tell them
  apart) and a port that refuses the draft (a ``call`` or ``synthesize`` state) are ``refused`` with
  no change and no kept report. Otherwise the reply is ``command`` and its text is the report as text
  and a cost line: ``W + K`` model sessions (W writer calls, 1 or 2, and K played conversations) and
  the seconds.
  The total time is ``AUTO_SECONDS`` (or ``try_seconds`` of the session) for the writer and the plays
  together; each script gets an equal share of what is left when it starts, among the scripts that
  can still get ``_MIN_PLAY_SECONDS`` each (cut between turns, as a typed try is); a script that
  does not fit is counted as ``skipped``, never played into a time bound (D-046). A script that errors is
  its own ``error`` row and the others still run. A model that is not configured raises
  ``ModelNotConfiguredError`` as an edit does; a ``KeyboardInterrupt`` passes and keeps nothing.
  The report is ``snapshot().run`` while the version it ran is current; ``fix_run`` after it fixes the
  FIRST script that errored (a timeout alone is the try's own bound and is not fixed: D-046), by the
  one change text a typed try's failure makes (``session_fix.run_change``), never with the text
  a simulated user typed.
"""

from __future__ import annotations

import time
from typing import Any

from fsm_llm.simulation import write_scenarios

from .auto import (
    AUTO_DEFAULT,
    AUTO_KINDS,
    AUTO_SECONDS,
    AUTO_TURN_CHARS,
    AUTO_TURNS,
    AutoReport,
    ScriptRun,
    auto_prompt,
    auto_system,
    build_report,
    count_refusal,
    shortest_route,
)
from .history import DraftVersion
from .reply import DesignReply, ReplyKind
from .session_surface import NO_DRAFT, _SessionSurface
from .tryrun import RunPort, RunReport

__all__ = ["AutoMixin"]

_MIN_PLAY_SECONDS = 5.0
_REPLY_CHARS = 7000
_WRITER_TRIES = 2
_RETRY_WITHIN_SECONDS = 45.0
_NO_USER = (
    "Simulated users are for an FSM, which talks to a user. A {kind} has no user to simulate: "
    "/try KEY=VALUE | KEY=VALUE runs it with inputs you give."
)
_NO_SCRIPTS = (
    "The model wrote no usable user scripts (it could not be reached, or its answer was not "
    "a list of scripts). Nothing was run and the draft is unchanged."
)


class AutoMixin(_SessionSurface):
    """``try_auto`` of ``DesignSession``."""

    def try_auto(self, count: int = AUTO_DEFAULT) -> DesignReply:
        """Run the draft against model-written user scripts; see the module contract."""
        current = self._history.current
        if current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        if current.kind != "fsm":
            return self._reply(_NO_USER.format(kind=current.kind), ReplyKind.REFUSED)
        wrong = count_refusal(count)
        if wrong:
            return self._reply(wrong, ReplyKind.REFUSED)
        refused = self._unrunnable(current)
        if refused is not None:
            return refused
        with self.progress.call("write"):  # one call: its seconds are the whole try's
            return self._auto_run(current, count)

    def _auto_run(self, current: DraftVersion, count: int) -> DesignReply:
        """The writer call and the plays of ``try_auto`` (a refused draft was turned away)."""
        # DECISION plan-2026-11-30T235344-030aea07/D-027
        # The simulated users are model-written TEXT played as typed messages: the writer is called
        # once through `write_scenarios` (purpose `simulate`; twice only when the first call gave no
        # usable script, see `_write_scripts`), each script is played through the
        # SAME run port a typed /try uses, and the verdict is code's (`auto.build_report`: endings,
        # visited and never reached states). Do NOT add a `Simulator` or a judge here (its roles rule
        # exists to keep a judge apart from the executor and nothing here judges; a stopped trial is
        # dropped there, while a try must show a timed out script as data), do NOT let a model say
        # whether a script passed, and do NOT put what a simulated user typed into /fix run or a
        # requirement (model text outside the data fences, the D-018 leak).
        total = self._try_seconds if self._try_seconds is not None else AUTO_SECONDS
        started = time.monotonic()
        scripts, writer_calls = self._write_scripts(current, count, started)
        if not scripts:
            return self._reply(_NO_SCRIPTS, ReplyKind.REFUSED)
        name = self._loaded_name or self._last_saved or "draft"
        port = self._port("fsm")
        runs: list[ScriptRun] = []
        skipped = 0
        for index, script in enumerate(scripts):
            left = total - (time.monotonic() - started)
            # DECISION plan-2026-11-30T235344-030aea07/D-046
            # A script gets an equal share of the time left AMONG THE SCRIPTS THAT CAN STILL
            # START, and every script that runs gets at least ``_MIN_PLAY_SECONDS``: with less
            # time than the floor times the scripts left, the ones that do not fit are SKIPPED
            # (counted), not played into the time bound and reported as timeouts the draft
            # did not cause. Do NOT divide ``left`` by every script left "to be fair".
            slots = min(len(scripts) - index, int(left // _MIN_PLAY_SECONDS))
            if slots < 1:
                skipped = len(scripts) - index
                break
            self.progress.stage("run", k=index + 1, n=len(scripts), word="script")
            report = self._play(
                port, current.artifact, name, script["turns"], left / slots
            )
            if report.status == "refused":
                return self._reply(report.render(), ReplyKind.REFUSED)
            runs.append(ScriptRun(index + 1, script["kind"], report))
        auto = build_report(
            list(current.artifact.get("states", {})),
            runs,
            asked=count,
            writer_calls=writer_calls,
            written=len(scripts),
            skipped=skipped,
            seconds=time.monotonic() - started,
        )
        self._run = (current, auto)
        return self._reply(_told(auto), ReplyKind.COMMAND)

    def _write_scripts(
        self, current: DraftVersion, count: int, started: float
    ) -> tuple[list[dict[str, Any]], int]:
        """The scripts the writer gave and how many writer calls it took: one, and a second only
        when the first gave none and came back soon (the 27b sometimes drops a closing bracket or
        runs on, and a second try costs seconds, never a played conversation)."""
        config = self._agent.meta_config
        llm = self._model()
        user = auto_prompt(
            self._ask_draft(current),
            current.requirements,
            shortest_route(current.artifact),
        )
        calls = 0
        scripts: list[dict[str, Any]] = []
        while not scripts and calls < _WRITER_TRIES:
            if calls and time.monotonic() - started > _RETRY_WITHIN_SECONDS:
                break
            calls += 1
            scripts = write_scenarios(
                llm,
                system=auto_system(count),
                user=user,
                kinds=AUTO_KINDS,
                max_scenarios=count,
                max_turns=AUTO_TURNS,
                turn_chars=AUTO_TURN_CHARS,
                max_tokens=config.max_tokens,
            )
        return scripts, calls

    @staticmethod
    def _play(
        port: RunPort, artifact: Any, name: str, turns: list[str], seconds: float
    ) -> RunReport:
        """One script on the port; a port that raises anyway is an ``error`` report."""
        try:
            return port.run(
                "fsm", artifact, name=name, messages=tuple(turns), max_seconds=seconds
            )
        except Exception as e:  # a port must not raise; one that does is a report
            return RunReport.errored("fsm", f"{type(e).__name__}: {e}")


def _told(auto: AutoReport) -> str:
    """The reply text: the report and what it cost, said plainly."""
    ran = len(auto.scripts)
    writer = (
        "1 model call"
        if auto.writer_calls == 1
        else f"{auto.writer_calls} model calls (the first gave no usable script)"
    )
    cost = (
        f"Cost: {writer} to write the scripts and {ran} conversation"
        f"{'' if ran == 1 else 's'} with the draft ({auto.writer_calls + ran} model "
        f"sessions), {auto.seconds:.0f} s. The scripts were written by the model: a script "
        "that stops early only means its messages ran out."
    )
    return f"{auto.render(_REPLY_CHARS)}\n\n{cost}"
