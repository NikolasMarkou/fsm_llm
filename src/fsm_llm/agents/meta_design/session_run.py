"""
``try_run`` of a design session (plan 030aea07, step 11): ``TryMixin``.

``/try`` runs the current draft and shows what happened. The run goes through a ``RunPort`` (an FSM in
process over messages the user typed, a workflow or agent in a killable child process, D-006), never
through the model that edits the draft, and its report is kept with the version it ran: a report of
another version is not shown and cannot be fixed (``fix_run`` of ``session_fix``). No model call is
made by this mixin itself; an FSM run calls the model the FSM is written for, as a person chatting
with it would.

Interface contract
------------------
``try_run(messages=(), inputs=None) -> DesignReply``
  ``messages`` are the user turns of an FSM (at most ``tryrun.MAX_MESSAGES``), ``inputs`` the
  ``KEY=VALUE`` data of a workflow or agent (strings). A draft the checker finds errors in is not run
  (``refused``, plain reason, no port call): fix it first. Otherwise the port of the draft's kind runs
  it (``run_ports[kind]`` when injected, else ``FsmTryPort`` over the session's ``llm_interface`` and
  model for an FSM and ``SubprocessRunPort`` over ``library_dir``, ``executables_dir``, the model and
  ``env_file`` for a workflow or agent, each built on first use) within ``TRY_SECONDS[kind]`` (or
  ``try_seconds``), and the reply is the report as text (kind ``command``; ``refused`` when the port
  refused the request). The report is ``snapshot().run`` while the version it ran is current. A port
  that raises an ``Exception`` anyway becomes an ``error`` report; a ``KeyboardInterrupt`` passes.
``TRY_SECONDS``
  the bound per kind, below the 300 seconds of one monitor request.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .history import DraftVersion
from .reply import DesignReply, ReplyKind
from .run_port import SubprocessRunPort
from .session_surface import NO_DRAFT, _SessionSurface, count
from .tryrun import FsmTryPort, RunPort, RunReport

__all__ = ["TRY_SECONDS", "TryMixin"]

TRY_SECONDS = {"fsm": 120.0, "workflow": 240.0, "agent": 240.0}


class TryMixin(_SessionSurface):
    """``try_run`` of ``DesignSession``."""

    def try_run(
        self,
        messages: Sequence[str] = (),
        inputs: Mapping[str, str] | None = None,
    ) -> DesignReply:
        """Run the current draft and show the report; see the module contract."""
        current = self._history.current
        if current is None:
            return self._reply(NO_DRAFT, ReplyKind.REFUSED)
        refused = self._unrunnable(current)
        if refused is not None:
            return refused
        seconds = (
            self._try_seconds
            if self._try_seconds is not None
            else TRY_SECONDS[current.kind]
        )
        try:
            with self.progress.call("run"):
                report = self._port(current.kind).run(
                    current.kind,
                    current.artifact,
                    name=self._loaded_name or self._last_saved or "draft",
                    messages=tuple(messages),
                    inputs=dict(inputs) if inputs else None,
                    max_seconds=seconds,
                )
        except Exception as e:  # a port must not raise; one that does is a report
            report = RunReport.errored(current.kind, f"{type(e).__name__}: {e}")
        self._run = (current, report)
        kind = ReplyKind.REFUSED if report.status == "refused" else ReplyKind.COMMAND
        return self._reply(report.render(), kind)

    def _unrunnable(self, current: DraftVersion) -> DesignReply | None:
        """The refusal for a draft the checker finds errors in (it is not run), else ``None``;
        shared by ``try_run`` and ``try_auto``."""
        check = self._check_of(current)
        if check.is_valid:
            return None
        return self._reply(
            f"The draft has {count(len(check.errors), 'error')}, so it is not run: "
            "fix them first (/check lists them, /fix all repairs them).",
            ReplyKind.REFUSED,
        )

    def _port(self, kind: str) -> RunPort:
        """The port that runs a draft of ``kind``: the injected one, else a default built once."""
        injected = self.run_ports.get(kind)
        if injected is not None:
            return injected
        built = self._default_ports.get(kind)
        if built is None:
            model: Any = self._agent.meta_config.model or None
            if kind == "fsm":
                built = FsmTryPort(self._llm, model=model)
            else:
                built = SubprocessRunPort(
                    library_dir=self._library_dir,
                    extra_executables_dir=self.executables_dir,
                    model=model,
                    env_file=self._env_file,
                )
            self._default_ports[kind] = built
        return built
