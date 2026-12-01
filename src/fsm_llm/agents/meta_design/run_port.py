"""
``SubprocessRunPort``: try a workflow or an agent draft in a child process (plan 030aea07, D-006).

``run_cli``, ``runner`` and ``__main__`` are leaf entry modules no module imports, and a thread
cannot be cancelled, so the run goes through the command line instead: the draft is written into a
TEMPORARY library (beside copies of the real library's executables, so a draft that names the user's
own documents resolves) and ``python -m fsm_llm.run_cli NAME --library TMP --json`` runs it. The
process is killable and its temporary library is removed in every case. The user's own library is read
and never written: only ``/save`` writes.

Interface contract
------------------
``SubprocessRunPort(*, library_dir=None, extra_executables_dir=None, python=sys.executable,
model=None, env_file=None, grace_seconds=15.0, max_output_bytes=262144, popen=subprocess.Popen,
kill_group=<default>)``
  ``library_dir`` is the real library (its ``executables`` folder is copied, never changed);
  ``extra_executables_dir`` the ``--executables`` directory of the build (copied first, so it wins an
  id the library shares). ``model`` and ``env_file`` are handed to the child as ``--model`` and
  ``--env-file`` (no built-in model: the child refuses without one and that is an ``error`` report).
  ``popen`` and ``kill_group`` are seams for tests: ``popen`` is called as ``subprocess.Popen`` is
  (it must give ``stdout`` and ``stderr`` binary streams, ``wait(timeout)``, ``kill()`` and ``pid``),
  ``kill_group(pid)`` kills the process group on POSIX (a no-op on Windows).
``run(kind, document, *, name, messages=(), inputs=None, max_seconds) -> RunReport``
  ``kind`` is ``workflow`` or ``agent`` (an FSM runs in process: ``FsmTryPort``). The child gets
  ``--max-seconds max_seconds`` and the port waits ``max_seconds + grace_seconds`` (the budget is read
  between steps, so a step in flight finishes first), then KILLS the child and its group and reaps it:
  status ``timeout``. The child's stdin is closed; stdout and stderr are drained so a chatty child
  never blocks, and only the LAST bytes of each are kept: ``max_output_bytes`` of stderr and
  ``_STDOUT_FACTOR`` (4) times that of stdout, where the one-line JSON report is (a report longer
  than that cannot be read whole and is an ``error`` that says it was cut). The report is read from the
  last JSON object on stdout (log noise before it is ignored); no report, garbage, a status that is not a
  ``core.codes.Status`` value or a non-zero exit with no report is status ``error`` with a plain
  excerpt of stderr; a report whose status is another ``Status`` than ``ok`` (``failed``, ``aborted``,
  ``running``, ``abstained``) is ``failed``; ``ok`` needs a report that says ``ok`` AND exit code 0.
  Never raises an ``Exception``; a ``KeyboardInterrupt`` kills the child and cleans up first.
  Inputs are data: ``--input KEY=VALUE`` pairs after ``validate_request``.

Windows: the child starts in a new process group, the kill is ``Popen.kill``, files are written
as UTF-8 and the cleanup of the temporary directory retries a refused removal. A grandchild of the
child is not killed there (a named limit; the child starts none of its own).
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from fsm_llm.core.codes import Status
from fsm_llm.core.executable_library import executables_dir
from fsm_llm.core.fsm_library import LibraryError
from fsm_llm.engine.executables.registry import MAX_DOCUMENT_BYTES
from fsm_llm.logging import logger

from .checks import plain
from .tryrun import RunReport, public_data, validate_request

__all__ = ["SubprocessRunPort"]

MAX_COPIED_FILES = 500
MAX_COPIED_BYTES = 16 * 1024 * 1024
_READ_CHUNK = 65536
_DEFAULT_OUTPUT_BYTES = 256 * 1024
_REAP_SECONDS = 5.0
_JOIN_SECONDS = 5.0
_CLEANUP_ATTEMPTS = 6
_CLEANUP_PAUSE = 0.2
_JSON_LINES = 50
_STATUS_OK = "ok"
_STATUSES = frozenset(s.value for s in Status)
_STDOUT_FACTOR = 4  # the report line is on stdout: it gets a room of its own


def _kill_process_group(pid: int) -> None:
    """SIGKILL the process group ``pid`` leads (POSIX only; a no-op elsewhere, errors ignored)."""
    if sys.platform == "win32" or not isinstance(pid, int) or pid <= 1:
        return
    try:
        os.killpg(pid, signal.SIGKILL)
    except (OSError, ProcessLookupError):
        pass


class _Drain:
    """Read a binary stream to its end on a daemon thread, keeping only the LAST ``cap`` bytes.

    Interface contract: ``_Drain(stream, cap)`` starts at once; ``join(timeout)`` waits for the end of
    the stream; ``data`` is at most ``cap`` bytes (the tail), ``total`` the bytes seen and ``cut``
    whether any were dropped. A broken stream ends the thread with what it had.
    """

    def __init__(self, stream: Any, cap: int) -> None:
        self._stream = stream
        self._cap = max(1, cap)
        self.data = bytearray()
        self.total = 0
        self.cut = False
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()

    def _pump(self) -> None:
        try:
            while True:
                chunk = self._stream.read(_READ_CHUNK)
                if not chunk:
                    return
                self.total += len(chunk)
                self.data += chunk
                if len(self.data) > self._cap:
                    del self.data[: len(self.data) - self._cap]
                    self.cut = True
        except (OSError, ValueError):  # the pipe was closed under the reader
            return

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)

    def text(self) -> str:
        return bytes(self.data).decode("utf-8", errors="replace")


def _last_json_object(text: str) -> dict[str, Any] | None:
    """The last JSON object on ``text``: the whole text, else the last lines that are one."""
    try:
        whole = json.loads(text)
        if isinstance(whole, dict):
            return whole
    except (ValueError, RecursionError):
        pass
    for line in reversed(text.splitlines()[-_JSON_LINES:]):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                found = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(found, dict):
                return found
    return None


def _tail(text: str, cap: int) -> str:
    """The last ``cap`` characters of ``text`` as one plain line."""
    return plain(text[-4 * cap :], 4 * cap)[-cap:]


def _remove_tree(path: Path) -> None:
    """Remove a temporary directory; a refused removal (Windows holds a file for a moment) is
    retried, and a removal that never works is one warning, never an exception."""
    for attempt in range(_CLEANUP_ATTEMPTS):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            if attempt + 1 < _CLEANUP_ATTEMPTS:
                time.sleep(_CLEANUP_PAUSE)
    logger.warning(f"design try: could not remove the temporary library {path.name}")


def _copy_documents(source: Path, target: Path, budget: dict[str, int]) -> str:
    """Copy the ``*.json`` regular files of ``source`` into ``target`` (never over a name that
    exists there, never a symbolic link). ``budget`` counts files and bytes across calls. Returns a
    plain reason when a limit is hit, else ``""``."""
    try:
        names = sorted(
            (p for p in source.iterdir() if p.suffix.lower() == ".json"),
            key=lambda p: p.name,
        )
    except OSError as exc:
        return f"cannot read {plain(source.name, 60)}: {plain(str(exc), 120)}"
    for entry in names:
        try:
            if entry.is_symlink() or not entry.is_file():
                continue
            size = entry.stat().st_size
        except OSError:
            continue
        if size > MAX_DOCUMENT_BYTES:
            continue  # the child's registry skips it too
        budget["files"] += 1
        budget["bytes"] += size
        if budget["files"] > MAX_COPIED_FILES or budget["bytes"] > MAX_COPIED_BYTES:
            return (
                f"the library is too large to copy for a try (over {MAX_COPIED_FILES} files "
                f"or {MAX_COPIED_BYTES // (1024 * 1024)} MiB)"
            )
        destination = target / entry.name
        if destination.exists():
            continue
        try:
            destination.write_bytes(entry.read_bytes())
        except OSError:
            continue
    return ""


class SubprocessRunPort:
    """Try a workflow or an agent draft through ``fsm-llm-run`` in a child; see the module contract."""

    def __init__(
        self,
        *,
        library_dir: str | os.PathLike[str] | None = None,
        extra_executables_dir: str | os.PathLike[str] | None = None,
        python: str = sys.executable,
        model: str | None = None,
        env_file: str | os.PathLike[str] | None = None,
        grace_seconds: float = 15.0,
        max_output_bytes: int = _DEFAULT_OUTPUT_BYTES,
        popen: Callable[..., Any] = subprocess.Popen,
        kill_group: Callable[[int], None] = _kill_process_group,
    ) -> None:
        self._library = Path(library_dir) if library_dir is not None else None
        self._extra = (
            Path(extra_executables_dir) if extra_executables_dir is not None else None
        )
        self._python = python
        self._model = model
        self._env_file = env_file
        self._grace = max(0.0, float(grace_seconds))
        self._cap = max(1, int(max_output_bytes))
        self._popen = popen
        self._kill_group = kill_group

    # -- the one public method -------------------------------------------------------------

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
        shown = kind if kind in ("workflow", "agent") else "workflow"
        started = time.monotonic()
        try:
            refusal = validate_request(
                kind, document, messages=(), inputs=inputs, max_seconds=max_seconds
            )
            if not refusal and kind not in ("workflow", "agent"):
                refusal = "an FSM runs in process, not in a child process"
            if refusal:
                return RunReport.refused(shown, refusal)
            return self._run(shown, document, inputs, float(max_seconds), started)
        except Exception as exc:
            return RunReport.errored(
                shown, f"{type(exc).__name__}: {exc}", time.monotonic() - started
            )

    # -- the temporary library -------------------------------------------------------------

    def _prepare(self, tmp: Path, document: dict[str, Any]) -> tuple[str, str]:
        """Fill ``tmp``: the copies, then the draft. Returns ``(draft name, problem)``."""
        folder = tmp / "executables"
        folder.mkdir()
        budget = {"files": 0, "bytes": 0}
        sources: list[Path] = []
        if self._extra is not None:
            sources.append(self._extra)
        if self._library is not None:
            try:
                real = executables_dir(self._library)
            except LibraryError as exc:
                return "", f"the library cannot be read: {plain(str(exc), 200)}"
            if real is not None:
                sources.append(real)
        for source in sources:
            problem = _copy_documents(source, folder, budget)
            if problem:
                return "", problem
        draft = f"design-try-{secrets.token_hex(4)}"
        text = json.dumps({**document, "id": draft}, indent=2, ensure_ascii=False)
        data = text.encode("utf-8")
        if len(data) > MAX_DOCUMENT_BYTES:
            return "", f"the draft is over {MAX_DOCUMENT_BYTES} bytes"
        (folder / f"{draft}.json").write_bytes(data)
        return draft, ""

    def _argv(
        self,
        draft: str,
        tmp: Path,
        inputs: Mapping[str, str] | None,
        max_seconds: float,
    ) -> list[str]:
        argv = [
            self._python,
            "-m",
            "fsm_llm.run_cli",
            draft,
            "--library",
            str(tmp),
            "--json",
            "--max-seconds",
            f"{max_seconds:g}",
        ]
        if self._model:
            argv += ["--model", self._model]
        if self._env_file:
            argv += ["--env-file", os.fspath(self._env_file)]
        for key, value in (inputs or {}).items():
            argv += ["--input", f"{key}={value}"]
        return argv

    # -- the child -------------------------------------------------------------------------

    def _spawn_options(self) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if sys.platform == "win32":
            options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            options["start_new_session"] = True
        return options

    def _stop(self, proc: Any) -> bool:
        """Kill the child and its group and reap it; whether it was reaped."""
        try:
            self._kill_group(proc.pid)
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=_REAP_SECONDS)
        except Exception:
            return False
        return True

    def _run(
        self,
        kind: str,
        document: dict[str, Any],
        inputs: Mapping[str, str] | None,
        max_seconds: float,
        started: float,
    ) -> RunReport:
        tmp = Path(tempfile.mkdtemp(prefix="fsm-llm-design-try-"))
        proc: Any = None
        reaped = True
        try:
            try:
                draft, problem = self._prepare(tmp, document)
            except (TypeError, ValueError, RecursionError) as exc:
                return RunReport.refused(kind, f"the draft is not JSON: {exc}")
            if problem:
                return RunReport.errored(kind, problem, time.monotonic() - started)
            argv = self._argv(draft, tmp, inputs, max_seconds)
            env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
            try:
                proc = self._popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    env=env,
                    **self._spawn_options(),
                )
            except OSError as exc:
                return RunReport.errored(
                    kind,
                    f"the child process could not start: {plain(str(exc), 200)}",
                    time.monotonic() - started,
                )
            out = _Drain(proc.stdout, self._cap * _STDOUT_FACTOR)
            err = _Drain(proc.stderr, self._cap)
            timed_out = False
            try:
                proc.wait(timeout=max_seconds + self._grace)
            except subprocess.TimeoutExpired:
                timed_out = True
                reaped = self._stop(proc)
            out.join(_JOIN_SECONDS)
            err.join(_JOIN_SECONDS)
            seconds = time.monotonic() - started
            if timed_out:
                note = "" if reaped else " (the process could not be confirmed ended)"
                return RunReport.errored(
                    kind,
                    f"the run did not end within {max_seconds:g} s plus {self._grace:g} s "
                    f"and was killed{note}",
                    seconds,
                    status="timeout",
                )
            return self._report(kind, proc.returncode, out, err, seconds)
        finally:
            try:
                if proc is not None and proc.poll() is None:
                    # an interrupt or an internal failure left the child running: never leave it
                    self._stop(proc)
            finally:  # a second interrupt during the kill must not leave the directory behind
                _remove_tree(tmp)

    # -- the report ------------------------------------------------------------------------

    def _report(
        self, kind: str, code: Any, out: _Drain, err: _Drain, seconds: float
    ) -> RunReport:
        report = _last_json_object(out.text())
        excerpt = _tail(err.text(), 300)
        suffix = f" Last stderr: {excerpt}" if excerpt else ""
        if report is None:
            if out.cut:
                return RunReport.errored(
                    kind,
                    f"the child ended with exit code {code} and printed no readable report "
                    f"(the output was cut at the cap: it is longer than the "
                    f"{self._cap * _STDOUT_FACTOR} bytes kept).{suffix}",
                    seconds,
                )
            return RunReport.errored(
                kind,
                f"the child ended with exit code {code} and printed no report.{suffix}",
                seconds,
            )
        status = report.get("status")
        if not isinstance(status, str) or not status:
            return RunReport.errored(
                kind, f"the child's report has no status.{suffix}", seconds
            )
        if status not in _STATUSES:
            return RunReport.errored(
                kind,
                f"the child's report has the unknown status {plain(status, 30)!r}.{suffix}",
                seconds,
            )
        reason = report.get("reason")
        reason_text = plain(reason, 120) if isinstance(reason, str) else ""
        outputs = public_data(report.get("outputs"))
        answer = report.get("answer")
        model = report.get("model")
        common: dict[str, Any] = {
            "kind": kind,
            "seconds": seconds,
            "reason": reason_text or (status if status != _STATUS_OK else ""),
            "model": model if isinstance(model, str) else "",
            "outputs": outputs,
            "answer": answer if isinstance(answer, str) else "",
        }
        if status == _STATUS_OK and code == 0:
            return RunReport(status="ok", **{**common, "reason": reason_text})
        if status == _STATUS_OK:
            return RunReport(
                status="error",
                error=f"the report says ok but the exit code is {code}.{suffix}",
                **common,
            )
        return RunReport(
            status="failed",
            error=suffix.strip() if code != 0 and excerpt else "",
            **common,
        )
