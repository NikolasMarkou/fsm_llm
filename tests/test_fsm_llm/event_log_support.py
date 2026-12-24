"""Helpers the event log test files share (not collected: no ``test_`` prefix)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypeVar

import pytest
from litellm.types.utils import Choices, Message, ModelResponse

from fsm_llm.aio import aiterate, iterate_sync, run_sync
from fsm_llm.core.definitions import ResponseGenerationRequest
from fsm_llm.llm import LiteLLMInterface, LLMInterface
from fsm_llm.runtime import EventLog, LlmCall, allm_call
from fsm_llm.runtime.events import LogLockedError
from fsm_llm.runtime.stores import SessionProjection, fold_stack
from fsm_llm.runtime.stores.jsonl import LOCK_SUFFIX
from tests.conftest import current_timing_factor
from tests.test_fsm_llm.event_log_child import BOUND_ENV
from tests.test_fsm_llm.support import _child_env

_T = TypeVar("_T")

REPO = Path(__file__).resolve().parents[2]
CHILD_MODULE = "tests.test_fsm_llm.event_log_child"
READY_SECONDS = (
    300  # a deadline, scaled by the timing factor; the child imports fsm_llm
)
POLL_SECONDS = 0.05


def fold_root(
    events: Iterable[Any], load_blob: Callable[[str], Any]
) -> SessionProjection | None:
    stack = fold_stack(events, load_blob)
    return None if stack is None else stack.root


class _Dead(BaseException):
    """The process is gone. A ``BaseException``, so no library ``except Exception`` eats it."""


def _reply(text: str = "Hello") -> ModelResponse:
    return ModelResponse(
        choices=[Choices(message=Message(content=text), finish_reason="stop")]
    )


def usage_reply(
    text: str = "ok", prompt: int | None = 11, completion: int = 4
) -> ModelResponse:
    """A provider reply with a usage block (no block when *prompt* is None)."""
    kwargs: dict[str, Any] = {}
    if prompt is not None:
        kwargs["usage"] = {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
        }
    return ModelResponse(
        choices=[Choices(message=Message(content=text), finish_reason="stop")], **kwargs
    )


def greeting_request(text: str = "hi") -> ResponseGenerationRequest:
    """The one-line reply request of the usage and purpose rows."""
    return ResponseGenerationRequest(system_prompt="Greet.", user_message=text)


def _chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
    )


class _Wrapper(LLMInterface):
    """A custom interface around a real one: it never reaches ``_send`` by itself."""

    def __init__(self, inner: LiteLLMInterface | None = None) -> None:
        self.inner = inner or LiteLLMInterface(model="gpt-4o")

    def generate_response(self, request: Any) -> Any:
        return self.inner.generate_response(request)

    def generate_response_stream(self, request: Any) -> Iterator[str]:
        return self.inner.generate_response_stream(request)

    def extract_field(self, request: Any) -> Any:
        return self.inner.extract_field(request)

    def extract_bulk_data(self, request: Any) -> Any:
        return self.inner.extract_bulk_data(request)

    def complete(self, request: Any) -> Any:
        return self.inner.complete(request)


def sync_stream(call: LlmCall, chunks: Iterable[str]) -> Iterator[str]:
    return iterate_sync(call.astream(aiterate(chunks)))


def has_writer(log: EventLog, conversation_id: str) -> bool:
    return conversation_id in log._live


@contextmanager
def llm_call(*args: Any, **kwargs: Any) -> Iterator[LlmCall]:
    recording = allm_call(*args, **kwargs)
    call = run_sync(recording.__aenter__())
    try:
        yield call
    except BaseException as exc:
        if not run_sync(recording.__aexit__(type(exc), exc, exc.__traceback__)):
            raise
    else:
        run_sync(recording.__aexit__(None, None, None))


def child_env() -> dict[str, str]:
    """The environment of a child process: the scrubbed ``support._child_env`` (dead model
    port, litellm cost map flag, temp and home variables) and ``PYTHONPATH`` when set.
    ``PYTHONUTF8`` stays unset on purpose."""
    extra = {
        name: os.environ[name]
        for name in ("PYTHONPATH", BOUND_ENV)  # the bound of ``writer_bound``, when set
        if name in os.environ
    }
    return _child_env(**extra)


def reopen_after_kill(
    open_: Callable[[], _T], *, retry: bool = sys.platform == "win32"
) -> _T:
    """Return ``open_()`` after a ``Popen.kill()``, retrying on ``LogLockedError`` if *retry*.

    Windows frees the ``LockFileEx`` lock of a terminated process asynchronously, so the first
    open after a kill can see the log locked: with *retry* (the default on win32) the call is
    repeated until a deadline scaled by the timing factor. Elsewhere one plain call, so a lock
    that is really held still fails the test at once.
    """
    deadline = time.monotonic() + 60 * current_timing_factor()
    while True:
        try:
            return open_()
        except LogLockedError:
            if not retry or time.monotonic() >= deadline:
                raise
            time.sleep(0.05)


def own_descriptors(root: str | os.PathLike[str]) -> int:
    """Open descriptors of this process on a path inside *root* (see the module contract)."""
    prefix = str(Path(root).resolve()) + os.sep
    count = 0
    for name in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{name}")
        except OSError:  # closed since the listing
            continue
        # a deleted file reads "<path> (deleted)" and still counts
        if target.startswith(prefix):
            count += 1
    return count


def tree_files(root: str | os.PathLike[str]) -> list[Path]:
    """Return the regular files under *root*, sorted, except the writer's lock files.

    A ``LOCK_SUFFIX`` file carries a byte-range lock for as long as its writer is open, and on
    Windows a read of it fails with ``PermissionError`` even in the holding process.
    """
    return sorted(
        p
        for p in Path(root).rglob("*")
        if p.is_file() and not p.name.endswith(LOCK_SUFFIX)
    )


def tree_bytes(root: str | os.PathLike[str]) -> bytes:
    """Return the concatenated bytes of ``tree_files(root)`` (empty when there are none)."""
    return b"".join(p.read_bytes() for p in tree_files(root))


@contextmanager
def child_process(
    args: list[str], err: Path, *, stdin: int = subprocess.DEVNULL
) -> Iterator[subprocess.Popen[bytes]]:
    """Start ``python -m <args>`` and yield it; on exit kill and reap it if it still runs."""
    with err.open("wb") as errfile:
        proc = subprocess.Popen(
            [sys.executable, "-m", *args],
            cwd=REPO,
            env=child_env(),
            stdin=stdin,
            stdout=subprocess.DEVNULL,
            stderr=errfile,
        )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if proc.stdin is not None:
            proc.stdin.close()


def wait_ready(proc: subprocess.Popen[bytes], ready: Path, err: Path) -> None:
    """Wait (a bounded number of polls) until *ready* exists; fail if the child exits first."""
    for _ in range(int(READY_SECONDS * current_timing_factor() / POLL_SECONDS)):
        if ready.exists():
            return
        if proc.poll() is not None:
            tail = err.read_text(encoding="utf-8", errors="replace")[-2000:]
            pytest.fail(
                f"the child exited {proc.returncode} before it was ready: {tail}"
            )
        time.sleep(POLL_SECONDS)
    pytest.fail("the child never reached its announced point")


def count_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the size of every ``os.read`` and ``os.pread`` result of the CALLING thread.

    Interface contract: patches both through *monkeypatch* (``monkeypatch.undo()`` ends the
    recording); the returned list grows by one length per read; other threads are not counted.
    """
    me = threading.get_ident()
    read: list[int] = []

    def counting(real: Callable[..., bytes]) -> Callable[..., bytes]:
        def spy(*args: Any) -> bytes:
            data = real(*args)
            if threading.get_ident() == me:
                read.append(len(data))
            return data

        return spy

    monkeypatch.setattr(os, "read", counting(os.read))
    if hasattr(os, "pread"):
        monkeypatch.setattr(os, "pread", counting(os.pread))
    return read


@pytest.fixture(
    autouse=True, params=[None, 0], ids=["unbounded", "reopen-every-append"]
)
def writer_bound(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> int | None:
    """Run a module's tests with every ``EventLog`` built there at ``max_open_writers`` None
    and 0 (G1 of plan 77e5fef9: with 0 every append closes its writer and re-opens the log).

    Import it into a test module (``from ... import writer_bound  # noqa: F401``): it is
    autouse and parametrized, and it moves the keyword default of ``EventLog.__init__`` for the
    test, so every ``EventLog(root)`` of the module takes the bound; it never reaches a child
    process by the keyword, so ``BOUND_ENV`` carries it to ``child_env()`` and the child's
    ``open_log``. Interface contract: returns the bound in force.
    """
    from fsm_llm.runtime import EventLog

    defaults = EventLog.__init__.__kwdefaults__
    assert defaults is not None and "max_open_writers" in defaults
    monkeypatch.setitem(defaults, "max_open_writers", request.param)
    monkeypatch.setenv(
        BOUND_ENV, "none" if request.param is None else str(request.param)
    )
    return request.param  # type: ignore[no-any-return]
