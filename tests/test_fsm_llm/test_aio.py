"""Tests for ``fsm_llm.aio``: drive a coroutine from sync code with no event loop.

Every rule has a test that fails when the code is mutated (plan 51fde95b, step 2). The one
version-sensitive rule (a suspended ``asend()`` is ended with ``throw(GeneratorExit)``, never
``close()``) is pinned by ``test_a_stream_that_suspends_is_closed_deterministically``.
"""

from __future__ import annotations

import ast
import asyncio
import gc
import sys
import threading
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from fsm_llm import aio
from fsm_llm.aio import (
    NOT_RUN,
    SYNC,
    SuspendedInSyncModeError,
    acall,
    aiterate,
    aoffload,
    aoffload_all,
    async_name,
    iterate_sync,
    run_sync,
)


class Llm:
    """A sync-only interface, like every double in the suite."""

    def __init__(self) -> None:
        self.thread = None

    def generate_response(self, req):
        self.thread = threading.get_ident()
        if req == "boom":
            raise ValueError("provider down")
        if req == "kbd":
            raise KeyboardInterrupt
        if req == "exit":
            raise SystemExit(3)
        return f"reply({req})"


class ALlm(Llm):
    async def agenerate_response(self, req):
        await asyncio.sleep(0)  # a real suspension: legal only in async mode
        return "a" + self.generate_response(req)


async def pipeline(llm, trace, msg):
    try:
        return await acall(llm, "generate_response", msg)
    except Exception:
        trace.append("rollback.Exception")
        raise
    except (KeyboardInterrupt, SystemExit):
        trace.append("rollback.BaseException")
        raise
    finally:
        trace.append("finally")


def reference(llm, trace, msg):
    """The same logic written by hand in sync form."""
    try:
        return llm.generate_response(msg)
    except Exception:
        trace.append("rollback.Exception")
        raise
    except (KeyboardInterrupt, SystemExit):
        trace.append("rollback.BaseException")
        raise
    finally:
        trace.append("finally")


def outcome(fn, msg):
    trace: list[str] = []
    try:
        return "ok", fn(Llm(), trace, msg), trace
    except BaseException as exc:
        return "exc", type(exc), str(exc), getattr(exc, "code", None), trace


class TestRunSync:
    def test_a_cleanup_error_is_not_hidden_by_the_suspension_error(self):
        async def work():
            try:
                await asyncio.sleep(0)
            except GeneratorExit:
                raise ValueError("cleanup failed") from None

        with pytest.raises(ValueError, match="cleanup failed"):
            run_sync(work())

    def test_a_non_coroutine_is_returned_as_is(self):
        sentinel, mock = object(), MagicMock()

        assert run_sync(sentinel) is sentinel  # type: ignore[arg-type]
        assert run_sync(mock.process("m")) is mock.process.return_value
        assert run_sync(AsyncMock(return_value="A")("m")) == "A"

    async def test_called_on_a_running_loop_it_works_and_restores_the_flag(self):
        assert run_sync(pipeline(Llm(), [], "n")) == "reply(n)"
        assert SYNC.get() is False


class TestAcall:
    def test_sync_mode_calls_the_sync_method_even_when_a_twin_exists(self):
        assert run_sync(acall(ALlm(), "generate_response", "x")) == "reply(x)"

    def test_sync_mode_is_intercepted_by_a_patch_or_a_mock_of_the_sync_name(self):
        with patch.object(ALlm, "generate_response", return_value="P") as patched:
            assert run_sync(acall(ALlm(), "generate_response", "x")) == "P"
        assert patched.call_count == 1
        llm = ALlm()
        llm.generate_response = MagicMock(side_effect=ValueError("mocked"))  # type: ignore[method-assign]
        with pytest.raises(ValueError, match="mocked"):
            run_sync(acall(llm, "generate_response", "x"))

    async def test_async_mode_awaits_the_twin(self):
        assert await acall(ALlm(), "generate_response", "x") == "areply(x)"

    async def test_async_mode_without_a_twin_runs_the_sync_method_on_a_worker(self):
        llm = Llm()

        assert await acall(llm, "generate_response", "x") == "reply(x)"
        assert llm.thread != threading.get_ident()

    async def test_a_flag_left_set_in_a_loop_task_takes_the_sync_path(self):
        token = SYNC.set(True)
        try:
            assert await acall(ALlm(), "generate_response", "z") == "reply(z)"
        finally:
            SYNC.reset(token)

    def test_async_name(self, subtests):
        for name, twin in [
            ("generate_response", "agenerate_response"),
            ("_send", "_asend"),
            ("_make_llm_call", "_amake_llm_call"),
            ("complete", "acomplete"),
        ]:
            with subtests.test(name=name, twin=twin):
                assert async_name(name) == twin


async def counted(n, log):
    try:
        for i in range(n):
            log.append(("step", i, SYNC.get()))
            yield i
    finally:
        log.append("finally")


async def inner(log):
    try:
        yield 1
        yield 2
    finally:
        log.append("inner.finally")


async def outer(log):
    try:
        try:
            async for item in inner(log):
                yield item
        except GeneratorExit:
            log.append("outer.GeneratorExit")
            raise
    finally:
        log.append("outer.finally")


class TestIterateSync:
    def test_it_is_lazy_and_binds_the_flag_only_during_a_step(self):
        log: list = []
        it = iterate_sync(counted(3, log))

        assert log == []
        assert next(it) == 0
        assert SYNC.get() is False
        assert list(it) == [1, 2]
        assert log == [("step", i, True) for i in range(3)] + ["finally"]

    def test_close_runs_the_generator_exit_arm_and_finally_inner_first(self):
        log: list = []
        agen = outer(log)  # held here, so only an explicit aclose() can end it
        it = iterate_sync(agen)

        assert next(it) == 1
        it.close()

        assert log == ["inner.finally", "outer.GeneratorExit", "outer.finally"]
        assert SYNC.get() is False

    def test_a_dropped_iterator_is_closed_on_collection(self):
        log: list = []
        it = iterate_sync(counted(3, log))
        next(it)
        del it
        gc.collect()

        assert log[-1] == "finally"

    def test_a_stream_that_suspends_is_closed_deterministically(self):
        # With close() instead of throw(GeneratorExit) this leaves the generator "already
        # running" on 3.11 and 3.12, and the aclose() of the finally raises instead.
        log: list = []

        async def suspending():
            try:
                yield 1
                await asyncio.sleep(0)
                yield 2
            finally:
                log.append("finally")

        got = []
        with pytest.raises(SuspendedInSyncModeError):
            for item in iterate_sync(suspending()):
                got.append(item)
        assert got == [1]
        assert log == ["finally"]

    def test_a_plain_iterator_passes_through(self):
        assert list(iterate_sync(iter([1, 2]))) == [1, 2]

    async def test_dropped_mid_stream_on_a_loop_thread_closes_once_and_the_loop_stays_quiet(
        self,
    ):
        log: list = []
        errors: list = []
        asyncio.get_running_loop().set_exception_handler(
            lambda _loop, context: errors.append(context)
        )
        it = iterate_sync(counted(3, log))
        next(it)
        del it
        gc.collect()
        await asyncio.sleep(0.05)

        assert log.count("finally") == 1
        assert errors == []


@pytest.fixture(params=["sync", "async"])
def drive(request):
    """Run a coroutine in sync mode (``run_sync``) or on a loop."""
    return request.param, (run_sync if request.param == "sync" else asyncio.run)


async def drain(source, stop=None):
    seen = []
    gen = aiterate(source)
    async for item in gen:
        seen.append(item)
        if len(seen) == stop:
            break
    await gen.aclose()
    return seen


def sync_source(log, n=4):
    try:
        for i in range(n):
            log.append(threading.get_ident())
            yield i
    finally:
        log.append("closed")


class TestAiterate:
    def test_a_cancel_during_a_worker_step_stays_a_cancel_and_the_source_closes_after_it(
        self,
    ):
        started, release, log = threading.Event(), threading.Event(), []

        def source():
            try:
                yield 1
                started.set()
                release.wait(5)  # a worker is inside this step when the cancel lands
                yield 2
            finally:
                log.append(threading.get_ident())

        held = source()  # held here, so only an explicit close() can end it

        async def main():
            task = asyncio.ensure_future(drain(held))
            while not started.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):  # never ValueError
                await task
            assert log == []  # not closed under the worker
            release.set()
            for _ in range(200):
                if log:
                    break
                await asyncio.sleep(0.01)

        asyncio.run(main())
        assert len(log) == 1  # closed once, when the step ended, off the loop thread
        assert log[0] != threading.get_ident()

    def test_a_stepper_closed_before_its_step_starts_never_steps(self):
        stepper = aio._Stepper(iter([1, 2]))
        stepper.close()
        assert stepper.step() is aio._DONE


class TestAoffload:
    """``aoffload``, the one worker hop (plan ace7a8c8 D-003): inline in sync mode."""

    @staticmethod
    def probe(*args, **kwargs):
        return threading.get_ident(), SYNC.get(), args, kwargs

    def test_sync_mode_runs_inline_on_the_caller_thread(self):
        got = run_sync(aoffload(self.probe, 1, k=2))

        assert got == (threading.get_ident(), True, (1,), {"k": 2})
        assert SYNC.get() is False

    async def test_async_mode_runs_on_a_worker_with_its_arguments(self):
        ident, flag, args, kwargs = await aoffload(self.probe, 1, k=2)

        assert ident != threading.get_ident()
        assert (flag, args, kwargs) == (False, (1,), {"k": 2})
        assert SYNC.get() is False

    def test_a_cancelled_await_returns_at_once_and_the_worker_runs_on(self):
        """Known limit (same as part A): the worker keeps going after a cancel."""
        started, release, done = (threading.Event() for _ in range(3))

        def work():
            started.set()
            release.wait(5)
            done.set()

        async def main():
            task = asyncio.ensure_future(aoffload(work))
            while not started.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not done.is_set()  # the await ended while the worker is inside
            release.set()
            for _ in range(200):
                if done.is_set():
                    break
                await asyncio.sleep(0.01)

        asyncio.run(main())
        assert done.is_set()


class TestModule:
    def test_it_imports_the_standard_library_only(self):
        tree = ast.parse(Path(aio.__file__).read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                roots.add((node.module or "").split(".")[0])

        assert roots <= set(sys.stdlib_module_names)
        assert sorted(aio.__all__) == [
            "NOT_RUN",
            "SYNC",
            "SuspendedInSyncModeError",
            "acall",
            "acall_stream",
            "aiterate",
            "aoffload",
            "aoffload_all",
            "asteps",
            "async_name",
            "iterate_sync",
            "run_sync",
        ]


class TestAoffloadAll:
    """The one fan-out (plan e2f26d0e D-032): bounded, ordered, stoppable, never swallowing."""

    async def test_results_come_back_in_order_and_the_limit_bounds_the_overlap(self):
        guard = threading.Lock()
        live = {"now": 0, "peak": 0}

        def work(n: int) -> int:
            with guard:
                live["now"] += 1
                live["peak"] = max(live["peak"], live["now"])
            threading.Event().wait(0.02)
            with guard:
                live["now"] -= 1
            return n * n

        out = await aoffload_all([lambda n=n: work(n) for n in range(6)], limit=2)
        assert out == [0, 1, 4, 9, 16, 25] and live["peak"] == 2

    async def test_a_call_not_started_when_cancelled_reads_true_is_not_run(self):
        ran: list[int] = []
        stop = threading.Event()

        def first() -> int:
            ran.append(0)
            stop.set()
            return 0

        calls = [first] + [lambda i=i: ran.append(i) for i in (1, 2)]
        out = await aoffload_all(calls, limit=1, cancelled=stop.is_set)
        assert ran == [0] and out == [0, NOT_RUN, NOT_RUN]

    async def test_the_first_failure_stops_later_calls_and_is_raised_after_the_join(
        self,
    ):
        ran: list[int] = []

        def bad() -> None:
            ran.append(0)
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            await aoffload_all(
                [bad, lambda: ran.append(1), lambda: ran.append(2)], limit=1
            )
        assert ran == [0]

    async def test_in_sync_mode_on_a_running_loop_it_runs_inline_one_by_one(self):
        threads: list[int] = []
        calls = [lambda: threads.append(threading.get_ident()) for _ in range(3)]
        run_sync(aoffload_all(calls, limit=3))
        assert threads == [threading.get_ident()] * 3

    def test_in_sync_mode_with_no_loop_the_calls_overlap_on_a_private_loop(self):
        barrier = threading.Barrier(2, timeout=5)
        seen: list[bool] = []

        def meet() -> int:
            seen.append(SYNC.get())  # the private loop clears the flag
            barrier.wait()
            return 1

        assert run_sync(aoffload_all([meet, meet], limit=2)) == [1, 1]
        assert seen == [False, False]

    def test_in_sync_mode_a_limit_of_one_runs_inline_on_the_callers_thread(self):
        threads: list[int] = []
        calls = [lambda: threads.append(threading.get_ident()) for _ in range(2)]
        run_sync(aoffload_all(calls, limit=1))
        assert threads == [threading.get_ident()] * 2

    async def test_a_cancelled_await_stops_the_calls_not_yet_started(self):
        started = threading.Event()
        release = threading.Event()
        ran: list[int] = []

        def first() -> None:
            ran.append(0)
            started.set()
            release.wait(5)

        task = asyncio.ensure_future(
            aoffload_all([first, lambda: ran.append(1)], limit=1)
        )
        await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        release.set()
        await asyncio.sleep(0.05)
        assert ran == [0]
