"""Tests for get_json_schemas() + CachingToolRegistry + RetryingToolRegistry."""

from __future__ import annotations

import threading
from typing import Annotated

import pytest

from fsm_llm.agents import CachingToolRegistry, RetryingToolRegistry, tool
from fsm_llm.tools import ToolAnnotations, ToolCall, ToolRegistry


@tool
def search(query: Annotated[str, "the search query"]) -> str:
    """Search the web."""
    return f"results for {query}"


@tool
def add(a: int, b: int) -> str:
    """Add two numbers."""
    return str(a + b)


class TestGetJsonSchemas:
    def test_empty_registry_returns_empty_list(self):
        assert ToolRegistry().get_json_schemas() == []

    def test_no_schema_tool_gets_empty_properties(self):
        reg = ToolRegistry()
        reg.register_function(lambda: "x", name="noop", description="does nothing")
        schemas = reg.get_json_schemas()
        assert schemas[0]["function"]["parameters"] == {
            "type": "object",
            "properties": {},
        }


class TestCachingToolRegistry:
    def test_failures_not_cached(self):
        state = {"fail": True}

        def flaky(query: str) -> str:
            if state["fail"]:
                raise RuntimeError("boom")
            return "ok"

        reg = CachingToolRegistry()
        reg.register_function(
            flaky,
            name="flaky",
            description="flaky",
            parameter_schema={
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        r1 = reg.execute(ToolCall(tool_name="flaky", parameters={"query": "x"}))
        assert not r1.success
        state["fail"] = False
        r2 = reg.execute(ToolCall(tool_name="flaky", parameters={"query": "x"}))
        assert r2.success  # not served from cache
        assert r2.result == "ok"


class _HeldLock:
    """A lock that knows whether it is held (to see where counters change)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.held = False

    def __enter__(self) -> _HeldLock:
        self._lock.acquire()
        self.held = True
        return self

    def __exit__(self, *exc: object) -> None:
        self.held = False
        self._lock.release()


class _ProbedCachingRegistry(CachingToolRegistry):
    """Records, for every write of a counter, whether the cache lock was held."""

    def __init__(self) -> None:
        self.writes: list[tuple[str, bool]] = []
        super().__init__()
        self._cache_lock = _HeldLock()  # after super(): the counters start at 0

    def _note(self, name: str) -> None:
        lock = self.__dict__.get("_cache_lock")
        if isinstance(lock, _HeldLock):
            self.writes.append((name, lock.held))

    @property
    def cache_hits(self) -> int:
        return self.__dict__.get("_hits", 0)

    @cache_hits.setter
    def cache_hits(self, value: int) -> None:
        self._note("cache_hits")
        self.__dict__["_hits"] = value

    @property
    def cache_misses(self) -> int:
        return self.__dict__.get("_misses", 0)

    @cache_misses.setter
    def cache_misses(self, value: int) -> None:
        self._note("cache_misses")
        self.__dict__["_misses"] = value


class TestCachingCountersUnderLock:
    def _register(self, reg: CachingToolRegistry) -> None:
        reg.register_function(
            lambda query: query,
            name="echo",
            description="e",
            parameter_schema={
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )

    def test_hit_and_miss_counters_change_only_under_the_cache_lock(self):
        reg = _ProbedCachingRegistry()
        self._register(reg)
        call = ToolCall(tool_name="echo", parameters={"query": "a"})
        reg.execute(call)  # miss
        reg.execute(call)  # hit
        assert reg.writes == [("cache_misses", True), ("cache_hits", True)]


class TestRetryingToolRegistry:
    def test_returns_last_failure_when_exhausted(self):
        def always_fail(query: str) -> str:
            raise RuntimeError("permanent")

        reg = RetryingToolRegistry(max_retries=2)
        reg.register_function(
            always_fail,
            name="boom",
            description="b",
            parameter_schema={
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        result = reg.execute(ToolCall(tool_name="boom", parameters={"query": "x"}))
        assert not result.success
        assert "permanent" in (result.error or "")

    def test_success_first_try_no_retry(self):
        attempts = {"n": 0}

        def ok(query: str) -> str:
            attempts["n"] += 1
            return "fine"

        reg = RetryingToolRegistry(max_retries=5)
        reg.register_function(
            ok,
            name="ok",
            description="o",
            parameter_schema={
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        reg.execute(ToolCall(tool_name="ok", parameters={"query": "x"}))
        assert attempts["n"] == 1

    def test_invalid_args_rejected(self):
        with pytest.raises(ValueError):
            RetryingToolRegistry(max_retries=-1)
        with pytest.raises(ValueError):
            RetryingToolRegistry(backoff_seconds=-1)


class TestCacheSkipsGatedCalls:
    def _registry(self, paid: list[int]) -> CachingToolRegistry:
        def pay(amount: int) -> str:
            paid.append(amount)
            return f"paid {amount}"

        registry = CachingToolRegistry()
        registry.register_function(pay, requires_approval=True)
        return registry

    def test_each_granted_call_runs(self):
        paid: list[int] = []
        registry = self._registry(paid)
        call = ToolCall(tool_name="pay", parameters={"amount": 10})
        for _ in range(2):
            assert registry.execute(call, gated=True).success
        assert paid == [10, 10]
        assert registry.cache_hits == 0

    def test_a_granted_result_is_never_served_to_a_later_call(self):
        paid: list[int] = []
        registry = self._registry(paid)
        call = ToolCall(tool_name="pay", parameters={"amount": 10})
        registry.execute(call, gated=True)
        registry.execute(call)
        assert paid == [10, 10]


class TestRetryingRegistryRespectsApproval:
    @staticmethod
    def _failing(
        registry: RetryingToolRegistry, runs: list[str], flagged: bool
    ) -> None:
        def pay(amount: str) -> str:
            runs.append(amount)
            raise RuntimeError("gateway down")

        # Idempotent, so only the approval flag decides (step 5 retry rule).
        registry.register_function(
            pay,
            name="pay",
            description="d",
            requires_approval=flagged,
            annotations=ToolAnnotations(idempotent=True),
        )
