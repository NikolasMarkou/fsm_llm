"""
Drop-in :class:`ToolRegistry` subclasses that add cross-cutting execution
behavior (result caching, retry-on-failure) without changing the dispatch
contract.

Both classes override only :meth:`ToolRegistry.execute`,
preserve its ``(ToolCall, *, gated=False) -> ToolResult`` signature, and inherit every other
method (registration, schema generation, prompt description). Any agent that
accepts a ``ToolRegistry`` accepts these unchanged.

Example::

    from fsm_llm.agents import create_agent
    from fsm_llm.agents.tool_registries import CachingToolRegistry

    registry = CachingToolRegistry()        # behaves like ToolRegistry
    registry.register(search._tool_definition)
    agent = create_agent("react", registry, model=model)
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterable
from typing import Any

from fsm_llm.logging import logger
from fsm_llm.tools import (
    ToolCall,
    ToolDefinition,
    ToolNotFoundError,
    ToolRegistry,
    ToolResult,
    require_int_limit,
)

from .tools import refuse_execute_without_gated


def _freeze(value: Any) -> Any:
    """Return a hashable key of ``value``: order-stable for a dict or a set, and injective.

    Every level carries its type: ``1``, ``True`` and ``1.0`` are equal in Python and a dict
    can look like a list of pairs, but they are different calls of a tool. A float is keyed by
    its ``repr``, which also tells ``0.0`` from ``-0.0``.
    """
    if isinstance(value, dict):
        return (dict, frozenset((_freeze(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return (type(value), tuple(_freeze(v) for v in value))
    if isinstance(value, (set, frozenset)):
        return (set, frozenset(_freeze(v) for v in value))
    if isinstance(value, float):
        return (type(value), repr(value))
    return (type(value), value)


class CachingToolRegistry(ToolRegistry):
    """A :class:`ToolRegistry` that memoizes successful tool results.

    Identical ``(tool_name, parameters)`` calls return the cached
    :class:`ToolResult` instead of re-invoking the tool; a granted (gated)
    call is never served from or stored in the cache. Only *successful*
    results are cached — failures always re-execute so transient errors are
    retryable. This is a pure latency/cost optimization for idempotent tools
    (search, lookups); do NOT use it for tools with side effects whose result
    depends on external mutable state.

    Args:
        max_entries: Upper bound on cached entries (insertion-ordered eviction).
            ``None`` means unbounded.
    """

    def __init__(self, max_entries: int | None = 256) -> None:
        super().__init__()
        # A cap of 0 or less would pop from an empty cache on the first success.
        if max_entries is not None:
            max_entries = require_int_limit(
                "max_entries", max_entries, minimum=1, error=ValueError
            )
        self._cache: dict[tuple[str, Any], ToolResult] = {}
        self._cache_lock = threading.Lock()
        self._max_entries = max_entries
        self.cache_hits = 0
        self.cache_misses = 0

    def _empty_like(self) -> CachingToolRegistry:
        """The ``subset`` hook: the same cap and a fresh, empty cache (never shared)."""
        return type(self)(self._max_entries)

    def _cache_key(self, tool_call: ToolCall) -> tuple[str, Any]:
        return (tool_call.tool_name, _freeze(tool_call.parameters))

    def execute(self, tool_call: ToolCall, *, gated: bool = False) -> ToolResult:
        """Return a cached success for an identical call, else run it.

        A ``gated`` call (one an approver granted) always runs and is never
        cached: one approval covers exactly one execution.
        """
        # A granted call bypasses the cache both ways: never serve it from the cache (the approved execution would not happen) and never store its result.
        if gated:
            return super().execute(tool_call, gated=True)
        key = self._cache_key(tool_call)
        with self._cache_lock:  # the counters change under the lock too
            cached = self._cache.get(key)
            if cached is not None:
                self.cache_hits += 1
            else:
                self.cache_misses += 1
        if cached is not None:
            logger.debug(f"Tool cache hit: {tool_call.tool_name}")
            # Return a copy so callers mutating the result don't corrupt the cache.
            return cached.model_copy(deep=True)

        result = super().execute(tool_call, gated=gated)
        if result.success:
            with self._cache_lock:
                if self._max_entries is not None:
                    while len(self._cache) >= self._max_entries:
                        # Evict oldest insertion.
                        self._cache.pop(next(iter(self._cache)))
                self._cache[key] = result.model_copy(deep=True)
        return result

    def clear_cache(self) -> None:
        """Drop all cached results."""
        with self._cache_lock:
            self._cache.clear()


class RetryingToolRegistry(ToolRegistry):
    """A :class:`ToolRegistry` that retries failed tool executions.

    ``ToolRegistry.execute`` never raises — it returns
    ``ToolResult(success=False)`` on error. This subclass re-invokes up to
    ``max_retries`` additional times (with optional backoff) whenever a result
    comes back unsuccessful, returning the first success or the last failure.

    Args:
        max_retries: Additional attempts after the first (total tries =
            ``max_retries + 1``).
        backoff_seconds: Base sleep between attempts; attempt *n* sleeps
            ``backoff_seconds * n`` (linear). ``0`` disables sleeping.

    Only a tool whose annotations say ``idempotent=True`` or
    ``read_only=True`` (``ToolAnnotations.retry_safe``) is retried. A tool
    registered with ``requires_approval=True``, and any execution an approver
    granted (``execute(..., gated=True)``, which covers policy-gated tools), is
    never retried: one approval covers exactly one execution.
    """

    def __init__(self, max_retries: int = 2, backoff_seconds: float = 0.0) -> None:
        super().__init__()
        max_retries = require_int_limit(
            "max_retries", max_retries, minimum=0, error=ValueError
        )
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must be >= 0")
        self._max_retries = max_retries
        self._backoff = backoff_seconds

    def _empty_like(self) -> RetryingToolRegistry:
        """The ``subset`` hook: the same retry count and backoff."""
        return type(self)(self._max_retries, self._backoff)

    def _retryable(self, tool_call: ToolCall, *, gated: bool) -> bool:
        """True when a failed *tool_call* may be re-run. Never raises."""
        # One approval is one call: never retry a requires_approval tool or any granted execution, which would re-run an approved side effect with no second approval.
        if gated:
            return False
        try:
            tool = self.get(tool_call.tool_name)
        except ToolNotFoundError:
            return False
        return not tool.requires_approval and tool.annotations.retry_safe

    def execute(self, tool_call: ToolCall, *, gated: bool = False) -> ToolResult:
        """Run *tool_call*, re-running a failed retry-safe, ungated call.

        ``gated=True`` (a call an approver granted) is never retried.
        """
        result = super().execute(tool_call, gated=gated)
        if not result.success and not self._retryable(tool_call, gated=gated):
            return result
        attempt = 0
        while not result.success and attempt < self._max_retries:
            attempt += 1
            if self._backoff:
                time.sleep(self._backoff * attempt)
            logger.debug(
                f"Retrying tool '{tool_call.tool_name}' "
                f"(attempt {attempt + 1}/{self._max_retries + 1})"
            )
            result = super().execute(tool_call, gated=gated)
        return result


class OverlayToolRegistry(ToolRegistry):
    """The caller's tools plus tools of the agent's own (the ``reason`` pseudo-tool, the private
    primitives of a pattern file), without mutating the caller's registry.

    Interface contract: built from the caller's registry ``base``; a LIVE view
    of ``base`` (a tool registered on ``base`` later is listed, flagged and
    executed with its current definition) plus the tools registered on this
    object (the ``reason`` pseudo-tool, a pattern's private primitives). A name
    registered on THIS object always resolves here, so a tool the caller
    registers later under a private name never takes its place; every other
    name ``base`` holds resolves to ``base``, and ``execute`` of it goes to
    ``base.execute``, so a ``CachingToolRegistry``/``RetryingToolRegistry``
    keeps its behaviour (REACT-05: a plain copy dropped it). Semantic prompt
    filtering (``SemanticToolRegistry.retrieve``) is not carried over.
    """

    # A live view of `base`, never a snapshot: a copy kept a tool's construction-time flag, so a tool later flagged requires_approval ran unasked.
    def __init__(self, base: ToolRegistry) -> None:
        # `execute` passes `gated` on to *base*.
        refuse_execute_without_gated(base)
        super().__init__()
        self._base = base

    def _own_tools(self) -> list[ToolDefinition]:
        return super().list_tools()

    def _owns(self, name: str) -> bool:
        return super().__contains__(name)

    # A name registered on the overlay resolves to the overlay whatever `base` holds: never let `base` win it, and keep the `NameCollisionError` check at the start of a run.
    def list_tools(self) -> list[ToolDefinition]:
        own = self._own_tools()
        names = {t.name for t in own}
        return [t for t in self._base.list_tools() if t.name not in names] + own

    def get(self, name: str) -> ToolDefinition:
        if self._owns(name):
            return super().get(name)
        return self._base.get(name)

    @property
    def tool_names(self) -> list[str]:
        return [t.name for t in self.list_tools()]

    def __len__(self) -> int:
        return len(self.list_tools())

    def __contains__(self, name: str) -> bool:
        return name in self._base or self._owns(name)

    def subset(self, names: Iterable[str]) -> OverlayToolRegistry:
        """The named tools: the caller's registry narrowed by ITS ``subset`` (so its wrapper
        policy is kept: a cache stays a fresh cache, a retry stays a retry) plus the
        ``reason`` tool when it is named. This class needs no ``_empty_like``: it is built here,
        from the narrowed base. See ``ToolRegistry.subset``."""
        wanted = self._resolve_names(names)
        narrowed = OverlayToolRegistry(
            self._base.subset(
                [name for name in wanted if name in self._base and not self._owns(name)]
            )
        )
        for tool in self._own_tools():
            if tool.name in wanted:
                narrowed.register(tool)
        return narrowed

    def execute(self, tool_call: ToolCall, *, gated: bool = False) -> ToolResult:
        """Run an own tool here, else the caller's tool on the caller's registry.

        ``gated`` reaches whichever registry runs the call.
        """
        if not self._owns(tool_call.tool_name) and tool_call.tool_name in self._base:
            return self._base.execute(tool_call, gated=gated)
        return super().execute(tool_call, gated=gated)
