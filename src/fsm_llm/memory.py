"""
Working memory management for FSM-LLM.

Provides structured, named memory buffers for organizing agent context
by function (core data, scratch/transient, environment/tool results,
reasoning traces) rather than a flat key-value bag.

Inspired by CoALA (Cognitive Architectures for Language Agents) and
Cognitive Workspace (CW) research on structured working memory.
"""

from __future__ import annotations

import builtins
import threading
from typing import Any

from .logging import logger

# Default buffer names
BUFFER_CORE = "core"
BUFFER_SCRATCH = "scratch"
BUFFER_ENVIRONMENT = "environment"
BUFFER_REASONING = "reasoning"
BUFFER_METADATA = "metadata"

DEFAULT_BUFFERS = (BUFFER_CORE, BUFFER_SCRATCH, BUFFER_ENVIRONMENT, BUFFER_REASONING)

# Hidden buffers are excluded from aggregate views (get_all_data) and search.  They carry orchestration metadata
# (user permissions, retry counts, routing decisions, billing tier)
# that should flow through multi-agent pipelines without polluting
# LLM context.
DEFAULT_HIDDEN_BUFFERS = frozenset({BUFFER_METADATA})

# Types whose `str()` is a built-in that cannot re-enter `WorkingMemory`, so
# `search` may coerce them while holding the lock. Membership is tested with
# `type(value) in`, never `isinstance` — a subclass can override `__str__`.
# Containers (`list`/`dict`/`tuple`/`set`) are deliberately ABSENT: their `str()`
# recurses into elements of arbitrary type. See `search`.
_LOCK_SAFE_STR_TYPES = frozenset(
    {int, float, bool, complex, bytes, bytearray, type(None)}
)


#: The "no such key" marker of ``WorkingMemory.set_if``: ``expected=MISSING`` is set-if-absent.
MISSING: Any = type("_Missing", (), {"__repr__": lambda self: "MISSING"})()


def _same_value(current: Any, expected: Any) -> bool:
    """Whether *current* is *expected*: identity, or ``==`` for one scalar type (no user code runs)."""
    if current is expected:
        return True
    kind = type(current)
    return (
        kind is type(expected)
        and (kind in _LOCK_SAFE_STR_TYPES or kind is str)
        and current == expected
    )


class WorkingMemory:
    """Structured working memory with named buffers.

    Organizes context data into functionally distinct buffers:

    - **core**: Primary conversation data (user info, extracted fields,
      accumulated facts). Persists across state transitions.
    - **scratch**: Transient data for the current processing step.
      Intended to be cleared between turns.
    - **environment**: Tool call results, API responses, file system
      state. Updated by tool execution handlers.
    - **reasoning**: Agent reasoning traces, hypotheses, plan state.
      Used by reasoning-heavy agent patterns.

    Custom buffers can be added at construction or dynamically.

    **Prompt reach (what the LLM and the rules see).** When attached as
    ``FSMContext.working_memory``, non-hidden buffer data is merged UNDER the
    flat ``context.data`` (``data`` wins on a key collision) by
    ``FSMContext.get_merged_data()``. That merge feeds the transition
    evaluator (a buffer key can satisfy a condition), the Pass-2
    ``<current_context>`` block at all three response sites (sync, stream,
    greeting), the Pass-1 per-field extraction prompt (a field whose
    ``FieldExtractionConfig.context_keys`` is left at ``None``), and both
    classifier call sites; prompts are scoped by the state's ``read_keys``.
    A field with explicit ``context_keys`` reads raw ``context.data`` only
    (narrowed by the state's ``read_keys`` first), and the bulk extraction
    pass sees ``data`` only. Hidden buffers reach
    none of these. ``API.update_context`` and handler return values write
    ``context.data`` only; nothing syncs a buffer into ``data`` or back.

    Example::

        memory = WorkingMemory()
        memory.set("core", "user_name", "Alice")
        memory.set("environment", "search_result", {"title": "..."})

        # Flat view of every buffer
        all_data = memory.get_all_data()  # {"user_name": "Alice", "search_result": {...}}

        # Search across all buffers
        results = memory.search("Alice")  # [("core", "user_name", "Alice")]
    """

    def __init__(
        self,
        buffers: tuple[str, ...] | list[str] | None = None,
        initial_data: dict[str, Any] | None = None,
        hidden_buffers: frozenset[str] | set[str] | None = None,
    ) -> None:
        """Initialize working memory with named buffers.

        Args:
            buffers: Buffer names to create. ``None`` (the default) means
                (core, scratch, environment, reasoning). An explicit empty
                sequence (``[]`` / ``()``) means NO buffers -- it is not
                treated as "use the defaults", so ``from_dict({})`` and
                ``WorkingMemory(buffers=[])`` both yield an empty memory.
            initial_data: Data to populate the core buffer with. If no
                ``core`` buffer is among *buffers* the data is dropped and
                a warning is logged naming the key count and buffer list.
            hidden_buffers: Buffer names to exclude from aggregate views
                (``get_all_data``) and ``search``.
                Hidden buffers carry orchestration metadata that should
                not appear in LLM prompts.  Defaults to ``{"metadata"}``.

        Raises:
            ValueError: If the reserved name ``"_hidden_buffers"`` appears in
                *buffers*.
        """
        # An explicit empty sequence means NO buffers: do NOT write `buffers or DEFAULT_BUFFERS`; a caller that wants the defaults passes None.
        buffer_names = buffers if buffers is not None else DEFAULT_BUFFERS
        if self._HIDDEN_BUFFERS_DICT_KEY in buffer_names:
            raise ValueError(
                f"{self._HIDDEN_BUFFERS_DICT_KEY!r} is a reserved WorkingMemory "
                "key (used by to_dict()/from_dict() to carry the hidden-buffer "
                "set) and cannot be passed as a buffer name"
            )
        # One NON-REENTRANT lock for every read and write of `_buffers`: never nest it or make it an RLock, call the lock-free `_*_locked()` twin.
        self._lock = threading.Lock()
        self._buffers: dict[str, dict[str, Any]] = {name: {} for name in buffer_names}
        self._hidden_buffers: frozenset[str] = frozenset(
            hidden_buffers if hidden_buffers is not None else DEFAULT_HIDDEN_BUFFERS
        )

        if initial_data:
            if BUFFER_CORE in self._buffers:
                self._buffers[BUFFER_CORE].update(initial_data)
            else:
                logger.warning(
                    f"Working memory: dropped {len(initial_data)} initial_data "
                    f"key(s) because no '{BUFFER_CORE}' buffer exists "
                    f"(buffers={list(buffer_names)})"
                )

    @property
    def hidden_buffers(self) -> frozenset[str]:
        """Buffer names excluded from aggregate views (read-only).

        Returns the instance's own ``frozenset``, which is already immutable.
        """
        # Do NOT add a setter: every write goes through the frozenset re-wrap in __init__ and __setstate__.
        return self._hidden_buffers

    # ------------------------------------------------------------------
    # CRUD operations
    # ------------------------------------------------------------------

    def get(self, buffer: str, key: str, default: Any = None) -> Any:
        """Get a value from a specific buffer.

        Args:
            buffer: Buffer name.
            key: Key to look up.
            default: Value to return if key not found.

        Returns:
            The value, or *default* if not found.

        Raises:
            KeyError: If the buffer does not exist.
        """
        with self._lock:
            if buffer not in self._buffers:
                raise KeyError(f"Buffer '{buffer}' does not exist")
            return self._buffers[buffer].get(key, default)

    def set(self, buffer: str, key: str, value: Any) -> None:
        """Set a value in a specific buffer.

        Creates the buffer if it does not exist.

        Args:
            buffer: Buffer name.
            key: Key to store.
            value: Value to store.

        Raises:
            ValueError: If *buffer* is the reserved name ``"_hidden_buffers"``
                (see ``to_dict``).
        """
        with self._lock:
            is_new = buffer not in self._buffers
            self._create_buffer_locked(buffer)
            if is_new:
                logger.debug(f"Working memory: created buffer '{buffer}'")
            self._buffers[buffer][key] = value

    def set_if(self, buffer: str, key: str, expected: Any, value: Any) -> bool:
        """Compare-and-set one key under the lock; return whether it was written.

        Args:
            buffer: Buffer name (created when the write happens, as ``set`` does).
            key: Key to store.
            expected: The value the key must hold now, or ``MISSING`` for "the key is absent"
                (set-if-absent). A buffer that does not exist holds no key.
            value: Value to store when the check passes.

        Returns:
            True when written, False when the current value was not *expected* (nothing changes).

        Equality is ``==`` only between two values of one built-in scalar type (``int``,
        ``float``, ``bool``, ``str``, ``bytes``, ``None``...), so no user ``__eq__`` runs under
        the lock; any other value matches by identity.

        Raises:
            ValueError: If *buffer* is the reserved name ``"_hidden_buffers"``, whatever
                *expected* is.
        """
        self._check_buffer_name(buffer)
        with self._lock:
            current = self._buffers.get(buffer, {}).get(key, MISSING)
            if not _same_value(current, expected):
                return False
            self._create_buffer_locked(buffer)
            self._buffers[buffer][key] = value
            return True

    def delete(self, buffer: str, key: str) -> bool:
        """Delete a key from a specific buffer.

        Args:
            buffer: Buffer name.
            key: Key to delete.

        Returns:
            True if the key existed and was deleted, False otherwise.
        """
        with self._lock:
            if buffer not in self._buffers:
                return False
            if key in self._buffers[buffer]:
                del self._buffers[buffer][key]
                return True
            return False

    def get_buffer(self, name: str) -> dict[str, Any]:
        """Get a copy of all data in a buffer.

        Args:
            name: Buffer name.

        Returns:
            Copy of the buffer contents.

        Raises:
            KeyError: If the buffer does not exist.
        """
        with self._lock:
            if name not in self._buffers:
                raise KeyError(f"Buffer '{name}' does not exist")
            return dict(self._buffers[name])

    def list_buffers(self) -> list[str]:
        """Return the names of all buffers."""
        with self._lock:
            return list(self._buffers.keys())

    def has_buffer(self, name: str) -> bool:
        """Check whether a buffer exists."""
        with self._lock:
            return name in self._buffers

    # The one buffer-creation check: the reserved name is refused HERE, because `to_dict()` overwrites that key and would destroy such a buffer.
    def _check_buffer_name(self, name: str) -> None:
        """``ValueError`` for the reserved name; touches no state."""
        if name == self._HIDDEN_BUFFERS_DICT_KEY:
            raise ValueError(
                f"{name!r} is a reserved WorkingMemory key (used by to_dict()/"
                "from_dict() to carry the hidden-buffer set) and cannot be "
                "used as a buffer name -- writing to it would be silently "
                "destroyed by the next to_dict() call"
            )

    def _create_buffer_locked(self, name: str) -> None:
        """Create ``name`` if absent. Caller MUST already hold ``self._lock``."""
        self._check_buffer_name(name)
        if name not in self._buffers:
            self._buffers[name] = {}

    # ------------------------------------------------------------------
    # Aggregate views
    # ------------------------------------------------------------------

    def get_all_data(self) -> dict[str, Any]:
        """Flatten all buffers into a single dict.

        When the same key exists in multiple buffers, the **core** buffer
        wins; among the others the most recently created buffer wins
        (non-core buffers are merged in creation order, so a later buffer
        overwrites an earlier one's value for the same key). Hidden
        buffers are never merged.

        Returns:
            Merged dictionary of all buffer contents.
        """
        with self._lock:
            return self._get_all_data_locked()

    def _get_all_data_locked(self) -> dict[str, Any]:
        """Lock-free body of :meth:`get_all_data`.

        Caller MUST already hold ``self._lock``: the merge is the one body behind the
        lock, so a caller already inside the lock does not re-acquire it.
        """
        merged: dict[str, Any] = {}
        shadowed: list[str] = []

        # Merge non-core buffers first (in order), skipping hidden buffers
        for name, data in self._buffers.items():
            if name == BUFFER_CORE or name in self._hidden_buffers:
                continue
            for key, value in data.items():
                if key in merged:
                    shadowed.append(f"{key} (in {name})")
                merged[key] = value

        # Core buffer wins on collision
        core = self._buffers.get(BUFFER_CORE, {})
        for key, value in core.items():
            if key in merged:
                shadowed.append(f"{key} (core overrides)")
            merged[key] = value

        if shadowed:
            logger.debug(f"Working memory: shadowed keys during flatten: {shadowed}")

        return merged

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, limit: int = 20) -> list[tuple[str, str, Any]]:
        """Search across all buffers for keys or values matching a query.

        Performs case-insensitive substring matching on:
        - Key names
        - String values
        - String representations of non-string values

        Args:
            query: Search string.
            limit: Maximum number of results to return.

        Returns:
            List of (buffer_name, key, value) tuples, ordered by
            buffer priority (core first).
        """
        if not query:
            return []

        query_lower = query.lower()
        results: list[tuple[str, str, Any]] = []

        # `str(value)` must NOT run under `self._lock` (a re-entrant `__str__` deadlocks): defer it to pass 2, keep the scan locked, and no RLock.
        with self._lock:
            # Search core first, then other buffers in order (skip hidden)
            search_order = []
            if BUFFER_CORE in self._buffers:
                search_order.append(BUFFER_CORE)
            for name in self._buffers:
                if name != BUFFER_CORE and name not in self._hidden_buffers:
                    search_order.append(name)

            # (buffer, key, value, already_matched); `False` means "undecided,
            # needs `str(value)`", which must not happen under the lock.
            pending: list[tuple[str, str, Any, bool]] = []
            decided = 0

            for buffer_name in search_order:
                if decided >= limit:
                    break
                for key, value in self._buffers[buffer_name].items():
                    if decided >= limit:
                        break

                    # `str.lower(key)`, NOT `key.lower()`: a `str` subclass cannot override the unbound builtin, so no consumer code runs under the lock.
                    if query_lower in str.lower(key):
                        pending.append((buffer_name, key, value, True))
                        decided += 1
                        continue

                    # EXACT type, not `isinstance(value, str)`: a `str` subclass falls through to the deferred pass, where the lock is not held.
                    if type(value) is str:
                        if query_lower in str.lower(value):
                            pending.append((buffer_name, key, value, True))
                            decided += 1
                        continue

                    # A built-in scalar's `str()` cannot run third-party code,
                    # so it is decided here and never enlarges the lock-free
                    # window below. EXACT type, not `isinstance`: a subclass may
                    # override `__str__`, which is precisely the hole.
                    if type(value) in _LOCK_SAFE_STR_TYPES:
                        if query_lower in str(value).lower():
                            pending.append((buffer_name, key, value, True))
                            decided += 1
                        continue

                    # Anything else: deciding it needs a `str()` that may call
                    # back into this instance. Defer past the release.
                    pending.append((buffer_name, key, value, False))

        for buffer_name, key, value, already_matched in pending:
            if len(results) >= limit:
                break

            if already_matched:
                results.append((buffer_name, key, value))
                continue

            # Match on string representation of non-string values
            try:
                value_str = str(value)
                if query_lower in value_str.lower():
                    results.append((buffer_name, key, value))
            except Exception:
                pass

        return results[:limit]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    # The one key in `to_dict()`'s return that is NOT a buffer name. Reused by
    # both `to_dict`/`from_dict` below -- keep the two in lockstep.
    _HIDDEN_BUFFERS_DICT_KEY = "_hidden_buffers"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a plain dict of dicts, plus the hidden-buffer set.

        The copy is SHALLOW: only the buffer mappings are copied. Buffer
        VALUES are shared by reference with the live memory, so mutating a
        nested list/dict inside the returned structure mutates the buffer
        (and vice versa). Mirrors the caveat on
        ``FSMManager.get_conversation_snapshot`` in ``engine/fsm/snapshots.py``; deep-copy
        the result if you need isolation.

        Returns:
            Dictionary mapping buffer names to their contents, PLUS one extra
            ``"_hidden_buffers"`` key (sorted list of hidden buffer names), so
            ``from_dict()`` round-trips a custom ``hidden_buffers`` set.
            ``"_hidden_buffers"`` is not a buffer name and CANNOT become one: every
            path that creates a buffer goes through ``_create_buffer_locked()``,
            which raises ``ValueError`` for it (a buffer of that name would be
            overwritten here, contents and all).
        """
        # The hidden-buffer set is embedded in the same flat dict under `"_hidden_buffers"` so a round trip keeps it; `from_dict()` MUST pop it first.
        with self._lock:
            result: dict[str, Any] = {
                name: dict(data) for name, data in self._buffers.items()
            }
            hidden = sorted(self._hidden_buffers)
        result[self._HIDDEN_BUFFERS_DICT_KEY] = hidden
        return result

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        # `builtins.set` disambiguates from `WorkingMemory.set` (the method), which
        # mypy otherwise resolves in classmethod scope under `from __future__
        # import annotations`. Same type as before — annotation-only.
        hidden_buffers: frozenset[str] | builtins.set[str] | None = None,
    ) -> WorkingMemory:
        """Deserialize from a plain dict of dicts.

        Args:
            data: Dictionary mapping buffer names to their contents. May also
                carry the ``"_hidden_buffers"`` key ``to_dict()`` emits: it is
                popped before the remaining keys are treated as buffer names, and
                used as the DEFAULT hidden-buffer set.
            hidden_buffers: Buffer names to exclude from aggregate views.
                Takes precedence over an embedded ``"_hidden_buffers"`` key
                in *data* when both are given.
                Defaults to ``DEFAULT_HIDDEN_BUFFERS`` when NEITHER is given
                (e.g. a hand-built dict with no such key).

        Returns:
            New WorkingMemory instance.

        Raises:
            ValueError: If a buffer body is not a ``dict`` (``None``
                included -- a corrupted session file must fail loudly, not
                restore as an empty buffer), or if the embedded
                ``"_hidden_buffers"`` value is not a ``list``/``tuple``/
                ``set``/``frozenset`` whose elements are all ``str`` (a
                bare ``str`` is rejected, never iterated character by
                character). The message names the offending buffer / key.
        """
        data = dict(data)  # shallow copy: never mutate the caller's dict
        embedded_hidden = data.pop(cls._HIDDEN_BUFFERS_DICT_KEY, None)
        # Validate every shape BEFORE constructing and do NOT coerce (`None` to `{}` would hide a corrupt session); build through `cls(...)`.
        if embedded_hidden is not None:
            if not isinstance(
                embedded_hidden, (list, tuple, builtins.set, frozenset)
            ) or not all(isinstance(n, str) for n in embedded_hidden):
                raise ValueError(
                    f"WorkingMemory.from_dict: {cls._HIDDEN_BUFFERS_DICT_KEY!r} "
                    "must be a list/tuple/set/frozenset of str, got "
                    f"{type(embedded_hidden).__name__}"
                )
        for name, contents in data.items():
            if not isinstance(contents, dict):
                raise ValueError(
                    f"WorkingMemory.from_dict: buffer {name!r} must be a dict, "
                    f"got {type(contents).__name__}"
                )
        if hidden_buffers is None and embedded_hidden is not None:
            hidden_buffers = frozenset(embedded_hidden)
        buffer_names = list(data.keys())
        memory = cls(buffers=buffer_names, hidden_buffers=hidden_buffers)
        for name, contents in data.items():
            memory._buffers[name] = dict(contents)
        return memory

    # These hooks serve copy, deepcopy and pickle: the unpicklable lock is EXCLUDED from the state and rebuilt, never shared with a copy.
    # Copy the buffer mappings INSIDE the lock (a live reference raced a concurrent `set()`); do NOT turn the rebuild back into a bare reference.
    def __getstate__(self) -> dict[str, Any]:
        """Return a picklable SNAPSHOT: everything except the unpicklable lock.

        The snapshot is materialised while the lock is held, so a concurrent
        writer can neither corrupt the copier's iteration nor be observed
        half-applied. Buffered values are shared by reference; only the
        mappings are rebuilt.
        """
        with self._lock:
            return {
                "_buffers": {
                    name: dict(contents) for name, contents in self._buffers.items()
                },
                "_hidden_buffers": frozenset(self._hidden_buffers),
            }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore state and give the copy its OWN fresh lock."""
        self._buffers = state["_buffers"]
        # `frozenset(...)`, NOT a bare assignment or `set(...)`: the set gates what reaches a prompt and must stay immutable in every copy.
        self._hidden_buffers = frozenset(state["_hidden_buffers"])
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """Total number of keys across all buffers."""
        with self._lock:
            return sum(len(b) for b in self._buffers.values())

    def __repr__(self) -> str:
        with self._lock:
            buffer_sizes = {n: len(d) for n, d in self._buffers.items()}
        return f"WorkingMemory(buffers={buffer_sizes})"
