"""Tests for WorkingMemory structured buffer system."""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import MagicMock

import pytest

from fsm_llm.engine.api.conversation import API
from fsm_llm.memory import (
    BUFFER_CORE,
    BUFFER_ENVIRONMENT,
    BUFFER_METADATA,
    BUFFER_SCRATCH,
    DEFAULT_BUFFERS,
    DEFAULT_HIDDEN_BUFFERS,
    WorkingMemory,
)
from tests.test_fsm_llm.support import _a7_fsm, _api


class TestModuleDocstring:
    """Regression for finding memory #1 (plan-2026-09-20T165703-0d9c218e).

    The module docstring used to sit AFTER ``from __future__ import
    annotations``, making it an inert expression statement and leaving
    ``fsm_llm.memory.__doc__`` as ``None``.
    """


class TestPackageExports:
    """Regression for finding memory #15 (plan-2026-09-20T165703-0d9c218e).

    The buffer-name constants used to be reachable only from the
    ``fsm_llm.memory`` submodule while ``BUFFER_METADATA`` alone sat at the
    package top level.
    """

    _NAMES = (
        "BUFFER_CORE",
        "BUFFER_SCRATCH",
        "BUFFER_ENVIRONMENT",
        "BUFFER_REASONING",
        "BUFFER_METADATA",
        "DEFAULT_BUFFERS",
        "DEFAULT_HIDDEN_BUFFERS",
        "WorkingMemory",
    )


class TestWorkingMemoryInit:
    """Test WorkingMemory construction."""

    def test_explicit_empty_list_means_no_buffers(self):
        # memory #8: `buffers=[]` used to fall through `or DEFAULT_BUFFERS`
        # and silently create the four defaults.
        memory = WorkingMemory(buffers=[])
        assert memory.list_buffers() == []
        assert len(memory) == 0

    def test_explicit_empty_tuple_means_no_buffers(self):
        memory = WorkingMemory(buffers=())
        assert memory.list_buffers() == []

    def test_none_buffers_still_means_defaults(self):
        memory = WorkingMemory(buffers=None)
        assert set(memory.list_buffers()) == set(DEFAULT_BUFFERS)

    def test_from_dict_empty_round_trips_to_empty_memory(self):
        restored = WorkingMemory.from_dict(WorkingMemory(buffers=[]).to_dict())
        assert restored.list_buffers() == []

    def test_empty_memory(self):
        memory = WorkingMemory()
        assert len(memory) == 0


class TestWorkingMemoryCRUD:
    """Test get/set/delete operations."""

    def test_get_nonexistent_buffer_raises(self):
        memory = WorkingMemory()
        with pytest.raises(KeyError, match="does not exist"):
            memory.get("nonexistent", "key")

    def test_set_creates_buffer_if_missing(self):
        memory = WorkingMemory()
        memory.set("new_buffer", "key", "value")
        assert memory.has_buffer("new_buffer")
        assert memory.get("new_buffer", "key") == "value"

    def test_delete_missing_key(self):
        memory = WorkingMemory()
        assert memory.delete(BUFFER_CORE, "missing") is False

    def test_delete_missing_buffer(self):
        memory = WorkingMemory()
        assert memory.delete("nonexistent", "key") is False


class TestWorkingMemoryBuffers:
    """Test buffer-level operations."""

    def test_get_buffer_nonexistent_raises(self):
        memory = WorkingMemory()
        with pytest.raises(KeyError, match="does not exist"):
            memory.get_buffer("nonexistent")


class TestWorkingMemoryGetAllData:
    """Test flattened view generation."""

    def test_empty_buffers(self):
        memory = WorkingMemory()
        assert memory.get_all_data() == {}


class TestWorkingMemorySearch:
    """Test search across buffers."""

    def test_search_case_insensitive(self):
        memory = WorkingMemory()
        memory.set(BUFFER_CORE, "name", "Alice")
        results = memory.search("alice")
        assert len(results) == 1

    def test_search_limit(self):
        memory = WorkingMemory()
        for i in range(10):
            memory.set(BUFFER_CORE, f"item_{i}", f"value_{i}")
        results = memory.search("item", limit=3)
        assert len(results) == 3

    def test_search_empty_query(self):
        memory = WorkingMemory()
        memory.set(BUFFER_CORE, "name", "Alice")
        assert memory.search("") == []

    def test_search_no_matches(self):
        memory = WorkingMemory()
        memory.set(BUFFER_CORE, "name", "Alice")
        assert memory.search("xyz") == []


class TestWorkingMemorySerialization:
    """Test serialization round-trip."""

    def test_from_dict(self):
        data = {
            "core": {"name": "Alice"},
            "custom": {"x": 1},
        }
        memory = WorkingMemory.from_dict(data)
        assert memory.get("core", "name") == "Alice"
        assert memory.get("custom", "x") == 1
        assert memory.list_buffers() == ["core", "custom"]


# ==================================================================
# D-021 / fresh-audit-sweep.md finding: to_dict() never emitted
# _hidden_buffers; from_dict() accepted it only as a separate kwarg,
# defaulting to DEFAULT_HIDDEN_BUFFERS when omitted -- so a caller that
# round-trips through to_dict()/from_dict() with NO explicit kwarg (e.g.
# fsm_llm.agents.memory_persistence.save_working_memory/load_working_memory)
# silently lost a custom hidden_buffers set on every reload.
# ==================================================================


class TestWorkingMemoryFromDictValidation:
    """Findings memory #10 / #11 (plan-2026-09-20T165703-0d9c218e, D-001).

    ``from_dict`` used to call ``dict(contents)`` on whatever a buffer body
    was: ``None`` raised a bare ``TypeError`` with no buffer name, a string
    raised a ``ValueError`` about dictionary update sequences, and an
    embedded ``"_hidden_buffers": "metadata"`` was iterated into the set
    ``{"m", "e", "t", "a", "d"}``. Every malformed shape now raises a
    ``ValueError`` that names the buffer / key.
    """

    def test_non_dict_buffer_body_raises_naming_the_buffer(self, subtests):
        for case_id, bad_body in zip(
            ["str", "None", "list"], ["not-a-dict", None, [1, 2, 3]], strict=True
        ):
            with subtests.test(msg=case_id, bad_body=bad_body):
                with pytest.raises(ValueError) as excinfo:
                    WorkingMemory.from_dict({"core": bad_body})
                message = str(excinfo.value)
                assert "'core'" in message
                assert type(bad_body).__name__ in message

    def test_none_body_does_not_become_an_empty_buffer(self):
        """The exact simpler alternative D-001 rejects: silently treating
        ``None`` as ``{}``."""
        with pytest.raises(ValueError):
            WorkingMemory.from_dict({"core": {"ok": 1}, "scratch": None})

    def test_bare_string_hidden_buffers_raises_and_is_not_iterated(self):
        with pytest.raises(ValueError) as excinfo:
            WorkingMemory.from_dict({"core": {}, "_hidden_buffers": "metadata"})
        message = str(excinfo.value)
        assert "_hidden_buffers" in message
        assert "str" in message

    def test_hidden_buffers_with_a_non_str_element_raises(self):
        with pytest.raises(ValueError, match="_hidden_buffers"):
            WorkingMemory.from_dict({"core": {}, "_hidden_buffers": [1]})

    def test_hidden_buffers_dict_value_raises(self):
        with pytest.raises(ValueError, match="_hidden_buffers"):
            WorkingMemory.from_dict({"core": {}, "_hidden_buffers": {"m": 1}})

    def test_restore_session_surfaces_corrupted_buffer_and_leaves_no_conversation(
        self, tmp_path, mock_llm_interface
    ):
        """Public path: a hand-corrupted session file (``buffers.core`` is a
        string) makes ``API.restore_session`` raise with ``'core'`` in the
        message, and the D-003 teardown (`engine/api/sessions.py`) leaves no half-restored
        conversation registered. ``restore_session`` re-raises the original
        exception unwrapped (``except Exception: ...; raise``), so the type
        is the ``ValueError`` from ``from_dict``."""
        import json

        from fsm_llm import API, FileSessionStore

        fsm = {
            "name": "wm-corrupt",
            "description": "Session corruption regression",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Only state",
                    "purpose": "Hold",
                    "response_instructions": "Say hi",
                }
            },
        }
        store = FileSessionStore(tmp_path)
        api = API(
            fsm_definition=fsm,
            llm_interface=mock_llm_interface,
            session_store=store,
        )
        conv_id, _ = api.start_conversation()
        wm = WorkingMemory()
        wm.set(BUFFER_CORE, "marker", "alive")
        api.fsm_manager.instances[conv_id].context.working_memory = wm
        api.save_session(conv_id)
        api.end_conversation(conv_id)

        session_file = tmp_path / f"{conv_id}.json"
        raw = json.loads(session_file.read_text(encoding="utf-8"))
        assert isinstance(raw["working_memory"]["buffers"]["core"], dict)
        raw["working_memory"]["buffers"]["core"] = "corrupted"
        session_file.write_text(json.dumps(raw), encoding="utf-8")

        before = set(api.list_active_conversations())
        with pytest.raises(ValueError) as excinfo:
            api.restore_session(conv_id)
        assert "'core'" in str(excinfo.value)
        assert set(api.list_active_conversations()) == before
        assert len(api.fsm_manager.instances) == 0


class TestRestoreSessionBuffersNoneVsEmpty:
    """Review N8 (plan-2026-09-20T165703-0d9c218e, iter-2 step 6).

    ``API.restore_session`` used to pass ``wm.get("buffers") or {}`` to
    ``WorkingMemory.from_dict``, collapsing "no ``buffers`` signal" (key
    missing or JSON ``null``) into the explicit-empty dict. Since iter-1
    step 4 ``from_dict({})`` honestly means ZERO buffers, so such a session
    restored with no ``core`` buffer and ``get("core", k, default)`` raised
    ``KeyError``. The caller now maps ``None`` to the DEFAULT buffers and
    leaves an explicit ``{}`` as zero buffers (that contract is unchanged).
    Not reachable via the in-repo round-trip (``to_dict`` always writes a
    map); reachable via hand-edited files and third-party ``SessionStore``.
    """

    @staticmethod
    def _saved_session(tmp_path, mock_llm_interface, working_memory):
        import json

        from fsm_llm import API, FileSessionStore

        fsm = {
            "name": "wm-none-vs-empty",
            "description": "Session buffers None-vs-{} regression",
            "initial_state": "start",
            "states": {
                "start": {
                    "id": "start",
                    "description": "Only state",
                    "purpose": "Hold",
                    "response_instructions": "Say hi",
                }
            },
        }
        store = FileSessionStore(tmp_path)
        api = API(
            fsm_definition=fsm,
            llm_interface=mock_llm_interface,
            session_store=store,
        )
        conv_id, _ = api.start_conversation()
        api.save_session(conv_id)
        api.end_conversation(conv_id)

        session_file = tmp_path / f"{conv_id}.json"
        raw = json.loads(session_file.read_text(encoding="utf-8"))
        raw["working_memory"] = working_memory
        session_file.write_text(json.dumps(raw), encoding="utf-8")
        return api, conv_id

    def _restored_memory(self, api, conv_id):
        api.restore_session(conv_id)
        assert len(api.fsm_manager.instances) == 1
        instance = next(iter(api.fsm_manager.instances.values()))
        return instance.context.working_memory

    def test_missing_buffers_key_restores_default_buffers(
        self, tmp_path, mock_llm_interface
    ):
        api, conv_id = self._saved_session(
            tmp_path, mock_llm_interface, {"hidden_buffers": ["environment"]}
        )
        restored = self._restored_memory(api, conv_id)
        assert restored.list_buffers() == list(DEFAULT_BUFFERS)
        assert restored.get(BUFFER_CORE, "x", "D") == "D"
        assert restored._hidden_buffers == frozenset({BUFFER_ENVIRONMENT})

    def test_null_buffers_restores_default_buffers(self, tmp_path, mock_llm_interface):
        api, conv_id = self._saved_session(
            tmp_path, mock_llm_interface, {"buffers": None, "hidden_buffers": []}
        )
        restored = self._restored_memory(api, conv_id)
        assert restored.list_buffers() == list(DEFAULT_BUFFERS)
        assert restored.get(BUFFER_CORE, "x", "D") == "D"
        assert restored._hidden_buffers == frozenset()

    def test_null_buffers_without_hidden_key_keeps_default_hidden_set(
        self, tmp_path, mock_llm_interface
    ):
        """Review-iter-2 concern 3 (iter-2 step 6.1): a session with NO
        ``hidden_buffers`` key used to restore ``hidden_buffers=frozenset()``
        (``wm.get(...) or []``), dropping the DEFAULT ``{"metadata"}`` hidden
        set so ``metadata`` leaked into the aggregate views."""
        api, conv_id = self._saved_session(
            tmp_path, mock_llm_interface, {"buffers": None}
        )
        restored = self._restored_memory(api, conv_id)
        assert restored.list_buffers() == list(DEFAULT_BUFFERS)
        assert restored._hidden_buffers == DEFAULT_HIDDEN_BUFFERS
        assert restored._hidden_buffers == frozenset({BUFFER_METADATA})
        restored.set(BUFFER_METADATA, "k", "v")
        assert "k" not in restored.get_all_data()

    def test_null_buffers_with_explicit_empty_hidden_list_is_honoured(
        self, tmp_path, mock_llm_interface
    ):
        """Companion: an explicit ``[]`` still means NO hidden buffers."""
        api, conv_id = self._saved_session(
            tmp_path, mock_llm_interface, {"buffers": None, "hidden_buffers": []}
        )
        restored = self._restored_memory(api, conv_id)
        assert restored._hidden_buffers == frozenset()
        restored.set(BUFFER_METADATA, "k", "v")
        assert restored.get_all_data().get("k") == "v"

    def test_explicit_empty_buffers_restores_zero_buffers(
        self, tmp_path, mock_llm_interface
    ):
        """Companion pin: an explicit ``{}`` still means zero buffers
        (``from_dict({})`` contract, iter-1 step 4); only ``None`` changed."""
        api, conv_id = self._saved_session(
            tmp_path, mock_llm_interface, {"buffers": {}, "hidden_buffers": []}
        )
        restored = self._restored_memory(api, conv_id)
        assert restored.list_buffers() == []
        with pytest.raises(KeyError):
            restored.get(BUFFER_CORE, "x", "D")


class TestWorkingMemoryReservedBufferNameRejected:
    """D-026 (iter-3 completion-fix) / review-iter-3.md WARNING 1.

    ``"_hidden_buffers"`` is the one key ``to_dict()`` embeds that is NOT a
    buffer name (D-021). Before D-026, a buffer literally named that --
    reachable from LLM-chosen input via
    ``fsm_llm/agents/memory_tools.py``'s ``remember(buffer=...)`` tool, which
    passes a free-form string straight into ``WorkingMemory.set()`` -- had
    its ENTIRE CONTENTS silently destroyed the next time ``to_dict()`` ran
    (``result["_hidden_buffers"] = hidden`` unconditionally overwrote it).
    Every buffer-creation entry point (`set`, the constructor) rejects the name outright instead.
    """

    def test_set_rejects_the_reserved_name(self):
        memory = WorkingMemory()
        with pytest.raises(ValueError, match="_hidden_buffers"):
            memory.set("_hidden_buffers", "x", 1)

    def test_constructor_rejects_the_reserved_name(self):
        with pytest.raises(ValueError, match="_hidden_buffers"):
            WorkingMemory(buffers=["core", "_hidden_buffers"])

    def test_rejection_leaves_no_partial_buffer_and_no_data_loss_on_to_dict(self):
        """The regression this whole decision exists to close: attempting
        the reserved name must never reach a state where to_dict() would
        silently destroy something. Confirm the buffer was never created at
        all, and a sibling legitimate buffer's data survives to_dict()
        untouched."""
        memory = WorkingMemory()
        memory.set(BUFFER_CORE, "name", "Alice")

        with pytest.raises(ValueError):
            memory.set("_hidden_buffers", "x", 1)

        assert "_hidden_buffers" not in memory.list_buffers()
        d = memory.to_dict()
        assert d[BUFFER_CORE] == {"name": "Alice"}
        assert d["_hidden_buffers"] == sorted(DEFAULT_HIDDEN_BUFFERS)


class TestWorkingMemoryLen:
    """Test __len__ and __repr__."""


class TestFSMContextWithWorkingMemory:
    """Test WorkingMemory integration with FSMContext."""


class TestWorkingMemoryConcurrency:
    """F-05: buffer mutation and iteration must be mutually exclusive.

    Pre-fix, ``search()``/``get_all_data()`` iterated ``self._buffers[...]``
    with no lock, so a concurrent ``set()`` raised
    ``RuntimeError: dictionary changed size during iteration``
    in 199-200 of 200 reads.
    """

    def test_public_methods_do_not_self_deadlock(self):
        """The lock is non-reentrant: no public method may nest an acquisition."""
        memory = WorkingMemory(initial_data={"name": "Alice"})
        done = threading.Event()
        error: list[BaseException] = []

        def exercise():
            try:
                memory.set(BUFFER_CORE, "k", "v")
                memory.get(BUFFER_CORE, "k")
                memory.get_buffer(BUFFER_CORE)
                memory.list_buffers()
                memory.has_buffer(BUFFER_CORE)
                memory.get_all_data()
                memory.search("Alice")
                memory.to_dict()
                len(memory)
                repr(memory)
                memory.delete(BUFFER_CORE, "k")
            except BaseException as e:  # reported to the main thread
                error.append(e)
            finally:
                done.set()

        thread = threading.Thread(target=exercise, daemon=True)
        thread.start()
        assert done.wait(timeout=10), "a public method self-deadlocked on the lock"
        assert error == [], f"public method raised: {error[0]!r}"

    def test_lock_is_not_reentrant(self):
        """I-6: the D-007 non-reentrant lock must not be "simplified" to an
        `RLock` to make a future self-deadlock go away. Asserted on the object,
        not by grepping the file, so a re-export or alias cannot dodge it."""
        memory = WorkingMemory()

        assert type(memory._lock) is type(threading.Lock()), (
            f"WorkingMemory._lock is {type(memory._lock).__name__}, not a plain Lock"
        )
        assert not isinstance(memory._lock, type(threading.RLock()))

    def test_search_result_order_and_limit_are_unchanged_by_the_hoist(self):
        """The snapshot must not reorder results or change which entries the
        `limit` cutoff considers — buffer order, then insertion order."""
        memory = WorkingMemory()
        memory.set(BUFFER_SCRATCH, "s_match_1", "hit")
        memory.set(BUFFER_SCRATCH, "s_match_2", "hit")
        memory.set(BUFFER_CORE, "c_match_1", "hit")
        memory.set(BUFFER_CORE, "c_match_2", 12345)  # matches via str() coercion

        assert [(b, k) for b, k, _ in memory.search("hit")] == [
            (BUFFER_CORE, "c_match_1"),
            (BUFFER_SCRATCH, "s_match_1"),
            (BUFFER_SCRATCH, "s_match_2"),
        ]
        # Core is searched first, so the limit cuts the scratch matches.
        assert [(b, k) for b, k, _ in memory.search("hit", limit=1)] == [
            (BUFFER_CORE, "c_match_1")
        ]
        # Coercion-only match still reached outside the lock.
        assert [(b, k) for b, k, _ in memory.search("2345")] == [
            (BUFFER_CORE, "c_match_2")
        ]


class TestWorkingMemoryCopySemantics:
    """D-018: the D-007 lock made WorkingMemory un-deepcopy-able/un-picklable."""

    @pytest.mark.parametrize("how", ["copy", "deepcopy", "pickle"])
    def test_hidden_buffers_stays_a_frozenset_across_every_copy_path(self, how):
        """D-032. `_hidden_buffers` is declared `frozenset[str]` because it gates
        what reaches an LLM prompt, so its immutability is a control rather than
        an incidental choice. D-027 rebuilt it as a mutable `set` inside
        `__getstate__` while fixing a different defect, and every copy path then
        silently downgraded the type -- a 138-line test addition specifically
        about copy semantics could not see it, because nothing asserted the TYPE.
        mypy cannot see it either: `__setstate__` reads from a `dict[str, Any]`.
        """
        import copy as copy_mod
        import pickle

        memory = WorkingMemory()
        memory.set(BUFFER_CORE, "k", "v")
        assert memory._hidden_buffers, (
            "vacuity guard: an empty hidden set makes the mutation assertion "
            "below meaningless"
        )

        clone = {
            "copy": lambda: copy_mod.copy(memory),
            "deepcopy": lambda: copy_mod.deepcopy(memory),
            "pickle": lambda: pickle.loads(pickle.dumps(memory)),
        }[how]()

        assert type(clone._hidden_buffers) is frozenset, (
            f"{how} downgraded _hidden_buffers to "
            f"{type(clone._hidden_buffers).__name__}; the declared type is "
            "frozenset[str] and it gates prompt visibility"
        )
        with pytest.raises(AttributeError):
            clone._hidden_buffers.add("injected")

    def test_deepcopy_gets_its_own_lock(self):
        """Sharing the original's lock would serialize two independent objects."""
        import copy

        memory = WorkingMemory()
        clone = copy.deepcopy(memory)
        assert clone._lock is not memory._lock

    def test_restored_instance_is_still_usable(self):
        """A rebuilt lock must actually work, not just exist."""
        import copy

        memory = WorkingMemory()
        memory.set(BUFFER_CORE, "a", 1)
        clone = copy.deepcopy(memory)
        clone.set(BUFFER_SCRATCH, "b", 2)
        assert len(clone) == 2
        assert clone.get_all_data() == {"a": 1, "b": 2}


class TestWorkingMemoryCopyUnderConcurrency:
    """D-027: D-018's first `__getstate__` held the lock but returned a LIVE
    `_buffers` reference, so the copier walked the dict AFTER the lock was
    released. That reintroduced SC-7's exact failure class
    (``RuntimeError: dictionary changed size during iteration``) on the code path
    D-018 had just created, and it also made `copy.copy` share `_buffers` while
    holding a DIFFERENT lock -- two objects mutating one dict under two locks.
    The five tests in `TestWorkingMemoryCopySemantics` all passed throughout:
    none of them exercised concurrency, and none exercised `copy.copy` at all.
    """

    def test_concurrent_set_during_deepcopy_produces_no_raises(self):
        """Mirrors SC-7's shape and scale: a large seeded buffer widens the
        iteration window so the race is reliable, not incidental. Against the
        live-reference `__getstate__` this measured 48/1200 raises here and
        1200/1200 under the reviewer's heavier writer; either way, non-zero."""
        import copy

        memory = WorkingMemory()
        # A small buffer makes the copy window too short to race into, which
        # would let this test pass against the un-fixed code.
        for i in range(2000):
            memory.set(BUFFER_CORE, f"seed_{i}", f"value_{i}")

        stop = threading.Event()
        writes = 0
        raises: list[str] = []

        def writer():
            # set-then-delete keeps the buffer SIZE stable. An append-only
            # writer would grow it without bound, and since each copy walks the
            # whole buffer the run time would go quadratic.
            nonlocal writes
            while not stop.is_set():
                memory.set(BUFFER_CORE, f"k_{writes}", writes)
                memory.delete(BUFFER_CORE, f"k_{writes}")
                writes += 1

        def copier():
            for _ in range(200):
                try:
                    copy.deepcopy(memory)
                except Exception as e:  # the defect under test
                    raises.append(f"{type(e).__name__}: {e}")

        writer_thread = threading.Thread(target=writer, daemon=True)
        copier_thread = threading.Thread(target=copier)
        writer_thread.start()
        copier_thread.start()
        copier_thread.join(timeout=120)
        stop.set()
        writer_thread.join(timeout=10)

        assert not copier_thread.is_alive(), "copier thread deadlocked"
        # Vacuity guard: a writer that never ran makes 0-raises meaningless.
        assert writes > 0, "writer never mutated the buffer; probe was vacuous"
        assert raises == [], f"{len(raises)}/200 deepcopies raised; first: {raises[0]}"

    def test_concurrent_set_during_pickle_produces_no_raises(self):
        """`pickle` goes through the same `__getstate__`, and it is the path
        session persistence uses -- so it needs its own pin, not an inference."""
        import pickle

        memory = WorkingMemory()
        for i in range(2000):
            memory.set(BUFFER_CORE, f"seed_{i}", f"value_{i}")

        stop = threading.Event()
        writes = 0
        raises: list[str] = []

        def writer():
            # set-then-delete: see the deepcopy test above.
            nonlocal writes
            while not stop.is_set():
                memory.set(BUFFER_CORE, f"k_{writes}", writes)
                memory.delete(BUFFER_CORE, f"k_{writes}")
                writes += 1

        def dumper():
            for _ in range(200):
                try:
                    pickle.dumps(memory)
                except Exception as e:
                    raises.append(f"{type(e).__name__}: {e}")

        writer_thread = threading.Thread(target=writer, daemon=True)
        dumper_thread = threading.Thread(target=dumper)
        writer_thread.start()
        dumper_thread.start()
        dumper_thread.join(timeout=120)
        stop.set()
        writer_thread.join(timeout=10)

        assert not dumper_thread.is_alive(), "dumper thread deadlocked"
        assert writes > 0, "writer never mutated the buffer; probe was vacuous"
        assert raises == [], f"{len(raises)}/200 pickles raised; first: {raises[0]}"


def _a7_api(
    wm_core: dict[str, Any] | None = None,
    wm_hidden: dict[str, Any] | None = None,
    read_keys: list[str] | None = None,
) -> tuple[API, str, MagicMock]:
    from fsm_llm.memory import WorkingMemory

    api, conv_id, llm = _api(_a7_fsm(read_keys))
    wm = WorkingMemory(initial_data=wm_core or {})
    for key, value in (wm_hidden or {}).items():
        wm.set("metadata", key, value)
    api.fsm_manager.instances[conv_id].context.working_memory = wm
    return api, conv_id, llm


class TestStep07A7:
    """A7: non-hidden WorkingMemory data reaches the transition evaluator and
    the Pass-2 system prompt at all three sites, under ``context.data`` (data
    wins) and through ``read_keys`` (plan-2026-09-21T203800-8a03483a/D-008)."""


def _module_source(module: Any) -> str:
    import inspect

    return inspect.getsource(module)


class TestStep12Accessors:
    """Step 12.2: public accessors replace three private reach-ins
    (``WorkingMemory._hidden_buffers``, the logging handler registry, and a
    prompt builder's ``_sanitize_text_for_prompt``)."""

    def test_pipeline_source_has_no_private_sanitiser_reach_in(self):
        import importlib
        import pkgutil

        import fsm_llm.engine.kinds as kinds
        import fsm_llm.engine.turn as turn

        # The pipeline is a package of modules (step 79) and its conversation Pass 1 lives
        # in the kinds package, nested (step 80): read every module of both, and see a few
        # (a facade alone would pass vacuously).
        names = [
            name
            for package in (turn, kinds)
            for name in (
                package.__name__,
                *(
                    m.name
                    for m in pkgutil.walk_packages(
                        package.__path__, prefix=f"{package.__name__}."
                    )
                ),
            )
        ]
        assert len(names) >= 22
        for name in names:
            module = importlib.import_module(name)
            assert "._sanitize_text_for_prompt" not in _module_source(module), name
