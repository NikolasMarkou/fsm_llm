"""The executable registry and weighted aliases (plan ace7a8c8 step 22.2, roadmap E2.1, E2.2, D-059).

The registry serves executables by id, by version and by template identity, reloads atomically
(validate every source with no lock held, swap one immutable snapshot under one leaf lock),
retains TEMPLATES only (a bounded LRU, pinned in-flight ones exempt) and never an instance.
Rows with threads use events and bounded waits, never sleeps. Real core, scripted model.
"""

from __future__ import annotations

import asyncio
import gc
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, ClassVar

import pytest

from fsm_llm.core.codes import Lifecycle
from fsm_llm.core.definitions.executable import (
    Contract,
    ExecutableError,
    InstanceIdentityMismatchError,
    Requires,
)
from fsm_llm.core.names import NameRegistry
from fsm_llm.core.results import RunResult
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import (
    EXECUTABLE_KINDS,
    MAX_DOCUMENT_BYTES,
    MAX_RETAINED_TEMPLATES,
    ExecutableCollisionError,
    ExecutableEvictedError,
    ExecutableNotFoundError,
    ExecutableRegistry,
    FsmInstance,
    GraphExecutable,
    is_template_identity,
    make_alias,
    pick_route,
)
from fsm_llm.engine.executables import reading as reading_module
from fsm_llm.engine.executables import registry as registry_module
from fsm_llm.testing import ScriptedLLM
from tests.conftest import (
    posix_only,
    run_unless_fifo_blocks,
    skip_if_root,
    symlink_or_skip,
)
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.test_async_engine import _Gated
from tests.test_fsm_llm_regression.workflow_support import passthrough_env

_BOUND = 10.0


def _fsm(response: str = "A.") -> dict[str, Any]:
    return kc._fsm(
        "Demo",
        "a",
        kc._state(
            "a",
            extraction_instructions="Extract the result.",
            required_context_keys=["result"],
            response_instructions=response,
            transitions=[kc._go("b")],
        ),
        kc._state("b", response_instructions="B."),
    )


def _doc(
    ident: str = "demo",
    version: str = "1",
    *,
    response: str = "A.",
    capabilities: tuple[str, ...] = (),
    callables: tuple[str, ...] = (),
) -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": ident,
        "version": version,
        "contract": {"inputs": ["topic"], "outputs": ["result"]},
        "requires": {"callables": list(callables)},
        "capabilities": list(capabilities),
        "body": {"fsm": _fsm(response)},
    }


def _write(path: Path, document: Any) -> Path:
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _context() -> RunContext:
    return RunContext(
        llm_interface=ScriptedLLM(extraction_data={"result": "1"}, default_response="r")
    )


class _CodeBacked:
    """A minimal code-backed executable: the protocol's attributes and nothing else."""

    kind = "fsm"
    contract = Contract()
    capabilities: ClassVar[list[Any]] = []
    lifecycle = Lifecycle.BUILTIN

    def __init__(
        self, ident: str, version: str = "1", callables: list[str] | None = None
    ):
        self.id, self.version = ident, version
        self.requires = Requires(callables=callables or [])
        self.template_identity = (ident + ":" + version).encode().hex().ljust(64, "0")

    def instantiate(self, options: Any = None, variables: Any = None) -> Any:
        raise NotImplementedError

    def run(self, inputs: Any, *, context: Any = None) -> RunResult:
        raise NotImplementedError

    async def arun(self, inputs: Any, *, context: Any = None) -> RunResult:
        raise NotImplementedError


# ---- lookup -----------------------------------------------------------------------------------


class TestLookup:
    def test_get_by_id_version_and_template_identity(self) -> None:
        registry = ExecutableRegistry()
        one = registry.add_document(_doc(version="1"))
        two = registry.add_document(_doc(version="2"))
        assert registry.get("demo") is two  # the greatest version
        assert registry.get("demo", "1") is one
        assert registry.get_by_template(one.template_identity) is one
        with pytest.raises(ExecutableNotFoundError, match="'nope'"):
            registry.get("nope")
        with pytest.raises(ExecutableNotFoundError, match="version '9'"):
            registry.get("demo", "9")

    def test_versions_order_by_integer_tuple(self) -> None:
        registry = ExecutableRegistry()
        for label in ("9", "10", "1.2", "1.10"):
            registry.add_document(_doc("v", label))
        assert registry.get("v").version == "10"  # 10 above 9, not text order
        assert [e.version for e in registry.list()] == ["1.2", "1.10", "9", "10"]

    @pytest.mark.parametrize("label", ["1\n", "1.2\n", "1\n\n"])
    def test_a_version_label_with_a_trailing_newline_is_not_an_integer_tuple(
        self, label: str
    ) -> None:
        assert reading_module._version_key(label) is None
        assert reading_module._version_key(label.strip()) is not None

    @pytest.mark.parametrize("order", [("alpha", "1"), ("1", "alpha")])
    def test_an_unparseable_label_is_allowed_only_alone(
        self, order: tuple[str, str]
    ) -> None:
        registry = ExecutableRegistry()
        registry.add_document(_doc("v", order[0]))
        with pytest.raises(ExecutableCollisionError, match="sole version"):
            registry.add_document(_doc("v", order[1]))
        assert [e.version for e in registry.list()] == [order[0]]

    def test_a_duplicate_id_and_version_is_refused_and_the_first_stays(self) -> None:
        registry = ExecutableRegistry()
        first = registry.add_document(_doc(response="first"))
        with pytest.raises(ExecutableCollisionError, match="already served"):
            registry.add_document(_doc(response="second"))
        assert registry.get("demo") is first

    def test_an_invalid_document_raises_with_the_errors_and_adds_nothing(self) -> None:
        registry = ExecutableRegistry()
        bad = _doc()
        bad["body"]["fsm"]["initial_state"] = "nowhere"
        with pytest.raises(ExecutableError, match="invalid executable document"):
            registry.add_document(bad)
        with pytest.raises(ExecutableError):
            registry.add_document({"kind": "fsm"})
        assert registry.list() == []

    def test_list_filters_by_kind_capability_and_launchable(self) -> None:
        registry = ExecutableRegistry()
        registry.add_document(_doc("a", capabilities=("tools",)))
        registry.add_document(_doc("b", capabilities=("hitl", "tools")))
        registry.register(_CodeBacked("c", callables=["hitl_policy"]))  # type: ignore[arg-type]
        assert [e.id for e in registry.list()] == ["a", "b", "c"]
        assert [e.id for e in registry.list(kind="fsm")] == ["a", "b", "c"]
        assert registry.list(kind="strategy") == []
        assert [e.id for e in registry.list(capability="tools")] == ["a", "b"]
        assert [e.id for e in registry.list(capability="hitl")] == ["b"]
        assert [e.id for e in registry.list(launchable=True)] == ["a", "b"]
        assert [e.id for e in registry.list(launchable=False)] == ["c"]
        with pytest.raises(ValueError, match="capability"):
            registry.list(capability="flying")

    def test_register_takes_the_same_collision_rule(self) -> None:
        registry = ExecutableRegistry()
        registry.register(_CodeBacked("x"))  # type: ignore[arg-type]
        with pytest.raises(ExecutableCollisionError):
            registry.register(_CodeBacked("x"))  # type: ignore[arg-type]
        assert registry.get_by_template(_CodeBacked("x").template_identity).id == "x"


# ---- paths and reload ---------------------------------------------------------------------------


class TestPaths:
    def test_a_directory_contributes_sorted_json_members_each_failure_reported(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path / "a.json", _doc("a"))
        _write(tmp_path / "b.json", _doc("b"))
        (tmp_path / "notes.txt").write_text("not a document", encoding="utf-8")
        (tmp_path / "bad_json.json").write_text("{not json", encoding="utf-8")
        (tmp_path / "list.json").write_text("[1, 2]", encoding="utf-8")
        (tmp_path / "latin.json").write_bytes(b'{"x": "\xe9"}')
        (tmp_path / "huge.json").write_text(
            " " * (MAX_DOCUMENT_BYTES + 1), encoding="utf-8"
        )
        _write(tmp_path / "invalid.json", {"kind": "fsm"})
        outside = tmp_path.parent / f"{tmp_path.name}-outside.json"
        _write(outside, _doc("outside"))
        symlink_or_skip(tmp_path / "link.json", outside)
        registry = ExecutableRegistry.from_paths([tmp_path])
        assert [e.id for e in registry.list()] == ["a", "b"]
        report = registry.reload()
        failed = {Path(k).name for k in report.failed}
        assert failed == {
            "bad_json.json",
            "list.json",
            "latin.json",
            "huge.json",
            "invalid.json",
            "link.json",
        }
        assert dict((Path(k).name, v) for k, v in report.failed.items())[
            "link.json"
        ] == ("a symbolic link is skipped",)
        assert report.ids == (("a", "1"), ("b", "1"))

    def test_a_file_path_loads_and_a_missing_path_contributes_nothing(
        self, tmp_path: Path
    ) -> None:
        one = _write(tmp_path / "one.json", _doc("one"))
        registry = ExecutableRegistry.from_paths([one, tmp_path / "missing"])
        assert [e.id for e in registry.list()] == ["one"]

    def test_the_first_source_wins_a_duplicate_and_the_refusal_is_reported(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path / "1_first.json", _doc("same", response="first"))
        _write(tmp_path / "2_second.json", _doc("same", response="second"))
        registry = ExecutableRegistry(paths=[tmp_path])
        report = registry.reload()
        assert len(report.collisions) == 1 and "2_second.json" in report.collisions[0]
        winner = registry.get("same")
        assert (
            winner.envelope.body.fsm["states"]["a"]["response_instructions"] == "first"
        )  # type: ignore[attr-defined]

    def test_a_reload_serves_the_new_template_and_keeps_the_old_one_retained(
        self, tmp_path: Path
    ) -> None:
        path = _write(tmp_path / "x.json", _doc("x", response="one"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        old = registry.get("x")
        _write(path, _doc("x", response="two"))
        report = registry.reload()
        new = registry.get("x")
        assert new is not old and new.template_identity != old.template_identity
        assert report.failed == {}
        # a running conversation (or a resume) still resolves the old identity
        assert registry.get_by_template(old.template_identity) is old
        path.unlink()
        registry.reload()
        with pytest.raises(ExecutableNotFoundError):
            registry.get("x")  # the id is gone with the file
        assert (
            registry.get_by_template(old.template_identity) is old
        )  # the identity is not

    def test_a_failing_file_keeps_its_previous_entries_and_is_reported(
        self, tmp_path: Path
    ) -> None:
        good = _write(tmp_path / "x.json", _doc("x", response="one"))
        _write(tmp_path / "y.json", _doc("y"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        before = registry.get("x")
        good.write_text("{broken", encoding="utf-8")
        report = registry.reload()
        assert registry.get("x") is before  # kept
        assert [Path(k).name for k in report.failed] == ["x.json"]
        assert registry.get("y")

    @pytest.mark.parametrize("through_link", [False, True])
    def test_a_directory_that_cannot_be_listed_keeps_every_entry_it_served(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        through_link: bool,
    ) -> None:
        real = tmp_path / "real"
        folder = real / "docs"
        folder.mkdir(parents=True)
        _write(folder / "a.json", _doc("a"))
        _write(folder / "b.json", _doc("b"))
        source = folder
        if through_link:
            symlink_or_skip(tmp_path / "link", real, target_is_directory=True)
            source = tmp_path / "link" / "docs"
        registry = ExecutableRegistry.from_paths([source])
        before = {e.id: e for e in registry.list()}
        assert set(before) == {"a", "b"}
        listdir = os.listdir

        def failing(path: Any = ".") -> list[str]:
            if Path(path).resolve() == folder.resolve():
                raise PermissionError("the share went away")
            return listdir(path)

        monkeypatch.setattr(reading_module.os, "listdir", failing)
        report = registry.reload()
        # the source failed as a whole, so what it served stays served
        assert {e.id: e for e in registry.list()} == before
        assert list(report.failed.values()) == [
            ("unreadable directory: PermissionError",)
        ]
        monkeypatch.undo()
        assert registry.reload().failed == {}
        assert [e.id for e in registry.list()] == ["a", "b"]

    @posix_only("a directory mode bit stops the listing")
    def test_a_directory_with_no_read_permission_keeps_its_entries(
        self, tmp_path: Path
    ) -> None:
        skip_if_root()
        folder = tmp_path / "docs"
        folder.mkdir()
        _write(folder / "a.json", _doc("a"))
        registry = ExecutableRegistry.from_paths([folder])
        before = registry.get("a")
        folder.chmod(0o000)
        try:
            report = registry.reload()
        finally:
            folder.chmod(0o755)
        assert registry.get("a") is before
        assert len(report.failed) == 1

    def test_a_utf8_bom_document_loads(self, tmp_path: Path) -> None:
        (tmp_path / "bom.json").write_bytes(
            b"\xef\xbb\xbf" + json.dumps(_doc("bom")).encode("utf-8")
        )
        registry = ExecutableRegistry.from_paths([tmp_path])
        assert registry.get("bom")
        assert registry.reload().failed == {}

    def test_an_uppercase_json_suffix_is_a_document(self, tmp_path: Path) -> None:
        _write(tmp_path / "Upper.JSON", _doc("upper"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        assert registry.get("upper")

    @pytest.mark.parametrize("order", [("01", "1"), ("1", "01"), ("1.0", "1.00")])
    def test_a_numeric_version_label_equal_to_a_served_one_is_a_collision(
        self, order: tuple[str, str]
    ) -> None:
        # "01" and "1" are the same integer tuple: which one get() served would depend on the
        # order they were added in, so the second one is refused, in either order.
        registry = ExecutableRegistry()
        first = registry.add_document(_doc(version=order[0]))
        with pytest.raises(ExecutableCollisionError, match="already served"):
            registry.add_document(_doc(version=order[1], response="B."))
        assert registry.get("demo") is first
        assert [e.version for e in registry.list()] == [order[0]]

    def test_equal_numeric_labels_from_two_files_are_reported_not_served(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path / "a.json", _doc(version="01"))
        _write(tmp_path / "b.json", _doc(version="1", response="B."))
        registry = ExecutableRegistry.from_paths([tmp_path])
        report = registry.reload()
        assert len(report.collisions) == 1 and "b.json" in report.collisions[0]
        assert registry.get("demo").version == "01"

    def test_memory_entries_survive_a_reload(self, tmp_path: Path) -> None:
        registry = ExecutableRegistry(paths=[tmp_path])
        mine = registry.add_document(_doc("mine"))
        _write(tmp_path / "f.json", _doc("f"))
        registry.reload()
        assert registry.get("mine") is mine and registry.get("f")


def _stat_says_small(monkeypatch: pytest.MonkeyPatch, target: Path) -> None:
    """Make ``Path.stat`` report 10 bytes for *target*: a file that grew after the stat."""
    real = Path.stat

    def stat(self: Path, *args: Any, **kwargs: Any) -> os.stat_result:
        result = real(self, *args, **kwargs)
        if self == target:
            return os.stat_result((*result[:6], 10, *result[7:10]))
        return result

    monkeypatch.setattr(Path, "stat", stat)


class TestReadDocumentIsBounded:
    """B2.1: ``_read_document`` reads one regular file, at most one byte past the bound,
    and refuses what it read past the bound whatever a stat said earlier."""

    def test_a_document_grown_past_the_bound_after_the_stat_is_refused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        grown = tmp_path / "grown.json"
        grown.write_bytes(b'{"a": 1}' + b" " * (MAX_DOCUMENT_BYTES + 5000))
        _stat_says_small(monkeypatch, grown)
        data, problem = reading_module._read_document(grown)
        assert data is None
        assert problem == f"larger than {MAX_DOCUMENT_BYTES} bytes"

    def test_a_document_of_exactly_the_bound_is_read(self, tmp_path: Path) -> None:
        exact = tmp_path / "exact.json"
        exact.write_bytes(b'{"a": 1}' + b" " * (MAX_DOCUMENT_BYTES - 8))
        assert reading_module._read_document(exact) == ({"a": 1}, None)

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
    def test_a_special_file_reached_past_the_member_check_is_refused_without_blocking(
        self, tmp_path: Path
    ) -> None:
        fifo = tmp_path / "pipe.json"
        os.mkfifo(fifo)
        results: list[Any] = []
        finished = run_unless_fifo_blocks(
            lambda: results.append(reading_module._read_document(fifo)), fifo
        )
        assert finished, "_read_document blocked on a FIFO"
        assert results == [(None, "unreadable: OSError")]

    def test_a_symbolic_link_is_not_followed(self, tmp_path: Path) -> None:
        real = _write(tmp_path / "real.json", {"a": 1})
        link = tmp_path / "link.json"
        symlink_or_skip(link, real)
        assert reading_module._read_document(link) == (None, "unreadable: OSError")


class TestAtomicReload:
    def test_a_run_started_before_a_reload_finishes_on_the_old_template(
        self, tmp_path: Path
    ) -> None:
        path = _write(tmp_path / "x.json", _doc("x", response="one"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        old = registry.get("x")

        async def scenario() -> tuple[RunResult, Any]:
            llm = _Gated(extraction_data={"result": "1"}, default_response="r")
            llm.arm()
            run = asyncio.create_task(
                old.arun({"topic": "t"}, context=RunContext(llm_interface=llm))
            )
            await asyncio.wait_for(llm.entered.wait(), _BOUND)
            # the run is in flight: it holds a pin on the OLD template
            assert registry._pins == {old.template_identity: 1}
            _write(path, _doc("x", response="two"))
            registry.reload()
            new = registry.get("x")
            llm.release.set()
            return await asyncio.wait_for(run, _BOUND), new

        result, new = asyncio.run(scenario())
        assert result.identity.template_identity == old.template_identity
        assert new.template_identity != old.template_identity
        assert result.success
        assert registry._pins == {}

    def test_a_reader_thread_sees_only_wholly_old_or_wholly_new_snapshots(
        self, tmp_path: Path, timing_factor: float
    ) -> None:
        # A busy-loop reader against 30 reloads is the shape of the stress test that stalled
        # inside coverage's data lock on CPython 3.12.16 in CI (test_core_hardening_seam skips
        # under a tracer for the same reason); every untraced leg still runs it.
        if timing_factor > 1:
            pytest.skip("stalls inside coverage's tracer on CPython 3.12 (CI)")
        x = tmp_path / "x.json"
        y = tmp_path / "y.json"
        _write(x, _doc("x", "1"))
        _write(y, _doc("y", "1"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        stop = threading.Event()
        started = threading.Event()
        seen: set[tuple[tuple[str, str], ...]] = set()
        samples = 0

        def reader() -> None:
            nonlocal samples
            started.set()
            while not stop.is_set():
                seen.add(tuple((e.id, e.version) for e in registry.list()))
                samples += 1

        thread = threading.Thread(target=reader)
        thread.start()
        assert started.wait(_BOUND)
        for generation in range(30):
            label = "2" if generation % 2 == 0 else "1"
            _write(x, _doc("x", label))
            _write(y, _doc("y", label))
            registry.reload()
        stop.set()
        thread.join(_BOUND)
        assert not thread.is_alive()
        assert samples > 0
        allowed = {(("x", "1"), ("y", "1")), (("x", "2"), ("y", "2"))}
        assert seen <= allowed, f"a torn snapshot was visible: {seen - allowed}"

    def test_a_reload_never_edits_an_installed_snapshot_and_swaps_once(
        self, tmp_path: Path
    ) -> None:
        """Kills: an in-place edit of the live snapshot, a swap in two steps (a half-new view)."""
        import ast
        import inspect
        import textwrap

        path = _write(tmp_path / "x.json", _doc("x", "1"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        installed = registry._snapshot
        frozen = dict(installed.entries)
        _write(path, _doc("x", "2"))
        registry.reload()
        assert registry._snapshot is not installed
        assert installed.entries == frozen  # the old view is whole
        tree = ast.parse(textwrap.dedent(inspect.getsource(ExecutableRegistry.reload)))
        swaps = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(
                isinstance(t, ast.Attribute) and t.attr == "_snapshot"
                for t in n.targets
            )
        ]
        assert len(swaps) == 1

    def test_no_read_validation_or_log_runs_under_the_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Kills: a loader, a file read or a logger call moved under ``_lock``."""
        _write(tmp_path / "x.json", _doc("x"))
        (tmp_path / "broken.json").write_text("{broken", encoding="utf-8")
        registry = ExecutableRegistry(paths=[tmp_path])

        class _SpyLock:
            def __init__(self) -> None:
                self._lock = threading.Lock()
                self.held = False

            def __enter__(self) -> None:
                self._lock.acquire()
                self.held = True

            def __exit__(self, *exc: object) -> None:
                self.held = False
                self._lock.release()

        spy = _SpyLock()
        registry._lock = spy  # type: ignore[assignment]
        violations: list[str] = []

        def guard(name: str, real: Any) -> Any:
            def wrapper(*a: Any, **k: Any) -> Any:
                if spy.held:
                    violations.append(name)
                return real(*a, **k)

            return wrapper

        monkeypatch.setattr(
            registry_module,
            "load_executable",
            guard("load", registry_module.load_executable),
        )
        monkeypatch.setattr(
            reading_module.json, "loads", guard("json", reading_module.json.loads)
        )
        monkeypatch.setattr(reading_module.os, "listdir", guard("listdir", os.listdir))
        monkeypatch.setattr(
            reading_module,
            "resolve_within",
            guard("confine", reading_module.resolve_within),
        )
        monkeypatch.setattr(
            registry_module.logger,
            "warning",
            guard("log", registry_module.logger.warning),
        )
        report = registry.reload()
        registry.add_document(_doc("y"))
        registry.get("x")
        registry.pin(registry.get("x"))
        registry.unpin(registry.get("x"))
        assert report.failed  # the broken file made the log call happen
        assert violations == []


# ---- retention -------------------------------------------------------------------------------------


class TestRetention:
    def test_many_runs_with_distinct_inputs_retain_one_template_and_no_instance(
        self,
    ) -> None:
        registry = ExecutableRegistry()
        registry.add_document(_doc())
        exe = registry.get("demo")
        for n in range(200):  # distinct task text on every run
            result = exe.run({"topic": f"task number {n}"}, context=_context())
            assert result.success
        for _ in range(10_000):
            registry.get("demo").instantiate()
        gc.collect()
        assert list(registry._retained) == [exe.template_identity]
        assert registry._pins == {}
        assert [o for o in gc.get_objects() if isinstance(o, FsmInstance)] == []
        assert len(registry._snapshot.entries) == 1

    def test_more_than_the_bound_evicts_the_oldest_unpinned_only(
        self, tmp_path: Path
    ) -> None:
        path = _write(tmp_path / "x.json", _doc("x", response="r0"))
        registry = ExecutableRegistry.from_paths([tmp_path], max_retained_templates=3)
        identities = [registry.get("x").template_identity]
        for n in range(1, 6):
            _write(path, _doc("x", response=f"r{n}"))
            registry.reload()
            identities.append(registry.get("x").template_identity)
        assert len(set(identities)) == 6
        assert len(registry._retained) == 3
        for old in identities[:3]:
            with pytest.raises(ExecutableEvictedError, match=old):
                registry.get_by_template(old)
        for kept in identities[3:]:
            assert registry.get_by_template(kept).template_identity == kept

    def test_a_pinned_template_survives_pressure_and_is_evictable_after_unpin(
        self, tmp_path: Path
    ) -> None:
        path = _write(tmp_path / "x.json", _doc("x", response="r0"))
        registry = ExecutableRegistry.from_paths([tmp_path], max_retained_templates=2)
        old = registry.get("x")
        registry.pin(old)
        registry.pin(old)  # counted: two runs in flight
        for n in range(1, 8):
            _write(path, _doc("x", response=f"r{n}"))
            registry.reload()
        assert registry.get_by_template(old.template_identity) is old
        registry.unpin(old)
        assert registry._pins == {old.template_identity: 1}  # one run left
        registry.unpin(old)
        assert registry._pins == {}
        for n in range(8, 12):  # pressure again: now the oldest unpinned goes
            _write(path, _doc("x", response=f"r{n}"))
            registry.reload()
        with pytest.raises(ExecutableEvictedError):
            registry.get_by_template(old.template_identity)
        registry.unpin(old)  # a stray unpin changes nothing
        assert registry._pins == {}

    def test_the_bound_is_validated_and_the_default_is_a_constant(self) -> None:
        assert MAX_RETAINED_TEMPLATES >= 16
        for bad in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="max_retained_templates"):
                ExecutableRegistry(max_retained_templates=bad)  # type: ignore[arg-type]

    def test_a_template_pinned_after_eviction_is_retained_again(
        self, tmp_path: Path
    ) -> None:
        path = _write(tmp_path / "x.json", _doc("x", response="r0"))
        registry = ExecutableRegistry.from_paths([tmp_path], max_retained_templates=1)
        old = registry.get("x")
        _write(path, _doc("x", response="r1"))
        registry.reload()
        with pytest.raises(ExecutableEvictedError):
            registry.get_by_template(old.template_identity)
        registry.pin(old)  # the running executable re-registers itself
        assert registry.get_by_template(old.template_identity) is old

    def test_a_registry_built_adapter_pins_through_the_registry(self) -> None:
        registry = ExecutableRegistry()
        exe = registry.add_document(_doc())
        assert isinstance(exe, GraphExecutable) and exe.pins is registry


class TestRebuild:
    def test_a_logged_record_rebuilds_and_a_tampered_one_fails(self) -> None:
        registry = ExecutableRegistry()
        document = _doc()
        document["variables"] = ["tone"]
        document["body"]["fsm"]["states"]["a"]["response_instructions"] = "Be {{tone}}."
        exe = registry.add_document(document)
        instance = exe.instantiate(variables={"tone": "kind"})
        rebuilt = registry.rebuild(
            exe.template_identity, instance.record, instance.instance_identity
        )
        assert rebuilt.instance_identity == instance.instance_identity
        with pytest.raises(InstanceIdentityMismatchError):
            registry.rebuild(
                exe.template_identity,
                {"options": {}, "variables": {"tone": "cold"}},
                instance.instance_identity,
            )
        with pytest.raises(InstanceIdentityMismatchError):
            registry.rebuild(exe.template_identity, instance.record, "0" * 64)

    def test_an_unretained_template_is_named_never_guessed(self) -> None:
        registry = ExecutableRegistry()
        with pytest.raises(ExecutableEvictedError, match="f" * 64):
            registry.rebuild("f" * 64, {"options": {}, "variables": {}}, "0" * 64)

    def test_a_code_backed_executable_has_no_instance_to_rebuild(self) -> None:
        registry = ExecutableRegistry()
        code = _CodeBacked("c")
        registry.register(code)  # type: ignore[arg-type]
        with pytest.raises(ExecutableError, match="no static instance"):
            registry.rebuild(code.template_identity, {}, "0" * 64)


# ---- sources ----------------------------------------------------------------------------------------


class TestSources:
    def test_each_factory_is_called_once_and_documents_and_objects_both_load(
        self,
    ) -> None:
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        calls: list[str] = []

        def mine() -> list[Any]:
            calls.append("mine")
            return [_doc("from_doc"), _CodeBacked("from_code")]

        sources.register("mine", mine)
        registry = ExecutableRegistry(sources=sources)
        report = registry.load_sources()
        assert [e.id for e in registry.list()] == ["from_code", "from_doc"]
        assert report.failed == {} and report.collisions == ()
        registry.load_sources()
        assert calls == ["mine"]  # called once
        sources.register("later", lambda: [_doc("later")])
        registry.load_sources()
        assert calls == ["mine"] and registry.get("later")

    def test_a_failing_factory_or_item_is_reported_not_raised(self) -> None:
        sources: NameRegistry[Any] = NameRegistry("executable_sources")

        def boom() -> list[Any]:
            raise RuntimeError("plugin broke")

        sources.register("boom", boom)
        sources.register("mixed", lambda: [_doc("ok"), {"kind": "fsm"}, _doc("ok")])
        registry = ExecutableRegistry(sources=sources)
        report = registry.load_sources()
        assert "boom" in report.failed and "mixed" in report.failed
        assert len(report.collisions) == 1 and "'ok'" in report.collisions[0]
        assert [e.id for e in registry.list()] == ["ok"]

    def test_a_factory_exception_text_is_not_reported_or_logged(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A source factory's exception text may carry a secret: the report and the log name
        the class only. Kills: the text back in the message."""
        sources: NameRegistry[Any] = NameRegistry("executable_sources")

        def leak() -> list[Any]:
            raise RuntimeError("DB password=hunter2 in dsn")

        sources.register("leak", leak)
        warned: list[str] = []
        monkeypatch.setattr(registry_module.logger, "warning", warned.append)
        report = ExecutableRegistry(sources=sources).load_sources()
        assert report.failed == {"leak": ("RuntimeError",)}
        assert warned and all("hunter2" not in w for w in warned)
        assert "hunter2" not in repr(report)

    def test_an_adapter_that_raises_a_type_error_is_reported_by_class_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An adapter or item raising something that is not an ``ExecutableError`` is reported,
        never raised, by ``load_sources``. Kills: ``except ExecutableError`` only."""
        kinds: NameRegistry[Any] = NameRegistry("executable_kinds")

        def adapter(envelope: Any, *, pins: Any) -> Any:
            raise TypeError("token=s3cret in an adapter")

        kinds.register("fsm", adapter)
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        sources.register("docs", lambda: [_doc("x")])
        warned: list[str] = []
        monkeypatch.setattr(registry_module.logger, "warning", warned.append)
        report = ExecutableRegistry(kinds=kinds, sources=sources).load_sources()
        assert report.failed == {"docs": ("TypeError",)}
        assert warned and all("s3cret" not in w for w in warned)

    def test_a_second_load_sources_waits_for_a_factory_still_running(
        self, timing_factor: float
    ) -> None:
        """Two threads call ``load_sources`` while the first factory is still running: the
        second does not return before the names are registered (it used to return at once with
        an empty list, the name already counted as called). Kills: ``_called`` filled and the
        lock dropped before the factory runs."""
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        entered = threading.Event()
        release = threading.Event()
        calls: list[str] = []

        def slow() -> list[Any]:
            calls.append("slow")
            entered.set()
            release.wait(10 * timing_factor)
            return [_doc("late")]

        sources.register("slow", slow)
        registry = ExecutableRegistry(sources=sources)
        seen: dict[str, list[str]] = {}

        def load(label: str) -> None:
            registry.load_sources()
            seen[label] = [e.id for e in registry.list()]

        first = threading.Thread(target=load, args=("first",), daemon=True)
        second = threading.Thread(target=load, args=("second",), daemon=True)
        try:
            first.start()
            assert entered.wait(10 * timing_factor)
            second.start()
            second.join(0.5 * timing_factor)
            assert second.is_alive(), (
                "the second load_sources returned before the factory"
            )
            assert seen == {}
        finally:
            release.set()
            first.join(10 * timing_factor)
            second.join(10 * timing_factor)
        assert not first.is_alive() and not second.is_alive()
        assert seen == {"first": ["late"], "second": ["late"]}
        assert calls == ["slow"] and len(registry.list()) == 1

    def test_a_factory_that_calls_load_sources_on_its_own_thread_does_not_deadlock(
        self, timing_factor: float
    ) -> None:
        """``_load_lock`` is re-entrant: a factory (or a hook it runs) that calls
        ``load_sources()`` or ``reload()`` itself returns instead of waiting for itself. Kills:
        a plain ``Lock``."""
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        inner: list[Any] = []

        def reentrant() -> list[Any]:
            inner.append(registry.load_sources())
            inner.append(registry.reload())
            return [_doc("again")]

        sources.register("reentrant", reentrant)
        registry = ExecutableRegistry(sources=sources)
        worker = threading.Thread(target=registry.load_sources, daemon=True)
        worker.start()
        worker.join(10 * timing_factor)
        assert not worker.is_alive(), "load_sources deadlocked on its own lock"
        assert len(inner) == 2
        assert [e.id for e in registry.list()] == ["again"]

    def test_a_file_whose_adapter_raises_is_reported_and_the_rest_load(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``reload`` and ``_load_file``: the same rule for a path source. Kills: the old
        ``except ExecutableError`` only (a ``TypeError`` aborted every file)."""
        kinds: NameRegistry[Any] = NameRegistry("executable_kinds")

        def adapter(envelope: Any, *, pins: Any) -> Any:
            if envelope.id == "bad":
                raise TypeError("token=s3cret in an adapter")
            return EXECUTABLE_KINDS.resolve("fsm")(envelope, pins=pins)

        kinds.register("fsm", adapter)
        _write(tmp_path / "bad.json", _doc("bad"))
        _write(tmp_path / "good.json", _doc("good"))
        warned: list[str] = []
        monkeypatch.setattr(registry_module.logger, "warning", warned.append)
        registry = ExecutableRegistry([tmp_path], kinds=kinds)
        report = registry.reload()
        assert {Path(k).name: v for k, v in report.failed.items()} == {
            "bad.json": ("unusable: TypeError",)
        }
        assert [e.id for e in registry.list()] == ["good"]
        assert warned and all("s3cret" not in w for w in warned)

    def test_a_keyboard_interrupt_from_a_factory_is_not_caught(self) -> None:
        sources: NameRegistry[Any] = NameRegistry("executable_sources")

        def stop() -> list[Any]:
            raise KeyboardInterrupt

        sources.register("stop", stop)
        with pytest.raises(KeyboardInterrupt):
            ExecutableRegistry(sources=sources).load_sources()

    def test_the_default_sources_namespace_has_no_l6_package_behind_it(self) -> None:
        """D4: the engine registers built-ins by name only. A fresh interpreter that imports the
        executables package loads no subpackage."""
        code = (
            "import sys, fsm_llm.engine.executables\n"
            "bad = [m for m in sys.modules if m.split('.')[:2] in ("
            "['fsm_llm', 'agents'], ['fsm_llm', 'reasoning'], ['fsm_llm', 'workflows'], "
            "['fsm_llm', 'synthesis'], ['fsm_llm', 'meta'], ['fsm_llm', 'monitor'], ['fsm_llm', 'eval'], "
            "['fsm_llm', 'testing'])]\n"
            "print(bad)\n"
        )
        root = Path(__file__).resolve().parents[2]
        out = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            env={
                "PYTHONPATH": str(root / "src"),
                "PATH": os.environ.get("PATH", ""),
                **passthrough_env(),
            },
            check=True,
        )
        assert out.stdout.strip() == "[]"


class TestMemoryEntriesComeFirst:
    """Plan a555dcfe step 20 (D-031): a registered built-in never loses its id to a file."""

    def test_a_file_named_like_a_source_built_in_is_refused_and_warns_once(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path / "react.json", _doc("react", response="from the file"))
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        builtin = _CodeBacked("react")
        sources.register("builtin", lambda: [builtin])
        registry = ExecutableRegistry.from_paths([tmp_path], sources=sources)
        warned: list[str] = []
        monkeypatch.setattr(registry_module.logger, "warning", warned.append)

        report = registry.load_sources()

        assert registry.get("react") is builtin
        assert report.failed == {}
        assert [m for m in warned if "react" in m] and len(warned) == 1
        assert "executable refused" in warned[0] and "react.json" in warned[0]
        # a later reload keeps the built-in
        registry.reload()
        assert registry.get("react") is builtin

    def test_register_after_the_files_displaces_a_file_entry_and_says_so(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _write(tmp_path / "x.json", _doc("x"))
        registry = ExecutableRegistry.from_paths([tmp_path])
        warned: list[str] = []
        monkeypatch.setattr(registry_module.logger, "warning", warned.append)
        builtin = _CodeBacked("x")

        registry.register(builtin)  # type: ignore[arg-type]

        assert registry.get("x") is builtin
        assert len(warned) == 1 and "x.json" in warned[0]

    def test_two_registered_entries_still_collide_and_the_first_stays(self) -> None:
        registry = ExecutableRegistry()
        first = _CodeBacked("same")
        registry.register(first)  # type: ignore[arg-type]
        with pytest.raises(ExecutableCollisionError):
            registry.register(_CodeBacked("same"))  # type: ignore[arg-type]
        assert registry.get("same") is first

    def test_the_order_of_the_paths_still_decides_two_files(
        self, tmp_path: Path
    ) -> None:
        one, two = tmp_path / "one", tmp_path / "two"
        one.mkdir()
        two.mkdir()
        _write(one / "d.json", _doc("d", response="first"))
        _write(two / "d.json", _doc("d", response="second"))
        registry = ExecutableRegistry.from_paths([two, one])
        assert registry.get("d").template_identity == (
            ExecutableRegistry.from_paths([two]).get("d").template_identity
        )

    @pytest.mark.parametrize("version", ["2", "999", "1.0", "0.9"])
    def test_a_file_of_a_registered_id_is_refused_at_any_version(
        self, tmp_path: Path, version: str
    ) -> None:
        _write(tmp_path / "x.json", _doc("react", version))
        registry = ExecutableRegistry([tmp_path])
        builtin = _CodeBacked("react")
        registry.register(builtin)  # type: ignore[arg-type]

        report = registry.reload()

        assert registry.get("react") is builtin
        assert registry.source_of("react") is None
        assert registry.list() == [builtin]
        with pytest.raises(ExecutableNotFoundError):
            registry.get("react", version)
        assert report.failed == {}
        assert len(report.collisions) == 1
        assert f"'react' version {version!r}" in report.collisions[0]
        assert "served from memory" in report.collisions[0]
        assert "x.json" in report.collisions[0]

    @pytest.mark.parametrize("version", ["2", "999", "1.0", "0.9"])
    def test_a_source_built_in_loaded_after_the_files_displaces_any_version(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str
    ) -> None:
        _write(tmp_path / "x.json", _doc("react", version))
        sources: NameRegistry[Any] = NameRegistry("executable_sources")
        builtin = _CodeBacked("react")
        sources.register("builtin", lambda: [builtin])
        registry = ExecutableRegistry.from_paths([tmp_path], sources=sources)
        warned: list[str] = []
        monkeypatch.setattr(registry_module.logger, "warning", warned.append)

        registry.load_sources()

        assert registry.get("react") is builtin
        assert registry.list() == [builtin]
        assert len(warned) == 1
        assert "executable refused" in warned[0] and "x.json" in warned[0]

    @pytest.mark.parametrize("version", ["2", "999", "1.0", "0.9"])
    def test_a_file_added_later_is_refused_by_the_next_reload(
        self, tmp_path: Path, version: str
    ) -> None:
        registry = ExecutableRegistry([tmp_path])
        builtin = _CodeBacked("react")
        registry.register(builtin)  # type: ignore[arg-type]
        assert registry.reload().collisions == ()

        _write(tmp_path / "x.json", _doc("react", version))
        report = registry.reload()

        assert registry.get("react") is builtin
        assert registry.list() == [builtin]
        assert len(report.collisions) == 1 and "x.json" in report.collisions[0]

    def test_the_directory_loader_serves_the_shipped_react_beside_a_v999_file(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import fsm_llm.agents  # noqa: F401  (registers the agents source)
        from fsm_llm.engine.executables.directory import load_directory_registry

        shipped = ExecutableRegistry()
        shipped.load_sources()
        _write(tmp_path / "x.json", _doc("react", "999"))
        capsys.readouterr()

        registry = load_directory_registry(tmp_path, shipped.list(), prog="prog-x")

        assert registry.get("react").version == "1"
        assert (
            registry.get("react").template_identity
            == shipped.get("react").template_identity
        )
        lines = [
            line
            for line in capsys.readouterr().err.splitlines()
            if "warning" in line and "react" in line
        ]
        assert len(lines) == 1
        assert "prog-x" in lines[0] and "served from memory" in lines[0]

    def test_two_registered_versions_of_one_id_still_serve_the_greater(self) -> None:
        registry = ExecutableRegistry()
        registry.register(_CodeBacked("same"))  # type: ignore[arg-type]
        newer = _CodeBacked("same", "2")
        registry.register(newer)  # type: ignore[arg-type]
        assert registry.get("same") is newer

    def test_two_files_of_an_id_no_memory_entry_holds_serve_the_greater(
        self, tmp_path: Path
    ) -> None:
        _write(tmp_path / "one.json", _doc("d", "1"))
        _write(tmp_path / "two.json", _doc("d", "2"))
        registry = ExecutableRegistry([tmp_path])
        registry.register(_CodeBacked("other"))  # type: ignore[arg-type]

        report = registry.reload()

        assert report.collisions == ()
        assert registry.get("d").version == "2"


# ---- aliases --------------------------------------------------------------------------------------------


class TestAliases:
    def _registry(self) -> tuple[ExecutableRegistry, Any, Any]:
        registry = ExecutableRegistry()
        one = registry.add_document(_doc("react", "1", response="one"))
        two = registry.add_document(_doc("react", "2", response="two"))
        return registry, one, two

    def test_the_weights_are_validated(self) -> None:
        for bad in (
            {},
            {"1": -1},
            {"1": 0},
            {"1": True},
            {"1": float("nan")},
            {"1": float("inf")},
            {"1": "2"},
            {"": 1},
        ):
            with pytest.raises(ValueError):
                make_alias("a", bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="alias name"):
            make_alias(" ", {"1": 1})
        assert make_alias("a", {"b": 1, "a": 2}).routes == (("a", 2.0), ("b", 1.0))

    def test_an_assignment_is_reproducible(self) -> None:
        registry, _, _ = self._registry()
        registry.set_alias("react", {"1": 70, "2": 30})
        first = [
            registry.resolve("react", experiment="e1", conversation_id=f"c{n}").route
            for n in range(50)
        ]
        again = [
            registry.resolve("react", experiment="e1", conversation_id=f"c{n}").route
            for n in range(50)
        ]
        assert first == again
        other = ExecutableRegistry()
        other.add_document(_doc("react", "1"))
        other.add_document(_doc("react", "2"))
        other.set_alias("react", {"2": 30, "1": 70})  # key order is irrelevant
        assert first == [
            other.resolve("react", experiment="e1", conversation_id=f"c{n}").route
            for n in range(50)
        ]

    def test_the_draw_is_pinned_by_a_golden(self) -> None:
        """A change of the hash recipe moves every assignment: this row fails on it."""
        spec = make_alias("a", {"1": 1, "2": 1})
        assert [pick_route(spec, "exp", f"c{n}") for n in range(8)] == [
            pick_route(spec, "exp", f"c{n}") for n in range(8)
        ]
        import hashlib

        for n in range(8):
            digest = hashlib.sha256(f"exp:c{n}".encode()).hexdigest()
            expected = "1" if int(digest[:16], 16) / 2**64 < 0.5 else "2"
            assert pick_route(spec, "exp", f"c{n}") == expected

    def test_the_split_is_within_tolerance_over_a_fixed_id_range(self) -> None:
        registry, _, _ = self._registry()
        registry.set_alias("react", {"1": 70, "2": 30})
        picks = [
            registry.resolve(
                "react", experiment="exp", conversation_id=f"conv-{n}"
            ).route
            for n in range(4000)
        ]
        share = picks.count("1") / len(picks)
        assert 0.66 < share < 0.74
        # a different experiment name re-draws the same conversations
        other = [
            registry.resolve(
                "react", experiment="exp2", conversation_id=f"conv-{n}"
            ).route
            for n in range(4000)
        ]
        assert other != picks

    def test_a_pinned_identity_is_served_and_never_rolls(self) -> None:
        registry, one, two = self._registry()
        registry.set_alias("react", {"1": 1, "2": 0.000001})
        resolution = registry.resolve(
            "react", pinned_template_identity=two.template_identity
        )
        assert resolution.executable is two and resolution.route == "pinned"
        assert resolution.template_identity == two.template_identity
        # no seed is needed either: a resumed conversation never rolls
        assert (
            registry.resolve(
                "react", pinned_template_identity=one.template_identity
            ).executable
            is one
        )
        with pytest.raises(ExecutableEvictedError):
            registry.resolve("react", pinned_template_identity="e" * 64)

    def test_a_route_may_name_a_template_identity(self) -> None:
        registry, one, _ = self._registry()
        assert is_template_identity(one.template_identity)
        assert not is_template_identity("1")
        # `$` before a final newline must not pass: an identity ends where the key ends
        assert is_template_identity(one.template_identity)
        assert not is_template_identity(one.template_identity + "\n")
        registry.set_alias("pick", {one.template_identity: 1}, target="react")
        got = registry.resolve("pick")
        assert got.executable is one and got.route == one.template_identity

    def test_a_single_route_needs_no_seed_and_several_routes_do(self) -> None:
        registry, _, two = self._registry()
        registry.set_alias("only", {"2": 1}, target="react")
        assert registry.resolve("only").executable is two
        registry.set_alias("react", {"1": 1, "2": 1})
        with pytest.raises(ValueError, match="experiment name and a conversation id"):
            registry.resolve("react")
        with pytest.raises(ValueError):
            registry.resolve("react", experiment="e")

    def test_a_zero_weight_route_is_never_picked(self) -> None:
        spec = make_alias("a", {"1": 0, "2": 1, "3": 0})
        assert {pick_route(spec, "e", f"c{n}") for n in range(200)} == {"2"}

    def test_a_plain_id_resolves_to_its_greatest_version(self) -> None:
        registry, _, two = self._registry()
        got = registry.resolve("react")
        assert got.executable is two and got.route == "2"
        with pytest.raises(ExecutableNotFoundError):
            registry.resolve("ghost")

    def test_a_route_to_a_version_that_does_not_exist_is_a_named_miss(self) -> None:
        registry, _, _ = self._registry()
        registry.set_alias("react", {"9": 1})
        with pytest.raises(ExecutableNotFoundError, match="version '9'"):
            registry.resolve("react")
