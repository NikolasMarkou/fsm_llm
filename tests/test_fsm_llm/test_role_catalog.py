"""``RoleCatalog``, the host's objects behind role names (plan 32019baf, step 7).

Connections (an interface, or a factory called once and lazily), the tool registry (the
superset), approvals whose mode is derived from the object, the frozen ``facts()`` shape that
``core.verify.roles`` will read duck-typed, the de-duplicated ``usage()`` and the import rules
(``import fsm_llm`` and ``import fsm_llm.engine.roles`` load neither ``tools`` nor ``policy``).
``API(roles=)`` (step 9) hands it to the rules of ``_require_roles``: ``test_role_wiring.py``.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import CompletionRequest, LLMUsage
from fsm_llm.core.definitions import FSMError, MissingExecutorError
from fsm_llm.core.definitions.role import (
    ROLE_APPROVAL_MODE_FLAGGED,
    ROLE_APPROVAL_MODE_NONE,
    ROLE_APPROVAL_MODE_POLICY,
)
from fsm_llm.engine.roles import RoleCatalog
from fsm_llm.llm import LLMInterface
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolAnnotations, ToolRegistry
from tests.test_fsm_llm_regression.test_import_laziness import (
    loaded_by_import,
    loaded_by_import_of,
)
from tests.test_fsm_llm_regression.workflow_support import passthrough_env

_REPO = Path(__file__).resolve().parents[2]
_ROLES_SOURCE = _REPO / "src" / "fsm_llm" / "engine" / "roles.py"
_SECRET = "sk-secret-credential-0123456789"


def _llm(*texts: str) -> ScriptedLLM:
    return ScriptedLLM(list(texts))


def _call(llm: ScriptedLLM, times: int = 1) -> None:
    for _ in range(times):
        llm.complete(CompletionRequest(messages=[{"role": "user", "content": "x"}]))


def _noop(**_: Any) -> str:
    return "ok"


def _registry() -> ToolRegistry:
    """One tool of each flavour, registered in an order that is not the sorted one."""
    registry = ToolRegistry()
    registry.register_function(
        _noop,
        name="zeta_unannotated",
        description="no hints at all",
        parameter_schema={},
    )
    registry.register_function(
        _noop,
        name="mid_flagged",
        description="asks first",
        parameter_schema={},
        requires_approval=True,
        annotations=ToolAnnotations(read_only=False, destructive=True),
    )
    registry.register_function(
        _noop,
        name="beta_sender",
        description="side effects on the open world",
        parameter_schema={},
        annotations=ToolAnnotations(read_only=False, open_world=True),
    )
    registry.register_function(
        _noop,
        name="alpha_reader",
        description="reads a closed store",
        parameter_schema={},
        annotations=ToolAnnotations(read_only=True, open_world=False),
    )
    return registry


class TestConnections:
    def test_interface_given_directly_is_returned_as_is(self):
        llm = _llm()
        catalog = RoleCatalog({"writer": llm})
        assert catalog.interface("writer") is llm

    def test_factory_is_lazy_and_cached(self):
        calls: list[int] = []
        built = _llm()

        def factory() -> LLMInterface:
            calls.append(1)
            return built

        catalog = RoleCatalog({"writer": factory})
        catalog.facts()
        catalog.usage()
        assert calls == []  # nothing asked for the interface yet
        first = catalog.interface("writer")
        assert catalog.interface("writer") is first is built
        assert calls == [1]

    def test_factory_runs_once_under_concurrent_first_use(self):
        calls: list[int] = []
        built = _llm()
        threads_n = 12
        gate = threading.Barrier(threads_n)

        def factory() -> LLMInterface:
            calls.append(1)
            time.sleep(0.05)  # a slow build widens the window a second caller would use
            return built

        catalog = RoleCatalog({"writer": factory})
        results: list[Any] = []

        def use() -> None:
            gate.wait()
            results.append(catalog.interface("writer"))

        workers = [threading.Thread(target=use) for _ in range(threads_n)]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=10)
        assert len(results) == threads_n
        assert all(result is built for result in results)
        assert len(calls) == 1

    # B-05: one lock per name, a short table lock, a clear error for a factory that asks for itself

    @staticmethod
    def _within(call: Any, seconds: float = 10.0) -> tuple[bool, Any]:
        """Run *call* on a daemon thread: ``(finished in time, result or exception)``. A hang
        fails the row at the bound and never hangs the suite."""
        box: list[Any] = []
        done = threading.Event()

        def run() -> None:
            try:
                box.append(call())
            except BaseException as exc:
                box.append(exc)
            done.set()

        threading.Thread(target=run, daemon=True).start()
        return done.wait(seconds), (box[0] if box else None)

    def test_a_factory_may_ask_the_catalog_for_another_connection(self):
        """Kills: one lock for every name (the call never returns on the parent)."""
        strong = _llm()
        holder: dict[str, RoleCatalog] = {}
        catalog = RoleCatalog(
            {
                "strong": lambda: strong,
                "cheap": lambda: holder["catalog"].interface("strong"),
            }
        )
        holder["catalog"] = catalog
        finished, got = self._within(lambda: catalog.interface("cheap"))
        assert finished and got is strong
        assert catalog.interface("cheap") is strong
        assert catalog.built_interfaces() == (strong,)  # one object under two names

    def test_a_factory_that_asks_for_its_own_name_is_an_error_not_a_wait(self):
        holder: dict[str, RoleCatalog] = {}
        catalog = RoleCatalog({"loop": lambda: holder["catalog"].interface("loop")})
        holder["catalog"] = catalog
        for _ in range(
            2
        ):  # the failed build left nothing held: the next use fails the same way
            finished, got = self._within(lambda: catalog.interface("loop"))
            assert finished and isinstance(got, FSMError)
            assert "loop" in str(got) and got.__cause__ is None
        assert catalog._builder == {}

    def test_two_factories_that_ask_each_other_end_in_an_error(self):
        holder: dict[str, RoleCatalog] = {}
        catalog = RoleCatalog(
            {
                "a": lambda: holder["catalog"].interface("b"),
                "b": lambda: holder["catalog"].interface("a"),
            }
        )
        holder["catalog"] = catalog
        finished, got = self._within(lambda: catalog.interface("a"))
        assert finished and isinstance(got, FSMError)

    def test_a_slow_factory_blocks_no_other_connection_and_no_read(self):
        """Kills: one lock for every name (an unrelated first use, ``usage()`` and
        ``built_interfaces()`` waited behind the slow factory)."""
        entered, release = threading.Event(), threading.Event()
        other = _llm()
        built_first = _llm()

        def slow() -> LLMInterface:
            entered.set()
            release.wait(10)
            return built_first

        catalog = RoleCatalog({"slow": slow, "other": lambda: other, "direct": _llm()})
        slow_result: list[Any] = []
        worker = threading.Thread(
            target=lambda: slow_result.append(catalog.interface("slow")), daemon=True
        )
        worker.start()
        try:
            assert entered.wait(10)
            finished, got = self._within(lambda: catalog.interface("other"), 5)
            assert finished and got is other
            finished, _ = self._within(lambda: catalog.usage(), 5)
            assert finished
            finished, got = self._within(lambda: catalog.built_interfaces(), 5)
            assert finished and other in got
            # a second caller of the SAME name waits for the one build and gets its object
            second = threading.Thread(
                target=lambda: slow_result.append(catalog.interface("slow")),
                daemon=True,
            )
            second.start()
        finally:
            release.set()
        worker.join(10)
        second.join(10)
        assert slow_result == [built_first, built_first]

    def test_two_names_one_factory_object_are_two_interfaces(self):
        catalog = RoleCatalog({"a": _llm, "b": _llm})
        assert catalog.interface("a") is not catalog.interface("b")

    def test_failing_factory_names_the_connection_and_never_its_closure(self):
        def boom() -> LLMInterface:
            # The closure holds a credential and the exception message quotes it: neither
            # may reach the catalog's error.
            raise RuntimeError(f"provider rejected key {_SECRET}")

        catalog = RoleCatalog({"writer": boom})
        with pytest.raises(FSMError) as caught:
            catalog.interface("writer")
        err = caught.value
        assert "writer" in str(err)
        assert "RuntimeError" in str(err)
        everything = "".join(
            [
                str(err),
                repr(err),
                repr(getattr(err, "details", None)),
                "".join(traceback.format_exception(err)),
            ]
        )
        assert _SECRET not in everything
        assert err.__cause__ is None and err.__suppress_context__

    def test_failing_factory_with_a_secret_argument_closure(self):
        def make(key: str):
            def factory() -> LLMInterface:
                raise ValueError(key)

            return factory

        catalog = RoleCatalog({"writer": make(_SECRET)})
        with pytest.raises(FSMError) as caught:
            catalog.interface("writer")
        assert _SECRET not in str(caught.value) + repr(caught.value)

    def test_failed_factory_caches_nothing_and_is_called_again(self):
        attempts: list[int] = []
        built = _llm()

        def flaky() -> LLMInterface:
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("down")
            return built

        catalog = RoleCatalog({"writer": flaky})
        with pytest.raises(FSMError):
            catalog.interface("writer")
        assert catalog.interface("writer") is built
        assert len(attempts) == 2

    def test_factory_returning_a_non_interface_is_refused_by_class_name(self):
        catalog = RoleCatalog({"writer": lambda: _SECRET})
        with pytest.raises(FSMError) as caught:
            catalog.interface("writer")
        assert "writer" in str(caught.value) and "str" in str(caught.value)
        assert _SECRET not in str(caught.value)

    def test_two_factories_that_ask_for_each_other_end_by_the_bound(self, monkeypatch):
        # R2-01: on two threads the cycle used to wait forever, and so did every later caller
        monkeypatch.setattr("fsm_llm.engine.roles.ROLE_FACTORY_WAIT_SECONDS", 0.3)
        barrier = threading.Barrier(2)
        calls: dict[str, int] = {"a": 0, "b": 0}

        def factory(mine: str, other: str):
            def build() -> LLMInterface:
                calls[mine] += 1
                if calls[mine] == 1:
                    barrier.wait(5)
                    catalog.interface(other)
                return _llm()

            return build

        catalog = RoleCatalog({"a": factory("a", "b"), "b": factory("b", "a")})
        outcome: dict[str, str] = {}

        def run(name: str) -> None:
            try:
                catalog.interface(name)
                outcome[name] = "ok"
            except FSMError as exc:
                outcome[name] = str(exc)

        threads = [threading.Thread(target=run, args=(n,), daemon=True) for n in "ab"]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(10)
        assert not any(thread.is_alive() for thread in threads)
        assert set(outcome) == {"a", "b"}
        assert any("failed (FSMError)" in text for text in outcome.values())
        # nothing stays held: a later caller of either name gets an interface or a clear error
        third = threading.Thread(target=run, args=("a",), daemon=True)
        third.start()
        third.join(10)
        assert not third.is_alive()
        assert outcome["a"] == "ok"

    def test_a_wait_past_the_bound_names_the_connection(self, monkeypatch):
        monkeypatch.setattr("fsm_llm.engine.roles.ROLE_FACTORY_WAIT_SECONDS", 0.2)
        inside, release = threading.Event(), threading.Event()

        def slow() -> LLMInterface:
            inside.set()
            release.wait(10)
            return _llm()

        catalog = RoleCatalog({"writer": slow})
        holder = threading.Thread(
            target=catalog.interface, args=("writer",), daemon=True
        )
        holder.start()
        assert inside.wait(5)
        try:
            with pytest.raises(FSMError, match="'writer'") as caught:
                catalog.interface("writer")
            assert caught.value.details["error_type"] == "wait_timeout"
        finally:
            release.set()
            holder.join(10)
        assert catalog.interface("writer") is catalog.interface("writer")

    def test_interrupt_passes_through_the_factory(self):
        def interrupted() -> LLMInterface:
            raise KeyboardInterrupt

        catalog = RoleCatalog({"writer": interrupted})
        with pytest.raises(KeyboardInterrupt):
            catalog.interface("writer")

    def test_unknown_name_is_refused_with_the_known_names(self):
        catalog = RoleCatalog({"writer": _llm(), "critic": _llm})
        with pytest.raises(MissingExecutorError) as caught:
            catalog.interface("editor")
        err = caught.value
        assert isinstance(err, ValueError)
        assert "editor" in str(err)
        assert err.details == {"connection": "editor", "known": ["critic", "writer"]}
        for bad in (None, 3, ["writer"]):
            with pytest.raises(MissingExecutorError):
                catalog.interface(bad)  # type: ignore[arg-type]

    def test_empty_catalog_knows_no_connection(self):
        with pytest.raises(MissingExecutorError):
            RoleCatalog().interface("writer")

    def test_mapping_is_copied(self):
        connections: dict[str, Any] = {"writer": _llm()}
        catalog = RoleCatalog(connections)
        connections["critic"] = _llm()
        del connections["writer"]
        assert catalog.facts()["connections"] == ["writer"]

    @pytest.mark.parametrize(
        "name", ["", "1st", "ollama_chat/some-model", "a:b", "x" * 65, "has space"]
    )
    def test_a_name_no_role_can_write_is_refused(self, name):
        with pytest.raises(ValueError, match="connection name"):
            RoleCatalog({name: _llm()})
        with pytest.raises(ValueError, match="approval name"):
            RoleCatalog(approvals={name: HumanInTheLoop(approval_callback=bool)})

    def test_wrong_types_are_refused(self):
        with pytest.raises(TypeError, match="mapping"):
            RoleCatalog(["writer"])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="writer"):
            RoleCatalog({"writer": 3})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="ToolRegistry"):
            RoleCatalog(tools=[])  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="HumanInTheLoop"):
            RoleCatalog(approvals={"gate": bool})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="mapping"):
            RoleCatalog(approvals=["gate"])  # type: ignore[arg-type]

    def test_attributes_are_the_hosts_objects(self):
        registry = _registry()
        gate = HumanInTheLoop(approval_callback=lambda request: True)
        catalog = RoleCatalog(tools=registry, approvals={"gate": gate})
        assert catalog.tools is registry
        assert catalog.approvals["gate"] is gate
        with pytest.raises(TypeError):
            catalog.approvals["other"] = gate  # type: ignore[index]


class TestFacts:
    def test_shape_for_every_tool_flavour(self):
        catalog = RoleCatalog({"writer": _llm()}, tools=_registry())
        assert catalog.facts()["tools"] == {
            "alpha_reader": {
                "requires_approval": False,
                "read_only": True,
                "open_world": False,
            },
            "beta_sender": {
                "requires_approval": False,
                "read_only": False,
                "open_world": True,
            },
            "mid_flagged": {
                "requires_approval": True,
                "read_only": False,
                "open_world": None,
            },
            "zeta_unannotated": {
                "requires_approval": False,
                "read_only": None,
                "open_world": None,
            },
        }

    def test_unannotated_is_none_and_never_false(self):
        facts = RoleCatalog(tools=_registry()).facts()["tools"]["zeta_unannotated"]
        assert facts["read_only"] is None and facts["open_world"] is None

    def test_approval_modes_are_derived_from_the_object(self):
        catalog = RoleCatalog(
            approvals={
                "by_policy": HumanInTheLoop(approval_policy=lambda call, ctx: True),
                "policy_and_callback": HumanInTheLoop(
                    approval_policy=lambda call, ctx: True,
                    approval_callback=lambda request: True,
                ),
                "callback_only": HumanInTheLoop(approval_callback=lambda r: True),
                "neither": HumanInTheLoop(on_escalation=lambda reason, ctx: None),
            }
        )
        assert catalog.facts()["approvals"] == {
            "by_policy": ROLE_APPROVAL_MODE_POLICY,
            # a policy wins over a callback: the host predicate decides what is asked
            "callback_only": ROLE_APPROVAL_MODE_FLAGGED,
            "neither": ROLE_APPROVAL_MODE_NONE,
            "policy_and_callback": ROLE_APPROVAL_MODE_POLICY,
        }
        assert (ROLE_APPROVAL_MODE_FLAGGED, ROLE_APPROVAL_MODE_POLICY) == (
            "flagged",
            "policy",
        )
        assert ROLE_APPROVAL_MODE_NONE == "none"

    def test_the_mode_follows_the_object_not_a_claim(self):
        gate = HumanInTheLoop(approval_callback=lambda request: True)
        catalog = RoleCatalog(approvals={"gate": gate})
        assert catalog.facts()["approvals"]["gate"] == "flagged"
        gate._approval_policy = lambda call, ctx: True  # the host changes the object
        assert catalog.facts()["approvals"]["gate"] == "policy"

    def test_no_entries_means_empty_maps(self):
        assert RoleCatalog().facts() == {
            "connections": [],
            "tools": {},
            "approvals": {},
        }

    def test_json_round_trip_and_sorted_order(self):
        catalog = RoleCatalog(
            {"writer": _llm(), "critic": _llm, "abacus": _llm()},
            tools=_registry(),
            approvals={
                "zz": HumanInTheLoop(approval_callback=lambda r: True),
                "aa": HumanInTheLoop(approval_policy=lambda c, x: True),
            },
        )
        facts = catalog.facts()
        assert json.loads(json.dumps(facts)) == facts
        assert facts["connections"] == ["abacus", "critic", "writer"]
        assert list(facts["tools"]) == sorted(facts["tools"])
        assert list(facts["approvals"]) == ["aa", "zz"]
        assert list(facts) == ["connections", "tools", "approvals"]
        assert json.dumps(facts) == json.dumps(catalog.facts())

    def test_facts_are_fresh_and_do_not_build_a_factory(self):
        built: list[int] = []
        catalog = RoleCatalog({"writer": lambda: built.append(1) or _llm()})
        first = catalog.facts()
        first["connections"].append("hacked")
        first["tools"]["x"] = {}
        assert catalog.facts()["connections"] == ["writer"]
        assert catalog.facts()["tools"] == {}
        assert built == []

    def test_a_tool_registered_later_is_seen_by_the_next_call(self):
        registry = ToolRegistry()
        catalog = RoleCatalog(tools=registry)
        assert catalog.facts()["tools"] == {}
        registry.register_function(
            _noop, name="late", description="d", parameter_schema={}
        )
        assert list(catalog.facts()["tools"]) == ["late"]


class TestUsage:
    def test_empty_catalog_is_zero(self):
        usage = RoleCatalog().usage()
        assert isinstance(usage, LLMUsage) and usage.calls == 0 and usage.by_kind == {}

    def test_sums_distinct_interfaces(self):
        a, b = _llm("1", "2"), _llm("3")
        catalog = RoleCatalog({"a": a, "b": b})
        _call(a, 2)
        _call(b)
        usage = catalog.usage()
        assert usage.calls == 3
        assert usage.by_kind["complete"].calls == 3

    def test_one_interface_under_two_names_counts_once(self):
        shared = _llm("1", "2")
        catalog = RoleCatalog(
            {"writer": shared, "critic": shared, "again": lambda: shared}
        )
        catalog.interface("again")
        _call(shared, 2)
        assert catalog.usage().calls == 2

    def test_unbuilt_factory_contributes_nothing_until_built(self):
        late = _llm("1")
        catalog = RoleCatalog({"late": lambda: late})
        _call(late)  # a call made outside the catalog, on an interface it has not built
        assert catalog.usage().calls == 0
        catalog.interface("late")
        assert catalog.usage().calls == 1

    def test_usage_reads_never_reset_the_owner_marker(self):
        llm = _llm("1")
        catalog = RoleCatalog({"a": llm})
        _call(llm)
        catalog.usage()
        catalog.usage()
        assert llm.usage().calls == 1

    def test_interface_without_usage_or_with_a_broken_one_contributes_nothing(self):
        class NoMeter(LLMInterface):
            generate_response = extract_field = extract_bulk_data = (  # type: ignore[assignment]
                lambda self, request: None
            )

        class BrokenMeter(NoMeter):
            def usage(self):
                raise RuntimeError("meter down")

        class WrongMeter(NoMeter):
            def usage(self):
                return {"calls": 9}

        good = _llm("1")
        catalog = RoleCatalog(
            {
                "plain": NoMeter(),
                "broken": BrokenMeter(),
                "wrong": WrongMeter(),
                "good": good,
            }
        )
        _call(good)
        assert catalog.usage().calls == 1


class TestImportRules:
    def test_loaders_import_no_tools_or_policy_lazily(self):
        # step 9: `API`, `FSMManager` and `MessagePipeline` type check `roles=` and `fsm_llm`
        # exports the catalog, so `import fsm_llm` loads this module; what stays out of the
        # eager set is what it must import lazily
        eager = loaded_by_import()["modules"]
        assert "fsm_llm.engine.roles" in eager
        assert not [
            m for m in eager if m.startswith(("fsm_llm.tools", "fsm_llm.policy"))
        ]
        modules = loaded_by_import_of("fsm_llm.engine.roles")
        assert "fsm_llm.engine.roles" in modules
        assert not [
            m for m in modules if m.startswith(("fsm_llm.tools", "fsm_llm.policy"))
        ]

    def test_a_catalog_loads_tools_and_policy_only_when_given_one(self):
        code = (
            "import json, sys\n"
            f"sys.path.insert(0, {str(_REPO / 'src')!r})\n"
            "from fsm_llm.testing import ScriptedLLM\n"
            "from fsm_llm.engine.roles import RoleCatalog\n"
            "def seen():\n"
            "    return sorted(m for m in sys.modules if m.startswith(('fsm_llm.tools',"
            " 'fsm_llm.policy')))\n"
            "catalog = RoleCatalog({'a': ScriptedLLM([])})\n"
            "catalog.facts(); catalog.usage()\n"
            "plain = seen()\n"
            "from fsm_llm.tools import ToolRegistry\n"
            "RoleCatalog(tools=ToolRegistry())\n"
            "print(json.dumps({'plain': plain, 'with_tools': seen()}))\n"
        )
        done = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            cwd=_REPO,
            env={
                "PATH": os.environ.get("PATH", ""),
                **passthrough_env(),
            },
        )
        assert done.returncode == 0, done.stderr
        seen = json.loads(done.stdout)
        assert seen["plain"] == []  # connections only: neither package is loaded
        assert (
            "fsm_llm.tools.registry" in seen["with_tools"]
        )  # the control: a registry loads it

    def test_source_has_no_top_level_import_of_tools_policy_or_agents(self):
        tree = ast.parse(_ROLES_SOURCE.read_text(encoding="utf-8"))
        imported: list[str] = []
        for (
            node
        ) in tree.body:  # module level only: a function-local import is the lazy one
            if isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
            elif isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
        for module in imported:
            assert not module.startswith(
                ("fsm_llm.tools", "fsm_llm.policy", "fsm_llm.agents")
            ), module
        # and the two lazy ones are really function-local, under __init__ only
        local = {
            n.module
            for fn in ast.walk(tree)
            if isinstance(fn, ast.FunctionDef)
            for n in ast.walk(fn)
            if isinstance(n, ast.ImportFrom) and n.module
        }
        assert {"fsm_llm.tools", "fsm_llm.policy"} <= local
