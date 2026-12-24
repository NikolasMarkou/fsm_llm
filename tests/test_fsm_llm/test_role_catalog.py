"""``RoleCatalog``, the host's objects behind role names."""

from __future__ import annotations

import threading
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

_REPO = Path(__file__).resolve().parents[2]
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


class TestFacts:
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

    def test_no_entries_means_empty_maps(self):
        assert RoleCatalog().facts() == {
            "connections": [],
            "tools": {},
            "approvals": {},
        }


class TestUsage:
    def test_each_built_interface_counts_once_and_a_broken_meter_as_nothing(self):
        class BrokenMeter(ScriptedLLM):
            def usage(self):
                raise RuntimeError("meter down")

        shared, other, late = _llm("1", "2"), _llm("3"), _llm("4")
        catalog = RoleCatalog(
            {
                "writer": shared,
                "critic": shared,
                "other": other,
                "broken": BrokenMeter([]),
                "late": lambda: late,
            }
        )
        _call(shared, 2)
        _call(other)
        _call(late)
        assert catalog.usage().calls == 3  # the factory is not built yet
        catalog.interface("late")
        assert catalog.usage().calls == 4 == catalog.usage().by_kind["complete"].calls

    def test_empty_catalog_is_zero(self):
        usage = RoleCatalog().usage()
        assert isinstance(usage, LLMUsage) and usage.calls == 0 and usage.by_kind == {}
