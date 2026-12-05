"""``roles=`` on ``API``, ``FSMManager`` and ``MessagePipeline`` and ``_require_roles`` (plan
32019baf, step 9).

The host gives the objects behind the names a role uses in a ``RoleCatalog`` (``API(roles=)``).
Where a definition enters an ``API`` (construction, ``push_fsm`` and the frames of ``fork`` and
``resume``) it is refused with ``MissingExecutorError`` when its roles cannot be served: a role that
names a connection, an approval or a tool and no catalog was given, a name the catalog lacks, a
flagged tool with no approval (the SAME rules ``check_fsm`` reports, read from ``catalog.facts()``),
and a role on a ``call`` state whose static target resolves as a frame or as a ``workflow`` (only a
delegated pattern is served). A role that sets only persona, instructions, scope or ``max_seconds``
needs no catalog. The planted-mutant proofs are in the step log.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

import fsm_llm
from fsm_llm import API, FSMManager, RoleCatalog
from fsm_llm.core.definitions import FSMDefinition, MissingExecutorError
from fsm_llm.engine.kinds.targets import DelegatedTarget, ResolvedTarget
from fsm_llm.engine.roles import check_roles
from fsm_llm.engine.turn import MessagePipeline
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolAnnotations, ToolRegistry
from tests.test_fsm_llm.event_log_child import chat_fsm
from tests.test_fsm_llm.test_event_log_forks import _KIDS, _nothing_left, _stacked
from tests.test_fsm_llm.test_event_log_forks import _api as _logged_api
from tests.test_fsm_llm.test_role_catalog_rules import _call, _fsm


def _noop(**_: Any) -> str:
    return "ok"


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(
        _noop,
        name="reader",
        description="reads",
        parameter_schema={},
        annotations=ToolAnnotations(read_only=True),
    )
    registry.register_function(
        _noop,
        name="mailer",
        description="sends and asks first",
        parameter_schema={},
        requires_approval=True,
        annotations=ToolAnnotations(read_only=False),
    )
    return registry


def _approving() -> HumanInTheLoop:
    return HumanInTheLoop(approval_callback=lambda request: True)


def _catalog(**kw: Any) -> RoleCatalog:
    """Connection ``writer``, tools ``reader`` and ``mailer`` (flagged), approval ``asks``."""
    # The connection answers every reply and extraction a state wearing the role asks (plan
    # 32019baf step 10: a role model serves those calls), whatever the state is called.
    writer = ScriptedLLM([], extraction_data={}, default_response="ok")
    return RoleCatalog(
        {"writer": writer},
        tools=_registry(),
        approvals={"asks": _approving()},
        **kw,
    )


def _definition(roles: dict[str, Any], **states: Any) -> dict[str, Any]:
    """A conversation definition: ``start`` wears role ``r``; *states* are extra states."""
    body = _fsm(roles, **states)
    body["states"]["start"]["role"] = "r"
    return body


def _conv(**role: Any) -> dict[str, Any]:
    return _definition({"r": role})


def _llm() -> ScriptedLLM:
    return ScriptedLLM([], extraction_data={"name": "Ann"}, default_response="ok")


def _api(definition: dict[str, Any], **kw: Any) -> API:
    kw.setdefault("llm_interface", _llm())
    return API(copy.deepcopy(definition), **kw)


class TestTheArgument:
    @pytest.mark.parametrize("bad", [{}, {"writer": ScriptedLLM([])}, object(), "x"])
    def test_a_non_catalog_is_a_type_error_everywhere(self, bad: Any) -> None:
        definition = _conv(persona="p")
        with pytest.raises(TypeError, match="RoleCatalog"):
            _api(definition, roles=bad)
        with pytest.raises(TypeError, match="RoleCatalog"):
            FSMManager(llm_interface=ScriptedLLM([]), roles=bad)
        with pytest.raises(TypeError, match="RoleCatalog"):
            check_roles(bad)

    def test_pipeline_rejects_a_non_catalog(self) -> None:
        manager = FSMManager(llm_interface=ScriptedLLM([]))
        pipeline = manager._pipeline
        with pytest.raises(TypeError, match="RoleCatalog"):
            MessagePipeline(
                pipeline.llm_interface,
                pipeline.data_extraction_prompt_builder,
                pipeline.response_generation_prompt_builder,
                pipeline.transition_evaluator,
                pipeline.handler_system,
                pipeline.fsm_resolver,
                roles={"writer": 1},  # type: ignore[arg-type]
            )

    def test_none_is_the_default_and_a_catalog_is_kept(self) -> None:
        plain = _api(chat_fsm())
        assert plain._roles is None and plain.fsm_manager._pipeline.role_catalog is None
        catalog = _catalog()
        wired = _api(chat_fsm(), roles=catalog)
        assert wired._roles is catalog
        assert wired.fsm_manager._pipeline.role_catalog is catalog

    def test_manager_and_pipeline_take_the_keyword_only(self) -> None:
        catalog = _catalog()
        manager = FSMManager(llm_interface=ScriptedLLM([]), roles=catalog)
        assert manager._pipeline.role_catalog is catalog
        assert FSMManager(llm_interface=ScriptedLLM([]))._pipeline.role_catalog is None
        with pytest.raises(TypeError):  # keyword-only: no positional slot for roles
            FSMManager(  # type: ignore[misc]
                lambda fsm_id: FSMDefinition(**chat_fsm()),
                ScriptedLLM([]),
                None,
                None,
                None,
                None,
                5,
                1000,
                None,
                None,
                64,
                None,
                None,
                catalog,
            )

    def test_roles_beside_an_injected_interface_is_allowed(self) -> None:
        llm = ScriptedLLM([])
        api = _api(chat_fsm(), llm_interface=llm, roles=_catalog())
        assert api.llm_interface is llm

    def test_the_public_name_is_the_engine_class(self) -> None:
        from fsm_llm.engine.roles import RoleCatalog as engine_catalog

        assert (
            fsm_llm.RoleCatalog is engine_catalog and "RoleCatalog" in fsm_llm.__all__
        )


class _Resolver:
    """A ``TargetResolver``: the ids in ``frames`` resolve as a frame, the rest to nothing."""

    def __init__(self, frames: tuple[str, ...] = ()) -> None:
        self.frames = frames
        self.definition = FSMDefinition(**chat_fsm())

    def resolve_target(self, target_id, *, conversation_id=None):
        if target_id in self.frames:
            return ResolvedTarget(self.definition, "t" * 64, "i" * 64)
        return None


class _Launcher(_Resolver):
    """A resolver that is a ``RunLauncher`` too: ``delegated`` maps an id to its kind."""

    def __init__(
        self, frames: tuple[str, ...] = (), delegated: dict[str, str] | None = None
    ) -> None:
        super().__init__(frames)
        self.delegated = delegated or {}

    def resolve_run(
        self, target_id, *, input_keys=(), max_steps=None, conversation_id=None
    ):
        kind = self.delegated.get(target_id)
        if kind is None:
            return None
        return DelegatedTarget(target_id, kind, object(), "t" * 64, None, ())

    def claim(self, handle, *, conversation_id):
        return True

    def start(self, handle, target, inputs, **kwargs):
        return True

    def poll(self, handle, *, conversation_id):
        return None

    def cancel(self, handle, *, conversation_id=None):
        return False

    def cancel_for(self, conversation_id):
        return 0


def _wearing_call(**role: Any) -> dict[str, Any]:
    return _fsm({"r": role}, work=_call("work", role="r"))


_CALL_FIELDS = {
    "tools",
    "approval",
    "max_seconds",
}  # a conversation state takes none of them


def _enter(role: dict[str, Any], **kw: Any) -> API:
    """An API over a definition whose one role is worn by a conversation state, or, when the
    role sets a field only a call state takes, by a call state on a pattern target."""
    if _CALL_FIELDS & role.keys():
        kw.setdefault(
            "targets", _Launcher(delegated={"reasoning.analytical": "pattern"})
        )
        return _api(_wearing_call(**role), **kw)
    return _api(_conv(**role), **kw)


def _wearer(role: dict[str, Any]) -> tuple[str, str]:
    return ("work", "call") if _CALL_FIELDS & role.keys() else ("start", "conversation")


class TestACatalogIsRefusedOrNotAtConstruction:
    def test_no_role_and_a_catalog_is_untouched(self) -> None:
        with_catalog, without = _llm(), _llm()
        results = []
        for llm, kw in ((with_catalog, {"roles": _catalog()}), (without, {})):
            api = _api(chat_fsm(), llm_interface=llm, **kw)
            cid, _ = api.start_conversation()
            results.append((api.converse("Ann", cid), api.get_data(cid)))
        assert results[0] == results[1]
        assert (
            with_catalog.requests == without.requests
        )  # not a byte of any request moved

    @pytest.mark.parametrize(
        "role",
        [
            {"persona": "A careful editor"},
            {"instructions": "Be brief"},
            {"context_scope": {"read_keys": ["a"]}},
            {"persona": "p", "max_seconds": 5},
            {"tools": []},  # an empty tool set names nothing
            {},
        ],
    )
    def test_a_role_that_names_nothing_needs_no_catalog(self, role: dict) -> None:
        api = _enter(role)
        assert api._roles is None
        _enter(role, roles=_catalog())  # and a catalog changes nothing

    @pytest.mark.parametrize(
        ("role", "needs", "name"),
        [
            ({"model": "writer"}, "connection", "writer"),
            ({"approval": "asks"}, "approval", "asks"),
            ({"tools": ["reader", "mailer"]}, "tool", "reader"),
            (
                {"persona": "p", "model": "writer", "tools": ["reader"]},
                "connection",
                "writer",
            ),
        ],
    )
    def test_a_role_that_names_something_and_no_catalog_is_refused(
        self, role: dict, needs: str, name: str
    ) -> None:
        with pytest.raises(MissingExecutorError) as raised:
            _enter(role)
        error = raised.value
        assert error.details == {
            "role": "r",
            "missing": "catalog",
            "needs": needs,
            "name": name,
        }
        assert (error.state_id, error.kind) == _wearer(role)
        assert f"Role 'r' names {needs} '{name}'" in str(error)
        assert "roles=<a RoleCatalog" in str(error)
        assert isinstance(
            error, ValueError
        )  # the monitor maps a ValueError to a refusal

    def test_the_first_role_of_the_table_is_the_one_named(self) -> None:
        definition = _definition({"r": {"persona": "p"}, "z": {"model": "writer"}})
        definition["states"]["end"]["role"] = "z"
        with pytest.raises(MissingExecutorError) as raised:
            _api(definition)
        assert raised.value.details["role"] == "z"
        assert (raised.value.state_id, raised.value.kind) == ("end", "conversation")

    def test_an_unused_role_is_judged_as_check_fsm_judges_it(self) -> None:
        definition = _conv(persona="p")
        definition["roles"]["spare"] = {"model": "writer"}
        with pytest.raises(MissingExecutorError) as raised:
            _api(definition)
        assert raised.value.details["role"] == "spare"
        assert (raised.value.state_id, raised.value.kind) == (None, None)

    @pytest.mark.parametrize(
        ("role", "missing", "name"),
        [
            ({"model": "slow"}, "connection", "slow"),
            ({"tools": ["reader", "ghost"]}, "tool", "ghost"),
            ({"approval": "nobody"}, "approval", "nobody"),
            ({"tools": ["mailer"]}, "approval_for_tool", "mailer"),
            ({"approval": "asks"}, "role-approval-without-tools", "asks"),
        ],
    )
    def test_a_name_the_catalog_lacks_is_refused_with_exact_details(
        self, role: dict, missing: str, name: str
    ) -> None:
        with pytest.raises(MissingExecutorError) as raised:
            _enter(role, roles=_catalog())
        error = raised.value
        assert error.details == {"role": "r", "missing": missing, "name": name}
        assert (error.state_id, error.kind) == _wearer(role)
        assert "refused by API(roles=)" in str(error)

    def test_a_flagged_tool_with_an_approval_that_asks_passes(self) -> None:
        _enter({"tools": ["mailer", "reader"], "approval": "asks"}, roles=_catalog())

    def test_an_inert_approval_does_not_cover_a_flagged_tool(self) -> None:
        catalog = RoleCatalog(tools=_registry(), approvals={"inert": HumanInTheLoop()})
        with pytest.raises(MissingExecutorError) as raised:
            _enter({"tools": ["mailer"], "approval": "inert"}, roles=catalog)
        assert raised.value.details["missing"] == "approval_for_tool"

    def test_a_warning_of_the_checker_is_no_refusal(self) -> None:
        _enter({"tools": ["reader"]}, roles=RoleCatalog(tools=_registry()))
        registry = ToolRegistry()
        registry.register_function(
            _noop, name="guess", description="d", parameter_schema={}
        )
        _enter({"tools": ["guess"]}, roles=RoleCatalog(tools=registry))  # unannotated

    def test_the_engine_reads_the_same_rule_as_the_check(self) -> None:
        from fsm_llm.core.verify.check import check_fsm

        catalog = _catalog()
        for role in (
            {"model": "slow"},
            {"tools": ["ghost"]},
            {"approval": "nobody"},
            {"tools": ["mailer"]},
        ):
            definition = (
                _wearing_call(**role) if _CALL_FIELDS & role.keys() else _conv(**role)
            )
            errors = [
                f
                for f in check_fsm(definition, catalog=catalog).findings
                if f.code.startswith("role-") and f.severity == "error"
            ]
            with pytest.raises(MissingExecutorError) as raised:
                _enter(role, roles=catalog)
            assert errors and errors[0].message in str(raised.value)


class TestARoleOnACallState:
    def test_a_call_state_with_a_role_and_no_resolver_gets_the_call_refusal_first(
        self,
    ) -> None:
        with pytest.raises(MissingExecutorError, match="TargetResolver") as raised:
            _api(_wearing_call(persona="p"))
        assert raised.value.details is None or "role" not in raised.value.details

    def test_a_pattern_target_is_served_even_for_a_persona_only_role(self) -> None:
        launcher = _Launcher(delegated={"reasoning.analytical": "pattern"})
        _api(_wearing_call(persona="p"), targets=launcher)
        _api(_wearing_call(model="writer"), targets=launcher, roles=_catalog())

    def test_a_target_that_resolves_to_nothing_is_not_judged(self) -> None:
        _api(_wearing_call(persona="p"), targets=_Resolver())
        _api(_wearing_call(persona="p"), targets=_Launcher())

    def test_a_frame_target_is_refused(self) -> None:
        with pytest.raises(MissingExecutorError) as raised:
            _api(
                _wearing_call(persona="p"),
                targets=_Launcher(frames=("reasoning.analytical",)),
            )
        error = raised.value
        assert error.details == {
            "role": "r",
            "missing": "pattern_target",
            "name": "reasoning.analytical",
            "resolves_as": "frame",
        }
        assert (error.state_id, error.kind) == ("work", "call")
        assert "resolves as a frame" in str(error)

    def test_a_frame_target_through_a_plain_resolver_is_refused(self) -> None:
        with pytest.raises(MissingExecutorError) as raised:
            _api(
                _wearing_call(persona="p"),
                targets=_Resolver(frames=("reasoning.analytical",)),
            )
        assert raised.value.details["resolves_as"] == "frame"

    def test_a_workflow_target_is_refused(self) -> None:
        launcher = _Launcher(delegated={"reasoning.analytical": "workflow"})
        with pytest.raises(MissingExecutorError) as raised:
            _api(_wearing_call(max_seconds=5), targets=launcher)
        assert raised.value.details == {
            "role": "r",
            "missing": "pattern_target",
            "name": "reasoning.analytical",
            "resolves_as": "workflow",
        }

    def test_a_choose_is_refused_when_any_declared_target_is_not_a_pattern(
        self,
    ) -> None:
        definition = _wearing_call(persona="p")
        definition["states"]["work"]["call"] = {
            "choose": {
                "key": "picked",
                "targets": ["pat.a", "pat.b"],
                "fallback": "pat.a",
            },
            "on_failure": "end",
        }
        launcher = _Launcher(delegated={"pat.a": "pattern", "pat.b": "pattern"})
        _api(definition, targets=launcher)  # every target a pattern: served
        launcher.delegated["pat.b"] = "workflow"
        with pytest.raises(MissingExecutorError) as raised:
            _api(definition, targets=launcher)
        assert raised.value.details["name"] == "pat.b"
        launcher.delegated["pat.b"] = "pattern"
        launcher.frames = ("pat.b",)
        with pytest.raises(MissingExecutorError) as raised:
            _api(definition, targets=launcher)
        assert raised.value.details["resolves_as"] == "frame"

    def test_a_call_state_with_no_role_is_not_judged(self) -> None:
        definition = _fsm({"r": {"persona": "p"}}, work=_call("work"))
        _api(definition, targets=_Launcher(frames=("reasoning.analytical",)))

    def test_the_catalog_rules_come_before_the_target_rule(self) -> None:
        with pytest.raises(MissingExecutorError) as raised:
            _api(
                _wearing_call(model="writer"),
                targets=_Launcher(frames=("reasoning.analytical",)),
            )
        assert raised.value.details["missing"] == "catalog"


_ROLE_KID: dict[str, Any] = {
    **copy.deepcopy(_KIDS),
    "roles": {"scribe": {"model": "writer"}},
}
_ROLE_KID["states"]["hello"]["role"] = "scribe"


def _stack_view(api: API, cid: str) -> tuple[Any, ...]:
    return (
        api.get_stack_depth(cid),
        api.get_current_state(cid),
        dict(api._temp_fsm_definitions),
        dict(api._pending_push_ids),
    )


class TestPushFsm:
    def test_a_role_needing_a_catalog_is_refused_and_the_stack_is_unchanged(
        self,
    ) -> None:
        api = _api(chat_fsm())
        cid, _ = api.start_conversation()
        before = _stack_view(api, cid)
        with pytest.raises(MissingExecutorError) as raised:
            api.push_fsm(cid, copy.deepcopy(_ROLE_KID))
        assert raised.value.details["role"] == "scribe"
        assert raised.value.details["missing"] == "catalog"
        assert _stack_view(api, cid) == before and not api._temp_fsm_definitions

    def test_a_name_the_catalog_lacks_is_refused_and_a_good_catalog_pushes(
        self,
    ) -> None:
        other = RoleCatalog({"other": ScriptedLLM([])})
        api = _api(chat_fsm(), roles=other)
        cid, _ = api.start_conversation()
        with pytest.raises(MissingExecutorError) as raised:
            api.push_fsm(cid, copy.deepcopy(_ROLE_KID))
        assert raised.value.details == {
            "role": "scribe",
            "missing": "connection",
            "name": "writer",
        }
        assert api.get_stack_depth(cid) == 1
        good = _api(chat_fsm(), roles=_catalog())
        cid, _ = good.start_conversation()
        good.push_fsm(cid, copy.deepcopy(_ROLE_KID))
        assert good.get_stack_depth(cid) == 2

    @pytest.mark.asyncio
    async def test_the_async_twin_refuses_the_same_way(self) -> None:
        api = _api(chat_fsm())
        cid, _ = await api.astart_conversation()
        with pytest.raises(MissingExecutorError):
            await api.apush_fsm(cid, copy.deepcopy(_ROLE_KID))
        assert api.get_stack_depth(cid) == 1 and not api._pending_push_ids

    def test_a_persona_only_child_pushes_with_no_catalog(self) -> None:
        kid = copy.deepcopy(_ROLE_KID)
        kid["roles"] = {"scribe": {"persona": "A scribe"}}
        api = _api(chat_fsm())
        cid, _ = api.start_conversation()
        api.push_fsm(cid, kid)
        assert api.get_stack_depth(cid) == 2


def _source(log: EventLog) -> tuple[API, str]:
    """A source API whose catalog serves ``writer``, with a role child pushed on its root."""
    api = _logged_api(log, roles=_catalog())
    cid, _ = api.start_conversation()
    api.converse("Ann", cid)
    api.push_fsm(cid, copy.deepcopy(_ROLE_KID))
    api.converse("hi", cid)
    return api, cid


class TestForkAndResumeFrames:
    def test_fork_refuses_a_frame_whose_roles_the_catalog_lacks(
        self, log: EventLog
    ) -> None:
        source, cid = _source(log)
        bare = _logged_api(log)
        with pytest.raises(MissingExecutorError) as raised:
            bare.fork(cid, at_turn=2)
        assert raised.value.details["role"] == "scribe"
        assert raised.value.details["missing"] == "catalog"
        _nothing_left(bare, log, frozenset({cid}))
        short = _logged_api(log, roles=RoleCatalog({"other": ScriptedLLM([])}))
        with pytest.raises(MissingExecutorError) as raised:
            short.fork(cid, at_turn=2)
        assert raised.value.details["name"] == "writer"
        _nothing_left(short, log, frozenset({cid}))
        served = _logged_api(log, roles=_catalog())
        forked, _ = served.fork(cid, at_turn=2)
        assert served.get_stack_depth(forked) == 2
        source.close()

    def test_resume_refuses_the_same_and_frees_the_lock(self, log: EventLog) -> None:
        import contextlib

        _source(log)
        log.close()  # the process died: locks free, files stay
        with EventLog(log.root) as again:
            bare = _logged_api(again)
            cid = next(
                p.stem for p in (log.root / "logs").iterdir() if p.suffix == ".jsonl"
            )
            with pytest.raises(MissingExecutorError) as raised:
                bare.resume(cid)
            assert raised.value.details["role"] == "scribe"
            _nothing_left(bare, again)
            with contextlib.closing(_logged_api(again, roles=_catalog())) as served:
                served.resume(cid)  # the same resume works once the catalog serves it
                assert served.get_stack_depth(cid) == 2


def test_stacked_helper_still_pushes_a_plain_child(log: EventLog) -> None:
    api = _logged_api(log)
    cid = _stacked(api)
    assert api.get_stack_depth(cid) == 2
