"""``roles=`` on ``API``, ``FSMManager`` and ``MessagePipeline`` and ``_require_roles`` (plan
32019baf, step 9).

The host gives the objects behind the names a role uses in a ``RoleCatalog`` (``API(roles=)``).
Where a definition enters an ``API`` (construction, ``push_fsm`` and the frames of ``fork`` and
``resume``) it is refused with ``MissingExecutorError`` when its roles cannot be served: a role that
names a connection, an approval or a tool and no catalog was given, a name the catalog lacks, a
flagged tool with no approval (the SAME rules ``check_fsm`` reports, read from ``catalog.facts()``),
and a role on a ``call`` state whose static target resolves as a frame, a ``pattern`` or a
``workflow`` (no call target serves a role since delegated mode was removed, plan 984b4c50). A role that sets only persona, instructions, scope or ``max_seconds``
needs no catalog. The planted-mutant proofs are in the step log.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest

from fsm_llm import API, FSMManager, RoleCatalog
from fsm_llm.core.definitions import FSMDefinition, MissingExecutorError
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.engine.turn import MessagePipeline
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolAnnotations, ToolRegistry
from tests.test_fsm_llm.event_log_child import chat_fsm
from tests.test_fsm_llm.test_event_log_forks import _KIDS, _nothing_left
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


class _Resolver:
    """A ``TargetResolver``: the ids in ``frames`` resolve as a frame, the rest to nothing."""

    def __init__(self, frames: tuple[str, ...] = ()) -> None:
        self.frames = frames
        self.definition = FSMDefinition(**chat_fsm())

    def resolve_target(self, target_id, *, conversation_id=None):
        if target_id in self.frames:
            return ResolvedTarget(self.definition, "t" * 64, "i" * 64)
        return None


class _Kinds(_Resolver):
    """A resolver that also names the non-frame kind of an id (``non_frame_kind``)."""

    def __init__(
        self, frames: tuple[str, ...] = (), kinds: dict[str, str] | None = None
    ) -> None:
        super().__init__(frames)
        self.kinds = kinds or {}

    def non_frame_kind(self, target_id):
        return self.kinds.get(target_id)


def _wearing_call(**role: Any) -> dict[str, Any]:
    return _fsm({"r": role}, work=_call("work", role="r"))


_CALL_FIELDS = {
    "tools",
    "approval",
    "max_seconds",
}  # a conversation state takes none of them


def _enter(role: dict[str, Any], **kw: Any) -> API:
    """An API over a definition whose one role is worn by a conversation state, or, when the
    role sets a field only a call state takes, by a call state whose target resolves to nothing
    (a call target that resolves is refused for any role)."""
    if _CALL_FIELDS & role.keys():
        kw.setdefault(
            "targets", _Resolver()
        )  # a target that resolves to nothing: not judged
        return _api(_wearing_call(**role), **kw)
    return _api(_conv(**role), **kw)


def _wearer(role: dict[str, Any]) -> tuple[str, str]:
    return ("work", "call") if _CALL_FIELDS & role.keys() else ("start", "conversation")


class TestACatalogIsRefusedOrNotAtConstruction:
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


class TestARoleOnACallState:
    def test_a_call_state_with_a_role_and_no_resolver_gets_the_call_refusal_first(
        self,
    ) -> None:
        with pytest.raises(MissingExecutorError, match="TargetResolver") as raised:
            _api(_wearing_call(persona="p"))
        assert raised.value.details is None or "role" not in raised.value.details

    def test_a_pattern_target_is_refused_even_for_a_persona_only_role(self) -> None:
        """Tier B (a role served by a delegated pattern) was removed with delegated mode."""
        kinds = _Kinds(kinds={"reasoning.analytical": "pattern"})
        for kw in ({}, {"roles": _catalog()}):
            with pytest.raises(MissingExecutorError) as raised:
                _api(_wearing_call(persona="p"), targets=kinds, **kw)
            assert raised.value.details == {
                "role": "r",
                "missing": "role_target",
                "name": "reasoning.analytical",
                "resolves_as": "pattern",
            }
            assert "only a frame carries a role" in str(raised.value)

    def test_a_frame_target_is_served_not_refused(self) -> None:
        """Role frames (plan b437dce8 step 12): a frame carries the role as its ambient role, so
        construction no longer refuses it (the rows that ran it are ``test_role_frames.py``)."""
        _api(
            _wearing_call(persona="p"),
            targets=_Kinds(frames=("reasoning.analytical",)),
        )

    def test_a_workflow_target_is_refused(self) -> None:
        kinds = _Kinds(kinds={"reasoning.analytical": "workflow"})
        with pytest.raises(MissingExecutorError) as raised:
            _api(_wearing_call(max_seconds=5), targets=kinds)
        assert raised.value.details == {
            "role": "r",
            "missing": "role_target",
            "name": "reasoning.analytical",
            "resolves_as": "workflow",
        }

    def test_a_choose_is_refused_when_any_declared_target_is_a_pattern(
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
        kinds = _Kinds()
        _api(definition, targets=kinds)  # nothing resolves: not judged
        kinds.kinds["pat.b"] = "workflow"  # one declared target is enough
        with pytest.raises(MissingExecutorError) as raised:
            _api(definition, targets=kinds)
        assert raised.value.details["name"] == "pat.b"
        assert raised.value.details["resolves_as"] == "workflow"
        kinds.kinds.clear()
        kinds.frames = ("pat.b",)
        _api(definition, targets=kinds)  # a frame carries the role: not refused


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
