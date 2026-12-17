"""``call.spawn``, ``inbox``, ``as`` and ``handle_key`` (plan b437dce8 step 11, D-001).

A ``call`` state with ``spawn: true`` starts its target as a run of its OWN under the ``Runner``
(the end-to-end rows, with threads, are in ``test_runner_spawn.py``). This file holds the rest:

- ``TestTheForm``: the loader rules of the four fields, the alias ``as`` surviving a dump, the
  definition identity of a call that omits them.
- ``TestTheDecision``: Pass 1 writes the ``running`` record of ``mode: spawn``, with no handle.
- ``TestSettleAsksTheRunner``: ``settle_spawn`` against a duck-typed Runner (no thread, no log): the
  exact call it makes, the handle MARKER that makes a retry ask for the same id, the final record,
  every refusal as a record, and what it never takes from the record.
- ``TestWithoutARunner``: a run no Runner holds ends the call ``failed/push_failed``.

Every row names the mutant it kills.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm import API
from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import (
    CallStateConfig,
    FSMDefinition,
)
from fsm_llm.core.definitions.fsm import definition_digest, fsm_id_of
from fsm_llm.core.verify.check import check_fsm
from fsm_llm.engine.context import RunContext
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import kind_corpus as kc
from tests.test_fsm_llm.spawn_support import (
    CALL_STATUS,
    boss,
    launch_state,
    registry,
    worker,
)
from tests.test_fsm_llm.test_call_state import _parent


def _spawn(**extra: Any) -> dict[str, Any]:
    return {"target": "worker", "on_failure": "apology", "spawn": True, **extra}


class TestTheForm:
    @pytest.mark.parametrize(
        "extra, text",
        [
            ({"as": "w1"}, "call as needs spawn"),
            ({"inbox": [{"notice": "go"}]}, "call inbox needs spawn"),
            ({"handle_key": "child"}, "call handle_key needs spawn"),
        ],
    )
    def test_the_spawn_only_fields_are_refused_without_spawn(self, extra, text):
        """Kills: an ``as``, ``inbox`` or ``handle_key`` that loads on a call that does not spawn
        (a claim nothing would ever read)."""
        with pytest.raises(ValidationError, match=text):
            CallStateConfig(target="worker", on_failure="x", **extra)

    @pytest.mark.parametrize(
        "extra",
        [
            {"returns": {"a": "b"}},
            {"max_steps": 3},
            {"max_seconds": 2.0},
            {"preserve_history": True},
        ],
    )
    def test_a_spawn_takes_no_returns_budget_or_history(self, extra):
        """Kills: ``returns`` that nothing can merge when the parent moves on, and a budget or
        history that belongs to a pushed frame."""
        with pytest.raises(ValidationError, match="a spawning call takes no"):
            CallStateConfig(**_spawn(on_failure="x", **extra))

    @pytest.mark.parametrize(
        "extra, text",
        [
            ({"as": "parent"}, "cannot be 'parent'"),
            ({"as": "has space"}, "String should match"),
            ({"as": ""}, "at least 1"),
            ({"member": "w1"}, "Extra inputs"),  # the JSON key is `as`, never `member`
            ({"inbox": [{"notice": "go"}] * 9}, "at most 8"),
            ({"inbox": [{"notice": "go", "payload": {"x": object()}}]}, "JSON data"),
            ({"inbox": [{"notice": "go", "payload": "x" * 10_001}]}, "at most 10000"),
            ({"inbox": [{"notice": "not a name"}]}, "String should match"),
            ({"inbox": [{"notice": "go", "extra": 1}]}, "Extra inputs"),
            ({"handle_key": "_internal"}, "call handle_key"),
            ({"handle_key": "api_key"}, "call handle_key"),
            ({"handle_key": "call_result"}, "handle_key cannot be"),
            ({"inputs": ["k"], "handle_key": "k"}, "handle_key cannot be"),
        ],
    )
    def test_the_values_are_judged(self, extra, text):
        """Kills: a member name that is not an identifier or is the spawner's own, an inbox that
        is unbounded or holds a non-JSON value, a handle key that is internal or secret-looking or
        collides with an input or the result key."""
        with pytest.raises(ValidationError, match=text):
            CallStateConfig(**_spawn(on_failure="x", **extra))

    def test_an_inbox_entry_is_data_and_a_member_is_kept(self):
        config = CallStateConfig(
            **_spawn(
                on_failure="x",
                inbox=[{"notice": "go", "payload": {"v": [1, 2.5, None, "t"]}}],
                handle_key="child",
                **{"as": "w1"},
            )
        )
        assert config.member == "w1" and config.handle_key == "child"
        assert [(e.notice, e.payload) for e in config.inbox] == [
            ("go", {"v": [1, 2.5, None, "t"]})
        ]

    def test_the_alias_as_survives_a_dump_and_a_reload(self):
        """Kills: a field dumped under its attribute name (``member``) that the loader then
        refuses: the definition logged for ``fork`` and ``resume`` must load again, with the same
        ``fsm_id``."""
        state = launch_state(**{"as": "w1", "inbox": [{"notice": "go", "payload": 1}]})
        fsm = kc._fsm(
            "Boss", "launch", state, kc._state("failed"), kc._state("chat"),
            handler_only_keys=["child"],
        )  # fmt: skip
        definition = FSMDefinition(**fsm)
        call = definition.states["launch"].call
        assert call is not None and call.member == "w1"
        for dumped in (
            definition.model_dump(mode="json"),
            definition.model_dump(),
            definition.model_dump(exclude_defaults=True),
        ):
            assert dumped["states"]["launch"]["call"]["as"] == "w1"
            assert "member" not in dumped["states"]["launch"]["call"]
        again = FSMDefinition(**definition.model_dump(mode="json"))
        assert fsm_id_of(again) == fsm_id_of(definition)

    def test_a_call_that_omits_the_fields_keeps_its_definition_identity(self):
        """The default of every new field is excluded from the identity: a document of the
        ``call`` form that does not spawn hashes as it did before (the id pinned here was taken on
        the parent commit)."""
        parent = FSMDefinition(**_parent())
        dumped = parent.model_dump(exclude_defaults=True)["states"]["work"]["call"]
        assert not {"spawn", "inbox", "as", "member", "handle_key"} & set(dumped)
        assert definition_digest(parent) == _PARENT_DIGEST

    def test_the_handle_key_may_be_handler_only_and_the_boss_checks_clean(self):
        """Kills: a ``handle_key`` the check reads as a ``returns`` entry (it collides with
        ``handler_only_keys`` there, and a wait's ``correlation_key`` must be one)."""
        report = check_fsm(boss()["body"]["fsm"])
        assert report.as_dict()["errors"] == []

    def test_the_handle_key_may_not_be_the_result_key_of_another_state(self):
        fsm = boss()["body"]["fsm"]
        fsm["states"]["join"]["wait"].update(
            result_key="child", correlation_key="other"
        )
        fsm["handler_only_keys"] = ["other"]
        with pytest.raises(ValidationError, match="handle_key entry 'child' collides"):
            FSMDefinition(**fsm)


#: ``definition_digest(FSMDefinition(**_parent()))`` on the parent commit (377ac10e).
_PARENT_DIGEST = "a858fc7453e79956b9669ac19cf561a9ba2c664bfd1abad329b80eb6753ae432"


def _api(
    runner: Any = None,
    *,
    document: dict[str, Any] | None = None,
    llm: ScriptedLLM | None = None,
    **api_kwargs: Any,
) -> API:
    """A parent API over the ``boss`` body (``worker`` is served), with *runner* in its context."""
    reg = registry(worker(), boss())
    body = (document or boss())["body"]["fsm"]
    return API.from_definition(
        copy.deepcopy(body),
        llm_interface=llm or ScriptedLLM(default_response="r"),
        targets=reg,
        context=None if runner is None else RunContext(runner=runner),
        **api_kwargs,
    )


def _record(api: API, cid: str) -> dict[str, Any]:
    frame = api.conversation_stacks[cid][-1].conversation_id
    return api.fsm_manager.copy_raw_context_data(frame)["call_result"]


class TestTheDecision:
    def test_pass_one_decides_a_running_record_of_mode_spawn_and_settle_marks_it(self):
        """Kills: a spawn decided as a ``frame`` (the child would be pushed), a request that names
        inputs it was not given, a record with no handle once settle asked (the marker), a host
        asked before the marker was written."""
        runner = _FakeRunner(raises=1)
        api = _api(runner)
        cid, _ = api.start_conversation()
        api.advance(
            cid
        )  # the ask dies; an END settle that raises is logged, never raised
        record = _record(api, cid)
        assert (record["status"], record["mode"], record["state"]) == (
            "running",
            "spawn",
            "launch",
        )
        assert record["target"] == "worker" and record["request"]["inputs"] == {}
        assert record["handle"] == runner.calls[0]["handle"]  # written BEFORE the ask


class _Dead(Exception):
    """The host died after the child started (a stand-in for a crash between two writes)."""


class _FakeRunner:
    """The duck type the engine calls: ``aspawn``; records what it was asked."""

    def __init__(
        self,
        reason: Reason | None = None,
        *,
        hold: bool = False,
        raises: int = 0,
    ) -> None:
        self.reason = reason
        self.raises = raises
        self.calls: list[dict[str, Any]] = []
        self.hold = hold  # a row that only reads the Pass-1 record never settles

    async def aspawn(self, parent_handle, executable_id, inputs, **kwargs):
        self.calls.append(
            {
                "parent": parent_handle,
                "target": executable_id,
                "inputs": dict(inputs),
                **kwargs,
            }
        )
        if self.raises:
            self.raises -= 1
            raise _Dead
        return self.reason


class TestSettleAsksTheRunner:
    def test_it_asks_with_what_the_parent_declares_and_writes_the_final_record(self):
        """Kills: a target, input, inbox or member taken from anywhere but the parent's own state;
        a final record that lacks the handle, the member or the ``handle_key`` write; a spawn that
        merges ``returns``; the handle not being a fresh id."""
        fsm = boss(
            inputs=["topic"],
            inbox=[{"notice": "go", "payload": {"v": 1}}],
            **{"as": "scout"},
        )
        runner = _FakeRunner()
        api = _api(runner, document=fsm)
        cid, _ = api.start_conversation({"topic": "why"})
        api.advance(cid)  # the arrival record, then settle at the end of the step
        api.advance(cid)  # the edge on the final record is taken by the next step
        (call,) = runner.calls
        assert call["parent"] == cid and call["target"] == "worker"
        assert (
            call["inputs"] == {}
        )  # `topic` is not an input `worker` declares: filtered
        assert call["inbox"] == [{"notice": "go", "payload": {"v": 1}}]
        assert call["member"] == "scout" and call["context"] is not None
        handle = call["handle"]
        assert isinstance(handle, str) and len(handle) == 36  # a uuid
        record = _record(api, cid)
        assert record == {
            "status": "ok",
            "state": "launch",
            "reason": None,
            "target": "worker",
            "template_identity": record["template_identity"],
            "instance_identity": record["instance_identity"],
            "mode": "spawn",
            "handle": handle,
            "member": "scout",
        }
        data = api.get_data(cid)
        assert data["child"] == handle  # the handle key, written in the same update
        assert api.get_current_state(cid) == "chat"  # the parent moved on at once

    def test_a_retry_asks_for_the_same_handle(self):
        """The marker: the settle that died after minting the handle (the host crashed, the call
        was cancelled) is asked again with the SAME id, so the runner accepts the child it already
        started and never starts a second. Kills: a fresh uuid on every settle, a marker written
        after the ask instead of before it."""
        runner = _FakeRunner(raises=1)
        api = _api(runner)
        cid, _ = api.start_conversation()
        api.advance(cid)  # the ask dies: the END settle is guarded and only logs it
        assert _record(api, cid)["status"] == "running"
        marked = _record(api, cid)["handle"]  # the marker is in the record already
        api.advance(cid)  # the next entry settles again
        first, second = runner.calls
        assert first["handle"] == second["handle"] == marked
        assert (
            _record(api, cid)["handle"] == marked
            and _record(api, cid)["status"] == "ok"
        )
        assert api.get_data(cid)["child"] == marked

    def test_a_forged_handle_in_the_record_is_only_ever_asked_not_trusted(self):
        """The record is evidence, never an instruction: a handle a handler wrote is passed to the
        runner (which accepts only a child of THIS parent and target), and the target and inputs
        are the state's own. Kills: a settle that merges the forged handle without asking."""
        runner = _FakeRunner(Reason.PUSH_FAILED)
        api = _api(runner)
        cid, _ = api.start_conversation()
        frame = api.conversation_stacks[cid][-1].conversation_id
        forged = {"status": "running", "state": "launch", "mode": "spawn",
                  "target": "not-the-target", "handle": "someone-elses"}  # fmt: skip
        api.update_context(cid, {"call_result": forged})
        api.advance(cid)
        (call,) = runner.calls
        assert call["target"] == "worker" and call["handle"] == "someone-elses"
        assert _record(api, cid)["reason"] == "push_failed"
        assert "handle" not in _record(api, cid)
        assert "child" not in api.fsm_manager.copy_raw_context_data(frame)

    @pytest.mark.parametrize(
        "reason",
        [
            Reason.PUSH_FAILED,
            Reason.UNKNOWN_TARGET,
            Reason.DEPTH_REFUSED,
            Reason.RUN_LOST,
            Reason.INPUTS_MISSING,
            Reason.BUDGET_SPENT,
        ],
    )
    def test_every_refusal_is_a_final_failed_record_the_parent_routes_on(self, reason):
        """Kills: a refusal that raises, leaves the record running, or never reaches
        ``on_failure``; a handle written for a child that did not start."""
        api = _api(_FakeRunner(reason))
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", reason.value)
        assert "handle" not in record and "child" not in api.get_data(cid)
        assert api.get_current_state(cid) == "failed"

    def test_the_ledger_refusal_says_which_budget_in_the_record(self):
        """Kills: a ``budget_spent`` that does not say it is the ledger's ``runs`` budget."""
        api = _api(_FakeRunner(Reason.BUDGET_SPENT))
        cid, _ = api.start_conversation()
        api.advance(cid)
        assert _record(api, cid)["shared_budget"] == "runs"
        other = _api(_FakeRunner(Reason.PUSH_FAILED))
        cid2, _ = other.start_conversation()
        other.advance(cid2)
        assert "shared_budget" not in _record(other, cid2)

    def test_a_refusal_that_comes_after_the_stack_moved_on_is_not_written(self):
        """A frame pushed while the runner was asked is the top when the refusal comes back, and
        ``update_context`` writes to the top. Kills: a ``failed`` record written without looking
        again (it landed in the new frame and the parent kept waiting)."""
        side = kc._fsm("Side", "s", kc._state("s", response_instructions=""))
        runner = _FakeRunner(Reason.PUSH_FAILED)
        api = _api(runner)
        cid, _ = api.start_conversation()
        ask = runner.aspawn

        async def moved(*args: Any, **kwargs: Any) -> Reason | None:
            await api.apush_fsm(cid, copy.deepcopy(side), inherit_context=False)
            return await ask(*args, **kwargs)

        runner.aspawn = moved  # type: ignore[method-assign]
        api.advance(cid)
        parent, child = (f.conversation_id for f in api.conversation_stacks[cid])
        manager = api.fsm_manager
        assert "call_result" not in manager.copy_raw_context_data(child)
        record = manager.copy_raw_context_data(parent)["call_result"]
        assert (record["status"], record["handle"]) == (
            "running",
            runner.calls[0]["handle"],
        )
        runner.aspawn = ask  # type: ignore[method-assign]
        api.pop_fsm(cid)
        api.advance(cid)  # the parent is the top again: asked with the same id
        first, second = runner.calls
        assert first["handle"] == second["handle"]
        assert _record(api, cid)["reason"] == "push_failed"

    def test_a_role_on_a_spawning_call_is_asked_for_with_its_site(self):
        """A role on a spawn is served by the Runner, which reads it off the parent's own
        definition: settle names the place (and no role). Kills: a spawn that runs a child with
        the role of its state dropped, a role handed over as text."""
        fsm = boss()
        fsm["body"]["fsm"]["roles"] = {"r": {"persona": "p"}}
        fsm["body"]["fsm"]["states"]["launch"]["role"] = "r"
        runner = _FakeRunner()
        api = _api(runner, document=fsm)
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        (call,) = runner.calls
        assert call["site"] == {"state": "launch", "branch": None}
        assert api.get_current_state(cid) == "chat"

    def test_a_spawn_with_no_role_names_no_site(self):
        """Kills: a site on every spawn (every child's ``run/start`` would grow a field and every
        restart would read the parent's definition)."""
        runner = _FakeRunner()
        api = _api(runner)
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        (call,) = runner.calls
        assert "site" not in call


class TestWithoutARunner:
    @pytest.mark.parametrize("how", ["no context", "a context with no runner"])
    def test_the_call_ends_failed_push_failed_and_the_parent_takes_on_failure(
        self, how
    ):
        """A spawn needs a host that owns the child: with none the call fails as a value (and
        a WARNING says why). Kills: a spawn that starts a thread or task of the engine, a
        record left ``running`` for ever, a raise out of the turn."""
        api = API.from_definition(
            copy.deepcopy(boss()["body"]["fsm"]),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=registry(worker(), boss()),
            context=RunContext() if how != "no context" else None,
        )
        cid, _ = api.start_conversation()
        api.advance(cid)
        api.advance(cid)
        record = _record(api, cid)
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert api.get_current_state(cid) == "failed"
        assert "child" not in api.get_data(cid)

    def test_a_tool_target_with_spawn_ends_push_failed_in_pass_one(self):
        """A tool is applied in place and is no run to host: refused when it is decided, the tool
        never runs. Kills: a spawn that falls through to the primitive path and runs the tool."""
        from fsm_llm.tools import ToolRegistry

        ran: list[str] = []

        def echo(text: str = "x") -> str:
            """Echo."""
            ran.append(text)
            return text

        tools = ToolRegistry()
        tools.register_function(echo, name="echo", description="echo")
        fsm = boss(target="echo", inputs=[])
        api = API.from_definition(
            fsm["body"]["fsm"],
            llm_interface=ScriptedLLM(default_response="r"),
            targets=registry(worker()),
            tools=tools,
            context=RunContext(runner=_FakeRunner()),
        )
        cid, _ = api.start_conversation()
        api.advance(cid)
        assert (_record(api, cid)["status"], _record(api, cid)["reason"]) == (
            "failed",
            "push_failed",
        )
        assert ran == []


def test_an_edge_that_passes_while_the_spawn_is_still_running_is_refused():
    """The loader's result-edge rule is unchanged by ``spawn``: the parent moves on because settle
    makes the record final, never because an edge may read a ``running`` record. Kills: a loader
    that exempts a spawning call from the rule."""
    fsm = boss()["body"]["fsm"]
    fsm["states"]["launch"]["transitions"][0]["conditions"][0]["logic"] = {
        "!=": [CALL_STATUS, "failed"]
    }
    with pytest.raises(ValidationError):
        FSMDefinition(**fsm)
