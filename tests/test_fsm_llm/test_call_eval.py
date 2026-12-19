"""``call.eval``: a call state that runs a graph which is a VALUE (plan b437dce8 step 21, D-014).

The value is read from the parent's own context, judged by the one gate
(``core/verify/eval_gate.py``) and pushed as a frame bound to a closed allow-list. This file holds
what a passing graph does: it runs, it merges the declared returns, it nests, it runs inside the
role of the call that evaluates it, and it survives a restart only with the same value. What a
graph may NOT do is in ``test_call_eval_refusals.py``. Offline: scripted interface, real
``ToolRegistry``, no model, no network.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import API, FileSessionStore, RoleCatalog
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.definitions.limits import EVAL_VERDICT_CACHE_SIZE
from fsm_llm.core.verify import eval_gate
from fsm_llm.engine.kinds.targets import ResolvedTarget
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry

CALLS: list[tuple[str, Any]] = []


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def _ping(topic: str) -> str:
    """Ping (not flagged)."""
    CALLS.append(("ping", topic))
    return f"pong:{topic}"


def _note(topic: str) -> str:
    """Note (not flagged)."""
    CALLS.append(("note", topic))
    return "noted"


def _mail(topic: str) -> str:
    """Send mail (flagged)."""
    CALLS.append(("mail", topic))
    return "sent"


def _publish(topic: str) -> str:
    """A stand-in for the team primitive of the same name."""
    CALLS.append(("team_publish", topic))
    return "published"


def tools() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_ping, name="ping", description="ping")
    registry.register_function(_note, name="note", description="note")
    registry.register_function(
        _mail, name="mail", description="mail", requires_approval=True
    )
    registry.register_function(_publish, name="team_publish", description="publish")
    return registry


class Resolver:
    """Answers a definition per id."""

    def __init__(self, known: dict[str, dict[str, Any]] | None = None) -> None:
        self.definitions = {k: FSMDefinition(**v) for k, v in (known or {}).items()}

    def resolve_target(self, target_id: str, *, conversation_id: str | None = None):
        definition = self.definitions.get(target_id)
        if definition is None:
            return None
        return ResolvedTarget(
            definition, f"template:{target_id}", f"instance:{target_id}"
        )


# --------------------------------------------------------------------------------------
# definitions
# --------------------------------------------------------------------------------------
_OK = {"==": [{"var": "call_result.status"}, "ok"]}
_BAD = {"in": [{"var": "call_result.status"}, ["failed", "aborted"]]}


def edge(target: str, priority: int, logic: Any, key: str = "call_result") -> dict:
    return {
        "target_state": target,
        "description": f"to {target}",
        "priority": priority,
        "conditions": [
            {"description": "gate", "requires_context_keys": [key], "logic": logic}
        ],
    }


def state(state_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": state_id,
        "description": state_id,
        "purpose": state_id,
        "response_instructions": "",
        **extra,
    }


def call_graph(call: dict[str, Any], name: str = "Procedure") -> dict[str, Any]:
    """A graph that applies ONE call and ends ``ok`` or in a failed terminal state."""
    return {
        "name": name,
        "description": "a graph that is a value",
        "initial_state": "w",
        "states": {
            "w": state(
                "w",
                call={"on_failure": "no", **call},
                transitions=[edge("yes", 1, _OK), edge("no", 2, _BAD)],
            ),
            "yes": state("yes"),
            "no": state("no", result={"status": "failed"}),
        },
    }


def tool_graph(target: str = "ping") -> dict[str, Any]:
    return call_graph(
        {"target": target, "inputs": ["topic"], "returns": {"found": "value"}}
    )


def parent(
    allow: list[str],
    *,
    graph_key: str = "procedure",
    role: dict[str, Any] | None = None,
    **call: Any,
) -> dict[str, Any]:
    """A host definition that begins in a state evaluating the graph under *graph_key*."""
    config = {
        "eval": {"graph": {"var": graph_key}, "allow": allow},
        "inputs": ["topic"],
        "returns": {"answer": "found"},
        "on_failure": "apology",
        **call,
    }
    work = state(
        "work",
        call=config,
        transitions=[edge("done", 1, _OK), edge("apology", 2, _BAD)],
    )
    definition: dict[str, Any] = {
        "name": "Host",
        "description": "evaluates a graph",
        "initial_state": "work",
        "states": {"work": work, "done": state("done"), "apology": state("apology")},
    }
    if role is not None:
        definition["roles"] = {"r": role}
        work["role"] = "r"
    return definition


def api_for(
    definition: dict[str, Any],
    known: dict[str, dict[str, Any]] | None = None,
    **kwargs: Any,
) -> API:
    registry = tools()
    return API.from_definition(
        definition,
        llm_interface=ScriptedLLM(default_response="r"),
        targets=Resolver(known),
        tools=registry,
        **kwargs,
    )


def run(api: API, context: dict[str, Any], steps: int = 40) -> str:
    """Start a conversation and advance it until the root ends; returns its id."""
    cid, _ = api.start_conversation(dict(context))
    for _ in range(steps):
        if api.has_conversation_ended(cid):
            return cid
        api.advance(cid)
    raise AssertionError(f"the run did not end: {api.get_data(cid)}")


def outcome(api: API, cid: str) -> tuple[str, str | None]:
    record = api.get_data(cid)["call_result"]
    return record["status"], record["reason"]


# --------------------------------------------------------------------------------------
class TestAGraphValueRuns:
    def test_the_call_budget_binds_the_frame_and_a_call_without_one_gets_the_default(
        self,
    ) -> None:
        for declared, expected in ((7, 7), (None, 100)):
            extra = {} if declared is None else {"max_steps": declared}
            api = api_for(parent(["ping"], **extra))
            cid, _ = api.start_conversation(
                {"topic": "why", "procedure": _holding_graph()}
            )
            api.advance(cid)
            frame = api.conversation_stacks[cid][1].conversation_id
            assert api.fsm_manager._turn_budgets[frame].max_steps == expected


# --------------------------------------------------------------------------------------
def nested(levels: int, leaf: dict[str, Any]) -> dict[str, Any]:
    """The context of a parent whose graph evaluates a graph that evaluates a graph, ``levels``
    deep with *leaf* as the innermost: ``procedure`` and then ``g2``, ``g3``, ... by key."""
    keys = ["procedure", *(f"g{n}" for n in range(2, levels + 1))]
    context = {keys[-1]: leaf}
    for index in range(levels - 1):
        context[keys[index]] = call_graph(
            {
                "eval": {"graph": {"var": keys[index + 1]}, "allow": ["ping"]},
                "inputs": ["topic", *keys[index + 1 :]],
                "returns": {"found": "found"},
            }
        )
    return {"topic": "why", **context}


def nesting_parent(levels: int) -> dict[str, Any]:
    keys = [f"g{n}" for n in range(2, levels + 1)]
    return parent(["ping"], inputs=["topic", *keys])


# --------------------------------------------------------------------------------------
class TestTheRoleOfTheEvaluatingCall:
    def _run(self, role_tools: list[str], target: str) -> tuple[API, str]:
        registry = tools()
        api = API.from_definition(
            parent(["ping", "note"], role={"tools": role_tools}),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=Resolver(),
            roles=RoleCatalog({}, tools=registry),
            tools=registry,
        )
        return api, run(api, {"topic": "why", "procedure": tool_graph(target)})

    def test_a_tool_on_the_allow_list_but_outside_the_role_is_refused(self) -> None:
        api, cid = self._run(["ping"], "note")
        assert CALLS == []
        assert outcome(api, cid) == ("failed", "unknown_target")

    def test_an_executable_outside_the_role_is_refused(self) -> None:
        kid = {
            "name": "Kid",
            "description": "an executable",
            "initial_state": "z",
            "states": {"z": state("z")},
        }
        registry = tools()
        api = API.from_definition(
            parent(["kid", "ping"], role={"tools": ["ping"]}),
            llm_interface=ScriptedLLM(default_response="r"),
            targets=Resolver({"kid": kid}),
            roles=RoleCatalog({}, tools=registry),
            tools=registry,
        )
        graph = call_graph({"target": "kid", "inputs": ["topic"]})
        cid = run(api, {"topic": "why", "procedure": graph})
        assert outcome(api, cid) == ("failed", "unknown_target")
        assert api.get_data(cid)["call_result"]["findings"] == ["off-list"]


# --------------------------------------------------------------------------------------
class TestTheVerdictCache:
    def test_the_cache_is_bounded(self) -> None:
        eval_gate._VERDICTS.clear()
        for index in range(EVAL_VERDICT_CACHE_SIZE + 20):
            value = eval_gate.read_graph_value({"states": {}, "n": index})
            assert not isinstance(value, str)
            eval_gate.judge_eval_graph(value, allow=())
        assert len(eval_gate._VERDICTS) == EVAL_VERDICT_CACHE_SIZE


# --------------------------------------------------------------------------------------
def _holding_graph(target: str = "ping") -> dict[str, Any]:
    """A graph that waits in ``hold`` until ``go`` is 1, then applies *target*."""
    graph = tool_graph(target)
    graph["states"]["hold"] = state(
        "hold",
        transitions=[edge("w", 1, {"==": [{"var": "go"}, 1]}, key="go")],
    )
    graph["initial_state"] = "hold"
    return graph


def _finish(api: API, cid: str) -> None:
    api.update_context(cid, {"go": 1})  # the top of the stack is the evaluated frame
    for _ in range(30):
        if api.has_conversation_ended(cid):
            return
        api.advance(cid)
    raise AssertionError(f"the run did not end: {api.get_data(cid)}")


class TestRestart:
    def _pushed(self, log: EventLog, context: dict[str, Any], **kw: Any) -> str:
        api = api_for(parent(["ping"], **kw), event_log=log)
        cid, _ = api.start_conversation(context)
        api.advance(cid)
        assert api.get_stack_depth(cid) == 2
        api.detach(cid)
        return cid

    def test_a_resume_with_the_same_value_runs_the_frame_to_its_end(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "log"
        with EventLog(root) as log:
            cid = self._pushed(log, {"topic": "why", "procedure": _holding_graph()})
        with EventLog(root) as log:
            api = api_for(parent(["ping"]), event_log=log)
            api.resume(cid)
            frame = api.conversation_stacks[cid][1].conversation_id
            bound = api.fsm_manager._bindings.eval_scopes[frame]
            assert bound.allow == {"ping"} and bound.depth == 1 and not bound.lost
            _finish(api, cid)
            assert outcome(api, cid) == ("ok", None)
            assert api.get_data(cid)["answer"] == "pong:why"
        assert CALLS == [("ping", "why")]

    def test_a_resumed_frame_resolves_only_its_allow_list(self, tmp_path: Path) -> None:
        root = tmp_path / "log"
        with EventLog(root) as log:
            cid = self._pushed(log, {"topic": "why", "procedure": _holding_graph()})
        with EventLog(root) as log:
            api = api_for(parent(["ping"]), event_log=log)
            api.resume(cid)
            frame = api.conversation_stacks[cid][1].conversation_id
            resolver, source = api.fsm_manager._scope_for(frame)
            assert "ping" in source and "note" not in source
            assert resolver.resolve_primitive("note") is None
            api.end_conversation(cid)

    def test_a_value_the_restore_cannot_read_again_ends_run_lost(
        self, tmp_path: Path
    ) -> None:
        """The graph sits under an internal key: a restore drops it, so the value the frame was
        pushed with cannot be proven and nothing of it runs."""
        root = tmp_path / "log"
        with EventLog(root) as log:
            cid = self._pushed_internal(log)
        with EventLog(root) as log:
            api = api_for(parent(["ping"], graph_key="_procedure"), event_log=log)
            api.resume(cid)
            frame = api.conversation_stacks[cid][1].conversation_id
            bound = api.fsm_manager._bindings.eval_scopes[frame]
            assert bound.lost and bound.allow == frozenset()
            api.advance(cid)
            assert api.get_stack_depth(cid) == 1
            assert outcome(api, cid) == ("failed", "run_lost")
            assert "answer" not in api.get_data(cid)
        assert CALLS == []

    def _pushed_internal(self, log: EventLog) -> str:
        api = api_for(parent(["ping"], graph_key="_procedure"), event_log=log)
        cid, _ = api.start_conversation(
            {"topic": "why", "_procedure": _holding_graph()}
        )
        api.advance(cid)
        assert api.get_stack_depth(cid) == 2
        api.detach(cid)
        return cid

    def test_a_frame_whose_definition_is_not_the_value_is_lost(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The digest matches but the pushed definition is another one (an altered log): the
        ``fsm_id`` of the frame must equal that of the value."""
        root = tmp_path / "log"
        with EventLog(root) as log:
            cid = self._pushed(log, {"topic": "why", "procedure": _holding_graph()})
        real = eval_gate.judge_eval_graph

        def other(value: Any, **kw: Any) -> Any:
            verdict = real(value, **kw)
            changed = json.loads(value.text)
            changed["description"] = "another graph"
            return type(verdict)((), FSMDefinition(**changed))

        monkeypatch.setattr(eval_gate, "judge_eval_graph", other)
        with EventLog(root) as log:
            api = api_for(parent(["ping"]), event_log=log)
            api.resume(cid)
            frame = api.conversation_stacks[cid][1].conversation_id
            assert api.fsm_manager._bindings.eval_scopes[frame].lost
            api.end_conversation(cid)

    def test_a_resume_under_a_narrower_allow_list_loses_the_frame(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "log"
        with EventLog(root) as log:
            cid = self._pushed(log, {"topic": "why", "procedure": _holding_graph()})
        with EventLog(root) as log:
            api = api_for(parent([]), event_log=log)
            api.resume(cid)
            frame = api.conversation_stacks[cid][1].conversation_id
            assert api.fsm_manager._bindings.eval_scopes[frame].lost
            api.advance(cid)
            assert outcome(api, cid) == ("failed", "run_lost")
        assert CALLS == []

    def test_a_frame_below_a_lost_frame_is_lost_too(self, tmp_path: Path) -> None:
        root = tmp_path / "log"
        kid = _holding_graph("ping")
        graph = call_graph(
            {"target": "kid", "inputs": ["topic"], "returns": {"found": "found"}}
        )
        definition = parent(["kid", "ping"], graph_key="_procedure")
        with EventLog(root) as log:
            api = api_for(definition, {"kid": kid}, event_log=log)
            cid, _ = api.start_conversation({"topic": "why", "_procedure": graph})
            for _ in range(4):
                if api.get_stack_depth(cid) == 3:
                    break
                api.advance(cid)
            assert api.get_stack_depth(cid) == 3
            api.detach(cid)
        with EventLog(root) as log:
            api = api_for(definition, {"kid": kid}, event_log=log)
            api.resume(cid)
            stack = api.conversation_stacks[cid]
            bounds = [
                api.fsm_manager._bindings.eval_scopes[f.conversation_id]
                for f in stack[1:]
            ]
            assert [b.lost for b in bounds] == [True, True]
            api.update_context(cid, {"go": 1})
            for _ in range(10):
                if api.get_stack_depth(cid) == 1:
                    break
                api.advance(cid)
            assert api.get_stack_depth(cid) == 1
        assert CALLS == []

    def test_a_resumed_frame_pushed_from_inside_inherits_the_bound(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "log"
        kid = _holding_graph("note")
        graph = call_graph(
            {"target": "kid", "inputs": ["topic"], "returns": {"found": "found"}}
        )
        definition = parent(["kid", "ping"])
        with EventLog(root) as log:
            api = api_for(definition, {"kid": kid}, event_log=log)
            cid, _ = api.start_conversation({"topic": "why", "procedure": graph})
            for _ in range(4):
                if api.get_stack_depth(cid) == 3:
                    break
                api.advance(cid)
            assert api.get_stack_depth(cid) == 3
            api.detach(cid)
        with EventLog(root) as log:
            api = api_for(definition, {"kid": kid}, event_log=log)
            api.resume(cid)
            top = api.conversation_stacks[cid][2].conversation_id
            bound = api.fsm_manager._bindings.eval_scopes[top]
            assert bound.allow == {"kid", "ping"} and bound.digest is None
            _finish(api, cid)
        assert CALLS == []  # `note` is outside the list, also after the restart


class TestSnapshotRestore:
    def _saved(self, tmp_path: Path) -> tuple[FileSessionStore, str]:
        store = FileSessionStore(tmp_path / "sessions")
        api = api_for(parent(["ping"]), session_store=store)
        cid, _ = api.start_conversation({"topic": "why", "procedure": _holding_graph()})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 2
        api.save_session(cid)
        return store, cid

    def test_another_value_under_the_recorded_digest_ends_run_lost(
        self, tmp_path: Path
    ) -> None:
        store, cid = self._saved(tmp_path)
        saved = store.load(cid)
        assert saved is not None
        assert saved.context_data["call_result"]["graph_digest"]
        saved.context_data["procedure"] = _holding_graph("note")
        store.save(cid, saved)
        api = api_for(parent(["ping", "note"]), session_store=store)
        restored = api.restore_session(cid)
        assert restored is not None
        new_id, _state = restored
        api.advance(new_id)
        assert api.get_stack_depth(new_id) == 1
        assert outcome(api, new_id) == ("failed", "run_lost")
        assert CALLS == []


# --------------------------------------------------------------------------------------
# a frame the HOST pushes on top of an evaluated frame (plan b437dce8 step 26)
# --------------------------------------------------------------------------------------
def _waiting_graph() -> dict[str, Any]:
    """A graph that holds: the evaluated frame stays open under what the host pushes."""
    never = edge("x", 1, {"==": [{"var": "never"}, 1]}, key="never")
    return {
        "name": "Waits",
        "description": "a graph that waits",
        "initial_state": "w",
        "states": {
            "w": state("w", response_instructions="hi", transitions=[never]),
            "x": state("x"),
        },
    }


class TestAFrameTheHostPushesInsideAnEvaluatedGraph:
    def _open(self, **kwargs: Any) -> tuple[API, str]:
        api = api_for(parent(["ping"]), **kwargs)
        cid, _ = api.start_conversation({"topic": "why", "procedure": _waiting_graph()})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 2
        return api, cid

    def _top(self, api: API, cid: str) -> str:
        return api.conversation_stacks[cid][-1].conversation_id

    def test_the_bound_is_the_one_a_resume_derives(self, tmp_path: Path) -> None:
        root = tmp_path / "log"
        with EventLog(root) as log:
            api, cid = self._open(event_log=log)
            api.push_fsm(cid, FSMDefinition(**_waiting_graph()))
            live = api.fsm_manager._bindings.eval_scopes.get(self._top(api, cid))
            api.detach(cid)
        with EventLog(root) as log:
            again = api_for(parent(["ping"]), event_log=log)
            again.resume(cid)
            assert again.get_stack_depth(cid) == 3
            assert (
                again.fsm_manager._bindings.eval_scopes[self._top(again, cid)] == live
            )
            again.end_conversation(cid)

    def test_a_push_that_fails_leaves_no_bound(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        api, cid = self._open()
        before = dict(api.fsm_manager._bindings.eval_scopes)

        async def fail(*args: Any, **kwargs: Any) -> Any:
            raise ValueError("no start")

        monkeypatch.setattr(api.fsm_manager, "astart_conversation", fail)
        monkeypatch.setattr(
            api.fsm_manager,
            "start_conversation",
            lambda *a, **k: (_ for _ in ()).throw(ValueError("no start")),
        )
        with pytest.raises(ValueError, match="no start"):
            api.push_fsm(cid, FSMDefinition(**tool_graph("note")))
        assert dict(api.fsm_manager._bindings.eval_scopes) == before


def test_an_analysis_that_raises_is_logged_and_is_no_cached_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    value = eval_gate.read_graph_value({**tool_graph("ping"), "name": "Raises once"})
    assert not isinstance(value, str)
    warned: list[str] = []
    monkeypatch.setattr(eval_gate.logger, "warning", warned.append)
    with monkeypatch.context() as patch:

        def broken(*args: Any) -> Any:
            raise RuntimeError("secret text of the value")

        patch.setattr(eval_gate, "_graph_codes", broken)
        verdict = eval_gate.judge_eval_graph(value, allow={"ping"}, inputs=("topic",))
    assert verdict.codes == ("check",)
    assert len(warned) == 1
    assert "RuntimeError" in warned[0] and "secret" not in warned[0]
    again = eval_gate.judge_eval_graph(value, allow={"ping"}, inputs=("topic",))
    assert again.definition is not None and again.codes == ()
