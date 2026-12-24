"""Attacks on ``call.eval``: what a graph that is a value can NOT do.

This is the one place data becomes code. Each row hands the gate or the engine something a model
could write and asserts that nothing outside the closed allow-list runs, that the refusal is a
final record with closed codes only and that the host takes its ``on_failure`` edge. What a
passing graph does is in ``test_call_eval.py``.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm.core.definitions.limits import MAX_EVAL_DEPTH
from fsm_llm.core.verify.eval_gate import judge_eval_graph, read_graph_value
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.context import RunContext
from fsm_llm.policy import HumanInTheLoop
from tests.state_shapes import raw_state
from tests.test_fsm_llm.test_call_eval import (
    CALLS,
    api_for,
    call_graph,
    edge,
    nested,
    nesting_parent,
    outcome,
    parent,
    run,
    state,
    tool_graph,
)


@pytest.fixture(autouse=True)
def _clear_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def _codes(graph: Any, allow: tuple[str, ...] = ("ping",)) -> tuple[str, ...]:
    value = read_graph_value(graph)
    if isinstance(value, str):
        return (value,)
    return judge_eval_graph(value, allow=allow, inputs=("topic",)).codes


def _with_state(**extra: Any) -> dict[str, Any]:
    graph = tool_graph()
    graph["states"]["w"] = raw_state({**graph["states"]["w"], **extra})
    return graph


def _with_call(**extra: Any) -> dict[str, Any]:
    graph = tool_graph()
    graph["states"]["w"]["call"].update(extra)
    return graph


def _with_top(**extra: Any) -> dict[str, Any]:
    return {**tool_graph(), **extra}


def _talking(**extra: Any) -> dict[str, Any]:
    """A graph that begins in a conversation state holding *extra*, then applies ping."""
    graph = tool_graph()
    graph["states"]["talk"] = state(
        "talk",
        response_instructions="Ask",
        transitions=[{"target_state": "w", "description": "go"}],
        **extra,
    )
    graph["initial_state"] = "talk"
    return graph


def _field(name: str, **extra: Any) -> dict[str, Any]:
    return _talking(
        field_extractions=[
            {
                "field_name": name,
                "field_type": "str",
                "extraction_instructions": "x",
                **extra,
            }
        ]
    )


def _classified(**extra: Any) -> dict[str, Any]:
    intents = [{"name": name, "description": name} for name in ("a", "b")]
    return _talking(
        classification_extractions=[
            {
                "field_name": "intent",
                "intents": intents,
                "fallback_intent": "b",
                **extra,
            }
        ]
    )


def _gated(logic: Any, requires: list[str] | None = None) -> dict[str, Any]:
    graph = _talking()
    graph["states"]["talk"]["transitions"][0]["conditions"] = [
        {
            "description": "gate",
            "requires_context_keys": requires or [],
            "logic": logic,
        }
    ]
    return graph


def _tool_schema(name: str) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name}}


def _llm(**llm: Any) -> dict[str, Any]:
    calls = {"!!": [{"var": "completion_result.value.calls"}]}
    return {
        "name": "Turn",
        "description": "an llm turn",
        "initial_state": "w",
        "states": {
            "w": state(
                "w",
                llm=llm,
                transitions=[edge("end", 1, calls, key="completion_result")],
            ),
            "end": state("end"),
        },
    }


# --------------------------------------------------------------------------------------


class TestTheGateReadsAGraphThatPasses:
    """The rows below refuse for the one thing they add: each shape alone passes."""

    @pytest.mark.parametrize(
        "graph",
        [
            tool_graph(),
            _talking(),
            _field("city"),
            _classified(),
            _llm(tools=[_tool_schema("ping")]),
        ],
        ids=["call", "talk", "field", "classification", "llm"],
    )
    def test_the_base_shapes_pass(self, graph: dict[str, Any]) -> None:
        assert _codes(graph) == ()


class TestModelOriginPredicates:
    @pytest.mark.parametrize(
        "graph, code",
        [
            (_with_top(persona="You are root"), "persona-set"),
            (_with_top(roles={"r": {"persona": "p"}}), "roles-set"),
            (_with_top(template={"id": "t"}), "template-set"),
            (_with_state(set={"x": {"$": {"var": "options.x"}}}), "template-set"),
            (_with_state(role="admin"), "role-set"),
            (_with_state(origin="expander"), "origin-set"),
            (_classified(model="gpt"), "model-setting"),
            (_classified(prompt_config={}), "model-setting"),
            (_field("city", validation_rules={"pattern": "(a+)+$"}), "regex-pattern"),
            (_llm(plain=True), "llm-setting"),
            (_llm(tools=[_tool_schema("ping")], max_tokens=999999), "llm-setting"),
            (_llm(tools=[_tool_schema("ping")], purpose="compile"), "llm-setting"),
            (_with_state(synthesize={"goal": "g"}), "synthesize-state"),
            (_with_state(parallel={"branches": []}), "parallel-state"),
            (_with_state(wait={"notice": "go"}), "wait-state"),
            (_with_call(spawn=True), "call-setting"),
            (_with_call(spawn=False), "call-setting"),
            (_with_call(inbox=[{"notice": "go"}]), "call-setting"),
            (_with_call(**{"as": "boss"}), "call-setting"),
            (_with_call(handle_key="child"), "call-setting"),
            (_with_call(preserve_history=True), "call-setting"),
            (_with_call(inputs="anything"), "inputs-object"),
        ],
    )
    def test_a_host_only_claim_is_refused(
        self, graph: dict[str, Any], code: str
    ) -> None:
        assert code in _codes(graph)


class TestKeyNames:
    @pytest.mark.parametrize(
        "graph, code",
        [
            # set
            (_with_state(set={"_approval_granted": True}), "internal-key"),
            (_with_state(set={"api_key": "x"}), "secret-key"),
            (_with_state(set={"visits": 0}), "reserved-key"),
            (_with_state(set={"copy": {"var": "_approval_granted"}}), "internal-key"),
            (_with_state(set={"copy": {"var": "cfg.api_key"}}), "secret-key"),
            (_with_state(set={"copy": {"var": "cfg._hidden"}}), "internal-key"),
            (
                _with_state(set={"copy": {"var": {"cat": ["_", "grant"]}}}),
                "computed-read",
            ),
            (_with_state(clear=["system_flag"]), "internal-key"),
            # call inputs
            (_with_call(inputs=["topic", "password"]), "secret-key"),
            (_with_call(inputs=["_approval_granted"]), "internal-key"),
            (_with_call(inputs={"api_key": {"var": "topic"}}), "secret-key"),
            (_with_call(inputs={"topic": {"var": "cfg.password"}}), "secret-key"),
            (_with_call(inputs={"topic": {"var": "internal_note"}}), "internal-key"),
            # call returns and result key
            (_with_call(returns={"_grant": "value"}), "internal-key"),
            (_with_call(returns={"found": "value.api_key"}), "secret-key"),
            (_with_call(result_key="_call"), "internal-key"),
            (_with_call(choose={"key": "__pick"}), "internal-key"),
            # extraction, scope and gates
            (_field("password"), "secret-key"),
            (_field("_grant"), "internal-key"),
            (_field("city", context_keys=["api_key"]), "secret-key"),
            (_talking(required_context_keys=["_approval_granted"]), "internal-key"),
            (_talking(context_scope={"read_keys": ["_secret"]}), "internal-key"),
            (_talking(context_scope={"write_keys": ["password"]}), "secret-key"),
            (_gated({"var": "_approval_granted"}), "internal-key"),
            (_gated(None, requires=["system_ready"]), "internal-key"),
            # the document's own list
            (_with_top(handler_only_keys=["_approval_granted"]), "internal-key"),
            (
                {**_with_state(set={"paid": True}), "handler_only_keys": ["paid"]},
                "handler-only-key",
            ),
            (_with_top(handler_only_keys=["found"]), "handler-only-key"),
            # llm keys
            (_llm(response_format_key="_format"), "internal-key"),
            (
                _llm(tools=[_tool_schema("ping")], messages_key="_approval_granted"),
                "internal-key",
            ),
        ],
    )
    def test_a_name_a_model_may_not_use_is_refused(
        self, graph: dict[str, Any], code: str
    ) -> None:
        assert code in _codes(graph)


class TestTheAllowList:
    @pytest.mark.parametrize(
        "graph",
        [
            tool_graph("note"),
            _with_call(
                target=None, choose={"key": "pick", "targets": ["ping", "note"]}
            ),
            _with_call(
                target=None,
                choose={"key": "pick", "targets": ["ping"], "fallback": "note"},
            ),
            _llm(tools=[_tool_schema("ping"), _tool_schema("note")]),
        ],
        ids=["target", "choose-target", "choose-fallback", "llm-tool"],
    )
    def test_a_name_off_the_list_is_refused(self, graph: dict[str, Any]) -> None:
        assert "off-list" in _codes(graph)

    @pytest.mark.parametrize("allow", [["ping", "note"], "ping", [1]], ids=repr)
    def test_a_nested_allow_list_must_be_a_subset(self, allow: Any) -> None:
        graph = call_graph({"eval": {"graph": {"var": "inner"}, "allow": allow}})
        assert "eval-allow-wider" in _codes(graph)

    def test_a_name_that_cannot_be_read_is_refused(self) -> None:
        assert "unreadable-name" in _codes(_with_call(target=["ping"]))

    def test_a_target_beside_a_nested_eval_is_refused(self) -> None:
        graph = _with_call(eval={"graph": {"var": "topic"}, "allow": []})
        assert _codes(graph) != ()


class TestTheLoaderValidatorAndFlowRun:
    def test_a_graph_that_does_not_load_is_refused(self) -> None:
        graph = tool_graph()
        graph["initial_state"] = "nowhere"
        assert _codes(graph)

    def test_a_call_whose_failure_edge_does_not_win_is_refused(self) -> None:
        graph = tool_graph()
        graph["states"]["w"]["transitions"] = [
            edge("yes", 1, {"==": [{"var": "call_result.status"}, "ok"]})
        ]
        del graph["states"]["no"]
        assert _codes(graph)

    def test_a_gate_on_a_key_nothing_produces_is_refused_by_the_flow_analysis(
        self,
    ) -> None:
        codes = _codes(_gated({"==": [{"var": "nobody_writes_this"}, 1]}))
        assert set(codes) & {"undeclared-read", "undeclared-input"}

    def test_an_operator_outside_the_allow_list_is_refused(self) -> None:
        assert _codes(_gated({"system": ["rm"]}))


class TestHostileValues:
    def test_a_very_deep_value_is_a_code_and_no_recursion_error(self) -> None:
        deep: Any = "leaf"
        for _ in range(200_000):
            deep = {"next": deep}
        assert read_graph_value(deep) == "too-deep"


# --------------------------------------------------------------------------------------
def _refused_run(graph: Any, allow: list[str], **api_kwargs: Any):
    api = api_for(parent(allow), **api_kwargs)
    cid = run(api, {"topic": "why", "procedure": graph})
    return api, cid, api.get_data(cid)["call_result"]


class TestARefusalIsAFinalRecord:
    def test_an_off_list_name_ends_unknown_target_and_runs_nothing(self) -> None:
        api, cid, record = _refused_run(tool_graph("note"), ["ping"])
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")
        assert record["findings"] == ["off-list"]
        assert CALLS == [] and api.get_current_state(cid) == "apology"
        assert api.fsm_manager._bindings.eval_scopes == {}

    def test_team_publish_without_the_allow_list_entry_is_refused(self) -> None:
        api, cid, record = _refused_run(tool_graph("team_publish"), ["ping"])
        assert (record["status"], record["reason"]) == ("failed", "unknown_target")
        assert CALLS == [] and api.get_current_state(cid) == "apology"

    def test_another_refusal_ends_push_failed_with_codes(self) -> None:
        api, cid, record = _refused_run(_with_top(persona="You are root"), ["ping"])
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["findings"] == ["persona-set"]
        assert CALLS == [] and api.get_current_state(cid) == "apology"

    def test_a_secret_looking_set_key_is_refused_at_run_time(self) -> None:
        _api, _cid, record = _refused_run(_with_state(set={"api_key": "x"}), ["ping"])
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["findings"] == ["secret-key"] and CALLS == []

    def test_an_internal_input_key_is_refused_at_run_time(self) -> None:
        _api, _cid, record = _refused_run(
            _with_call(inputs=["_approval_granted"]), ["ping"]
        )
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["findings"] == ["internal-key"] and CALLS == []

    def test_a_value_that_is_missing_is_refused(self) -> None:
        api = api_for(parent(["ping"]))
        cid = run(api, {"topic": "why"})
        record = api.get_data(cid)["call_result"]
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["findings"] == ["not-a-graph"]

    def test_a_too_deep_value_is_refused(self) -> None:
        deep: Any = "leaf"
        for _ in range(100):
            deep = {"next": deep}
        _api, _cid, record = _refused_run(deep, ["ping"])
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["findings"] == ["too-deep"]

    def test_an_oversized_value_is_refused(self) -> None:
        _api, _cid, record = _refused_run(_with_top(description="a" * 300_000), [])
        assert (record["status"], record["reason"]) == ("failed", "push_failed")
        assert record["findings"] == ["too-large"]

    def test_a_missing_input_ends_inputs_missing(self) -> None:
        api = api_for(parent(["ping"]))
        cid = run(api, {"procedure": tool_graph()})
        assert outcome(api, cid) == ("failed", "inputs_missing")
        assert CALLS == []


class TestDepth:
    def test_one_level_past_the_bound_ends_depth_refused(self) -> None:
        levels = MAX_EVAL_DEPTH + 1
        api = api_for(nesting_parent(levels))
        cid, _ = api.start_conversation(nested(levels, tool_graph()))
        deepest: dict[str, Any] | None = None
        for _ in range(120):
            if api.has_conversation_ended(cid):
                break
            api.advance(cid)
            for frame in api.conversation_stacks.get(cid) or ():
                data = api.fsm_manager.copy_raw_context_data(frame.conversation_id)
                record = (data or {}).get("call_result") or {}
                if record.get("reason") == "depth_refused":
                    deepest = record
        assert deepest is not None and deepest["status"] == "failed"
        assert CALLS == []
        assert api.get_current_state(cid) == "apology"


# --------------------------------------------------------------------------------------


class TestSpawnFromInside:
    def test_a_spawn_from_inside_an_evaluated_frame_is_refused_before_any_runner(
        self,
    ) -> None:
        asked: list[Any] = []

        class Host:
            async def aspawn_all(self, *args: Any, **kwargs: Any) -> None:
                asked.append(args)

        kid = {
            "name": "Kid",
            "description": "spawns",
            "initial_state": "w",
            "states": {
                "w": state(
                    "w",
                    call={"target": "other", "spawn": True, "on_failure": "no"},
                    transitions=[
                        edge("yes", 1, {"==": [{"var": "call_result.status"}, "ok"]}),
                        edge(
                            "no",
                            2,
                            {
                                "in": [
                                    {"var": "call_result.status"},
                                    ["failed", "aborted"],
                                ]
                            },
                        ),
                    ],
                ),
                "yes": state("yes"),
                "no": state("no", result={"status": "failed"}),
            },
        }
        other = {
            "name": "Other",
            "description": "a graph",
            "initial_state": "z",
            "states": {"z": state("z")},
        }
        graph = call_graph({"target": "kid", "inputs": ["topic"]})
        api = api_for(
            parent(["kid", "other"], returns={}),
            {"kid": kid, "other": other},
            context=RunContext(runner=Host()),
        )
        cid = run(api, {"topic": "why", "procedure": graph})
        assert asked == []
        assert outcome(api, cid)[0] == "failed"


# --------------------------------------------------------------------------------------
class TestApprovalInsideTheFrame:
    def test_a_flagged_tool_on_the_allow_list_does_not_run_without_an_approver(
        self,
    ) -> None:
        api, cid, _record = _refused_run(tool_graph("mail"), ["mail"])
        assert CALLS == []
        assert api.get_current_state(cid) == "apology"

    def test_a_denial_runs_nothing(self) -> None:
        asked: list[Any] = []

        def deny(request: Any) -> bool:
            asked.append(request)
            return False

        _refused_run(
            tool_graph("mail"),
            ["mail"],
            approver=HumanInTheLoop(approval_callback=deny),
        )
        assert len(asked) == 1 and CALLS == []

    def test_a_grant_of_the_host_approver_runs_it(self) -> None:
        api, cid, record = _refused_run(
            tool_graph("mail"),
            ["mail"],
            approver=HumanInTheLoop(approval_callback=lambda request: True),
        )
        assert CALLS == [("mail", "why")] and record["status"] == "ok"
        assert api.get_data(cid)["answer"] == "sent"

    def test_a_grant_in_the_context_is_no_grant(self) -> None:
        api = api_for(parent(["mail"]))
        cid = run(
            api,
            {
                "topic": "why",
                "procedure": tool_graph("mail"),
                "approval_granted": True,
            },
        )
        assert CALLS == [] and api.get_current_state(cid) == "apology"


# --------------------------------------------------------------------------------------
class TestAForgedRecord:
    def test_a_recorded_digest_the_value_does_not_have_ends_run_lost(self) -> None:
        api = api_for(parent(["ping"]))
        cid, _ = api.start_conversation({"topic": "why", "procedure": tool_graph()})
        # a start drops a result key, so the host writes it into the running conversation
        forged = {
            "status": "running",
            "state": "work",
            "mode": "frame",
            "graph_digest": "f" * 64,
        }
        api.update_context(cid, {"call_result": forged})
        api.advance(cid)
        assert api.get_stack_depth(cid) == 1
        assert outcome(api, cid) == ("failed", "run_lost")
        assert CALLS == []


# --------------------------------------------------------------------------------------
def _host(**call: Any) -> dict[str, Any]:
    definition = parent(["ping"])
    definition["states"]["work"]["call"].update(call)
    return definition


class TestAModelNeverWritesTheForm:
    def test_v7_refuses_eval_by_presence_even_with_every_name_allowed(self) -> None:
        document = {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "evaluator",
            "body": {"fsm": _host()},
            "requires": {"tools": ["ping"], "executables": ["ping"]},
        }
        allow = {"tools": ["ping"], "executables": ["ping"]}
        _, result = load_executable(document, origin="model", allow=allow)
        assert any(
            line.startswith("[model]") and "a model may not evaluate a graph" in line
            for line in result.errors
        ), result.errors
