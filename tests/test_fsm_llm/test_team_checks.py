"""The team rules of ``check_fsm`` and ``check_executable`` (``core/verify/team.py``).

``team-unknown-member``, ``wait-unsent-notice`` and ``spawn-unjoined``, each with the shapes it
must NOT report: the rules are narrow, so no shipped document and no example gains a finding.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import FSMDefinition
from fsm_llm.core.verify.check import check_executable, check_fsm
from tests.test_fsm_llm.test_check_fsm import TestRedundantGateCorpus

_CODES = ("team-unknown-member", "wait-unsent-notice", "spawn-unjoined")


def _edge(target: str, key: str, ok: bool = True) -> dict[str, Any]:
    logic: dict[str, Any] = (
        {"==": [{"var": f"{key}.status"}, "ok"]}
        if ok
        else {"in": [{"var": f"{key}.status"}, ["failed", "aborted"]]}
    )
    return {
        "target_state": target,
        "description": f"to {target}",
        "conditions": [{"description": "gate", "logic": logic}],
    }


def _call(
    sid: str,
    nxt: str,
    target: str = "worker",
    *,
    inputs: Any = None,
    **config: Any,
) -> dict[str, Any]:
    key = f"{sid}_result"
    call = {"target": target, "on_failure": "broken", "result_key": key, **config}
    if inputs is not None:
        call["inputs"] = inputs
    return {
        "id": sid,
        "description": sid,
        "purpose": sid,
        "call": call,
        "transitions": [_edge(nxt, key), _edge("broken", key, ok=False)],
    }


def _spawn(sid: str, nxt: str, member: str | None = "alice", **config: Any):
    if member is not None:
        config["as"] = member
    return _call(sid, nxt, spawn=True, **config)


def _notify(sid: str, nxt: str, to: Any, target: str = "team_notify"):
    return _call(sid, nxt, target, inputs={"to": to, "notice": "go"})


def _wait(sid: str, nxt: str, **config: Any) -> dict[str, Any]:
    key = f"{sid}_result"
    config.setdefault("notice", "call_done")
    if config["notice"] is None:
        del config["notice"]
    return {
        "id": sid,
        "description": sid,
        "purpose": sid,
        "wait": {"on_failure": "broken", "result_key": key, **config},
        "transitions": [_edge(nxt, key), _edge("broken", key, ok=False)],
    }


def _fsm(*states: dict[str, Any], **extra: Any) -> dict[str, Any]:
    ends = [
        {"id": sid, "description": sid, "purpose": sid, "say": sid}
        for sid in ("done", "broken")
        if sid == "broken"
        or any(
            edge["target_state"] == sid
            for state in states
            for edge in state.get("transitions", [])
        )
    ]
    every = [*states, *ends]
    document = {
        "name": "team",
        "description": "a team",
        "initial_state": states[0]["id"],
        "states": {s["id"]: s for s in every},
        **extra,
    }
    FSMDefinition(**document)  # every document of this file loads
    return document


def _found(document: dict[str, Any]) -> list[tuple[str, str]]:
    report = check_fsm(document)
    return [(f.code, f.state) for f in report.findings if f.code in _CODES]


class TestUnknownMember:
    def test_a_literal_name_nobody_declares_is_an_error(self):
        document = _fsm(
            _spawn("start", "tell"),
            _notify("tell", "join", "bob"),
            _wait("join", "done"),
        )
        report = check_fsm(document)
        (finding,) = [f for f in report.findings if f.code == "team-unknown-member"]
        assert finding.severity == "error"
        assert finding.state == "tell"
        assert "'bob'" in finding.message
        assert not report.is_valid

    def test_it_is_not_a_load_error(self):
        document = _fsm(
            _spawn("start", "tell"),
            _notify("tell", "join", "bob"),
            _wait("join", "done"),
        )
        report = check_fsm(document)
        assert report.load_errors == []
        verdict = report.as_verdict()
        assert verdict["is_valid"] is True and verdict["errors"] == []
        assert any("'bob'" in line for line in verdict["warnings"])

    @pytest.mark.parametrize("to", ["alice", "parent", {"var": "who"}])
    def test_a_declared_member_the_parent_and_an_expression_pass(self, to):
        document = _fsm(
            _spawn("start", "tell"), _notify("tell", "join", to), _wait("join", "done")
        )
        assert _found(document) == []

    def test_a_document_that_declares_no_member_is_not_judged(self):
        """A member's own graph names siblings that only its spawner declares."""
        assert _found(_fsm(_notify("tell", "done", "bob"))) == []

    def test_another_tool_with_a_to_parameter_is_not_judged(self):
        document = _fsm(
            _spawn("start", "tell"),
            _notify("tell", "join", "bob", target="send_mail"),
            _wait("join", "done"),
        )
        assert _found(document) == []

    def test_a_choose_that_may_apply_team_notify_is_judged(self):
        tell = _notify("tell", "join", "bob")
        del tell["call"]["target"]
        tell["call"]["choose"] = {"key": "how", "targets": ["team_notify", "send_mail"]}
        document = _fsm(_spawn("start", "tell"), tell, _wait("join", "done"))
        assert _found(document) == [("team-unknown-member", "tell")]

    def test_a_parallel_branch_is_judged(self):
        key = "fan_result"
        fan = {
            "id": "fan",
            "description": "fan",
            "purpose": "fan",
            "parallel": {
                "branches": [
                    {
                        "target": "team_notify",
                        "inputs": {"to": "alice", "notice": "go"},
                    },
                    {"target": "team_notify", "inputs": {"to": "carl", "notice": "go"}},
                ],
                "on_failure": "broken",
                "result_key": key,
            },
            "transitions": [_edge("join", key), _edge("broken", key, ok=False)],
        }
        document = _fsm(_spawn("start", "fan"), fan, _wait("join", "done"))
        report = check_fsm(document)
        assert [f.state for f in report.findings if f.code == _CODES[0]] == ["fan"]
        assert "'carl'" in report.repair_text()


class TestUnsentNotice:
    def test_call_done_with_no_spawn_in_the_document(self):
        document = _fsm(_wait("join", "done"))
        assert _found(document) == [("wait-unsent-notice", "join")]
        assert check_fsm(document).is_valid  # a warning

    def test_call_done_in_a_several_notice_wait(self):
        document = _fsm(
            _wait("join", "done", notice=None, notices=["go", "call_done"], mode="any")
        )
        assert _found(document) == [("wait-unsent-notice", "join")]

    @pytest.mark.parametrize(
        "config",
        [
            {"notice": "go"},
            {"notice": "approved"},
            {"notice": None, "notices": ["go", "stop"], "mode": "any"},
        ],
    )
    def test_a_notice_a_host_sends_is_never_reported(self, config):
        assert _found(_fsm(_wait("join", "done", **config))) == []

    def test_a_team_notice_beside_a_spawn_is_not_reported(self):
        """A member could send it, and its graph is another document."""
        document = _fsm(
            _spawn("start", "ready"),
            _wait("ready", "join", notice="ready"),
            _wait("join", "done"),
        )
        assert _found(document) == []

    def test_a_correlation_no_spawn_writes(self):
        document = _fsm(
            _spawn("start", "join", handle_key="alice_run"),
            _wait("join", "other", correlation_key="bob_run"),
            _wait("other", "done", correlation_key="alice_run"),
            handler_only_keys=["alice_run", "bob_run"],
        )
        assert _found(document) == [("wait-unsent-notice", "join")]

    def test_a_correlation_a_set_writes_is_the_authors_flow(self):
        mark = {
            "id": "mark",
            "description": "mark",
            "purpose": "mark",
            "say": "copied",
            "set": {"bob_run": {"var": "alice_run"}},
            "transitions": [{"target_state": "join", "description": "on"}],
        }
        document = _fsm(
            _spawn("start", "mark", handle_key="alice_run"),
            mark,
            _wait("join", "done", correlation_key="bob_run"),
            handler_only_keys=["alice_run", "bob_run"],
        )
        assert "wait-unsent-notice" not in [code for code, _ in _found(document)]


class TestUnjoinedSpawn:
    def test_a_spawn_nothing_joins(self):
        document = _fsm(_spawn("start", "done"))
        assert _found(document) == [("spawn-unjoined", "start")]
        assert check_fsm(document).is_valid  # a warning

    def test_a_later_wait_for_call_done_joins_it(self):
        document = _fsm(
            _spawn("start", "work"),
            _call("work", "join", "lookup"),
            _wait("join", "done"),
        )
        assert _found(document) == []

    def test_a_later_team_cancel_closes_it(self):
        document = _fsm(
            _spawn("start", "stop"),
            _call("stop", "done", "team_cancel", inputs={"member": "alice"}),
        )
        assert _found(document) == []

    def test_a_wait_before_the_spawn_does_not_join_it(self):
        document = _fsm(
            _spawn("first", "join"),
            _wait("join", "last"),
            _spawn("last", "done", member="bob"),
        )
        assert _found(document) == [("spawn-unjoined", "last")]

    def test_a_wait_in_a_loop_back_joins_it(self):
        join = _wait("join", "start")
        document = _fsm(_spawn("start", "join"), join)
        assert _found(document) == []

    def test_a_wait_for_the_handle_of_another_spawn_does_not_join_it(self):
        document = _fsm(
            _spawn("one", "two", handle_key="one_run"),
            _spawn("two", "join", member="bob", handle_key="two_run"),
            _wait("join", "done", correlation_key="two_run"),
            handler_only_keys=["one_run", "two_run"],
        )
        assert _found(document) == [("spawn-unjoined", "one")]

    def test_a_wait_for_another_notice_does_not_join_it(self):
        document = _fsm(_spawn("start", "join"), _wait("join", "done", notice="go"))
        assert _found(document) == [("spawn-unjoined", "start")]


class TestRepairLines:
    @pytest.mark.parametrize(
        ("document", "line"),
        [
            (
                lambda: _fsm(
                    _spawn("start", "tell"),
                    _notify("tell", "join", "bob"),
                    _wait("join", "done"),
                ),
                "team-unknown-member [tell]: state 'tell' notifies 'bob'",
            ),
            (
                lambda: _fsm(_wait("join", "done")),
                "wait-unsent-notice [join]: state 'join' waits for 'call_done'",
            ),
            (
                lambda: _fsm(_spawn("start", "done")),
                "spawn-unjoined [start]: state 'start' spawns a run",
            ),
        ],
    )
    def test_each_code_gives_one_line_with_its_fix(self, document, line):
        lines = [
            text
            for text in check_fsm(document()).repair_text().splitlines()
            if text.split(" ")[0] in _CODES
        ]
        assert len(lines) == 1
        assert lines[0].startswith(line)
        assert lines[0].endswith(")")


class TestCheckExecutable:
    @staticmethod
    def _envelope(body: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": "boss",
            "description": "a supervisor",
            "body": {"fsm": body},
            "requires": {"executables": ["worker", "team_notify"]},
        }

    def test_the_team_rules_run_over_the_fsm_body(self):
        report = check_executable(
            self._envelope(
                _fsm(_spawn("start", "tell"), _notify("tell", "done", "bob"))
            ),
            origin="operator",
        )
        codes = {(f.code, f.state, f.severity) for f in report.findings}
        assert ("team-unknown-member", "tell", "error") in codes
        assert ("spawn-unjoined", "start", "warning") in codes
        assert not report.is_valid

    def test_a_joined_team_body_gets_none(self):
        report = check_executable(
            self._envelope(
                _fsm(
                    _spawn("start", "tell"),
                    _notify("tell", "join", "alice"),
                    _wait("join", "done"),
                )
            ),
            origin="operator",
        )
        assert [f for f in report.findings if f.code in _CODES] == []


class TestShippedDocumentsStayQuiet:
    """No document this repository shipped before the rules gains a finding."""

    def test_the_examples_and_the_docs(self):
        loaded = 0
        noisy: list[tuple[str, str, str]] = []
        for where, data in TestRedundantGateCorpus._blocks():
            report = check_fsm(data)
            loaded += 1
            noisy += [
                (where, f.code, f.state) for f in report.findings if f.code in _CODES
            ]
        assert loaded > 20
        assert noisy == []

    def test_the_built_in_patterns(self):
        from fsm_llm.agents.executables import PatternExecutable
        from fsm_llm.agents.pattern_files import PATTERN_ORDER
        from fsm_llm.core.verify.team import team_findings

        older = [name for name in PATTERN_ORDER if name not in ("swarm", "team")]
        judged = 0
        for name in older:
            preview = PatternExecutable(name).preview_definition()
            assert preview is not None, name
            assert team_findings(FSMDefinition(**preview)) == [], name
            judged += 1
        assert judged == len(older) > 10
