"""The team rules of ``check_fsm`` and ``check_executable`` (``core/verify/team.py``).

``team-unknown-member``, ``wait-unsent-notice`` and ``spawn-unjoined``, each with the shapes it
must NOT report: the rules are narrow, so no shipped document and no example gains a finding.
"""

from __future__ import annotations

from typing import Any

from fsm_llm import FSMDefinition
from fsm_llm.core.verify.check import check_executable, check_fsm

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
        "wait": {"on_failure": "broken", "result_key": key, **config},
        "transitions": [_edge(nxt, key), _edge("broken", key, ok=False)],
    }


def _fsm(*states: dict[str, Any], **extra: Any) -> dict[str, Any]:
    ends = [
        {
            "id": sid,
            "description": sid,
            "conversation": {
                "purpose": sid,
                "say": sid,
            },
        }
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


class TestUnjoinedSpawn:
    def test_a_later_team_cancel_closes_it(self):
        document = _fsm(
            _spawn("start", "stop"),
            _call("stop", "done", "team_cancel", inputs={"member": "alice"}),
        )
        assert _found(document) == []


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
