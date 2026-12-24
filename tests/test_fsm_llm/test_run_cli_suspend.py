"""``fsm-llm-run --event-log``: suspend, notify, resume, list and expire.

Each ``_run`` is one invocation of the command: it builds its own ``Runner`` and event log and closes
both, so a second ``_run`` over the same directory is what a second process sees (the runs exist
only in the log). The model is a scripted double put in place of the ``LiteLLMInterface`` the module
builds; the executables are documents written into a temporary library.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm import run_cli
from fsm_llm.core.codes import Reason
from fsm_llm.engine.executables import Runner
from fsm_llm.runtime import EventLog
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm import spawn_support as spawn
from tests.test_fsm_llm import test_wait_engine as wait_rows
from tests.test_fsm_llm import test_wait_timeout as timed
from tests.test_fsm_llm.test_executable_adapters import _doc

_MODEL = "test/model"


def _pay() -> dict[str, Any]:
    """``start`` -> ``hold`` (waits for ``paid``, returns ``receipt``) -> ``done``."""
    fsm = wait_rows._definition(returns={"receipt": "value.receipt"})
    return _doc(fsm=fsm, ident="pay", inputs=(), outputs=("receipt",))


def _order() -> dict[str, Any]:
    """The same wait, keyed by the run's ``order`` input."""
    fsm = wait_rows._definition(
        correlation_key="order", returns={"receipt": "value.receipt"}
    )
    return _doc(fsm=fsm, ident="order", inputs=("order",), outputs=("receipt",))


class _Interfaces:
    """Replaces ``LiteLLMInterface`` in ``run_cli``; counts how often one was built."""

    def __init__(self, llm: ScriptedLLM) -> None:
        self.llm = llm
        self.built = 0

    def __call__(self, model: str, **kwargs: Any) -> ScriptedLLM:
        self.built += 1
        return self.llm


@pytest.fixture(autouse=True)
def interfaces(monkeypatch: pytest.MonkeyPatch) -> _Interfaces:
    monkeypatch.delenv("LLM_MODEL", raising=False)
    made = _Interfaces(spawn.Gated(block=None))
    monkeypatch.setattr(run_cli, "LiteLLMInterface", made)
    return made


class _Cli:
    """One library and one event-log directory; ``run`` is one invocation of the command."""

    def __init__(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.library = root / "lib"
        (self.library / "executables").mkdir(parents=True)
        self.log = root / "events"
        self._capsys = capsys

    def add(self, *documents: dict[str, Any]) -> _Cli:
        for doc in documents:
            path = self.library / "executables" / f"{doc['id']}.json"
            path.write_text(json.dumps(doc), encoding="utf-8")
        return self

    def raw(self, *argv: str) -> tuple[int, str, str]:
        code = run_cli.main(list(argv))
        out, err = self._capsys.readouterr()
        return code, out, err

    def run(self, *argv: str) -> tuple[int, str, str]:
        return self.raw(
            *argv,
            "--event-log",
            str(self.log),
            "--library",
            str(self.library),
            "--model",
            _MODEL,
        )

    def json(self, *argv: str) -> tuple[int, dict[str, Any]]:
        code, out, _ = self.run(*argv, "--json")
        return code, json.loads(out)

    def waiting(self) -> list[dict[str, Any]]:
        code, out, _ = self.run("--list-waiting")
        assert code == 0
        rows: list[dict[str, Any]] = json.loads(out)
        return rows


@pytest.fixture
def cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> _Cli:
    return _Cli(tmp_path, capsys).add(_pay())


class TestSuspendNotifyResume:
    def test_resume_without_a_notice_is_one_leg_that_stops_at_the_wait_again(
        self, cli: _Cli
    ) -> None:
        _, started = cli.json("pay")
        code, report = cli.json("--resume", started["handle"])
        assert code == 0
        assert (report["status"], report["reason"], report["handle"]) == (
            "running",
            "awaiting_notice",
            started["handle"],
        )

    def test_a_notice_reaches_the_wait_only_with_its_correlation_value(
        self, cli: _Cli
    ) -> None:
        cli.add(_order())
        _, started = cli.json("order", "--input", "order=42")
        handle = started["handle"]
        (row,) = cli.waiting()
        assert row == {
            "handle": handle,
            "id": "order",
            "reason": "awaiting_notice",
            "notices": ["paid"],
            "correlation": "42",
        }
        notify = ("--notify", handle, "paid", "--payload", '{"receipt": "R-2"}')
        code, report = cli.json(*notify, "--correlation", "another")
        assert (code, report["status"]) == (0, "running")
        code, report = cli.json(*notify, "--correlation", "42")
        assert (code, report["outputs"]) == (0, {"receipt": "R-2"})
        assert cli.waiting() == []

    def test_a_failing_end_exits_1(self, cli: _Cli) -> None:
        cli.add(
            _doc(
                fsm=_failing(),
                ident="doomed",
                inputs=(),
                outputs=("receipt",),
            )
        )
        _, started = cli.json("doomed")
        code, report = cli.json("--notify", started["handle"], "paid")
        assert code == 1
        assert report["status"] == "failed"
        assert cli.waiting() == []


def _failing() -> dict[str, Any]:
    """The ``pay`` wait whose failure edge ends in a state that declares ``failed``."""
    fsm = wait_rows._definition(returns={"receipt": "value.receipt"})
    fsm["states"]["sorry"]["result"] = {"status": "failed"}
    return fsm


class TestListWaiting:
    def test_an_empty_log_directory_lists_nothing(self, cli: _Cli) -> None:
        cli.log.mkdir()
        assert cli.waiting() == []


class TestExpire:
    def test_a_spent_wait_takes_on_timeout_in_a_later_invocation(
        self, cli: _Cli, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from fsm_llm.engine.kinds import wait

        clock = timed._Clock()
        monkeypatch.setattr(wait, "time", clock)
        cli.add(timed._executable())
        _, first = cli.json("timed")
        _, untimed = cli.json("pay")
        code, report = cli.json("--expire")
        assert (code, report) == (0, {"expired": []})
        clock.advance(3600)
        code, report = cli.json("--expire")
        assert code == 0
        (row,) = report["expired"]
        assert (row["handle"], row["status"], row["outputs"]) == (
            first["handle"],
            "ok",
            {"receipt": "late"},
        )
        assert [r["handle"] for r in cli.waiting()] == [untimed["handle"]]

    def test_a_swept_run_that_raised_is_named_and_exits_1(
        self, cli: _Cli, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Runner, "expire", lambda self: {"abc": RuntimeError("x")})
        cli.log.mkdir()
        code, out, _ = cli.run("--expire")
        assert (code, out) == (1, "abc: RuntimeError\n")


class TestRefusals:
    def test_a_run_that_ended_cannot_be_resumed(self, cli: _Cli) -> None:
        _, started = cli.json("pay")
        cli.json("--notify", started["handle"], "paid", "--payload", '{"receipt": 1}')
        code, _, err = cli.run("--resume", started["handle"])
        assert code == 1 and "no open run" in err

    def test_a_payload_that_is_not_json_is_a_usage_error_that_does_not_echo_it(
        self, cli: _Cli, capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as caught:
            cli.run("--notify", "h", "paid", "--payload", "{hunter2")
        assert caught.value.code == 2
        err = capsys.readouterr().err
        assert "not valid JSON" in err and "hunter2" not in err

    def test_a_run_that_waits_for_an_approver_is_not_resumed(
        self, cli: _Cli, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, started = cli.json("pay")
        listed = Runner.list_waiting

        def pending(self: Runner) -> dict[str, dict[str, Any]]:
            return {
                h: {**e, "reason": Reason.AWAITING_APPROVAL}
                for h, e in listed(self).items()
            }

        def never(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("a leg was driven")

        monkeypatch.setattr(Runner, "list_waiting", pending)
        monkeypatch.setattr(Runner, "resume", never)
        code, _, err = cli.run("--resume", started["handle"])
        assert code == 1 and "approver" in err

    @pytest.mark.parametrize(
        "argv",
        [
            ["--resume", "h"],
            ["--notify", "h", "paid"],
            ["--list-waiting"],
            ["--expire"],
            ["pay", "--event-log", "d", "--resume", "h"],
            ["--event-log", "d", "--resume", "h", "--input", "a=b"],
            ["--event-log", "d", "--resume", "h", "--expire"],
            ["--event-log", "d", "--expire", "--message", "hi"],
            ["pay", "--message", "hi"],
            ["pay", "--payload", "1"],
            ["pay", "--correlation", "x"],
            ["--list", "--library", "d", "--event-log", "d"],
        ],
    )
    def test_usage_errors_exit_2(
        self, argv: list[str], capsys: pytest.CaptureFixture[str]
    ) -> None:
        with pytest.raises(SystemExit) as caught:
            run_cli.main(argv)
        assert caught.value.code == 2

    def test_an_event_log_that_is_a_file_is_refused(self, cli: _Cli) -> None:
        cli.log.write_text("x", encoding="utf-8")
        code, _, err = cli.run("pay")
        assert code == 1 and "not an existing directory" in err

    def test_an_unknown_id_creates_no_log(self, cli: _Cli) -> None:
        code, _, err = cli.run("nothing_here")
        assert code == 1 and "no executable" in err
        assert not cli.log.exists()


class TestTheRunnerSeams:
    """The two methods the command needs from the host: ``drain`` and ``load(drive=False)``."""

    def test_load_without_drive_resumes_no_child_and_delivers_nothing(
        self, tmp_path: Path
    ) -> None:
        llm = spawn.Gated()
        reg = spawn.registry(spawn.worker(), spawn.boss())
        with EventLog(tmp_path) as log:
            runner = spawn.runner_of(reg, log, llm)
            parent = runner.start("boss").handle
            assert parent and llm.entered.wait(spawn.BOUND)
            llm.gate.set()
            assert runner.drain(spawn.BOUND)
            runner.close()
        quiet = spawn.Gated(block=None)
        with EventLog(tmp_path) as log:
            before = _work(log)
            runner = spawn.runner_of(reg, log, quiet)
            report = runner.load(drive=False)
            assert report["loaded"] == [parent]
            assert runner.drain() is True and runner._table.owed == {}
            runner.close()
            assert _work(log) == before
        assert quiet.call_history == []


def _work(log: EventLog) -> dict[str, list[str]]:
    """What a leg or a delivery would add to each log: turns, model calls, notices."""
    kinds = {"turn/start", "llm/request", "notice/send", "notice/deliver", "run/end"}
    return {
        handle: [kind for kind in spawn.types(log, handle) if kind in kinds]
        for handle in log.conversation_ids()
    }
