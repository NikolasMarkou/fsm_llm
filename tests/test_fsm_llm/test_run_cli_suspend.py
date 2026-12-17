"""``fsm-llm-run --event-log``: suspend, notify, resume, list and expire (plan b437dce8 step 30).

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
from fsm_llm.engine.context import RunContext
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
    def test_a_run_that_waits_prints_its_handle_and_exits_0(self, cli: _Cli) -> None:
        code, out, _ = cli.run("pay")
        assert code == 0
        lines = out.splitlines()
        assert lines[0].startswith("pay (fsm): running (awaiting_notice) in ")
        handle = lines[1].removeprefix("handle: ")
        assert lines[2] == "waiting for: paid"
        assert (cli.log / "logs" / f"{handle}.jsonl").is_file()

    def test_json_is_one_object_with_the_handle_and_the_reason(self, cli: _Cli) -> None:
        code, report = cli.json("pay")
        assert code == 0
        assert (report["id"], report["status"], report["reason"]) == (
            "pay",
            "running",
            "awaiting_notice",
        )
        assert report["handle"] and report["waiting_for"] == ["paid"]
        assert report["model"] == _MODEL

    def test_a_later_invocation_notifies_the_run_to_its_end(self, cli: _Cli) -> None:
        _, started = cli.json("pay")
        handle = started["handle"]
        code, report = cli.json(
            "--notify", handle, "paid", "--payload", '{"receipt": "R-1"}'
        )
        assert code == 0
        assert (report["id"], report["status"], report["outputs"]) == (
            "pay",
            "ok",
            {"receipt": "R-1"},
        )
        assert cli.waiting() == []

    def test_a_notice_the_wait_does_not_take_is_queued_and_the_run_stays(
        self, cli: _Cli
    ) -> None:
        _, started = cli.json("pay")
        code, report = cli.json("--notify", started["handle"], "other")
        assert code == 0
        assert (report["status"], report["reason"]) == ("running", "awaiting_notice")
        assert report["detail"] == {"queued": "other"}
        assert [row["handle"] for row in cli.waiting()] == [started["handle"]]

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

    @pytest.mark.parametrize("given", ["42", "A-7"])
    def test_a_correlation_value_reaches_the_wait(self, cli: _Cli, given: str) -> None:
        cli.add(_order())
        _, started = cli.json("order", "--input", f"order={given}")
        handle = started["handle"]
        code, report = cli.json(
            "--notify", handle, "paid", "--payload", '{"receipt": "no"}',
            "--correlation", "another",
        )  # fmt: skip
        assert (code, report["status"]) == (0, "running")
        code, report = cli.json(
            "--notify", handle, "paid", "--payload", '{"receipt": "R-2"}',
            "--correlation", given,
        )  # fmt: skip
        assert (code, report["status"], report["outputs"]) == (
            0,
            "ok",
            {"receipt": "R-2"},
        )

    def test_an_integer_correlation_the_run_waits_for_is_matched_as_an_integer(
        self, cli: _Cli, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, started = cli.json("pay")
        handle = started["handle"]
        listed = Runner.list_waiting
        seen: list[Any] = []

        def with_integer(self: Runner) -> dict[str, dict[str, Any]]:
            return {h: {**e, "correlation": 42} for h, e in listed(self).items()}

        def notify(
            self: Runner, handle: str, notice: str, payload: Any = None, **kw: Any
        ) -> None:
            seen.append(kw["correlation"])

        monkeypatch.setattr(Runner, "list_waiting", with_integer)
        monkeypatch.setattr(Runner, "notify", notify)
        cli.run("--notify", handle, "paid", "--correlation", "42")
        cli.run("--notify", handle, "paid", "--correlation", "042")
        assert seen == [42, "042"]


def _failing() -> dict[str, Any]:
    """The ``pay`` wait whose failure edge ends in a state that declares ``failed``."""
    fsm = wait_rows._definition(returns={"receipt": "value.receipt"})
    fsm["states"]["sorry"]["result"] = {"status": "failed"}
    return fsm


class TestSpawn:
    """The command hosts the runs it spawns: it waits for them before it exits, and a later
    invocation joins one through ``call_done``."""

    def test_a_spawned_run_ends_before_the_command_exits_and_is_joined_later(
        self, cli: _Cli
    ) -> None:
        boss = spawn.boss()
        boss["requires"] = {"tools": "none", "executables": ["worker"]}
        cli.add(spawn.worker(), boss)
        code, started = cli.json("boss")
        assert code == 0
        assert (started["status"], started["reason"]) == ("running", "needs_user_input")
        handle = started["handle"]
        with EventLog(cli.log) as log:
            children = [h for h in log.conversation_ids() if h != handle]
            assert len(children) == 1 and spawn.ended(log, children[0])

        code, done = cli.json("--resume", handle, "--message", "go")
        assert code == 0
        assert (done["id"], done["status"]) == ("boss", "ok")
        assert done["outputs"] == {
            "worker_out": {
                "result": spawn_label("child-done"),
            }
        }
        assert cli.waiting() == []


def spawn_label(text: str) -> str:
    from fsm_llm.constants import RUN_UNTRUSTED_LABEL

    return f"{RUN_UNTRUSTED_LABEL} {text}"


class TestListWaiting:
    def test_an_empty_log_directory_lists_nothing(self, cli: _Cli) -> None:
        cli.log.mkdir()
        assert cli.waiting() == []

    def test_each_open_run_is_a_row_with_id_reason_and_notice_names(
        self, cli: _Cli
    ) -> None:
        cli.add(_order())
        _, pay = cli.json("pay")
        _, order = cli.json("order", "--input", "order=A-7")
        rows = {row["handle"]: row for row in cli.waiting()}
        assert rows == {
            pay["handle"]: {
                "handle": pay["handle"],
                "id": "pay",
                "reason": "awaiting_notice",
                "notices": ["paid"],
                "correlation": None,
            },
            order["handle"]: {
                "handle": order["handle"],
                "id": "order",
                "reason": "awaiting_notice",
                "notices": ["paid"],
                "correlation": "A-7",
            },
        }

    def test_it_needs_no_model_and_builds_no_interface(
        self, cli: _Cli, interfaces: _Interfaces
    ) -> None:
        cli.json("pay")
        interfaces.built = 0
        calls = len(interfaces.llm.call_history)
        code, out, err = cli.raw(
            "--list-waiting", "--event-log", str(cli.log), "--library", str(cli.library)
        )
        assert (code, err) == (0, "")
        assert len(json.loads(out)) == 1
        assert interfaces.built == 0 and len(interfaces.llm.call_history) == calls

    def test_listing_gives_an_open_spawned_run_no_leg(
        self, cli: _Cli, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cli.log.mkdir()
        asked: list[bool] = []
        load = Runner.load

        def spy(self: Runner, *, drive: bool = True) -> dict[str, list[str]]:
            asked.append(drive)
            return load(self, drive=drive)

        monkeypatch.setattr(Runner, "load", spy)
        cli.waiting()
        assert asked == [False]

    def test_a_run_whose_executable_is_gone_is_named_on_stderr(self, cli: _Cli) -> None:
        _, pay = cli.json("pay")
        (cli.library / "executables" / "pay.json").unlink()
        code, out, err = cli.run("--list-waiting")
        assert (code, json.loads(out)) == (0, [])
        assert pay["handle"] in err and "could not be opened" in err


class TestExpire:
    def test_nothing_is_due(self, cli: _Cli) -> None:
        cli.json("pay")
        code, out, _ = cli.run("--expire")
        assert (code, out) == (0, "no wait deadline has passed\n")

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
    @pytest.mark.parametrize(
        "flag", [["--resume", "nope"], ["--notify", "nope", "paid"]]
    )
    def test_a_bad_handle_is_one_line_and_exit_1(
        self, cli: _Cli, flag: list[str]
    ) -> None:
        cli.json("pay")
        code, out, err = cli.run(*flag)
        assert (code, out) == (1, "")
        assert "no open run 'nope'" in err and len(err.splitlines()) == 1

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

    def test_a_bad_notice_name_is_one_line_and_the_run_stays(self, cli: _Cli) -> None:
        _, started = cli.json("pay")
        code, out, err = cli.run("--notify", started["handle"], "not a name!")
        assert (code, out) == (1, "") and "--notify" in err
        assert [row["handle"] for row in cli.waiting()] == [started["handle"]]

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

    @pytest.mark.parametrize(
        "argv", [["--resume", "h"], ["--list-waiting"], ["--expire"]]
    )
    def test_only_a_first_run_creates_the_directory(
        self, cli: _Cli, argv: list[str]
    ) -> None:
        code, _, err = cli.run(*argv)
        assert code == 1 and "not an existing directory" in err
        assert not cli.log.exists()

    def test_an_event_log_that_is_a_file_is_refused(self, cli: _Cli) -> None:
        cli.log.write_text("x", encoding="utf-8")
        code, _, err = cli.run("pay")
        assert code == 1 and "not an existing directory" in err

    def test_an_unknown_id_creates_no_log(self, cli: _Cli) -> None:
        code, _, err = cli.run("nothing_here")
        assert code == 1 and "no executable" in err
        assert not cli.log.exists()

    def test_an_undeclared_input_is_one_line(self, cli: _Cli) -> None:
        code, out, err = cli.run("pay", "--input", "nope=1")
        assert (code, out) == (1, "") and "nope" in err


class TestWithoutTheFlag:
    """A run without ``--event-log`` is what it was: no Runner, no log, the same report."""

    def test_no_runner_is_built_and_nothing_is_written(
        self, cli: _Cli, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        def never(*args: Any, **kwargs: Any) -> None:
            raise AssertionError("built without --event-log")

        monkeypatch.setattr(run_cli, "Runner", never)
        monkeypatch.setattr(run_cli, "EventLog", never)
        seen: list[RunContext] = []
        context = run_cli.RunContext

        def spy(**kwargs: Any) -> RunContext:
            seen.append(context(**kwargs))
            return seen[-1]

        monkeypatch.setattr(run_cli, "RunContext", spy)
        before = sorted(p.name for p in tmp_path.rglob("*"))
        code, out, _ = cli.raw(
            "pay", "--library", str(cli.library), "--model", _MODEL, "--json"
        )
        report = json.loads(out)
        assert code == 1 and report["status"] != "running"
        assert set(report) == {
            "id", "kind", "model", "seconds", "status", "reason", "answer",
            "outputs", "detail", "identity", "handle",
        }  # fmt: skip
        assert seen and seen[0].event_log is None and seen[0].runner is None
        assert sorted(p.name for p in tmp_path.rglob("*")) == before


class TestTheRunnerSeams:
    """The two methods the command needs from the host: ``drain`` and ``load(drive=False)``."""

    def test_drain_waits_for_a_hosted_child_and_says_when_it_did_not_end(
        self, tmp_path: Path
    ) -> None:
        llm = spawn.Gated()
        reg = spawn.registry(spawn.worker(), spawn.boss())
        with EventLog(tmp_path) as log:
            runner = spawn.runner_of(reg, log, llm)
            try:
                runner.start("boss")
                assert llm.entered.wait(spawn.BOUND)
                assert runner.drain(0.05) is False
                llm.gate.set()
                assert runner.drain(spawn.BOUND) is True
                assert runner.drain() is True
            finally:
                llm.gate.set()
                runner.close()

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
