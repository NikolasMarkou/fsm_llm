"""Builders shared by the spawn rows (``test_call_spawn.py``, ``test_runner_spawn.py``): plan
b437dce8 step 11, ``call.spawn`` and the ``call_done`` notice.

Two executables and one double:

- ``worker`` (``w1`` -> ``w2`` -> ``fin``): a child that speaks in every state and writes its one
  declared output ``result`` on arrival in ``fin``. With ``Gated`` it parks in ``w2`` until the row
  opens the gate, so a row controls WHEN the child ends.
- ``boss`` (``launch`` -> ``chat`` -> ``join`` -> ``done``): a parent that spawns ``worker`` (the
  handle in the handler-only key ``child``), then chats with its user (it stays in ``chat`` until a
  message holds ``go``), then waits for ``call_done`` correlated with the handle and returns the
  child's outputs as ``worker_out``.
- ``Gated``: a ``ScriptedLLM`` that parks the reply of one state until ``gate`` is set, in sync mode
  (a blocking wait on the calling thread) and in async mode (the wait runs on a worker thread, so the
  loop is free), and extracts ``go: true`` from a message that contains ``go``.
"""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

from fsm_llm.core.definitions import DataExtractionResponse
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableRegistry, Runner
from fsm_llm.runtime import EventLog
from fsm_llm.runtime.checkpoint import run_marks
from fsm_llm.testing import ScriptedLLM
from fsm_llm.testing.doubles import state_in_prompt
from tests.test_fsm_llm import kind_corpus as kc

BOUND = 20.0  # seconds: a wait that would hang fails instead
CALL_STATUS = {"var": "call_result.status"}
WAIT_STATUS = {"var": "wait_result.status"}


def envelope(
    ident: str,
    fsm: dict[str, Any],
    inputs: tuple[str, ...] = (),
    outputs: tuple[str, ...] = (),
) -> dict[str, Any]:
    """A 2.0 graph document."""
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": ident,
        "contract": {"inputs": list(inputs), "outputs": list(outputs)},
        "body": {"fsm": fsm},
    }


def worker(ident: str = "worker", *, hold: bool = False) -> dict[str, Any]:
    """The child. With *hold* it first waits for the notice ``go`` (what ``call.inbox`` can
    pre-load) and returns its payload field ``v`` as ``result``."""
    if hold:
        fsm = kc._fsm(
            "Worker",
            "w1",
            kc._state("w1", response_instructions="W1.", transitions=[kc._go("hold")]),
            kc._state(
                "hold",
                wait={
                    "notice": "go",
                    "returns": {"result": "value.v"},
                    "on_failure": "broken",
                },
                transitions=[
                    kc._go(
                        "fin",
                        priority=1,
                        conditions=kc._when("wait_result", {"==": [WAIT_STATUS, "ok"]}),
                    ),
                    kc._go(
                        "broken",
                        priority=2,
                        conditions=kc._when(
                            "wait_result", {"in": [WAIT_STATUS, ["failed", "aborted"]]}
                        ),
                    ),
                ],
            ),
            kc._state("fin", response_instructions="Done."),
            kc._state("broken", response_instructions="Broken."),
        )
    else:
        fsm = kc._fsm(
            "Worker",
            "w1",
            kc._state("w1", response_instructions="W1.", transitions=[kc._go("w2")]),
            kc._state("w2", response_instructions="W2.", transitions=[kc._go("fin")]),
            kc._state(
                "fin", set={"result": "child-done"}, response_instructions="Done."
            ),
        )
    return envelope(ident, fsm, outputs=("result",))


def launch_state(**call: Any) -> dict[str, Any]:
    """The spawning ``call`` state of the parents: ``ok`` goes on to ``chat``."""
    config = {
        "target": "worker",
        "on_failure": "failed",
        "spawn": True,
        "handle_key": "child",
        **call,
    }
    return kc._state(
        "launch",
        call=config,
        transitions=[
            kc._go(
                "chat",
                priority=1,
                conditions=kc._when("call_result", {"==": [CALL_STATUS, "ok"]}),
            ),
            kc._go(
                "failed",
                priority=2,
                conditions=kc._when(
                    "call_result", {"in": [CALL_STATUS, ["failed", "aborted"]]}
                ),
            ),
        ],
    )


def join_state(**wait: Any) -> dict[str, Any]:
    """The waiting state of the parents: ``call_done`` of THIS child, its outputs as ``worker_out``."""
    config = {
        "notice": "call_done",
        "correlation_key": "child",
        "returns": {"worker_out": "value.outputs"},
        "on_failure": "failed",
        **wait,
    }
    return kc._state(
        "join",
        wait=config,
        transitions=[
            kc._go(
                "done",
                priority=1,
                conditions=kc._when("wait_result", {"==": [WAIT_STATUS, "ok"]}),
            ),
            kc._go(
                "failed",
                priority=2,
                conditions=kc._when(
                    "wait_result", {"in": [WAIT_STATUS, ["failed", "aborted"]]}
                ),
            ),
        ],
    )


def chat_state() -> dict[str, Any]:
    """The conversational state: it answers every message and leaves for ``join`` on ``go``."""
    return kc._state(
        "chat",
        extraction_instructions="Extract go.",
        required_context_keys=["go"],
        response_instructions="Reply.",
        transitions=[
            kc._go(
                "join",
                conditions=kc._when(
                    "go", {"==": [{"var": "go"}, True]}, "the user said go"
                ),
            )
        ],
    )


def boss(ident: str = "boss", **call: Any) -> dict[str, Any]:
    """The parent: spawn, chat, join, done (``failed`` when the spawn or the join fails)."""
    fsm = kc._fsm(
        "Boss",
        "launch",
        launch_state(**call),
        chat_state(),
        join_state(),
        kc._state("done", response_instructions="Bye."),
        kc._state(
            "failed", response_instructions="Sorry.", result={"status": "failed"}
        ),
        handler_only_keys=["child"],
    )
    return envelope(ident, fsm, outputs=("worker_out",))


class Gated(ScriptedLLM):
    """Parks the reply of the state ``block`` until ``gate`` is set; extracts ``go`` from a message
    that holds it. ``entered`` is set when a call parks."""

    def __init__(self, *args: Any, block: str | None = "w2", **kwargs: Any) -> None:
        kwargs.setdefault("default_response", "r")
        super().__init__(*args, **kwargs)
        self.block = block
        self.gate = threading.Event()
        self.entered = threading.Event()

    def _parks(self, request: Any) -> bool:
        return (
            self.block is not None
            and state_in_prompt(request.system_prompt) == self.block
        )

    def generate_response(self, request: Any) -> Any:
        if self._parks(request):
            self.entered.set()
            self.gate.wait(BOUND)
        return super().generate_response(request)

    async def agenerate_response(self, request: Any) -> Any:
        if self._parks(request):
            self.entered.set()
            await asyncio.to_thread(self.gate.wait, BOUND)
        return ScriptedLLM.generate_response(self, request)  # not the parking override

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        self.call_history.append(("extract_bulk_data", request))
        said = "go" in (request.user_message or "")
        return DataExtractionResponse(extracted_data={"go": True} if said else {})


def registry(*documents: dict[str, Any]) -> ExecutableRegistry:
    reg = ExecutableRegistry()
    for document in documents:
        reg.add_document(document)
    return reg


def runner_of(
    reg: ExecutableRegistry, log: Any, llm: Any = None, **context: Any
) -> Runner:
    """A Runner whose runs share *llm* (a ``Gated`` by default)."""
    ctx = RunContext(
        llm_interface=llm or Gated(), event_log=log, registry=reg, **context
    )
    return Runner(reg, context=ctx)


def types(log: EventLog, handle: str) -> list[str]:
    return [event["type"] for event in log.read(handle)]


def sends(
    log: EventLog, handle: str, notice: str = "call_done"
) -> list[dict[str, Any]]:
    return [
        event
        for event in log.read(handle)
        if event["type"] == "notice/send" and event.get("notice") == notice
    ]


def ended(log: EventLog, handle: str) -> bool:
    return run_marks(log.read(handle))[1] is not None


def wait_children(runner: Runner) -> None:
    """Block until the hosted children of *runner* are all done, the ones they spawn included
    (a bound, never for ever)."""
    deadline = time.monotonic() + BOUND
    while runner._table.hosts:
        for host in list(runner._table.hosts.values()):
            assert host.done.wait(max(0.01, deadline - time.monotonic())), (
                f"child {host.handle} did not finish"
            )


def log_root(tmp_path: Path) -> Path:
    root = tmp_path / "log"
    root.mkdir(exist_ok=True)
    return root
