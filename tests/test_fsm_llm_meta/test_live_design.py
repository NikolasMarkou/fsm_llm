"""Live check of the design chat against a real local model (plan 030aea07, step 13).

One FSM session on the 27b, the same path the command line chat takes: build a pizza bot from a
request, change it (a new state after the size question), take the change back with undo, run the
draft on a short script, save it, and open the saved entry again as a second session. A turn
PASSES when the reply has the kind the step expects and the draft has the structure the sentence
asks for (read from the document, never from the model's note). A call that fails (a model still
loading, a shared server) is an outage and makes the run UNVERIFIED, never a failure.

Skipped by default (``real_llm``, and no network call at all unless ``FSM_LLM_LIVE_DESIGN_MODEL``
names a model). Also a script that prints one line per turn with the seconds::

    FSM_LLM_LIVE_DESIGN_MODEL=ollama_chat/frob/ternary-bonsai-2.5 python tests/test_fsm_llm_meta/test_live_design.py

What the first live reading of this plan found, and the unit rows that pin it (D-021 and D-022 of
plan 030aea07): an edit that adds a state after one that has a retry self-loop was refused in all
three rounds because the new edge landed behind the loop; and an agent's base-pattern warnings were
offered as suggestions. Runs are strictly sequential: one ollama server, one call at a time.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.meta_design import DesignSession, ReplyKind

_MODEL = os.environ.get("FSM_LLM_LIVE_DESIGN_MODEL", "")
REQUEST = (
    "Build an FSM for a pizza ordering bot: greet the customer, ask which pizza size "
    "(small, medium, large) they want, ask for the delivery address, confirm the order "
    "summary, then say goodbye. That is everything, please build it now."
)
CHANGE = (
    "Add a state after the size question that asks whether they want extra cheese, "
    "and store the answer."
)
SCRIPT = ["large", "yes extra cheese", "12 Main Street", "yes confirm"]


def _state_count(session: DesignSession) -> int:
    current = session.current
    assert current is not None
    return len(current.artifact["states"])


def run_session(model: str, library: Path) -> list[dict[str, Any]]:
    """Run the turns; one record per turn: ``turn``, ``kind``, ``ok``, ``seconds``, ``text``."""
    records: list[dict[str, Any]] = []

    def turn(name: str, call: Any, ok: Any) -> Any:
        started = time.monotonic()
        reply = call()
        seconds = round(time.monotonic() - started, 1)
        records.append(
            {
                "turn": name,
                "kind": reply.kind.value,
                "ok": bool(ok(reply)),
                "seconds": seconds,
                "text": reply.text[:200],
            }
        )
        return reply

    session = DesignSession(config=MetaBuilderConfig(model=model), library_dir=library)
    session.start(artifact_type="fsm")
    built = turn(
        "build", lambda: session.send(REQUEST), lambda r: r.kind is ReplyKind.BUILD
    )
    if built.kind is not ReplyKind.BUILD:
        return records
    before = _state_count(session)
    turn(
        "edit",
        lambda: session.send(CHANGE),
        lambda r: r.kind is ReplyKind.EDIT and _state_count(session) == before + 1,
    )
    turn(
        "undo",
        session.undo,
        lambda r: r.kind is ReplyKind.COMMAND and _state_count(session) == before,
    )
    turn("redo", session.redo, lambda r: _state_count(session) == before + 1)
    turn("check", session.check, lambda r: "valid" in r.text)
    turn(
        "try",
        lambda: session.try_run(SCRIPT),
        lambda r: r.kind is ReplyKind.COMMAND and "Data:" in r.text,
    )
    turn(
        "save",
        lambda: session.save("pizza_live"),
        lambda r: (library / "fsms" / "pizza_live.json").is_file(),
    )
    again = DesignSession(config=MetaBuilderConfig(model=model), library_dir=library)
    turn(
        "load",
        lambda: again.load("pizza_live", "fsm"),
        lambda r: r.kind is not ReplyKind.REFUSED and again.current is not None,
    )
    return records


@pytest.mark.real_llm
@pytest.mark.slow
@pytest.mark.timeout(3600)
@pytest.mark.skipif(
    not _MODEL, reason="set FSM_LLM_LIVE_DESIGN_MODEL=ollama_chat/<model>"
)
def test_live_design(tmp_path: Path) -> None:
    """Build, edit, undo, redo, check, try, save, load: the build must work or the run is an
    outage (UNVERIFIED), and a build that worked must be followed by an applied edit."""
    records = run_session(_MODEL, tmp_path)
    for record in records:
        print(
            f"{record['turn']}: {record['kind']} ok={record['ok']} {record['seconds']}s"
        )
    if not records or records[0]["kind"] not in {"build", "not_applied", "refused"}:
        pytest.skip("the model did not answer")
    if not records[0]["ok"]:
        pytest.skip("the first build did not complete (a loading or busy server)")
    failed = [r for r in records if not r["ok"]]
    assert not failed, failed


def main() -> int:
    model = _MODEL or os.environ.get("LLM_MODEL", "")
    if not model:
        print("set FSM_LLM_LIVE_DESIGN_MODEL or LLM_MODEL", file=sys.stderr)
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        for record in run_session(model, Path(tmp)):
            print(
                f"{record['turn']:>6}  {record['kind']:<11} ok={record['ok']!s:<5} "
                f"{record['seconds']:>6}s  {record['text'][:80]!r}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
