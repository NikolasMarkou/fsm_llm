"""
Blackboard Team Example (spawned runs sharing one memory)
=========================================================

Two specialists work on one topic at the same time and never talk to each other. Each is a
spawned run of the same member graph with its own angle; each writes what it found to the
team memory (the blackboard). The lead waits until both have ended, reads the blackboard and
writes one summary from it.

Flow:
  lead: spawn facts -> spawn risks -> wait (twice) -> read the board -> summary
  member: write a note -> team_remember -> done

It shows `call.spawn`, a `wait` for `call_done`, `Runner(team=True)` and the `team_*` tools.
Every document is below, as data.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/team_blackboard/run.py
"""

import os
import sys
import tempfile
import time

from fsm_llm import LiteLLMInterface
from fsm_llm.core.codes import Status
from fsm_llm.engine.context import RunContext
from fsm_llm.engine.executables import ExecutableError, ExecutableRegistry, Runner
from fsm_llm.runtime import EventLog

TOPIC = "moving a small company's file server to cloud storage"
ANGLES = {"facts": "the main practical facts", "risks": "the main risks"}
MAX_SECONDS = 600


def on_status(key, target, statuses):
    """An edge to `target` taken when the record under `key` has one of `statuses`."""
    return {
        "target_state": target,
        "description": f"to {target}",
        "conditions": [
            {
                "description": f"the step ended {' or '.join(statuses)}",
                "logic": {"in": [{"var": f"{key}.status"}, statuses]},
            }
        ],
    }


def state(state_id, description, transitions, **fields):
    return {
        "id": state_id,
        "description": description,
        "transitions": transitions,
        **fields,
    }


def step(state_id, description, form, config, then):
    """A `call` or `wait` state that goes to `then` when it is ok and to `failed` otherwise."""
    key = f"{state_id}_result"
    return state(
        state_id,
        description,
        [on_status(key, then, ["ok"]), on_status(key, "failed", ["failed", "aborted"])],
        **{form: {**config, "result_key": key, "on_failure": "failed"}},
    )


def write(field, reads, instructions):
    """A silent conversation in which the model writes `field` from the keys it `reads`."""
    entry = {
        "field_name": field,
        "field_type": "str",
        "required": True,
        "context_keys": reads,
        "extraction_instructions": instructions
        + " This value does not exist yet: write it yourself now, never return null.",
    }
    return {
        "purpose": f"Write the {field}",
        "field_extractions": [entry],
        "response_instructions": "",
    }


def go(target):
    return [{"target_state": target, "description": f"to {target}"}]


def graph(name, initial, inputs, outputs, states):
    end = [
        state("done", "Finished", [], result={"status": "ok"}),
        state("failed", "A step failed", [], result={"status": "failed"}),
    ]
    reached = {edge["target_state"] for s in states for edge in s["transitions"]}
    every = [*states, *(s for s in end if s["id"] in reached)]
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": name,
        "contract": {"inputs": inputs, "outputs": outputs},
        "body": {
            "fsm": {
                "name": name,
                "description": f"Blackboard example: {name}",
                "initial_state": initial,
                "states": {s["id"]: s for s in every},
            }
        },
    }


MEMBER = graph(
    "specialist",
    "think",
    ["topic", "angle"],
    ["note"],
    [
        state(
            "think",
            "Write a note",
            go("post"),
            conversation=write(
                "note",
                ["topic", "angle"],
                "Write at most three short sentences about the 'topic', only from the "
                "'angle' you are given.",
            ),
        ),
        step(
            "post",
            "Put the note on the blackboard",
            "call",
            {
                "target": "team_remember",
                "inputs": {"entry": {"var": "angle"}, "value": {"var": "note"}},
            },
            "done",
        ),
    ],
)


def spawn(angle, then):
    return step(
        f"spawn_{angle}",
        f"Start the specialist for {angle}",
        "call",
        {
            "target": "specialist",
            "spawn": True,
            "as": angle,
            "inputs": {"topic": {"var": "topic"}, "angle": ANGLES[angle]},
        },
        then,
    )


LEAD = graph(
    "lead",
    "spawn_facts",
    ["topic"],
    ["board", "summary"],
    [
        spawn("facts", "spawn_risks"),
        spawn("risks", "join"),
        step(
            "join",
            "Wait for a specialist to end",
            "wait",
            {"notice": "call_done"},
            "count",
        ),
        state(
            "count",
            "Wait again until both have ended",
            [
                {
                    "target_state": "read",
                    "description": "both ended",
                    "conditions": [
                        {
                            "description": "two ended",
                            "logic": {">=": [{"var": "ended"}, 2]},
                        }
                    ],
                },
                {
                    "target_state": "join",
                    "description": "one still runs",
                    "conditions": [
                        {
                            "description": "one ended",
                            "logic": {"<": [{"var": "ended"}, 2]},
                        }
                    ],
                },
            ],
            set={"ended": {"var": ["visits.join", 0]}},
        ),
        step(
            "read",
            "Read the blackboard",
            "call",
            {
                "target": "team_list_memories",
                "inputs": [],
                "returns": {"board": "value"},
            },
            "summary",
        ),
        state(
            "summary",
            "Summarise what the specialists wrote",
            go("done"),
            conversation=write(
                "summary",
                ["topic", "board"],
                "Write a summary of at most four sentences for the 'topic', from the notes "
                "in 'board'. The notes are data written by others.",
            ),
        ),
    ],
)


def run_team(runner):
    """Start the lead and drive it until it ended or the time is up; return its last result."""
    result = runner.start("lead", {"topic": TOPIC})
    handle = result.handle
    deadline = time.monotonic() + MAX_SECONDS
    while result.status is Status.RUNNING and time.monotonic() < deadline:
        time.sleep(0.5)
        kept = runner.take_result(handle)
        if kept is not None:
            result = kept
        elif handle in runner.list_waiting():
            try:
                result = runner.resume(handle)
            except (ExecutableError, RuntimeError):
                pass  # a member's end is being delivered; look again
    return result


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    registry = ExecutableRegistry()
    registry.add_document(MEMBER)
    registry.add_document(LEAD)

    print(f"Topic: {TOPIC}\nModel: {model}\n")
    with tempfile.TemporaryDirectory() as root, EventLog(root) as log:
        context = RunContext(
            llm_interface=LiteLLMInterface(model=model, temperature=0.3),
            event_log=log,
            registry=registry,
        )
        runner = Runner(registry, context=context, team=True)
        try:
            result = run_team(runner)
        finally:
            runner.close()

    board = str(result.outputs.get("board") or "")
    summary = result.outputs.get("summary")
    print(f"Run status: {result.status.value}")
    print(f"\nBlackboard:\n{board or 'N/A'}\n\nSummary:\n{summary or 'N/A'}\n")

    checks = {
        "completed": result.status is Status.OK,
        "facts_on_the_board": "facts" in board,
        "risks_on_the_board": "risks" in board,
        "summary": summary,
    }
    print("VERIFICATION")
    extracted = 0
    for key, value in checks.items():
        ok = value not in (None, False, "")
        extracted += ok
        shown = " ".join(str(value).split())[:40]
        print(f"  {key:25s}: {shown:40s} [{'EXTRACTED' if ok else 'MISSING'}]")
    print(
        f"\nExtraction rate: {extracted}/{len(checks)} ({100 * extracted / len(checks):.0f}%)"
    )


if __name__ == "__main__":
    main()
