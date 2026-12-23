"""
Contract-Net Team Example (bids from spawned runs, then an award)
=================================================================

A manager has one job to give away. It announces the job to three bidders, each a spawned run
with its own working style; each writes a short bid to the team memory. When all three have
ended the manager reads the bids, awards the job to one worker and has that worker do it.

Flow:
  manager: spawn three bidders -> wait (three times) -> read the bids -> award
           -> call the awarded worker -> done
  bidder:  write a bid -> team_remember -> done

It shows `call.spawn`, a `wait` for `call_done`, `Runner(team=True)`, the `team_*` tools and a
`call` whose target is chosen from a closed list. Every document is below, as data.

Run:
    export LLM_MODEL=ollama_chat/<your-model>
    python examples/agents/team_contract_net/run.py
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

JOB = "write a two-line invitation to a team lunch on Friday"
STYLES = {
    "quick": "you work fast and keep everything as short as possible",
    "careful": "you work slowly and check every detail",
    "friendly": "you work in a warm and informal voice",
}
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
                "description": f"Contract-net example: {name}",
                "initial_state": initial,
                "states": {s["id"]: s for s in every},
            }
        },
    }


BIDDER = graph(
    "bidder",
    "think",
    ["job", "style", "name"],
    [],
    [
        state(
            "think",
            "Write a bid",
            go("post"),
            conversation=write(
                "bid",
                ["job", "style"],
                "You bid for the 'job'. In one sentence say how you would do it, in the way "
                "the 'style' describes you.",
            ),
        ),
        step(
            "post",
            "Hand the bid in",
            "call",
            {
                "target": "team_remember",
                "inputs": {"entry": {"var": "name"}, "value": {"var": "bid"}},
            },
            "done",
        ),
    ],
)


def worker(name):
    return graph(
        f"{name}_worker",
        "work",
        ["job"],
        ["answer"],
        [
            state(
                "work",
                "Do the job",
                go("done"),
                conversation=write(
                    "answer", ["job"], f"Do the 'job' yourself; {STYLES[name]}."
                ),
            )
        ],
    )


def spawn(name, then):
    return step(
        f"spawn_{name}",
        f"Ask {name} for a bid",
        "call",
        {
            "target": "bidder",
            "spawn": True,
            "as": name,
            "inputs": {"job": {"var": "job"}, "style": STYLES[name], "name": name},
        },
        then,
    )


def counted(target, description, logic):
    return {
        "target_state": target,
        "description": description,
        "conditions": [{"description": description, "logic": logic}],
    }


WORKERS = [f"{name}_worker" for name in STYLES]
MANAGER = graph(
    "manager",
    "spawn_quick",
    ["job"],
    ["bids", "winner", "deliverable"],
    [
        spawn("quick", "spawn_careful"),
        spawn("careful", "spawn_friendly"),
        spawn("friendly", "join"),
        step(
            "join", "Wait for a bidder to end", "wait", {"notice": "call_done"}, "count"
        ),
        state(
            "count",
            "Wait again until all three have ended",
            [
                counted("read", "all three ended", {">=": [{"var": "ended"}, 3]}),
                counted("join", "one still runs", {"<": [{"var": "ended"}, 3]}),
            ],
            set={"ended": {"var": ["visits.join", 0]}},
        ),
        step(
            "read",
            "Read the bids",
            "call",
            {
                "target": "team_list_memories",
                "inputs": [],
                "returns": {"bids": "value"},
            },
            "award",
        ),
        state(
            "award",
            "Choose who gets the job",
            go("do"),
            conversation=write(
                "winner",
                ["job", "bids"],
                "Choose the bid in 'bids' that fits the 'job' best and answer with exactly "
                f"one of these words and nothing else: {', '.join(WORKERS)}.",
            ),
        ),
        step(
            "do",
            "Have the awarded worker do the job",
            "call",
            {
                "choose": {"key": "winner", "targets": WORKERS, "fallback": WORKERS[1]},
                "inputs": ["job"],
                "returns": {"deliverable": "answer"},
            },
            "done",
        ),
    ],
)


def run_manager(runner):
    """Start the manager and drive it until it ended or the time is up; return its last result."""
    result = runner.start("manager", {"job": JOB})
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
                pass  # a bidder's end is being delivered; look again
    return result


def main():
    model = os.environ.get("LLM_MODEL")
    if not (model or "").strip():
        sys.exit("LLM_MODEL is not set: export it (for example ollama_chat/<model>).")

    registry = ExecutableRegistry()
    for document in [BIDDER, *(worker(name) for name in STYLES), MANAGER]:
        registry.add_document(document)

    print(f"Job: {JOB}\nModel: {model}\n")
    with tempfile.TemporaryDirectory() as root, EventLog(root) as log:
        context = RunContext(
            llm_interface=LiteLLMInterface(model=model, temperature=0.3),
            event_log=log,
            registry=registry,
        )
        runner = Runner(registry, context=context, team=True)
        try:
            result = run_manager(runner)
        finally:
            runner.close()

    bids = str(result.outputs.get("bids") or "")
    deliverable = result.outputs.get("deliverable")
    print(f"Run status: {result.status.value}")
    print(f"\nBids:\n{bids or 'N/A'}")
    print(f"\nAwarded to: {result.outputs.get('winner') or 'N/A'}")
    print(f"\nDeliverable:\n{deliverable or 'N/A'}\n")

    checks = {
        "completed": result.status is Status.OK,
        "three_bids": all(name in bids for name in STYLES),
        "winner": result.outputs.get("winner"),
        "deliverable": deliverable,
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
