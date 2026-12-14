"""Live check of the FSM build path against a real local model (plan 276ef57a, step 9).

Three fixed tasks (pizza order, support ticket, doctor appointment) are built by
`fsm-llm-meta` (path ``cli``) or through the builder routes of a real `fsm-llm-monitor`
subprocess (path ``monitor``), saved to a library, listed, run with fixed scripted user
turns and judged on what the conversation did. A third path, ``baseline``, builds the same
tasks with a `git archive` of an older commit (``--baseline-src``) and runs the same bot, so a
check that the old hollow build also passes shows up as a number, not a hope.

Skipped by default (`real_llm`, and no network call at all unless
``FSM_LLM_LIVE_BUILD_MODEL`` names a model). Also a script::

    python tests/test_fsm_llm_meta/test_live_build.py --runs 3 --model ollama_chat/frob/ternary-bonsai-2.5 \
        --repair-rounds 0,2 --paths cli --out DIR
    python tests/test_fsm_llm_meta/test_live_build.py --summarize DIR/results.jsonl

A run PASSES when the build is valid, saved, listed, run (or launched), turn 1 ("Hi", no
information) leaves the state (monitor, baseline) and the data unchanged, every information
turn puts its supplied text (or the obvious value) into some context VALUE (key names vary),
and the conversation reaches a terminal state. A call that times out (a model still loading)
makes the run UNVERIFIED, never a failure. Runs are strictly sequential: one ollama server.

Step 14 of iteration 2 adds the path ``exec`` for the workflow and agent tasks (``EXEC_TASKS``):
the document is built in-process by `MetaBuilderAgent` over a registry that holds the built-ins and a
small operator pack of three one-state ``fsm`` envelopes, saved with ``save_executable``, loaded back
through ``load_directory_registry`` and run ONCE per distinct document through the Python call
``registry.get(id).run(inputs, context=RunContext(llm_interface, registry))``. A run that ends
``failed`` (for example ``no_result``) still counts as run: the status is a column, not a gate. A
build over ``GUARD_SECONDS`` is UNVERIFIED and retried once (another job may share the server).

Limit of the ``cli`` path: `fsm-llm` prints the data only when the session ends, so the first
turn is judged by a separate session of just "Hi" (data must stay empty; the state is not
visible) and the information turns by the final data of the full session.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

BIN = Path(sys.executable).parent
DEFAULT_REPAIR_ROUNDS = (
    2  # the monitor builder session has no flag: it runs the default
)
BUILD_TIMEOUT = 1200
TURN_TIMEOUT = 600
CONFIRM_TURN = "Yes, that is correct, thank you"  # one extra turn after the script
RESULTS = "results.jsonl"


@dataclass(frozen=True)
class Task:
    """One fixed scenario. ``turns[0]`` carries no information; ``expect[i]`` holds the
    lowercase substrings, any of which proves ``turns[i + 1]`` was extracted."""

    name: str
    request: str
    turns: tuple[str, ...]
    expect: tuple[tuple[str, ...], ...]
    kind: str = "fsm"
    run_inputs: tuple[tuple[str, str], ...] = ()
    return_keys: tuple[str, ...] = ()


TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task(
            "pizza",
            "Build an FSM chatbot that takes a pizza order. It asks for the pizza size, "
            "then the toppings, then the delivery address, and finally confirms the "
            "order with the collected details and says goodbye.",
            (
                "Hi",
                "A large one please",
                "I want pepperoni and mushrooms on it",
                "Deliver it to 12 Oak Street",
            ),
            (("large",), ("pepperoni",), ("oak street",)),
        ),
        Task(
            "ticket",
            "Build an FSM chatbot that opens a support ticket. It asks the customer's "
            "email, then a short description of the problem, then how urgent it is, and "
            "finally confirms that the ticket was opened.",
            (
                "Hi",
                "Sure, it is dana.kim@example.com",
                "The VPN keeps disconnecting every few minutes",
                "It is very urgent, I cannot work at all",
            ),
            (("dana.kim@example.com",), ("vpn",), ("urgent", "high", "critical")),
        ),
        Task(
            "appointment",
            "Build an FSM chatbot that books a doctor appointment. It asks the patient's "
            "name, then the preferred day of the week, then the reason for the visit, "
            "then confirms the booking with the collected details and says goodbye.",
            (
                "Hi",
                "My name is Priya Raman",
                "Next Tuesday works best for me",
                "I have a persistent cough and a mild fever",
            ),
            (("priya",), ("tuesday",), ("cough",)),
        ),
    )
}


GUARD_SECONDS = 100  # a build over this is UNVERIFIED (a shared server), retried once
# The budget of one Python-call run, 900 s by default (D-043 of plan 276ef57a): measured on a 9b, one
# strategy step of a workflow takes 110 to 130 s and a workflow of three strategy steps 329 s on a
# quiet server and 517 s or more on a shared one, so the old 420 s read as `aborted/budget_spent` on a
# workflow that was running fine. `LIVE_RUN_SECONDS` overrides it.
RUN_SECONDS = int(os.environ.get("LIVE_RUN_SECONDS", "900"))
EXEC_REPAIR_ROUNDS = 2

_COMPLAINT = (
    "Hello, my order 4417 arrived two weeks late and the box was crushed. I paid for "
    "express shipping and nobody answered my emails. I want a refund or a replacement "
    "by Friday."
)
EXEC_TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task(
            "wf_reply",
            "Build a workflow for customer complaints: first summarise the complaint, then "
            "classify how urgent it is, then draft a short reply to the customer.",
            (),
            (),
            "workflow",
            (("text", _COMPLAINT),),
        ),
        Task(
            "wf_analyse",
            "Build a workflow that analyses a problem with a reasoning strategy and then "
            "summarises the analysis in two sentences.",
            (),
            (),
            "workflow",
            (
                (
                    "text",
                    "Our team ships late every sprint although the estimates look reasonable.",
                ),
            ),
        ),
        Task(
            "wf_views",
            "Build a workflow that looks at an idea from two different views, a critical "
            "one and then a creative one, and then gives a verdict.",
            (),
            (),
            "workflow",
            (
                (
                    "text",
                    "Replace the weekly status meeting with a shared written update.",
                ),
            ),
        ),
        Task(
            "ag_planner",
            "Build an agent that plans a small launch for whatever the user describes. It "
            "writes the plan in a house style: three short numbered steps, each starting "
            "with a verb.",
            (),
            (),
            "agent",
            (("request", "launch a newsletter for a small bakery next month"),),
        ),
        Task(
            "ag_proscons",
            "Build an agent that weighs pros and cons: given a decision it argues both "
            "sides and ends with a one-line recommendation.",
            (),
            (),
            "agent",
            (("request", "Should a two-person startup adopt microservices?"),),
        ),
        Task(
            "ag_notes",
            "Build an agent that turns raw meeting notes into a short summary that lists "
            "the decisions and the action items.",
            (),
            (),
            "agent",
            (
                (
                    "request",
                    "Mon sync. Ana: the API freeze moves to the 14th. Raj will update the "
                    "docs by Wednesday. We agreed to drop the legacy export. Lee to email "
                    "the vendor about the invoice.",
                ),
            ),
        ),
    )
}

# Step 19 (iteration 2): the two synthesis goals of the step 17 check. ``request`` is the goal text,
# ``turns``/``expect`` script the conversation with the compiled FSM (turn 0 carries no information).
SYNTH_TASKS: dict[str, Task] = {
    t.name: t
    for t in (
        Task(
            "syn_contact",
            "Ask the user for their full name and their email address, then read both "
            "back and confirm them",
            (
                "Hi",
                "My name is Ada Lovelace",
                "ada.lovelace@example.com",
            ),
            (("ada",), ("ada.lovelace@example.com",)),
            "synth",
            (),
            ("full_name", "email"),
        ),
        Task(
            "syn_triage",
            "Triage a support request: ask what the problem is and how urgent it is "
            "(low, medium or high). If it is high, ask for a phone number, otherwise "
            "ask for an email address. Return the urgency and the contact.",
            (
                "Hi",
                "It is high urgency, the checkout page crashes for every customer",
                "My phone number is 555 0142",
            ),
            (("high",), ("555 0142", "5550142")),
            "synth",
            (),
            ("urgency", "contact"),
        ),
    )
}
ALL_TASKS = {**TASKS, **EXEC_TASKS, **SYNTH_TASKS}
# which task kinds each arm takes (``exec`` is the step 14 Python-call arm)
ARM_KINDS: dict[str, tuple[str, ...]] = {
    "cli": ("fsm",),
    "monitor": ("fsm",),
    "baseline": ("fsm",),
    "exec": ("workflow", "agent"),
    "exec-cli": ("workflow", "agent"),
    "exec-monitor": ("workflow", "agent"),
    "synth-cli": ("synth",),
    "synth-monitor": ("synth",),
}
STEP19_ARMS = ("exec-cli", "exec-monitor", "synth-cli", "synth-monitor")


def pack_documents() -> dict[str, dict[str, Any]]:
    """The operator pack of the ``exec`` path: three one-state ``fsm`` envelopes with one input
    (``text``), the targets a workflow of text steps can run (the step 13 live check used them)."""

    def doc(doc_id: str, description: str, instruction: str) -> dict[str, Any]:
        state = {"description": description, "purpose": description}
        silent = {**state, "response_instructions": ""}
        return {
            "schema": "fsm-llm/executable",
            "schema_version": "2.0",
            "id": doc_id,
            "name": doc_id,
            "description": description,
            "contract": {"inputs": ["text"], "outputs": ["said"]},
            "body": {
                "fsm": {
                    "name": doc_id,
                    "description": description,
                    "initial_state": "work",
                    "persona": "A concise assistant",
                    "states": {
                        "work": {
                            **silent,
                            "id": "work",
                            "field_extractions": [
                                {
                                    "field_name": "said",
                                    "field_type": "str",
                                    "extraction_instructions": instruction,
                                }
                            ],
                            "transitions": [
                                {
                                    "target_state": "done",
                                    "description": "answered",
                                    "conditions": [
                                        {
                                            "description": "answered",
                                            "requires_context_keys": ["said"],
                                        }
                                    ],
                                }
                            ],
                        },
                        "done": {**silent, "id": "done"},
                    },
                }
            },
        }

    return {
        d["id"]: d
        for d in (
            doc(
                "summarize_text",
                "Summarize a text in two sentences",
                "Summarize the text in the context key 'text' in two sentences. "
                "Reply with the summary only.",
            ),
            doc(
                "classify_urgency",
                "Classify how urgent a text is as low, medium or high",
                "Read the text in the context key 'text' and answer with exactly one word: "
                "low, medium or high urgency.",
            ),
            doc(
                "draft_reply",
                "Draft a short polite reply to a customer message",
                "Write a short polite reply draft to the customer based on the text in "
                "the context key 'text'.",
            ),
        )
    }


# ---------------------------------------------------------------------------
# Judging (pure: unit tested below, no model)
# ---------------------------------------------------------------------------


def public(data: dict[str, Any]) -> dict[str, Any]:
    """The context without internal (underscore) keys."""
    return {k: v for k, v in (data or {}).items() if not str(k).startswith("_")}


def has_value(data: dict[str, Any], options: tuple[str, ...]) -> bool:
    """Whether any option occurs, case-insensitively, in some VALUE of the context."""
    blob = json.dumps(list(public(data).values()), default=str).lower()
    return any(o in blob for o in options)


def declared_keys(artifact: dict[str, Any]) -> set[str]:
    """The union of ``required_context_keys`` over every state of the definition."""
    return {
        k
        for s in (artifact.get("states") or {}).values()
        for k in (s.get("required_context_keys") or [])
    }


def invented_keys(artifact: dict[str, Any], data: dict[str, Any]) -> list[str]:
    """Public keys in the final data that no state declares in required_context_keys."""
    return sorted(set(public(data)) - declared_keys(artifact))


def duplicate_keys(data: dict[str, Any]) -> list[str]:
    """Public keys whose non-empty value equals the value of another public key (the same
    answer stored twice: ``size`` and ``pizza_size``). Strings compare stripped and
    case-folded, other values by their JSON text."""
    seen: dict[str, list[str]] = {}
    for key, value in public(data).items():
        norm = (
            value.strip().lower()
            if isinstance(value, str)
            else json.dumps(value, sort_keys=True, default=str)
        )
        if norm and norm not in ("null", "[]", "{}"):
            seen.setdefault(norm, []).append(key)
    return sorted(k for keys in seen.values() if len(keys) > 1 for k in keys)


def judge(
    task: Task,
    artifact: dict[str, Any],
    *,
    final_data: dict[str, Any],
    ended: bool,
    turn1_data: dict[str, Any],
    initial_state: str | None = None,
    turn1_state: str | None = None,
    per_turn_data: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The checks of one finished conversation. ``per_turn_data[i]`` is the data after
    information turn ``i + 1``; without it the final data judges every information turn."""
    turn1_ok = not public(turn1_data) and (
        turn1_state is None or turn1_state == initial_state
    )
    if per_turn_data is not None:
        by_turn = [
            has_value(d, opts)
            for d, opts in zip(per_turn_data, task.expect, strict=False)
        ]
        by_turn += [False] * (len(task.expect) - len(by_turn))
    else:
        by_turn = [has_value(final_data, opts) for opts in task.expect]
    return {
        "turn1_ok": turn1_ok,
        "info_by_turn": by_turn,
        "info_ok": all(by_turn),
        "terminal": bool(ended),
        "invented_keys": invented_keys(artifact, final_data),
        "duplicate_keys": duplicate_keys(final_data),
        "behaviour_pass": turn1_ok and all(by_turn) and bool(ended),
    }


def parse_cli_data(stdout: str) -> dict[str, Any] | None:
    """The ``Data:`` dump `fsm-llm` prints when a session ends, or None."""
    marker = "Data: \n"
    at = stdout.rfind(marker)
    if at < 0:
        return None
    try:
        data = json.loads(stdout[at + len(marker) :])
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def cli_extra_turns(stdout: str, turns_sent: int) -> int | None:
    """Turns beyond the script that `fsm-llm` needed to end the conversation: 0, 1, or None
    (still running after one extra). It prints one ``You: `` prompt per read, and the extra
    confirming line is read only when the conversation had not ended by then."""
    prompts = stdout.count("You: ")
    if prompts <= turns_sent:
        return 0
    return 1 if prompts == turns_sent + 1 else None


def _passes_with_confirmation(r: dict[str, Any]) -> bool:
    """Whether a conversation row ends by the one confirming turn of the script: the whole script of
    step 19 is the information turns plus one confirmation (a build that asks the user to confirm is
    not wrong for needing it), and ``full pass`` stays the iteration 1 rule (ended inside the script)."""
    return bool(
        r.get("valid")
        and r.get("saved")
        and r.get("listed")
        and r.get("ran")
        and r.get("turn1_ok")
        and r.get("info_ok")
        and r.get("extra_turns_needed") in (0, 1)
    )


def summarize(rows: list[dict[str, Any]]) -> str:
    """A markdown table, one row per (model, path, repair) with raw counts."""
    groups: dict[tuple[str, str, Any], list[dict[str, Any]]] = {}
    for r in rows:
        if r["path"] in (
            "cli",
            "monitor",
            "baseline",
        ):  # the other arms have their own table
            groups.setdefault((r["model"], r["path"], r["repair"]), []).append(r)
    head = (
        "| model | path | repair | runs | unverified | valid | saved/listed/run | "
        "turn1 ok | info ok | terminal | 1 extra turn ends it | behaviour pass | "
        "full pass | pass with the confirmation turn | median build s | mean states | "
        "mean invented keys | builds with an undeclared key | "
        "builds with a duplicate pair |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [head]
    for (model, path, repair), g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        live = [r for r in g if r["status"] != "unverified"]
        n = len(live)

        def cnt(key: str, rows_: list[dict[str, Any]] = live) -> int:
            return sum(1 for r in rows_ if r.get(key))

        secs = [r["build_secs"] for r in live if r.get("build_secs") is not None]
        states = [r["n_states"] for r in live if r.get("n_states")]
        inv = [len(r.get("invented_keys") or []) for r in live if r.get("valid")]
        ops = (
            "n/a"
            if path == "baseline"
            else f"{cnt('saved')}/{cnt('listed')}/{cnt('ran')}"
        )
        lines.append(
            f"| {model} | {path} | {repair} | {len(g)} | {len(g) - n} | {cnt('valid')}/{n} "
            f"| {ops} | {cnt('turn1_ok')}/{n} | {cnt('info_ok')}/{n} "
            f"| {cnt('terminal')}/{n} "
            f"| {sum(1 for r in live if r.get('extra_turns_needed') == 1)}/{n} "
            f"| {cnt('behaviour_pass')}/{n} "
            f"| {sum(1 for r in live if r['status'] == 'pass')}/{n} "
            f"| {sum(1 for r in live if _passes_with_confirmation(r))}/{n} "
            f"| {statistics.median(secs) if secs else '-'} "
            f"| {round(statistics.mean(states), 1) if states else '-'} "
            f"| {round(statistics.mean(inv), 1) if inv else '-'} "
            f"| {sum(1 for r in live if r.get('valid') and r.get('invented_keys'))}/{n} "
            f"| {sum(1 for r in live if r.get('valid') and r.get('duplicate_keys'))}/{n} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Plumbing
# ---------------------------------------------------------------------------


class Unverified(Exception):
    """A timeout or a refused connection: the model was not ready, nothing is judged."""


def _tag(model: str) -> str:
    """A file-name safe tag of a model, so two models never share a library directory."""
    return model.rsplit("/", 1)[-1].replace(":", "-")


def _exe(name: str) -> str:
    local = BIN / name
    return str(local) if local.exists() else (shutil.which(name) or name)


def _env(model: str, *, run_temp: bool) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "FSM_LLM_MONITOR_API_KEY"}
    env["LLM_MODEL"] = model
    if run_temp:  # the settings of the bot, the same on every path
        env["LLM_TEMPERATURE"] = "0.3"
        env["LLM_MAX_TOKENS"] = "1000"
    return env


def _run(
    argv: list[str], env: dict[str, str], timeout: float, stdin: str | None = None
):
    try:
        return subprocess.run(
            argv, env=env, input=stdin, capture_output=True, text=True, timeout=timeout
        )
    except subprocess.TimeoutExpired as e:
        raise Unverified(f"timeout after {timeout}s: {Path(argv[0]).name}") from e


def warm(model: str) -> float:
    """One tiny call so the first timed build does not pay the model load (ollama only)."""
    if not model.startswith("ollama"):
        return 0.0
    base = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434").rstrip("/")
    body = {
        "model": model.split("/", 1)[1],
        "prompt": "hi",
        "stream": False,
        "options": {"num_predict": 4},
    }
    req = urllib.request.Request(
        base + "/api/generate",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    t0 = time.time()
    urllib.request.urlopen(req, timeout=900).read()
    return round(time.time() - t0, 1)


def _fail(rec: dict[str, Any], why: str) -> dict[str, Any]:
    rec.update(status="fail", reason=why)
    return rec


def _record(arm: str, task: Task, model: str, repair: Any, run: int) -> dict[str, Any]:
    return {
        "path": arm,
        "model": model,
        "repair": repair,
        "task": task.name,
        "run": run,
        "status": "pass",
        "valid": False,
        "saved": False,
        "listed": False,
        "ran": False,
    }


def _finish(rec: dict[str, Any], verdict: dict[str, Any], full: bool) -> dict[str, Any]:
    rec.update(verdict)
    ok = rec["behaviour_pass"] and (
        not full or (rec["saved"] and rec["listed"] and rec["ran"])
    )
    rec["status"] = "pass" if ok else "fail"
    if not ok:
        rec.setdefault("reason", "behaviour check failed")
    return rec


# ---------------------------------------------------------------------------
# Path cli
# ---------------------------------------------------------------------------


def run_cli(task: Task, model: str, repair: int, run: int, out: Path) -> dict[str, Any]:
    rec = _record("cli", task, model, repair, run)
    lib = out / "lib" / f"{_tag(model)}-cli-r{repair}-{task.name}-{run}"
    t0 = time.time()
    try:
        p = _run(
            [
                _exe("fsm-llm-meta"),
                "--model",
                model,
                "--request",
                task.request,
                "--type",
                "fsm",
                "--json",
                "--library",
                str(lib),
                "--name",
                task.name,
                "--repair-rounds",
                str(repair),
            ],
            _env(model, run_temp=False),
            BUILD_TIMEOUT,
        )
        rec["build_secs"] = round(time.time() - t0, 1)
        try:
            built = json.loads(p.stdout)
        except ValueError:
            return _fail(
                rec, f"no JSON on stdout (exit {p.returncode}): {p.stderr[-300:]}"
            )
        art = built.get("artifact") or {}
        rec.update(
            valid=bool(built.get("is_valid")),
            repair_rounds_used=built.get("repair_rounds_used"),
            warnings=built.get("validation_warnings") or [],
            errors=built.get("validation_errors") or [],
            n_states=len(art.get("states") or {}),
            artifact=art,
            saved=bool(built.get("saved_to")),
        )
        if not (rec["valid"] and rec["saved"] and p.returncode == 0):
            return _fail(rec, f"build not valid or not saved (exit {p.returncode})")
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    return _cli_conversation(rec, task, lib, model)


def _cli_conversation(
    rec: dict[str, Any], task: Task, lib: Path, model: str
) -> dict[str, Any]:
    """List the saved FSM, run it twice under `fsm-llm` (a session of just the first turn, then the
    whole script plus one confirming turn) and judge it. Shared by the ``cli`` and ``synth-cli`` arms."""
    env = _env(model, run_temp=True)
    try:
        listing = _run([_exe("fsm-llm"), "--library", str(lib), "--list"], env, 60)
        rows = json.loads(listing.stdout or "[]")
        rec["listed"] = any(r.get("name") == task.name and r.get("valid") for r in rows)
        run_argv = [
            _exe("fsm-llm"),
            "--library",
            str(lib),
            "--name",
            task.name,
            "--model",
            model,
        ]
        first = _run(run_argv, env, TURN_TIMEOUT, stdin=task.turns[0] + "\n")
        full = _run(
            run_argv,
            env,
            TURN_TIMEOUT,
            stdin="\n".join([*task.turns, CONFIRM_TURN]) + "\n",
        )
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    t1 = parse_cli_data(first.stdout)
    final = parse_cli_data(full.stdout)
    rec["ran"] = t1 is not None and final is not None
    rec["transcript"] = full.stdout[-3000:]
    if t1 is None or final is None:
        return _fail(rec, f"a session printed no Data dump: {full.stderr[-300:]}")
    extra = cli_extra_turns(full.stdout, len(task.turns))
    verdict = judge(
        task,
        rec["artifact"],
        final_data=final,
        ended=extra == 0,
        turn1_data=t1,
    )
    rec["final_data"] = public(final)
    rec["extra_turns_needed"] = extra
    return _finish(rec, verdict, full=True)


# ---------------------------------------------------------------------------
# Path monitor
# ---------------------------------------------------------------------------


class Monitor:
    """A `fsm-llm-monitor --library` subprocess and a tiny JSON client for it."""

    def __init__(self, model: str, lib: Path, log: Path, extra: tuple[str, ...] = ()):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"
        self.log = open(log, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [
                _exe("fsm-llm-monitor"),
                "--library",
                str(lib),
                "--port",
                str(port),
                "--no-browser",
                *extra,
            ],
            env=_env(model, run_temp=True),
            stdout=self.log,
            stderr=self.log,
        )

    def call(self, method: str, path: str, body: Any = None, timeout: float = 700):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            self.base + path, data, {"Content-Type": "application/json"}, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            if e.code == 504:
                raise Unverified(f"504 on {method} {path}") from e
            return e.code, json.loads(e.read() or b"null")
        except (TimeoutError, urllib.error.URLError) as e:
            raise Unverified(f"{type(e).__name__} on {method} {path}") from e

    def wait_ready(self) -> None:
        for _ in range(90):
            try:
                if self.call("GET", "/health", timeout=2)[0] == 200:
                    return
            except Unverified:
                time.sleep(1)
        raise RuntimeError("the monitor did not come up")

    def close(self) -> None:
        self.proc.terminate()
        try:
            self.proc.wait(15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def run_monitor(task: Task, model: str, run: int, out: Path) -> dict[str, Any]:
    rec = _record("monitor", task, model, DEFAULT_REPAIR_ROUNDS, run)
    lib = out / "lib" / f"{_tag(model)}-monitor-{task.name}-{run}"
    mon = Monitor(model, lib, out / f"{_tag(model)}-monitor-{task.name}-{run}.log")
    try:
        mon.wait_ready()
        return _monitor_session(mon, task, model, rec)
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    finally:
        mon.close()


def _monitor_session(
    mon: Monitor, task: Task, model: str, rec: dict[str, Any]
) -> dict[str, Any]:
    st, b = mon.call(
        "POST",
        "/api/builder/start",
        {"artifact_type": "fsm", "model": model, "temperature": 0.7},
    )
    if st != 200:
        return _fail(rec, f"builder start {st}: {str(b)[:200]}")
    sid = b["session_id"]
    mon.call("POST", "/api/builder/send", {"session_id": sid, "message": task.request})
    t0 = time.time()
    st, b = mon.call(
        "POST", "/api/builder/send", {"session_id": sid, "message": "build it"}
    )
    rec["build_secs"] = round(time.time() - t0, 1)
    st, res = mon.call("GET", f"/api/builder/result/{sid}")
    if st != 200 or not res.get("is_complete"):
        return _fail(rec, f"no completed build: {st} {str(res)[:200]}")
    art = res.get("artifact") or {}
    rec.update(
        valid=bool(res.get("is_valid")),
        repair_rounds_used=res.get("repair_rounds_used"),
        warnings=res.get("validation_warnings") or [],
        errors=res.get("validation_errors") or [],
        n_states=len(art.get("states") or {}),
        artifact=art,
    )
    if not rec["valid"]:
        return _fail(rec, "build not valid")
    st, saved = mon.call("POST", "/api/library", {"name": task.name, "fsm_json": art})
    rec["saved"] = st == 200
    st, lst = mon.call("GET", "/api/library")
    rec["listed"] = st == 200 and any(
        r.get("name") == task.name and r.get("valid") for r in lst.get("fsms", [])
    )
    st, ver = mon.call("POST", "/api/fsm/validate", {"fsm_json": art})
    rec["validate_ok"] = st == 200 and bool(ver.get("is_valid"))
    if not (rec["saved"] and rec["listed"]):
        return _fail(rec, f"save {saved} or listing failed")
    st, info = mon.call(
        "POST",
        "/api/fsm/launch",
        {"library_name": task.name, "model": model, "temperature": 0.3},
    )
    if st != 200:
        return _fail(rec, f"launch {st}: {str(info)[:200]}")
    iid = info["instance_id"]
    st, conv = mon.call("POST", f"/api/fsm/{iid}/start", {})
    if st != 200:
        return _fail(rec, f"start {st}: {str(conv)[:200]}")
    cid = conv["conversation_id"]

    def snapshot() -> dict[str, Any]:
        _, snaps = mon.call("GET", f"/api/fsm/{iid}/conversations")
        return next((s for s in snaps if s["conversation_id"] == cid), {})

    initial = snapshot().get("current_state")
    replies = [conv.get("response", "")]
    datas: list[dict[str, Any]] = []
    states: list[str | None] = []
    ended = False
    for msg in task.turns:
        st, r = mon.call(
            "POST", f"/api/fsm/{iid}/converse", {"message": msg, "conversation_id": cid}
        )
        if st != 200:
            return _fail(rec, f"converse {st}: {str(r)[:200]}")
        replies.append(r.get("response", ""))
        snap = snapshot()
        datas.append(public(snap.get("context_data") or {}))
        states.append(r.get("current_state"))
        ended = bool(r.get("is_terminal"))
        if ended:
            break
    rec["extra_turns_needed"] = 0 if ended else None
    if not ended:  # one more natural turn, recorded, never part of the judged script
        st, r = mon.call(
            "POST",
            f"/api/fsm/{iid}/converse",
            {"message": CONFIRM_TURN, "conversation_id": cid},
        )
        replies.append(r.get("response", "") if st == 200 else f"[{st}]")
        rec["extra_turns_needed"] = 1 if st == 200 and r.get("is_terminal") else None
    rec["ran"] = True
    rec["replies"] = replies
    rec["states"] = [initial, *states]
    rec["final_data"] = datas[-1] if datas else {}
    verdict = judge(
        task,
        art,
        final_data=rec["final_data"],
        ended=ended,
        turn1_data=datas[0] if datas else {},
        initial_state=initial,
        turn1_state=states[0] if states else None,
        per_turn_data=datas[1:],
    )
    return _finish(rec, verdict, full=True)


# ---------------------------------------------------------------------------
# Path baseline (an older tree, built and run by the CURRENT engine for the bot)
# ---------------------------------------------------------------------------

_BASELINE_WORKER = """
import json, sys
src, model, task, out = sys.argv[1:5]
sys.path.insert(0, src)
import fsm_llm
assert fsm_llm.__file__.startswith(src), fsm_llm.__file__
from fsm_llm.agents.definitions import MetaBuilderConfig
from fsm_llm.agents.meta_builder import MetaBuilderAgent
cfg = MetaBuilderConfig(model=model, temperature=0.7, max_tokens=4096, timeout_seconds=900)
r = MetaBuilderAgent(cfg).run(task)
json.dump({"is_valid": r.is_valid, "artifact": r.artifact, "type": str(r.artifact_type),
           "errors": r.validation_errors}, open(out, "w"))
"""


def run_baseline(
    task: Task, model: str, run: int, out: Path, src: Path
) -> dict[str, Any]:
    from fsm_llm import API

    rec = _record("baseline", task, model, "n/a", run)
    dump = out / f"{_tag(model)}-baseline-{task.name}-{run}.json"
    t0 = time.time()
    try:
        p = _run(
            [
                sys.executable,
                "-I",
                "-c",
                _BASELINE_WORKER,
                str(src),
                model,
                task.request,
                str(dump),
            ],
            _env(model, run_temp=False),
            BUILD_TIMEOUT,
        )
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    rec["build_secs"] = round(time.time() - t0, 1)
    if p.returncode != 0 or not dump.exists():
        return _fail(rec, f"baseline build crashed: {p.stderr[-300:]}")
    built = json.loads(dump.read_text(encoding="utf-8"))
    art = built.get("artifact") or {}
    rec.update(
        valid=bool(built.get("is_valid")),
        n_states=len(art.get("states") or {}),
        artifact=art,
        errors=built.get("errors") or [],
    )
    if not rec["valid"]:
        return _fail(rec, "baseline build not valid")
    api = API.from_definition(
        art, model=model, temperature=0.3, max_tokens=1000, timeout=TURN_TIMEOUT
    )
    try:
        cid, _ = api.start_conversation()
        initial = api.get_current_state(cid)
        datas, states, replies, ended = [], [], [], False
        for msg in task.turns:
            replies.append(api.converse(msg, cid))
            datas.append(public(api.get_data(cid)))
            states.append(api.get_current_state(cid))
            ended = api.has_conversation_ended(cid)
            if ended:
                break
        rec["extra_turns_needed"] = 0 if ended else None
        if not ended:
            replies.append(api.converse(CONFIRM_TURN, cid))
            rec["extra_turns_needed"] = 1 if api.has_conversation_ended(cid) else None
    except Exception as e:  # a timeout of the model is UNVERIFIED
        if "timeout" in f"{type(e).__name__} {e}".lower():
            rec.update(
                status="unverified", reason=f"{type(e).__name__}: {str(e)[:120]}"
            )
            return rec
        return _fail(rec, f"{type(e).__name__}: {str(e)[:200]}")
    finally:
        api.close()
    rec.update(ran=True, replies=replies, states=[initial, *states])
    rec["final_data"] = datas[-1] if datas else {}
    verdict = judge(
        task,
        art,
        final_data=rec["final_data"],
        ended=ended,
        turn1_data=datas[0] if datas else {},
        initial_state=initial,
        turn1_state=states[0] if states else None,
        per_turn_data=datas[1:],
    )
    return _finish(rec, verdict, full=False)


# ---------------------------------------------------------------------------
# Path exec (workflow and agent documents: build, save, load, run through the Python call)
# ---------------------------------------------------------------------------


def digest_of(doc: dict[str, Any]) -> str:
    """A short digest of a document, so repeats of one build are counted once."""
    import hashlib

    text = json.dumps(doc, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def summarize_exec(rows: list[dict[str, Any]]) -> str:
    """A markdown table of the ``exec`` rows: one per (model, kind), raw counts. ``pass`` is the
    whole script (valid, saved, loaded and run through the call); ``run ok`` is the run's own
    status (``failed/no_result`` is a run, not a pass of the answer)."""
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        if r["path"] == "exec":
            groups.setdefault((r["model"], r.get("kind", "?")), []).append(r)
    lines = [
        "| model | kind | builds | unverified | valid | repaired | saved | ran | "
        "run ok | whole-script pass | distinct documents | distinct valid | median build s |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    ]
    for (model, kind), g in sorted(groups.items()):
        live = [r for r in g if r["status"] != "unverified"]
        n = len(live)

        def cnt(key: str, rows_: list[dict[str, Any]] = live) -> int:
            return sum(1 for r in rows_ if r.get(key))

        secs = [r["build_secs"] for r in live if r.get("build_secs") is not None]
        lines.append(
            f"| {model} | {kind} | {len(g)} | {len(g) - n} | {cnt('valid')}/{n} "
            f"| {sum(1 for r in live if (r.get('repair_rounds_used') or 0) > 0)}/{n} "
            f"| {cnt('saved')}/{n} | {cnt('ran')}/{n} "
            f"| {sum(1 for r in live if r.get('run_status') == 'ok')}/{n} "
            f"| {sum(1 for r in live if r['status'] == 'pass')}/{n} "
            f"| {len({r['digest'] for r in live if r.get('digest')})} "
            f"| {len({r['digest'] for r in live if r.get('digest') and r.get('valid')})} "
            f"| {statistics.median(secs) if secs else '-'} |"
        )
    return "\n".join(lines)


def _build_exec(
    task: Task, model: str, repair: int, registry: Any
) -> tuple[Any, float]:
    """One build through ``MetaBuilderAgent`` and its seconds; ``BuilderError`` propagates."""
    from fsm_llm.agents.definitions import MetaBuilderConfig
    from fsm_llm.agents.meta_builder import MetaBuilderAgent

    config = MetaBuilderConfig(
        model=model, max_repair_rounds=repair, timeout_seconds=900
    )
    t0 = time.time()
    result = MetaBuilderAgent(config, registry=registry).run(
        task.request, artifact_type=task.kind
    )
    return result, round(time.time() - t0, 1)


def run_exec(
    task: Task,
    model: str,
    repair: int,
    run: int,
    out: Path,
    seen: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build, save, load back and run one workflow or agent task (see the module docstring).

    ``seen`` maps a document digest to the run fields of its first run: a repeat of the same
    document is not run again (the result is copied and ``run_reused`` is set).
    """
    from fsm_llm.agents.exceptions import MetaBuilderError
    from fsm_llm.agents.meta_builders.executables import (
        agent_bases,
        bases_lookup,
        default_registry,
        workflow_targets,
    )
    from fsm_llm.core.executable_library import save_executable
    from fsm_llm.core.fsm_library import LibraryError
    from fsm_llm.engine.context import RunContext
    from fsm_llm.engine.executables.directory import load_directory_registry
    from fsm_llm.llm.providers.litellm import LiteLLMInterface

    rec = _record("exec", task, model, repair, run)
    rec["kind"] = task.kind
    lib = out / "lib" / f"{_tag(model)}-exec-r{repair}-{task.name}-{run}"
    (lib / "executables").mkdir(parents=True, exist_ok=True)
    for doc_id, doc in pack_documents().items():
        (lib / "executables" / f"{doc_id}.json").write_text(
            json.dumps(doc, indent=1), encoding="utf-8"
        )
    builtins = default_registry().list()
    registry = load_directory_registry(lib / "executables", builtins, prog="live")
    slow: list[float] = []
    try:
        for _attempt in (1, 2):
            try:
                result, secs = _build_exec(task, model, repair, registry)
            except MetaBuilderError as e:
                if "timeout" in str(e).lower():
                    raise Unverified(f"build timed out: {str(e)[:120]}") from e
                return _fail(rec, f"{type(e).__name__}: {str(e)[:300]}")
            if secs <= GUARD_SECONDS:
                break
            slow.append(secs)
        else:
            raise Unverified(
                f"two builds over {GUARD_SECONDS}s: {slow} (contended server?)"
            )
        rec["slow_builds_before"] = slow
        rec["build_secs"] = secs
        doc = result.artifact
        rec.update(
            valid=bool(result.is_valid),
            repair_rounds_used=result.repair_rounds_used,
            warnings=result.validation_warnings,
            errors=result.validation_errors,
            artifact=doc,
            digest=digest_of(doc),
        )
        if not rec["valid"]:
            return _fail(rec, "build not valid: " + "; ".join(rec["errors"])[:300])
        ids = [
            t.id
            for t in (
                workflow_targets(registry)
                if task.kind == "workflow"
                else agent_bases(registry)
            )
        ]
        try:
            saved = save_executable(
                lib,
                task.name,
                doc,
                allow={"executables": ids, "callables": [], "tools": []},
                bases=bases_lookup(registry),
                reserved=[e.id for e in builtins],
                overwrite=True,
            )
        except LibraryError as e:
            return _fail(rec, f"save refused: {str(e)[:300]}")
        rec["saved"] = True
        rec["saved_to"] = str(saved.path)
        loaded = load_directory_registry(lib / "executables", builtins, prog="live")
        try:
            executable = loaded.get(task.name)
        except Exception as e:  # the file saved did not load back
            return _fail(rec, f"saved file did not load: {type(e).__name__}: {e}")
        rec["listed"] = True
        if rec["digest"] in seen:
            rec.update(seen[rec["digest"]], run_reused=True)
        else:
            llm = LiteLLMInterface(
                model=model, temperature=0.3, max_tokens=1000, timeout=TURN_TIMEOUT
            )
            context = RunContext(
                llm_interface=llm, registry=loaded, max_seconds=RUN_SECONDS
            )
            t0 = time.time()
            res = executable.run(dict(task.run_inputs), context=context)
            fields = {
                "ran": True,
                "run_status": str(getattr(res.status, "value", res.status)),
                "run_reason": str(getattr(res.reason, "value", res.reason or "")),
                "run_secs": round(time.time() - t0, 1),
                # a workflow reports its answer in the declared output, an agent in `answer`
                "answer": (
                    res.answer or "\n---\n".join(str(v) for v in res.outputs.values())
                )[:1500],
                "run_outputs": {k: str(v)[:300] for k, v in res.outputs.items()},
                "run_detail": {k: str(v)[:160] for k, v in res.detail.items()},
                "llm_calls": llm.usage().calls,
                "llm_tokens": llm.usage().total_tokens,
            }
            seen[rec["digest"]] = fields
            rec.update(fields, run_reused=False)
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    except (
        Exception
    ) as e:  # the call itself raised: a failed row, never a crash of the matrix
        return _fail(rec, f"run raised {type(e).__name__}: {str(e)[:300]}")
    rec["status"] = "pass" if rec["valid"] and rec["saved"] and rec["ran"] else "fail"
    return rec


# ---------------------------------------------------------------------------
# Step 19 (iteration 2): the workflow and agent arms through the CLI (`fsm-llm-meta --library`,
# `fsm-llm-run`) and the monitor (builder routes, library routes, launch routes), and the synthesis
# arms (`python -m fsm_llm.synthesis` then `fsm-llm`, and a monitor host FSM with a synthesize state)
# ---------------------------------------------------------------------------

POLL_SECONDS = 3.0


def _build_guard(rec: dict[str, Any]) -> None:
    """A build over ``GUARD_SECONDS`` is UNVERIFIED (another job may share the server): the cell
    is re-run by the matrix, never reported."""
    secs = rec.get("build_secs")
    if secs is not None and secs > GUARD_SECONDS and rec["status"] != "unverified":
        rec.update(
            guard_status=rec["status"],
            status="unverified",
            reason=f"build took {secs}s, over the {GUARD_SECONDS}s guard (shared server?)",
        )


def _pack_into(lib: Path) -> Path:
    """Write the operator pack of ``pack_documents`` into ``lib/executables``; returns that folder."""
    folder = lib / "executables"
    folder.mkdir(parents=True, exist_ok=True)
    for doc_id, doc in pack_documents().items():
        (folder / f"{doc_id}.json").write_text(
            json.dumps(doc, indent=1), encoding="utf-8"
        )
    return folder


def _declared_outputs(doc: dict[str, Any]) -> list[str]:
    return [str(k) for k in ((doc.get("contract") or {}).get("outputs") or [])]


def _exec_verdict(rec: dict[str, Any], task: Task) -> dict[str, Any]:
    """The whole-script verdict of a workflow or agent cell: valid, saved, listed, validated, ran, a
    run that ended ``ok`` and the declared outputs (workflow) or an answer (agent) present. The
    agent's own ``success`` stays a column, never a gate (a 9b agent flips it)."""
    produced = (
        bool(rec.get("answer"))
        if task.kind == "agent"
        else bool(rec.get("outputs_present"))
    )
    ok = all(rec.get(k) for k in ("valid", "saved", "listed", "validated", "ran"))
    ok = ok and rec.get("run_status") == "ok" and produced
    rec["status"] = "pass" if ok else "fail"
    if not ok:
        rec.setdefault(
            "reason",
            f"script incomplete: run_status={rec.get('run_status')} produced={produced}",
        )
    return rec


def run_exec_cli(
    task: Task,
    model: str,
    repair: int,
    run: int,
    out: Path,
    seen: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """`fsm-llm-meta --library`, `fsm-llm-validate`, `fsm-llm-run --list`, `fsm-llm-run` (one run per
    distinct document: a repeat copies the first run's fields and sets ``run_reused``)."""
    rec = _record("exec-cli", task, model, repair, run)
    rec["kind"] = task.kind
    lib = out / "lib" / f"{_tag(model)}-execcli-r{repair}-{task.name}-{run}"
    folder = _pack_into(lib)
    t0 = time.time()
    try:
        p = _run(
            [
                _exe("fsm-llm-meta"),
                "--model",
                model,
                "--request",
                task.request,
                "--type",
                task.kind,
                "--json",
                "--library",
                str(lib),
                "--name",
                task.name,
                "--executables",
                str(folder),
                "--repair-rounds",
                str(repair),
            ],
            _env(model, run_temp=False),
            BUILD_TIMEOUT,
        )
        rec["build_secs"] = round(time.time() - t0, 1)
        try:
            built = json.loads(p.stdout)
        except ValueError:
            return _fail(
                rec, f"no JSON on stdout (exit {p.returncode}): {p.stderr[-300:]}"
            )
        doc = built.get("artifact") or {}
        rec.update(
            valid=bool(built.get("is_valid")),
            repair_rounds_used=built.get("repair_rounds_used"),
            warnings=built.get("validation_warnings") or [],
            errors=built.get("validation_errors") or [],
            artifact=doc,
            digest=digest_of(doc),
            saved=bool(built.get("saved_to")),
        )
        if not (rec["valid"] and rec["saved"] and p.returncode == 0):
            return _fail(rec, f"build not valid or not saved (exit {p.returncode})")
        env = _env(model, run_temp=True)
        saved_file = folder / f"{task.name}.json"
        val = _run([_exe("fsm-llm-validate"), "--fsm", str(saved_file)], env, 120)
        rec["validated"] = val.returncode == 0
        listing = _run([_exe("fsm-llm-run"), "--library", str(lib), "--list"], env, 120)
        rows = json.loads(listing.stdout or "[]")
        rec["listed"] = any(r.get("name") == task.name and r.get("valid") for r in rows)
        if rec["digest"] in seen:
            rec.update(seen[rec["digest"]], run_reused=True)
            return _exec_verdict(rec, task)
        argv = [
            _exe("fsm-llm-run"),
            task.name,
            "--library",
            str(lib),
            "--model",
            model,
            "--max-seconds",
            str(RUN_SECONDS),
            "--json",
        ]
        for key, value in task.run_inputs:
            argv += ["--input", f"{key}={value}"]
        t1 = time.time()
        r = _run(argv, env, RUN_SECONDS + 300)
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    try:
        rep = json.loads(r.stdout)
    except ValueError:
        return _fail(
            rec, f"fsm-llm-run printed no JSON (exit {r.returncode}): {r.stderr[-300:]}"
        )
    outputs = rep.get("outputs") or {}
    fields = {
        "ran": True,
        "run_status": str(rep.get("status")),
        "run_reason": str(rep.get("reason") or ""),
        "run_exit": r.returncode,
        "run_secs": round(time.time() - t1, 1),
        "answer": str(rep.get("answer") or "\n---\n".join(map(str, outputs.values())))[
            :1500
        ],
        "run_outputs": {k: str(v)[:300] for k, v in outputs.items()},
        "outputs_present": bool(outputs)
        and all(
            outputs.get(k) not in (None, "") for k in _declared_outputs(rec["artifact"])
        ),
        "run_success": rep.get("status") == "ok",
    }
    seen[rec["digest"]] = fields
    rec.update(fields, run_reused=False)
    return _exec_verdict(rec, task)


def _poll(
    mon: Monitor, path: str, done: tuple[str, ...], limit: float
) -> dict[str, Any]:
    """GET ``path`` every ``POLL_SECONDS`` until its ``status`` is one of ``done`` (else the last
    answer, ``status`` set to ``timeout`` after ``limit`` seconds)."""
    end = time.time() + limit
    last: dict[str, Any] = {}
    while time.time() < end:
        st, last = mon.call("GET", path, timeout=60)
        if st == 200 and last.get("status") in done:
            return last
        if st not in (200, 202):
            return {"status": f"http-{st}", "detail": last}
        time.sleep(POLL_SECONDS)
    return {**last, "status": "timeout"}


def run_exec_monitor(
    task: Task, model: str, run: int, out: Path, seen: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    rec = _record("exec-monitor", task, model, DEFAULT_REPAIR_ROUNDS, run)
    rec["kind"] = task.kind
    lib = out / "lib" / f"{_tag(model)}-execmon-{task.name}-{run}"
    folder = _pack_into(lib)
    mon = Monitor(
        model,
        lib,
        out / f"{_tag(model)}-execmon-{task.name}-{run}.log",
        ("--executables", str(folder)),
    )
    try:
        mon.wait_ready()
        return _exec_monitor_session(mon, task, model, rec, seen)
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    finally:
        mon.close()


def _exec_monitor_session(
    mon: Monitor,
    task: Task,
    model: str,
    rec: dict[str, Any],
    seen: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    st, b = mon.call(
        "POST",
        "/api/builder/start",
        {"artifact_type": task.kind, "model": model, "temperature": 0.7},
    )
    if st != 200:
        return _fail(rec, f"builder start {st}: {str(b)[:200]}")
    sid = b["session_id"]
    mon.call("POST", "/api/builder/send", {"session_id": sid, "message": task.request})
    t0 = time.time()
    mon.call("POST", "/api/builder/send", {"session_id": sid, "message": "build it"})
    rec["build_secs"] = round(time.time() - t0, 1)
    st, res = mon.call("GET", f"/api/builder/result/{sid}")
    if st != 200 or not res.get("is_complete"):
        return _fail(rec, f"no completed build: {st} {str(res)[:200]}")
    doc = res.get("artifact") or {}
    rec.update(
        valid=bool(res.get("is_valid")),
        repair_rounds_used=res.get("repair_rounds_used"),
        warnings=res.get("validation_warnings") or [],
        errors=res.get("validation_errors") or [],
        artifact=doc,
        digest=digest_of(doc),
        runnable=res.get("runnable"),
    )
    if not rec["valid"]:
        return _fail(rec, "build not valid: " + "; ".join(rec["errors"])[:300])
    st, saved = mon.call(
        "POST", "/api/library", {"name": task.name, "kind": task.kind, "document": doc}
    )
    rec["saved"] = st == 200
    rec["save_warnings"] = (
        (saved or {}).get("warnings") if st == 200 else str(saved)[:200]
    )
    st, lst = mon.call("GET", "/api/library")
    rec["listed"] = st == 200 and any(
        r.get("name") == task.name
        and r.get("valid")
        and r.get("kind") == ("workflow" if task.kind == "workflow" else "pattern")
        for r in lst.get("executables", [])
    )
    st, ver = mon.call(
        "POST", "/api/fsm/validate", {"kind": task.kind, "library_name": task.name}
    )
    rec["validated"] = st == 200 and bool(ver.get("is_valid"))
    if not (rec["saved"] and rec["listed"]):
        return _fail(rec, f"save {saved} or listing failed")
    if rec["digest"] in seen:
        rec.update(seen[rec["digest"]], run_reused=True)
        return _exec_verdict(rec, task)
    inputs = dict(task.run_inputs)
    t1 = time.time()
    if task.kind == "workflow":
        st, info = mon.call(
            "POST",
            "/api/workflow/launch",
            {"library_name": task.name, "model": model, "initial_context": inputs},
        )
        if st != 200:
            return _fail(rec, f"workflow launch {st}: {str(info)[:200]}")
        iid, wid = info["instance_id"], info["workflow_instance_id"]
        final = _poll(
            mon,
            f"/api/workflow/{iid}/status?workflow_instance_id={wid}",
            ("completed", "failed", "cancelled"),
            RUN_SECONDS + 300,
        )
        ctx = final.get("context") or {}
        statuses = {k: v for k, v in ctx.items() if k.endswith("_status")}
        outs = {k: ctx.get(k) for k in _declared_outputs(doc)}
        fields = {
            "ran": True,
            "run_status": "ok"
            if final.get("status") == "completed"
            and statuses
            and all(v == "ok" for v in statuses.values())
            else str(final.get("status")),
            "run_reason": str(statuses),
            "run_secs": round(time.time() - t1, 1),
            "answer": "\n---\n".join(str(v) for v in outs.values() if v)[:1500],
            "run_outputs": {k: str(v)[:300] for k, v in outs.items()},
            "outputs_present": bool(outs)
            and all(v not in (None, "") for v in outs.values()),
            "run_success": final.get("status") == "completed",
        }
    else:
        st, info = mon.call(
            "POST",
            "/api/agent/launch",
            {"agent_type": task.name, "task": inputs["request"], "model": model},
        )
        if st != 200:
            return _fail(rec, f"agent launch {st}: {str(info)[:200]}")
        iid = info["instance_id"]
        final = _poll(
            mon,
            f"/api/agent/{iid}/status",
            ("completed", "failed", "cancelled"),
            RUN_SECONDS + 300,
        )
        _, result = mon.call("GET", f"/api/agent/{iid}/result")
        answer = str((result or {}).get("answer") or "")
        fields = {
            "ran": True,
            "run_status": "ok"
            if final.get("status") == "completed" and answer
            else str(final.get("status")),
            "run_reason": str((result or {}).get("error") or ""),
            "run_secs": round(time.time() - t1, 1),
            "answer": answer[:1500],
            "run_outputs": {},
            "outputs_present": bool(answer),
            "run_success": bool((result or {}).get("success")),
        }
    seen[rec["digest"]] = fields
    rec.update(fields, run_reused=False)
    return _exec_verdict(rec, task)


def run_synth_cli(task: Task, model: str, run: int, out: Path) -> dict[str, Any]:
    """`python -m fsm_llm.synthesis` (goal, gates, saved plain FSM), `fsm-llm-validate`, then the
    scripted conversation of ``_cli_conversation`` under `fsm-llm --library --name`."""
    from fsm_llm.core.fsm_library import fsm_path, load_fsm

    rec = _record("synth-cli", task, model, "n/a", run)
    rec["kind"] = "synth"
    lib = out / "lib" / f"{_tag(model)}-synthcli-{task.name}-{run}"
    argv = [
        sys.executable,
        "-m",
        "fsm_llm.synthesis",
        "--goal",
        task.request,
        "--model",
        model,
        "--library",
        str(lib / "synthesis"),
        "--save-fsm",
        task.name,
        "--fsm-library",
        str(lib),
    ]
    for key in task.return_keys:
        argv += ["--return-key", key]
    t0 = time.time()
    try:
        p = _run(argv, _env(model, run_temp=False), BUILD_TIMEOUT)
        rec["build_secs"] = round(time.time() - t0, 1)
        try:
            report = json.loads(p.stdout)
        except ValueError:
            return _fail(
                rec, f"no JSON on stdout (exit {p.returncode}): {p.stderr[-300:]}"
            )
        rec.update(
            valid=report.get("status") == "ok",
            rounds=report.get("rounds"),
            gates_passed=report.get("gates_passed"),
            synth_usage=(report.get("usage") or {}).get("calls"),
            errors=[str(report.get("error"))] if report.get("error") else [],
        )
        if not rec["valid"] or p.returncode != 0:
            return _fail(
                rec,
                f"compile did not pass the gates (exit {p.returncode}): {p.stderr[-300:]}",
            )
        target = fsm_path(lib, task.name)
        rec["saved"] = target.is_file()
        if not rec["saved"]:
            return _fail(rec, "the plain FSM was not saved")
        rec["artifact"] = load_fsm(lib, task.name)
        rec["digest"] = digest_of(rec["artifact"])
        val = _run(
            [_exe("fsm-llm-validate"), "--fsm", str(target)],
            _env(model, run_temp=True),
            120,
        )
        rec["validated"] = val.returncode == 0
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    return _cli_conversation(rec, task, lib, model)


def synth_host(task: Task) -> dict[str, Any]:
    """The host FSM of the monitor arm: greet, one silent ``synthesize`` state with the task's goal,
    wrap up on ``ok`` and apologise on ``failed`` or ``aborted`` (the step 16.3 host)."""

    def state(
        sid: str, text: str, edges: list[dict[str, Any]], **extra: Any
    ) -> dict[str, Any]:
        out: dict[str, Any] = {"id": sid, "description": sid, "purpose": sid}
        if text:
            out["response_instructions"] = text
        if edges:
            out["transitions"] = edges
        return {**out, **extra}

    def edge(target: str, priority: int, logic: dict[str, Any]) -> dict[str, Any]:
        return {
            "target_state": target,
            "description": target,
            "priority": priority,
            "conditions": [
                {
                    "description": target,
                    "requires_context_keys": ["synthesis_result"],
                    "logic": logic,
                }
            ],
        }

    status = {"var": "synthesis_result.status"}
    return {
        "name": f"Host {task.name}",
        "description": "Welcomes, runs a procedure compiled from a goal, wraps up.",
        "persona": "A calm, brief assistant",
        "initial_state": "welcome",
        "states": {
            "welcome": state(
                "welcome",
                "Greet the user in one short sentence.",
                [{"target_state": "work", "description": "go"}],
            ),
            "work": state(
                "work",
                "",
                [
                    edge("wrapup", 1, {"==": [status, "ok"]}),
                    edge("sorry", 2, {"in": [status, ["failed", "aborted"]]}),
                ],
                synthesize={
                    "goal": task.request,
                    "inputs": [],
                    "return_keys": list(task.return_keys),
                    "on_failure": "sorry",
                },
            ),
            "wrapup": state(
                "wrapup",
                "Tell the user the details are saved and say goodbye. Do not ask a question.",
                [],
            ),
            "sorry": state(
                "sorry", "Apologise briefly: the details could not be collected.", []
            ),
        },
    }


def run_synth_monitor(task: Task, model: str, run: int, out: Path) -> dict[str, Any]:
    rec = _record("synth-monitor", task, model, "n/a", run)
    rec["kind"] = "synth"
    lib = out / "lib" / f"{_tag(model)}-synthmon-{task.name}-{run}"
    mon = Monitor(model, lib, out / f"{_tag(model)}-synthmon-{task.name}-{run}.log")
    try:
        mon.wait_ready()
        return _synth_monitor_session(mon, task, model, rec)
    except Unverified as e:
        rec.update(status="unverified", reason=str(e))
        return rec
    finally:
        mon.close()


def _synth_monitor_session(
    mon: Monitor, task: Task, model: str, rec: dict[str, Any]
) -> dict[str, Any]:
    host = synth_host(task)
    st, info = mon.call("POST", "/api/fsm/launch", {"fsm_json": host, "model": model})
    if st != 200:
        return _fail(rec, f"launch {st}: {str(info)[:200]}")
    rec.update(
        valid=True, saved=True, listed=True, artifact=host, digest=digest_of(host)
    )
    iid = info["instance_id"]
    st, conv = mon.call("POST", f"/api/fsm/{iid}/start", {"initial_context": {}})
    if st != 200:
        return _fail(rec, f"start {st}: {str(conv)[:200]}")
    cid = conv["conversation_id"]
    replies = [conv.get("response", "")]
    states: list[str | None] = []
    ended = False
    secs: list[float] = []
    messages = [
        *task.turns,
        CONFIRM_TURN,
        CONFIRM_TURN,
    ]  # two extra natural turns at most
    turn1_data: dict[str, Any] = {}
    for i, msg in enumerate(messages):
        t0 = time.time()
        st, r = mon.call(
            "POST", f"/api/fsm/{iid}/converse", {"message": msg, "conversation_id": cid}
        )
        secs.append(round(time.time() - t0, 1))
        if st != 200:
            return _fail(rec, f"converse {st}: {str(r)[:200]}")
        replies.append(r.get("response", ""))
        states.append(r.get("current_state"))
        if i == 0:  # the compile happens in this turn
            rec["build_secs"] = secs[0]
            _, snaps = mon.call("GET", f"/api/fsm/{iid}/conversations")
            turn1_data = public(
                next((s for s in snaps if s["conversation_id"] == cid), {}).get(
                    "context_data"
                )
                or {}
            )
        if bool(r.get("is_terminal")):
            ended = True
            break
    _, snaps = mon.call("GET", f"/api/fsm/{iid}/conversations")
    snap = next((s for s in snaps if s["conversation_id"] == cid), {})
    data = public(snap.get("context_data") or {})
    record = data.get("synthesis_result") or {}
    rec.update(
        ran=True,
        replies=replies,
        states=states,
        turn_secs=secs,
        synthesis_status=record.get("status"),
        synthesis_reason=record.get("reason"),
        final_data={k: v for k, v in data.items() if k != "synthesis_result"},
    )
    turn1 = {k: v for k, v in turn1_data.items() if k != "synthesis_result"}
    verdict = judge(
        task, {}, final_data=rec["final_data"], ended=ended, turn1_data=turn1
    )
    ok = verdict["behaviour_pass"] and record.get("status") == "ok"
    rec.update(verdict)
    rec["status"] = "pass" if ok else "fail"
    if not ok:
        rec["reason"] = (
            f"synthesis {record.get('status')}/{record.get('reason')}, "
            f"info={verdict['info_by_turn']}, terminal={ended}"
        )
    return rec


def _arm_pass(path: str, r: dict[str, Any]) -> bool:
    """The whole-script verdict of a step 19 row. A scripted conversation of the ``synth-cli`` arm may
    end by the one confirming turn of the script (``_passes_with_confirmation``); every other arm
    keeps the verdict the runner wrote."""
    if path == "synth-cli" and r["status"] == "fail":
        return _passes_with_confirmation(r)
    return r["status"] == "pass"


def summarize_arms(rows: list[dict[str, Any]]) -> str:
    """A markdown table of the step 19 arms: one row per (model, path, kind), raw counts, distinct
    documents next to the repeats of a document (the server is near-deterministic)."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in rows:
        if r["path"] in STEP19_ARMS:
            groups.setdefault((r["model"], r["path"], r.get("kind", "?")), []).append(r)
    lines = [
        "| model | path | kind | cells | unverified | valid | saved | listed | validated | "
        "ran | run ok | whole-script pass | distinct docs | distinct valid docs | "
        "repeats of a valid doc | median build s |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    ]
    for (model, path, kind), g in sorted(groups.items()):
        live = [r for r in g if r["status"] != "unverified"]
        n = len(live)

        def cnt(key: str, rows_: list[dict[str, Any]] = live) -> int:
            return sum(1 for r in rows_ if r.get(key))

        valid_digests = [
            r["digest"] for r in live if r.get("valid") and r.get("digest")
        ]
        secs = [r["build_secs"] for r in live if r.get("build_secs") is not None]
        lines.append(
            f"| {model} | {path} | {kind} | {len(g)} | {len(g) - n} | {cnt('valid')}/{n} "
            f"| {cnt('saved')}/{n} | {cnt('listed')}/{n} | {cnt('validated')}/{n} "
            f"| {cnt('ran')}/{n} "
            f"| {sum(1 for r in live if r.get('run_status') == 'ok' or r.get('synthesis_status') == 'ok')}/{n} "
            f"| {sum(1 for r in live if _arm_pass(path, r))}/{n} "
            f"| {len({r['digest'] for r in live if r.get('digest')})} "
            f"| {len(set(valid_digests))} "
            f"| {len(valid_digests) - len(set(valid_digests))} "
            f"| {statistics.median(secs) if secs else '-'} |"
        )
    return "\n".join(lines)


def contention() -> str:
    """One line on who else uses the machine (loaded models and GPU memory), for a guard hit."""
    parts: list[str] = []
    try:
        base = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434").rstrip("/")
        with urllib.request.urlopen(base + "/api/ps", timeout=5) as r:
            parts.append(
                "ollama ps: "
                + ",".join(m["name"] for m in json.loads(r.read())["models"])
            )
    except Exception as e:  # a missing server is itself the answer
        parts.append(f"ollama ps failed: {type(e).__name__}")
    try:
        gpu = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        parts.append("gpu: " + gpu.stdout.strip().replace("\n", " | "))
    except Exception as e:
        parts.append(f"nvidia-smi failed: {type(e).__name__}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# The matrix
# ---------------------------------------------------------------------------


def _warm_up(model: str, log: Any) -> float:
    """Warm the model; a warm-up over 120 s is logged UNVERIFIED (a load, a swap or another job)
    and repeated once, so the first timed cell never pays for it."""
    first = warm(model)
    log(f"warm {model}: {first}s")
    if first > 120:
        log(
            f"warm {model}: UNVERIFIED ({first}s over 120s) {contention()}; warming again"
        )
        again = warm(model)
        log(f"warm {model} again: {again}s")
        return again
    return first


def _run_cell(
    arm: str,
    repair: int | None,
    task: Task,
    run: int,
    model: str,
    out: Path,
    seens: dict[str, dict[str, dict[str, Any]]],
    baseline_src: Path | None,
) -> dict[str, Any]:
    """One cell of the matrix: the arm's runner for one task."""
    if arm == "exec":
        assert repair is not None
        return run_exec(task, model, repair, run, out, seens["exec"])
    if arm == "exec-cli":
        assert repair is not None
        return run_exec_cli(task, model, repair, run, out, seens["exec-cli"])
    if arm == "exec-monitor":
        return run_exec_monitor(task, model, run, out, seens["exec-monitor"])
    if arm == "synth-cli":
        return run_synth_cli(task, model, run, out)
    if arm == "synth-monitor":
        return run_synth_monitor(task, model, run, out)
    if arm == "cli":
        assert repair is not None
        return run_cli(task, model, repair, run, out)
    if arm == "monitor":
        return run_monitor(task, model, run, out)
    assert baseline_src is not None
    return run_baseline(task, model, run, out, baseline_src)


def run_matrix(
    *,
    models: list[str],
    paths: list[str],
    repairs: list[int],
    runs: int,
    tasks: list[str],
    out: Path,
    baseline_src: Path | None = None,
    log=lambda line: print(line, flush=True),
) -> list[dict[str, Any]]:
    """Every record is appended to ``out/results.jsonl`` as it finishes. Interleaved by
    run, then task, then cell, so a slow stretch of the server hits every arm alike. A cell whose
    build took over ``GUARD_SECONDS`` is marked UNVERIFIED and run once more."""
    out.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for model in models:
        _warm_up(model, log)
        cells: list[tuple[str, int | None]] = []
        seens: dict[str, dict[str, dict[str, Any]]] = {
            "exec": {},
            "exec-cli": {},
            "exec-monitor": {},
        }
        if "exec" in paths:
            cells += [("exec", r) for r in repairs]
        if "exec-cli" in paths:
            cells += [("exec-cli", r) for r in repairs]
        if "exec-monitor" in paths and DEFAULT_REPAIR_ROUNDS in repairs:
            cells.append(("exec-monitor", DEFAULT_REPAIR_ROUNDS))
        if "baseline" in paths:
            cells.append(("baseline", None))
        if "cli" in paths:
            cells += [("cli", r) for r in repairs]
        if "monitor" in paths and DEFAULT_REPAIR_ROUNDS in repairs:
            cells.append(("monitor", DEFAULT_REPAIR_ROUNDS))
        if "synth-cli" in paths:
            cells.append(("synth-cli", None))
        if "synth-monitor" in paths:
            cells.append(("synth-monitor", None))

        for run in range(1, runs + 1):
            for name in tasks:
                task = ALL_TASKS[name]
                for arm, repair in cells:
                    if task.kind not in ARM_KINDS[arm]:
                        continue
                    for attempt in (1, 2):
                        rec = _run_cell(
                            arm, repair, task, run, model, out, seens, baseline_src
                        )
                        if arm in ("cli", "monitor", *STEP19_ARMS):
                            _build_guard(rec)
                        rec["attempt"] = attempt
                        records.append(rec)
                        with open(out / RESULTS, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec, default=str) + "\n")
                        log(
                            f"{arm} r={rec['repair']} {model} {name}#{run}.{attempt}: "
                            f"{rec['status']} valid={rec['valid']} build={rec.get('build_secs')}s "
                            f"{rec.get('reason', '')[:100]}"
                        )
                        if rec["status"] != "unverified":
                            break
                        log(f"  UNVERIFIED, {contention()}; one rerun")
    return records


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "--model", action="append", help="repeatable; default env LLM_MODEL"
    )
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--repair-rounds", default="0,2", help="comma list (cli path)")
    ap.add_argument(
        "--paths",
        default="cli,monitor",
        help="cli, monitor, baseline, exec, exec-cli, exec-monitor, synth-cli, synth-monitor",
    )
    ap.add_argument(
        "--tasks", default=",".join(TASKS), help=f"any of: {', '.join(ALL_TASKS)}"
    )
    ap.add_argument("--baseline-src", type=Path, help="src dir of a git archive")
    ap.add_argument(
        "--out", type=Path, default=Path(tempfile.gettempdir()) / "live_build"
    )
    ap.add_argument("--summarize", type=Path, help="print the table of a results.jsonl")
    args = ap.parse_args(argv)
    if args.summarize:
        rows = [
            json.loads(x)
            for x in args.summarize.read_text(encoding="utf-8").splitlines()
            if x
        ]
        print(summarize(rows))
        print()
        print(summarize_exec(rows))
        print()
        print(summarize_arms(rows))
        return 0
    models = args.model or [os.environ.get("LLM_MODEL", "")]
    if not all(models):
        ap.error("no model: --model or LLM_MODEL")
    paths = args.paths.split(",")
    if "baseline" in paths and not args.baseline_src:
        ap.error("--paths baseline needs --baseline-src")
    records = run_matrix(
        models=models,
        paths=paths,
        repairs=[int(x) for x in args.repair_rounds.split(",")],
        runs=args.runs,
        tasks=args.tasks.split(","),
        out=args.out,
        baseline_src=args.baseline_src,
    )
    print(summarize(records))
    print()
    print(summarize_exec(records))
    print()
    print(summarize_arms(records))
    return 0


# ---------------------------------------------------------------------------
# pytest: the harness helpers always run (no model); the live rows only when asked
# ---------------------------------------------------------------------------


class TestHarnessHelpers:
    def test_tasks_carry_no_information_in_the_first_turn(self):
        for task in TASKS.values():
            assert len(task.turns) == len(task.expect) + 1
            assert not any(
                o in task.turns[0].lower() for opts in task.expect for o in opts
            )

    def test_each_expectation_is_in_its_turn(self):
        for task in TASKS.values():
            for turn, opts in zip(task.turns[1:], task.expect, strict=True):
                assert opts[0] in turn.lower()

    def test_has_value_reads_values_not_keys_and_skips_internal(self):
        assert has_value({"x": "A LARGE pie"}, ("large",))
        assert not has_value({"large": "yes"}, ("large",))
        assert not has_value({"_size": "large"}, ("large",))
        assert has_value({"toppings": ["Pepperoni", "ham"]}, ("pepperoni",))

    def test_invented_keys_are_those_no_state_declares(self):
        art = {"states": {"a": {"required_context_keys": ["size"]}, "b": {}}}
        assert invented_keys(art, {"size": 1, "extra": 2, "_hidden": 3}) == ["extra"]

    def test_duplicate_keys_are_keys_that_hold_one_value(self):
        data = {
            "size": "Large",
            "pizza_size": " large ",
            "toppings": "ham",
            "_x": "ham",
        }
        assert duplicate_keys(data) == ["pizza_size", "size"]
        assert duplicate_keys({"a": [1], "b": [1], "c": "", "d": ""}) == ["a", "b"]
        assert duplicate_keys({"a": None, "b": None, "c": [], "d": []}) == []
        assert duplicate_keys({"a": "x", "b": "y"}) == []

    def test_hollow_conversation_fails_the_information_check(self):
        task = TASKS["pizza"]
        v = judge(
            task,
            {},
            final_data={},
            ended=True,
            turn1_data={},
            initial_state="a",
            turn1_state="b",
            per_turn_data=[{}, {}, {}],
        )
        assert not v["turn1_ok"] and not v["info_ok"] and not v["behaviour_pass"]

    def test_a_good_conversation_passes(self):
        task = TASKS["pizza"]
        d1, d2, d3 = (
            {"size": "large"},
            {"size": "large", "t": "pepperoni"},
            {"size": "large", "t": "pepperoni", "a": "12 Oak Street"},
        )
        v = judge(
            task,
            {},
            final_data=d3,
            ended=True,
            turn1_data={},
            initial_state="a",
            turn1_state="a",
            per_turn_data=[d1, d2, d3],
        )
        assert v["behaviour_pass"] and v["info_by_turn"] == [True, True, True]

    def test_a_missed_early_key_fails_the_per_turn_check_only(self):
        task = TASKS["pizza"]
        late = {"size": "large", "t": "pepperoni", "a": "12 oak street"}
        v = judge(
            task,
            {},
            final_data=late,
            ended=True,
            turn1_data={},
            per_turn_data=[{}, {"t": "pepperoni"}, late],
        )
        assert not v["info_ok"]
        assert judge(task, {}, final_data=late, ended=True, turn1_data={})["info_ok"]

    def test_cli_parsing(self):
        out = 'You: System: hi\nYou: System: ok\nData: \n{\n   "size": "large"\n}\n'
        assert parse_cli_data(out) == {"size": "large"}
        assert parse_cli_data("no dump") is None
        assert cli_extra_turns("You: " * 4, 4) == 0
        assert cli_extra_turns("You: " * 5, 4) == 1
        assert cli_extra_turns("You: " * 6, 4) is None

    def test_summary_counts_and_median(self):
        base = {
            "model": "m",
            "path": "cli",
            "repair": 0,
            "valid": True,
            "saved": True,
            "listed": True,
            "ran": True,
            "turn1_ok": True,
            "info_ok": True,
            "terminal": True,
            "behaviour_pass": True,
            "extra_turns_needed": 1,
            "n_states": 4,
            "invented_keys": ["x"],
            "duplicate_keys": [],
        }
        rows = [
            {**base, "status": "pass", "build_secs": 10.0},
            {**base, "status": "pass", "build_secs": 30.0},
            {**base, "status": "fail", "build_secs": 20.0, "info_ok": False},
            {**base, "status": "unverified", "build_secs": 900.0},
        ]
        line = summarize(rows).splitlines()[-1]
        assert (
            "| 4 | 1 | 3/3 | 3/3/3 | 3/3 | 2/3 | 3/3 | 3/3 | 3/3 | 2/3 | 2/3 | 20.0 |"
            in line
        )
        assert line.endswith(
            "| 3/3 | 0/3 |"
        )  # builds with an undeclared key, with a pair


class TestExecHarness:
    """The workflow and agent arm: its tasks, its pack, its table and one whole offline run."""

    def test_every_exec_task_names_a_kind_and_its_run_inputs(self):
        assert {t.kind for t in EXEC_TASKS.values()} == {"workflow", "agent"}
        for task in EXEC_TASKS.values():
            assert task.request and task.run_inputs and not task.turns
            names = [k for k, _ in task.run_inputs]
            assert names == (["text"] if task.kind == "workflow" else ["request"])
        assert [t.kind for t in EXEC_TASKS.values()].count("workflow") == 3
        assert not set(TASKS) & set(EXEC_TASKS)
        assert set(ALL_TASKS) == set(TASKS) | set(EXEC_TASKS) | set(SYNTH_TASKS)

    def test_the_pack_documents_load_and_are_workflow_targets(self, tmp_path):
        from fsm_llm.agents.meta_builders.executables import (
            default_registry,
            workflow_targets,
        )
        from fsm_llm.engine.executables.directory import load_directory_registry

        for doc_id, doc in pack_documents().items():
            (tmp_path / f"{doc_id}.json").write_text(json.dumps(doc), encoding="utf-8")
        registry = load_directory_registry(
            tmp_path, default_registry().list(), prog="t"
        )
        targets = {t.id: t.takes for t in workflow_targets(registry)}
        for doc_id in pack_documents():
            assert targets[doc_id] == "text"

    def test_the_digest_ignores_key_order_and_sees_a_change(self):
        assert digest_of({"a": 1, "b": 2}) == digest_of({"b": 2, "a": 1})
        assert digest_of({"a": 1}) != digest_of({"a": 2})

    def test_the_exec_table_counts_distinct_documents_and_keeps_failed_runs(self):
        base = {
            "model": "m",
            "path": "exec",
            "repair": 2,
            "kind": "agent",
            "valid": True,
            "saved": True,
            "ran": True,
            "run_status": "ok",
            "repair_rounds_used": 0,
            "build_secs": 10.0,
        }
        rows = [
            {**base, "status": "pass", "digest": "d1"},
            {**base, "status": "pass", "digest": "d1", "repair_rounds_used": 1},
            {**base, "status": "pass", "digest": "d2", "run_status": "failed"},
            {
                **base,
                "status": "fail",
                "digest": "d3",
                "valid": False,
                "ran": False,
                "run_status": None,
            },
            {**base, "status": "unverified", "build_secs": 900.0},
            {**base, "path": "cli", "status": "pass"},  # not an exec row
        ]
        line = summarize_exec(rows).splitlines()[-1]
        assert line == (
            "| m | agent | 5 | 1 | 3/4 | 1/4 | 4/4 | 3/4 | 2/4 | 3/4 | 3 | 2 | 10.0 |"
        )
        assert len(summarize(rows).splitlines()) == 3  # the head and the one `cli` row

    def test_a_scripted_run_builds_saves_loads_and_runs_once_per_document(
        self, monkeypatch, tmp_path
    ):
        from fsm_llm.agents.definitions import ArtifactType, MetaBuilderResult
        from fsm_llm.agents.meta_builders.executables import compile_workflow
        from fsm_llm.testing import ScriptedLLM

        steps = [
            {"id": "sum", "run": "summarize_text", "reads": "input"},
            {"id": "cls", "run": "classify_urgency", "reads": "sum"},
        ]
        doc = compile_workflow(
            "Flow", "d", steps, {"summarize_text": "text", "classify_urgency": "text"}
        )
        built = MetaBuilderResult(
            artifact_type=ArtifactType.WORKFLOW,
            artifact=doc,
            artifact_json="{}",
            is_valid=True,
            repair_rounds_used=1,
        )
        monkeypatch.setattr(
            sys.modules[__name__], "_build_exec", lambda *a, **k: (built, 1.5)
        )
        monkeypatch.setattr(
            "fsm_llm.llm.providers.litellm.LiteLLMInterface",
            lambda **kw: ScriptedLLM(extraction_data={"said": "a scripted answer"}),
        )
        task = EXEC_TASKS["wf_reply"]
        seen: dict[str, dict[str, Any]] = {}

        first = run_exec(task, "m/x", 2, 1, tmp_path, seen)
        again = run_exec(task, "m/x", 2, 2, tmp_path, seen)

        assert first["status"] == "pass" and first["run_status"] == "ok"
        assert first["valid"] and first["saved"] and first["listed"] and first["ran"]
        assert first["run_reused"] is False and again["run_reused"] is True
        assert again["answer"] == first["answer"] == "a scripted answer"
        assert first["digest"] == again["digest"] and len(seen) == 1
        saved = (
            tmp_path / "lib" / "x-exec-r2-wf_reply-1" / "executables" / "wf_reply.json"
        )
        assert json.loads(saved.read_text(encoding="utf-8"))["id"] == "wf_reply"

    def test_an_invalid_build_is_a_failed_row_with_its_findings(
        self, monkeypatch, tmp_path
    ):
        from fsm_llm.agents.definitions import ArtifactType, MetaBuilderResult

        bad = MetaBuilderResult(
            artifact_type=ArtifactType.AGENT,
            artifact={"name": "x"},
            artifact_json="{}",
            is_valid=False,
            validation_errors=["Unknown pattern 'react'"],
        )
        monkeypatch.setattr(
            sys.modules[__name__], "_build_exec", lambda *a, **k: (bad, 2.0)
        )
        rec = run_exec(EXEC_TASKS["ag_notes"], "m/x", 2, 1, tmp_path, {})
        assert rec["status"] == "fail" and not rec["saved"] and not rec["ran"]
        assert "Unknown pattern 'react'" in rec["reason"]

    def test_two_slow_builds_are_unverified_not_failed(self, monkeypatch, tmp_path):
        from fsm_llm.agents.definitions import ArtifactType, MetaBuilderResult

        built = MetaBuilderResult(
            artifact_type=ArtifactType.AGENT, artifact={"name": "x"}, artifact_json="{}"
        )
        calls: list[int] = []

        def slow(*a: Any, **k: Any) -> Any:
            calls.append(1)
            return built, GUARD_SECONDS + 1.0

        monkeypatch.setattr(sys.modules[__name__], "_build_exec", slow)
        rec = run_exec(EXEC_TASKS["ag_notes"], "m/x", 2, 1, tmp_path, {})
        assert rec["status"] == "unverified" and len(calls) == 2
        assert "contended" in rec["reason"]


class TestStep19Arms:
    """The step 19 arms (workflow and agent through the CLI and the monitor, synthesis): the pure
    parts, with no model and no server."""

    def test_every_task_kind_has_an_arm_and_every_arm_a_runner(self):
        kinds = {t.kind for t in ALL_TASKS.values()}
        assert kinds == {"fsm", "workflow", "agent", "synth"}
        assert kinds <= {k for ks in ARM_KINDS.values() for k in ks}
        assert set(STEP19_ARMS) <= set(ARM_KINDS)

    def test_synthesis_tasks_script_one_uninformative_turn_then_the_answers(self):
        for task in SYNTH_TASKS.values():
            assert task.return_keys and task.request
            assert len(task.turns) == len(task.expect) + 1
            for turn, opts in zip(task.turns[1:], task.expect, strict=True):
                assert any(o in turn.lower() for o in opts)

    def test_the_host_fsm_loads_and_carries_the_goal_and_the_keys(self):
        from fsm_llm.core.definitions import FSMDefinition

        task = SYNTH_TASKS["syn_triage"]
        host = synth_host(task)
        FSMDefinition(**host)
        config = host["states"]["work"]["synthesize"]
        assert config["goal"] == task.request
        assert config["return_keys"] == ["urgency", "contact"]
        assert config["on_failure"] == "sorry"

    def test_a_build_over_the_guard_becomes_unverified_and_keeps_its_old_status(self):
        rec = {"status": "pass", "build_secs": GUARD_SECONDS + 0.1}
        _build_guard(rec)
        assert rec["status"] == "unverified" and rec["guard_status"] == "pass"
        quick = {"status": "pass", "build_secs": GUARD_SECONDS}
        _build_guard(quick)
        assert quick["status"] == "pass"

    def test_a_workflow_needs_its_declared_outputs_and_an_agent_an_answer(self):
        full = {k: True for k in ("valid", "saved", "listed", "validated", "ran")}
        wf, ag = EXEC_TASKS["wf_reply"], EXEC_TASKS["ag_notes"]
        ok = {**full, "run_status": "ok", "outputs_present": True, "answer": "x"}
        assert _exec_verdict(dict(ok), wf)["status"] == "pass"
        assert _exec_verdict({**ok, "outputs_present": False}, wf)["status"] == "fail"
        assert _exec_verdict({**ok, "answer": ""}, ag)["status"] == "fail"
        assert _exec_verdict({**ok, "run_status": "failed"}, ag)["status"] == "fail"
        assert _exec_verdict({**ok, "validated": False}, wf)["status"] == "fail"
        # an agent that answered but reports success false still passes: success is a column
        assert _exec_verdict({**ok, "run_success": False}, ag)["status"] == "pass"

    def test_the_arm_table_counts_documents_repeats_and_unverified_cells(self):
        base = {
            "model": "m",
            "path": "exec-cli",
            "kind": "workflow",
            "repair": 2,
            "valid": True,
            "saved": True,
            "listed": True,
            "validated": True,
            "ran": True,
            "run_status": "ok",
            "build_secs": 8.0,
        }
        rows = [
            {**base, "status": "pass", "digest": "a"},
            {**base, "status": "pass", "digest": "a"},
            {**base, "status": "fail", "digest": "b", "run_status": "failed"},
            {**base, "status": "fail", "digest": "c", "valid": False},
            {**base, "status": "unverified", "digest": "d", "build_secs": 400.0},
            {**base, "path": "exec", "status": "pass"},  # another arm's row
        ]
        line = summarize_arms(rows).splitlines()[-1]
        assert line == (
            "| m | exec-cli | workflow | 5 | 1 | 3/4 | 4/4 | 4/4 | 4/4 | 4/4 | 3/4 "
            "| 2/4 | 3 | 2 | 1 | 8.0 |"
        )
        assert len(summarize_arms(rows).splitlines()) == 3

    def test_a_synth_cli_row_that_ends_by_the_confirming_turn_passes(self):
        row = {
            "model": "m",
            "path": "synth-cli",
            "kind": "synth",
            "status": "fail",
            "valid": True,
            "saved": True,
            "listed": True,
            "ran": True,
            "turn1_ok": True,
            "info_ok": True,
            "extra_turns_needed": 1,
            "digest": "x",
        }
        assert _arm_pass("synth-cli", row)
        assert not _arm_pass("synth-cli", {**row, "extra_turns_needed": None})
        assert not _arm_pass("synth-monitor", row)  # that arm keeps its own verdict


_MODEL = os.environ.get("FSM_LLM_LIVE_BUILD_MODEL", "")


@pytest.mark.real_llm
@pytest.mark.slow
@pytest.mark.timeout(7200)
@pytest.mark.skipif(
    not _MODEL, reason="set FSM_LLM_LIVE_BUILD_MODEL=ollama_chat/<model>"
)
@pytest.mark.parametrize("path", ["cli", "monitor"])
def test_live_build(path: str, tmp_path: Path) -> None:
    """One run of the three tasks: at least one must pass, or every run is UNVERIFIED."""
    records = run_matrix(
        models=[_MODEL],
        paths=[path],
        repairs=[DEFAULT_REPAIR_ROUNDS],
        runs=1,
        tasks=list(TASKS),
        out=tmp_path,
    )
    live = [r for r in records if r["status"] != "unverified"]
    if not live:
        pytest.skip("every run was UNVERIFIED (model still loading?)")
    assert any(r["status"] == "pass" for r in live), summarize(records)


if __name__ == "__main__":
    sys.exit(main())
