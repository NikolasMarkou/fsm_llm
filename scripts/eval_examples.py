#!/usr/bin/env python
"""Score the repository examples: run every ``run.py`` under ``examples/``, 0 to 4.

A maintenance tool of the checkout (``examples/`` is not in the wheel); it needs
the package installed in the running interpreter. Usage::

    python scripts/eval_examples.py --category agents --workers 6
    python scripts/eval_examples.py --config eval.json --fail-under 80
    python scripts/eval_examples.py --list

It discovers ``<examples_dir>/<category>/<example>/run.py`` (and
``run_manual.py``), runs each in its own subprocess with a canned stdin script,
scores the output with a 0-4 heuristic, and writes ``scorecard.md``,
``results.json`` and ``logs/<category>/<category>_<example>.log`` into a new
run directory.

The rubric keys on the examples' print conventions (``Extraction rate: X/Y``,
``[EXTRACTED]``/``[MISSING]``, ``State: <name>``, HANDLER/HOOK sections) and is
pinned by a golden table in ``tests/test_fsm_llm_eval/test_scoring.py``. Change
it only for rubric reasons, and never together with a structural change: scores
are comparable, with each other and with the runs in ``EVALUATE.md``, only
under one rubric. The heuristic overstates.

Settings precedence: built-in defaults < ``--config FILE`` < explicit flags.
Exit codes: ``0`` success, also for a low score; ``1`` a usage error or any
failure; ``2`` only below ``--fail-under PCT``; ``130`` interrupted (a partial
report is written).
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import Field, PositiveInt

from fsm_llm.cli_support import add_env_file, apply_env_file
from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_INTERRUPTED, CLI_EXIT_OK
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.eval import (
    EvalConfig,
    EvalError,
    git_short_hash,
    load_config,
    merge_config,
    open_run_dir,
    write_json,
)
from fsm_llm.eval.constants import EXIT_BELOW_THRESHOLD
from fsm_llm.eval.pool import run_interruptible, sigterm_as_interrupt
from fsm_llm.fileio import read_bytes
from fsm_llm.llm import resolve_model
from fsm_llm.logging import setup_cli_logging
from fsm_llm.simulation.stats import below_percent

_PROG = "eval_examples.py"
_RULE = "=" * 60

# --------------------------------------------------------------------------------------
# Constants and the repository example tables
# --------------------------------------------------------------------------------------

#: Seconds per example when neither timeout table names it.
DEFAULT_TIMEOUT = 120
#: Directory scanned for ``<category>/<example>/run.py`` scripts.
DEFAULT_EXAMPLES_DIR = "examples"
#: Script names discovered as examples; ``run_<x>.py`` becomes ``<dir>_<x>``.
EXAMPLE_SCRIPT_NAMES = ("run.py", "run_manual.py")
#: Seconds an interrupted run lets running example subprocesses exit after
#: SIGTERM before it kills them.
CHILD_TERMINATE_GRACE_SECONDS = 2.0

#: Label per score, indexed by the score itself.
SCORE_LABELS = ("CRASH", "BROKEN", "PARTIAL", "MOSTLY", "PASS")
#: Highest heuristic score; health is ``sum(scores) / (MAX_SCORE * n)``.
MAX_SCORE = 4
# Do not rename this label: every recorded ``results.json`` and scorecard carries it.
EVALUATOR_NAME = "fsm-llm-eval examples (automated)"

# A config file can add or override entries of the three tables (merged over these).

# Timeout overrides per category (seconds)
CATEGORY_TIMEOUTS: dict[str, int] = {
    "agents": 180,
    "reasoning": 300,
    "workflows": 180,
    "advanced": 180,
    "meta": 120,
}

# Per-example timeout overrides (for known slow examples).
# An example whose agent runs on the default agent timeout_seconds
# (300 s) gets 360 here, budget + 60: at 300 the agent's own timeout and the
# harness timeout fired together (an Error: Agent timed out line or a
# score-1 kill, by chance); at 360 the agent's timeout always fires first.
# tests/test_fsm_llm_eval/test_timeout_table.py pins this against the
# examples' source.
EXAMPLE_TIMEOUTS: dict[str, int] = {
    "advanced/e_commerce": 300,
    "reasoning/math_tutor": 300,
    "agents/reflexion": 240,
    "agents/debate": 360,
    "agents/evaluator_optimizer": 360,
    "agents/orchestrator": 360,
    "agents/adapt": 240,
    "agents/memory_agent": 360,
    "agents/concurrent_react": 240,
    "agents/agent_as_tool": 360,
    "agents/structured_output": 240,
    "agents/react_hitl_combined": 240,
    "agents/skill_loader": 240,
    "agents/orchestrator_specialist": 360,
    "agents/hierarchical_orchestrator": 360,
    "agents/pipeline_review": 360,
    "agents/adapt_with_memory": 360,
    "agents/react_structured_pipeline": 360,
    "agents/multi_debate_panel": 360,
    "agents/reflexion_code_gen": 240,
    "agents/agent_memory_chain": 360,
    "agents/debate_with_tools": 240,
    "agents/eval_opt_structured": 360,
    "agents/legal_document_review": 360,
    "agents/investment_portfolio": 360,
    "agents/security_audit": 360,
    "agents/medical_literature": 360,
    "agents/architecture_review": 360,
    "agents/supply_chain_optimizer": 360,
    "agents/regulatory_compliance": 360,
    # classifies every message: the 10 scripted messages make 26 to 36 model calls (11 replies,
    # 10 classifications, 5 to 15 field extractions); at the old 6.7 s per call (EVALUATE.md,
    # 100.6 s for 15 calls) the worst case is about 241 s, and 1.5 times that is about 362 s
    "basic/story_time": 400,
    "intermediate/adaptive_quiz": 300,
    "meta/meta_review_loop": 240,
    "meta/meta_from_spec": 240,
    "meta/build_fsm": 240,
    "meta/build_agent": 240,
    "meta/build_workflow": 240,
    "workflows/workflow_agent_loop": 360,
    "workflows/loan_processing": 300,
    "workflows/release_management": 360,
    "workflows/customer_onboarding": 360,
}

# Stdin inputs for interactive examples (those with input() calls or a
# run_interactive() session). tests/test_fsm_llm_eval/test_example_inputs.py pins
# every script against its example's source.
# Each value is a newline-separated string piped to stdin.
EXAMPLE_INPUTS: dict[str, str] = {
    # basic
    "basic/simple_greeting": "Hello there!\nMy name is Alex\nquit\n",
    "basic/form_filling": "My name is John Smith\njohn@example.com\n30\nSoftware engineer\nyes\nquit\n",
    "basic/story_time": "Yes, I'm ready, please start the story\nThat's a silly choice, straw is way too weak! Please continue\nOh no, the wolf is coming! Go on\nSticks are barely any better, the wolf will blow them down too. Please continue\nThe wolf huffed and puffed! Go on\nI predict the wolf cannot blow down the brick house. Please continue\nGo on with the story\nThey should put a pot of boiling water in the fireplace. Please continue\nPlease continue\nGreat story, I loved it! Please continue\nquit\n",
    # intermediate
    "intermediate/book_recommendation": "I like science fiction\nSomething like Dune\nquit\n",
    "intermediate/product_recommendation": "I need a laptop for programming\nAround 1500 dollars\nquit\n",
    "intermediate/adaptive_quiz": "My name is Sam\nParis\n42\nH2O\nThat was fun!\nquit\n",
    # advanced
    "advanced/yoga_instructions": "I want to do some yoga\nI'm a beginner\nquit\n",
    "advanced/support_pipeline": "Hi, I'm Sarah and my order hasn't arrived\nOrder number 12345\nyes that fixed it\nno thanks\nquit\nquit\nquit\n",
    # classification
    "classification/smart_helpdesk": "My internet is down\nI've already tried restarting the router\nquit\n",
    "classification/classified_transitions_manual": "I want to buy something\nA new laptop\nquit\n",
    # agents (interactive)
    "agents/react_search": "What is the population of Tokyo?\nquit\n",
    "agents/hitl_approval": "Send an email to bob@example.com saying hello\ny\nquit\n",
    # The task must call a gated tool (publish_report, archive_data) for the example
    # to ask for approval; the "y" answers that one prompt. A task that calls no
    # gated tool would turn the "y" into a second task. It names the tool: the
    # default model skipped the gated tool on "... and publish a summary report"
    # (3 of 3 live runs, live-runs-3 D2) and claimed the publication in prose.
    "agents/react_hitl_combined": "Use the publish_report tool to publish a one-paragraph summary of recent AI papers\ny\nquit\n",
    "agents/classified_dispatch": "Search for information about climate change\nquit\n",
    "agents/classified_tools": "Calculate the sum of 15, 23, and 100\nquit\n",
    "agents/full_pipeline": "Look up the latest news about AI\nquit\n",
    "agents/hierarchical_tools": "What is 15 times 23?\nquit\n",
    "agents/reasoning_stacking": "What is the square root of 144?\nquit\n",
    # reasoning
    "reasoning/math_tutor": "What is 15 + 27?\nquit\n",
    # meta: run_interactive reads until EOF and sends every line to the builder, so
    # no "quit" line (it would cost one more model call)
    "meta/build_fsm": "Build a simple greeting bot\nyes\n",
    "meta/build_workflow": "Build a workflow for order processing with validation payment and fulfillment\nyes\n",
    "meta/build_agent": "Build a research agent that can search the web and summarize using ReAct pattern\nyes\n",
}


# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------


class ExamplesConfig(EvalConfig):
    """The settings of a scorer run: those of ``EvalConfig`` plus these.

    ``python`` ``None`` means the running interpreter. The three table fields
    add to or override ``EXAMPLE_INPUTS``, ``EXAMPLE_TIMEOUTS`` and
    ``CATEGORY_TIMEOUTS``, and merge key by key across layers.
    """

    timeout: int = Field(default=DEFAULT_TIMEOUT, ge=1)
    examples_dir: str = DEFAULT_EXAMPLES_DIR
    python: str | None = None
    category: str | None = None
    name_filter: str | None = None
    example_inputs: dict[str, str] = Field(default_factory=dict)
    example_timeouts: dict[str, PositiveInt] = Field(default_factory=dict)
    category_timeouts: dict[str, PositiveInt] = Field(default_factory=dict)


def examples_config(*layers: Mapping[str, Any] | None) -> ExamplesConfig:
    """Fold config layers over the defaults, later layers winning.

    Raises ``EvalConfigError`` on an unknown key or a bad value.
    """
    config = merge_config(*layers, config_type=ExamplesConfig)
    assert isinstance(config, ExamplesConfig)
    return config


# --------------------------------------------------------------------------------------
# Example subprocesses that an interrupt ends
# --------------------------------------------------------------------------------------

_POSIX = os.name == "posix"
#: ``signal.SIGKILL`` where it exists (POSIX); Windows kills with ``Popen.kill``.
_SIGKILL = getattr(signal, "SIGKILL", signal.SIGTERM)


class PoolInterrupted(RuntimeError):
    """A child was refused because the run it belongs to was interrupted."""


def _signal_child(proc: subprocess.Popen[str], sig: signal.Signals) -> None:
    """Send ``sig`` to the child's whole process group (POSIX) or to the child.

    ``run_tracked`` starts every child in its own session, so its process group
    id is its pid and the example's own subprocesses go with it. A child that is
    already reaped is left alone (its pid could have been reused). Never raises.
    """
    if proc.returncode is not None:
        return
    try:
        if _POSIX:
            os.killpg(proc.pid, sig)
        elif sig == _SIGKILL:
            proc.kill()
        else:
            proc.terminate()
    except (ProcessLookupError, PermissionError, OSError):
        pass


class _ChildScope:
    """The example subprocesses of ONE ``run_examples`` call.

    ``add`` registers a running child and raises :class:`PoolInterrupted` once
    ``terminate_all`` ran, so a child spawned by a worker that was mid-spawn at
    the interrupt is refused, not left running (the caller kills it).
    ``terminate_all`` SIGTERMs every registered child's process group, waits up
    to ``grace`` seconds, then SIGKILLs the rest. Thread-safe.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._children: set[subprocess.Popen[str]] = set()
        self._closed = False

    def add(self, proc: subprocess.Popen[str]) -> None:
        with self._lock:
            if self._closed:
                raise PoolInterrupted("the run was interrupted")
            self._children.add(proc)

    def discard(self, proc: subprocess.Popen[str]) -> None:
        with self._lock:
            self._children.discard(proc)

    def terminate_all(self, grace: float = CHILD_TERMINATE_GRACE_SECONDS) -> None:
        with self._lock:
            self._closed = True
            children = list(self._children)
        for proc in children:
            _signal_child(proc, signal.SIGTERM)
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline and any(
            proc.poll() is None for proc in children
        ):
            time.sleep(0.02)
        for proc in children:
            if proc.poll() is None:
                _signal_child(proc, _SIGKILL)


# The scope of the run a worker thread belongs to. Never track children in one module-wide set: one run would end the children of another.
_active = threading.local()


def run_tracked(
    args: Sequence[str],
    *,
    cwd: str | Path,
    env: Mapping[str, str],
    input: str | None,
    timeout: float,
) -> subprocess.CompletedProcess[str]:
    """``subprocess.run(args, capture_output, utf-8 text)`` whose child an interrupt ends.

    As ``subprocess.run`` with ``capture_output=True, text=True,
    encoding="utf-8", errors="replace", check=False``: stdin is piped only when
    ``input`` is not ``None``, and ``subprocess.TimeoutExpired`` carries the
    partial output. Differences: on POSIX the child runs in its own session, so
    a timeout or an interrupt ends its whole process group, and when called by
    a worker of ``run_examples`` the child is registered with that run, so an
    interrupt terminates it. Raises :class:`PoolInterrupted` for a child
    refused after an interrupt.
    """
    scope: _ChildScope | None = getattr(_active, "scope", None)
    with subprocess.Popen(
        list(args),
        cwd=str(cwd),
        env=dict(env),
        stdin=subprocess.PIPE if input is not None else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=_POSIX,
    ) as proc:
        try:
            if scope is not None:
                scope.add(proc)
            try:
                stdout, stderr = proc.communicate(input, timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                _signal_child(proc, _SIGKILL)
                if _POSIX:
                    proc.wait()
                else:  # pragma: no cover  (as subprocess.run does on Windows)
                    exc.stdout, exc.stderr = proc.communicate()  # type: ignore[assignment]
                raise
            except BaseException:
                _signal_child(proc, _SIGKILL)
                raise
        finally:
            if scope is not None:
                scope.discard(proc)
    return subprocess.CompletedProcess(list(args), proc.returncode, stdout, stderr)


# --------------------------------------------------------------------------------------
# The rubric
# --------------------------------------------------------------------------------------

#: A line the example itself printed as an error: ``Error: ...`` or
#: ``Error during ...``, optionally indented. Anchored at the line start so
#: prose that quotes ``Error:`` mid-line, ``ValueError: x`` and metric lines such
#: as ``Error Rate: 0.02%`` do not match.
_ERROR_LINE = re.compile(r"^[ \t]*Error(?::|[ \t]+during\b)", re.MULTILINE)
#: A line the example printed to say the run did not reach its goal.
_SUCCESS_FALSE = re.compile(r"^[ \t]*Success:[ \t]*False\b", re.MULTILINE)
#: Highest score of a run that exited 0 but printed one of the two lines above.
_REPORTED_FAILURE_CAP = 2


def _parse_extraction_rate(stdout: str) -> tuple[int, int] | None:
    """Parse 'Extraction rate: X/Y (Z%)' from output. Returns (extracted, total) or None."""
    m = re.search(r"Extraction rate:\s*(\d+)/(\d+)", stdout)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def _check_state_stuck(stdout: str) -> bool:
    """True when every ``State: <name>`` line names the same state (no transition)."""
    states = re.findall(r"State:\s+(\S+)", stdout)
    if not states:
        return False
    return len(set(states)) == 1


def _count_missing_fields(stdout: str) -> tuple[int, int]:
    """Count [EXTRACTED] vs [MISSING] fields in output. Returns (missing, total)."""
    extracted = len(re.findall(r"\[EXTRACTED\]", stdout))
    missing = len(re.findall(r"\[MISSING\]", stdout))
    total = extracted + missing
    return missing, total


def _check_empty_handler_metrics(stdout: str) -> bool:
    """Check if handler analytics show zero activity (empty arrays, 0 counts)."""
    if "HANDLER" not in stdout and "HOOK" not in stdout:
        return False  # No handler section: not applicable

    empty_lists = len(re.findall(r":\s*\[\]", stdout))
    zero_metrics = len(re.findall(r":\s*0\b", stdout))

    return empty_lists >= 2 or zero_metrics >= 2


def classify_result(result: ExampleResult) -> tuple[int, list[str]]:
    """Score one example run: returns ``(score 0-4, list of failure codes)``.

    A run that could not start scores 0 and a timeout 1. Otherwise the error
    signals in the output, the extraction quality and the handler activity
    give the failure codes, and the score follows from them. A clean exit that
    printed an ``Error:`` line or ``Success: False`` adds ``F-CODE`` /
    ``F-MODEL`` and is capped at ``_REPORTED_FAILURE_CAP``. An extraction rate
    of at most 50% is a partial failure.
    """
    failures: list[str] = []
    combined = result.stdout + result.stderr

    # ------------------------------------------------------------------
    # Score 0: crash / can't start
    # ------------------------------------------------------------------
    if result.exit_code == -1 or (
        result.exit_code is not None
        and result.exit_code != 0
        and result.duration < 3.0
        and not result.stdout.strip()
    ):
        if "ImportError" in combined or "ModuleNotFoundError" in combined:
            failures.append("F-CODE")
        elif "ValidationError" in combined or "pydantic" in combined.lower():
            failures.append("F-SCHEMA")
        else:
            failures.append("F-CODE")
        return 0, failures

    # ------------------------------------------------------------------
    # Score 1: timeout
    # ------------------------------------------------------------------
    if result.timed_out:
        failures.append("F-LOOP")
        return 1, failures

    # ------------------------------------------------------------------
    # Check for error signals in output
    # ------------------------------------------------------------------
    lower = combined.lower()

    if "traceback" in lower and "error" in lower:
        failures.append("F-CODE")

    if any(
        kw in lower
        for kw in ["no tool was selected", "0 tools called", "tool_status: skipped"]
    ):
        failures.append("F-TOOL")

    if any(
        kw in lower
        for kw in ["0 keys extracted", "extraction produced no", "none extracted"]
    ):
        failures.append("F-EXTRACT")

    if "budget" in lower and "exhaust" in lower:
        failures.append("F-LOOP")

    if any(kw in lower for kw in ["parse error", "jsondecodeerror", "json.decoder"]):
        if "F-CODE" not in failures:
            failures.append("F-PARSE")

    # The example itself said the run failed. Keep this after the signals above:
    # the F-PARSE rule must not see an F-CODE added here.
    reported_failure = False
    if _ERROR_LINE.search(result.stdout):
        if "F-CODE" not in failures:
            failures.append("F-CODE")
        reported_failure = True
    if _SUCCESS_FALSE.search(result.stdout):
        failures.append("F-MODEL")
        reported_failure = True

    # ------------------------------------------------------------------
    # Check extraction quality (FSM examples print extraction summaries)
    # ------------------------------------------------------------------
    extraction = _parse_extraction_rate(result.stdout)
    if extraction is not None:
        extracted, total = extraction
        if total > 0 and extracted == 0:
            # Zero extraction: nothing was captured despite running
            if "F-EXTRACT" not in failures:
                failures.append("F-EXTRACT")
        elif total > 0 and extracted * 2 <= total:
            # At most 50% extraction: partial failure
            if "F-EXTRACT" not in failures:
                failures.append("F-EXTRACT")

    # Check if all printed fields are MISSING
    missing, field_total = _count_missing_fields(result.stdout)
    if field_total > 0 and missing == field_total:
        if "F-EXTRACT" not in failures:
            failures.append("F-EXTRACT")

    # Check if FSM never transitioned (stuck in initial state)
    # Only flag as F-TRANS if there are also extraction failures: on its own,
    # some examples legitimately stay in one state (stacking, classification, agents)
    state_stuck = _check_state_stuck(result.stdout)
    if state_stuck and "F-EXTRACT" in failures:
        if "F-TRANS" not in failures:
            failures.append("F-TRANS")

    # Check for empty handler metrics (handlers registered but never fired)
    # Same rule: only flag if extraction also failed
    if _check_empty_handler_metrics(result.stdout) and "F-EXTRACT" in failures:
        if "F-TRANS" not in failures:
            failures.append("F-TRANS")

    # ------------------------------------------------------------------
    # Non-zero exit without crash (ran but failed)
    # ------------------------------------------------------------------
    if result.exit_code is not None and result.exit_code != 0:
        if not failures:
            failures.append("F-CODE")
        if len(result.stdout.strip()) > 300:
            return 2, failures
        return 1, failures

    # ------------------------------------------------------------------
    # Exit code 0: ran to completion, score based on failure signals
    # ------------------------------------------------------------------
    if not failures:
        return 4, failures

    # Determine severity based on failure types and counts
    # Zero extraction + stuck state = fundamentally broken despite clean exit
    has_extract_fail = "F-EXTRACT" in failures
    has_trans_fail = "F-TRANS" in failures

    if has_extract_fail and has_trans_fail:
        # Both extraction and transitions failed: broken
        score = 1
    elif has_extract_fail:
        # Extraction failed but may have transitioned (or no transitions expected)
        if extraction and extraction[0] == 0:
            score = 1  # Zero extraction = broken
        else:
            score = 2  # Partial extraction = partial
    elif len(failures) == 1:
        score = 3
    else:
        score = 2

    if reported_failure:
        score = min(score, _REPORTED_FAILURE_CAP)
    return score, failures


# --------------------------------------------------------------------------------------
# Discovery, runs and the report
# --------------------------------------------------------------------------------------

#: Called once per finished example: ``(completed, total, result)``.
ProgressCallback = Callable[[int, int, "ExampleResult"], None]


@dataclass(frozen=True)
class ExampleTarget:
    """One discovered example script and how to run it."""

    name: str  # "<category>/<dir>" or "<category>/<dir>_manual"
    category: str
    path: Path
    interactive: bool  # source contains "input(" (informational, --list)
    stdin_data: str | None
    timeout: int


@dataclass
class ExampleResult:
    """Outcome of one example run; ``score``/``failures`` are set once, on completion."""

    name: str
    category: str
    exit_code: int | None  # None = timeout, -1 = could not run
    duration: float
    stdout: str
    stderr: str
    timed_out: bool
    error: str | None = None
    score: int = 0
    failures: list[str] = field(default_factory=list)


@dataclass
class ExampleReport:
    """A finished examples run: its directory, sorted results and health score."""

    run_dir: Path
    model: str
    results: list[ExampleResult]
    health: float
    wall_time: float
    interrupted: bool = False  # Ctrl-C: results hold only finished examples


def get_timeout(
    name: str,
    category: str,
    default: int,
    example_timeouts: Mapping[str, int] = EXAMPLE_TIMEOUTS,
    category_timeouts: Mapping[str, int] = CATEGORY_TIMEOUTS,
) -> int:
    """Timeout for one example: per-example table, then category table, then default."""
    # The tables win over `default` (the --timeout flag), with no min() or max(): changing this breaks score comparability with the earlier runs in EVALUATE.md.
    if name in example_timeouts:
        return example_timeouts[name]
    if category in category_timeouts:
        return category_timeouts[category]
    return default


def discover_examples(config: ExamplesConfig) -> list[ExampleTarget]:
    """Find the example scripts selected by ``config``.

    Scans ``config.examples_dir`` for every name in ``EXAMPLE_SCRIPT_NAMES``
    (all ``run.py`` first, then all ``run_manual.py``, each sorted by path);
    scripts fewer than two directories deep are skipped. Names are
    ``<category>/<dir>`` plus ``_<x>`` for ``run_<x>.py``. stdin and timeout
    come from the built-in tables merged with the config's overrides. Returns
    ``[]`` when the directory is missing or nothing matches.
    """
    root = Path(config.examples_dir)
    inputs = {**EXAMPLE_INPUTS, **config.example_inputs}
    example_timeouts = {**EXAMPLE_TIMEOUTS, **config.example_timeouts}
    category_timeouts = {**CATEGORY_TIMEOUTS, **config.category_timeouts}

    scripts = [
        path for script in EXAMPLE_SCRIPT_NAMES for path in sorted(root.rglob(script))
    ]
    targets = []
    for script in scripts:
        parts = script.relative_to(root).parts  # ("agents", "debate", "run.py")
        if len(parts) < 3:
            continue
        category = parts[0]
        suffix = "" if script.stem == "run" else f"_{script.stem[len('run_') :]}"
        name = f"{category}/{parts[1]}{suffix}"
        if config.category and category != config.category:
            continue
        if config.name_filter and config.name_filter not in name:
            continue
        try:
            text = read_bytes(
                script, None, regular_only=True, follow_symlinks=True
            ).decode("utf-8", errors="replace")
            interactive = "input(" in text
        except OSError:
            interactive = False
        targets.append(
            ExampleTarget(
                name=name,
                category=category,
                path=script.resolve(),
                interactive=interactive,
                stdin_data=inputs.get(name),
                timeout=get_timeout(
                    name, category, config.timeout, example_timeouts, category_timeouts
                ),
            )
        )
    return targets


def _decode(stream: str | bytes | None) -> str:
    """Partial output captured before a timeout, as text."""
    if isinstance(stream, bytes):
        return stream.decode("utf-8", errors="replace")
    return stream or ""


def run_example(
    target: ExampleTarget, model: str, python: str, cwd: Path
) -> ExampleResult:
    """Run one example to completion or timeout and return its scored result.

    The subprocess gets a copy of the environment plus ``LLM_MODEL=model`` and
    UTF-8, unbuffered standard streams, the target's stdin script (or none),
    and ``cwd``. Never raises: a timeout gives ``exit_code=None,
    timed_out=True`` with the partial output; any other failure to run gives
    ``exit_code=-1``. The child runs through ``run_tracked``: inside
    ``run_examples`` an interrupt (Ctrl-C, SIGTERM) ends it, and on POSIX a
    timeout kills its whole process group.
    """
    env = os.environ.copy()
    env["LLM_MODEL"] = model
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Keep it unbuffered: a child killed at the timeout loses whatever a
    # block-buffered pipe had not flushed, and the partial output is empty.
    env["PYTHONUNBUFFERED"] = "1"
    # `run_tracked` encodes the stdin script and decodes both pipes as UTF-8; a
    # child on a Windows host (or a legacy locale) would use cp1252, mangle
    # every non-ASCII reply and die printing an emoji. Both variables: an
    # ambient PYTHONIOENCODING outranks PYTHONUTF8 for the standard streams.
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    start = time.monotonic()
    try:
        proc = run_tracked(
            [python, str(target.path)],
            cwd=cwd,
            input=target.stdin_data,
            timeout=target.timeout,
            env=env,
        )
        result = ExampleResult(
            target.name,
            target.category,
            exit_code=proc.returncode,
            duration=time.monotonic() - start,
            stdout=proc.stdout,
            stderr=proc.stderr,
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        result = ExampleResult(
            target.name,
            target.category,
            exit_code=None,
            duration=time.monotonic() - start,
            stdout=_decode(exc.stdout),
            stderr=_decode(exc.stderr),
            timed_out=True,
            error=f"Timeout after {target.timeout}s",
        )
    except Exception as exc:  # interpreter missing, not executable, OS limits
        result = _crashed(target, str(exc), time.monotonic() - start)
    result.score, result.failures = classify_result(result)
    return result


def _crashed(target: ExampleTarget, error: str, duration: float = 0.0) -> ExampleResult:
    """A score-0 result for an example that could not be run at all."""
    result = ExampleResult(
        target.name,
        target.category,
        exit_code=-1,
        duration=duration,
        stdout="",
        stderr=error,
        timed_out=False,
        error=error,
    )
    result.score, result.failures = classify_result(result)
    return result


def write_example_log(result: ExampleResult, output_dir: Path) -> Path:
    """Write ``logs/<category>/<category>_<example>.log`` and return its path."""
    cat_dir = output_dir / "logs" / result.category
    cat_dir.mkdir(parents=True, exist_ok=True)
    log_path = cat_dir / f"{result.name.replace('/', '_')}.log"
    lines = [
        f"# Example: {result.name}",
        f"# Exit code: {result.exit_code}",
        f"# Duration: {result.duration:.1f}s",
        f"# Timed out: {result.timed_out}",
        *([f"# Error: {result.error}"] if result.error else []),
        f"# {'=' * 60}",
        "",
        "=== STDOUT ===",
    ]
    text = (
        "\n".join(lines) + "\n" + result.stdout + "\n\n=== STDERR ===\n" + result.stderr
    )
    log_path.write_text(text, encoding="utf-8")
    return log_path


def score_totals(results: list[ExampleResult]) -> tuple[int, int]:
    """``(score sum, maximum possible)`` of ``results``: the one health arithmetic."""
    return sum(r.score for r in results), len(results) * MAX_SCORE


def health_score(results: list[ExampleResult]) -> float:
    """Percentage of the maximum score reached; 0.0 for no results."""
    score_sum, max_possible = score_totals(results)
    return score_sum / max_possible * 100 if max_possible else 0.0


def create_output_dir(config: ExamplesConfig, model: str) -> Path:
    """Create the run directory (``fsm_llm.eval.open_run_dir``).

    A fresh directory is named after the git commit of the examples tree's
    parent. Raises ``EvalError`` when no directory can be created.
    """
    repo = Path(config.examples_dir).resolve().parent
    return open_run_dir(config.output_dir, config.output_root, model, cwd=repo)


def run_examples(
    targets: list[ExampleTarget],
    config: ExamplesConfig,
    model: str,
    run_dir: Path,
    progress: ProgressCallback | None = None,
) -> ExampleReport:
    """Run ``targets`` on a thread pool and write logs, scorecard and results.json.

    ``config.workers`` threads each drive one subprocess (:func:`run_example`),
    in the parent directory of ``config.examples_dir``. Each log is written as
    its example finishes, then ``progress`` is called; a worker that raises
    becomes a score-0 result. Ctrl-C or SIGTERM (main thread only) cancels the
    examples not yet started and returns a partial report
    (``interrupted=True``), still written to disk. Results are sorted by name.
    """
    python = config.python or sys.executable
    cwd = Path(config.examples_dir).resolve().parent
    results: list[ExampleResult] = []
    # The closing banner and the scorecard name ``logs/``: create it before the
    # first example starts, here and not in ``create_output_dir``, so it exists
    # after an early interrupt and for a caller that passes its own ``run_dir``.
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)

    def record(target: ExampleTarget, future: Future[ExampleResult]) -> None:
        try:
            result = future.result()
        except Exception as exc:  # runner bug or OS error: record, never drop
            result = _crashed(target, f"runner error: {exc}")
        results.append(result)
        write_example_log(result, run_dir)
        if progress is not None:
            progress(len(results), len(targets), result)

    scope = _ChildScope()

    def run_scoped(target: ExampleTarget) -> ExampleResult:
        _active.scope = scope
        try:
            return run_example(target, model, python, cwd)
        finally:
            _active.scope = None

    start = time.monotonic()
    interrupted = True
    with sigterm_as_interrupt():
        try:
            interrupted = run_interruptible(run_scoped, targets, config.workers, record)
        finally:
            if interrupted:
                # End the running example subprocesses (whole process groups) once the queue is cancelled, or the process lingers until the harness timeout.
                scope.terminate_all()
    wall_time = time.monotonic() - start
    results.sort(key=lambda r: r.name)
    report = ExampleReport(
        run_dir, model, results, health_score(results), wall_time, interrupted
    )
    write_scorecard(report, config, git_short_hash(cwd))
    return report


def write_scorecard(
    report: ExampleReport,
    config: ExamplesConfig,
    git_hash: str,
    now: datetime | None = None,
) -> Path:
    """Write ``scorecard.md`` and ``results.json`` for ``report``; return the scorecard path.

    ``results.json`` holds ``date``, ``git_commit``, ``model``, ``health_score``,
    ``total_examples``, ``distribution``, ``results[name, category, score, failures,
    duration, exit_code, timed_out]``, ``wall_time_s``, ``workers``,
    ``default_timeout``, ``evaluator`` and ``interrupted``.
    """
    now = now or datetime.now()
    results = report.results
    total = len(results)
    score_sum, max_possible = score_totals(results)
    dist = {i: sum(1 for r in results if r.score == i) for i in range(MAX_SCORE + 1)}
    cat_scores: dict[str, list[int]] = {}
    failure_counts: dict[str, int] = {}
    for r in results:
        cat_scores.setdefault(r.category, []).append(r.score)
        for code in r.failures:
            failure_counts[code] = failure_counts.get(code, 0) + 1

    stamp = now.strftime("%Y-%m-%d %H:%M")
    lines = [
        f"# Evaluation: {stamp}",
        "",
        f"- **Date**: {stamp}",
        f"- **Git commit**: {git_hash}",
        f"- **Model**: {report.model}",
        f"- **Example count**: {total}",
        f"- **Workers**: {config.workers}",
        f"- **Evaluator**: {EVALUATOR_NAME}",
        "",
        "## Scores",
        "",
        "| # | Example | Score | Duration | Failures | Notes |",
        "|---|---------|-------|----------|----------|-------|",
    ]
    for i, r in enumerate(results, 1):
        if r.timed_out:
            note = f"Timeout ({r.duration:.0f}s)"
        elif r.exit_code != 0 and r.exit_code is not None:
            note = f"Exit {r.exit_code}"
        else:
            note = f"{r.duration:.1f}s"
        lines.append(
            f"| {i} | {r.name} | {r.score} ({SCORE_LABELS[r.score]}) | "
            f"{r.duration:.1f}s | {', '.join(r.failures)} | {note} |"
        )
    lines += [
        "",
        "## Summary",
        "",
        f"- **Total examples**: {total}",
        *(
            ["- **Interrupted**: yes, partial run (finished examples only)"]
            if report.interrupted
            else []
        ),
        f"- **Score distribution**: {dist[4]}x4, {dist[3]}x3, {dist[2]}x2, "
        f"{dist[1]}x1, {dist[0]}x0",
        f"- **Health Score**: {score_sum}/{max_possible} = **{report.health:.1f}%**",
        "- **Category breakdown**:",
    ]
    for cat in sorted(cat_scores):
        cat_sum, cat_max = sum(cat_scores[cat]), len(cat_scores[cat]) * MAX_SCORE
        lines.append(f"  - {cat}: {cat_sum}/{cat_max} ({cat_sum / cat_max * 100:.0f}%)")
    if failure_counts:
        top = sorted(failure_counts.items(), key=lambda item: -item[1])
        codes = ", ".join(f"{code} ({count})" for code, count in top)
        lines.append(f"- **Top failure codes**: {codes}")
    if results:
        durations = [r.duration for r in results]
        lines += [
            "",
            "## Timing",
            "",
            f"- **Total wall time**: {report.wall_time:.1f}s ({config.workers} workers)",
            f"- **Total example time**: {sum(durations):.1f}s (sequential equivalent)",
            f"- **Fastest**: {min(durations):.1f}s",
            f"- **Slowest**: {max(durations):.1f}s",
            f"- **Mean**: {sum(durations) / len(durations):.1f}s",
        ]
    lines.append("")

    scorecard_path = report.run_dir / "scorecard.md"
    scorecard_path.write_text("\n".join(lines), encoding="utf-8")
    data: dict[str, Any] = {
        "date": now.isoformat(),
        "git_commit": git_hash,
        "model": report.model,
        "health_score": round(report.health, 1),
        "total_examples": total,
        "distribution": {str(score): count for score, count in dist.items()},
        "results": [
            {
                "name": r.name,
                "category": r.category,
                "score": r.score,
                "failures": r.failures,
                "duration": round(r.duration, 1),
                "exit_code": r.exit_code,
                "timed_out": r.timed_out,
            }
            for r in results
        ],
        "wall_time_s": round(report.wall_time, 1),
        "workers": config.workers,
        "default_timeout": config.timeout,
        "evaluator": EVALUATOR_NAME,
        "interrupted": report.interrupted,
    }
    write_json(report.run_dir / "results.json", data)
    return scorecard_path


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    """An ``ArgumentParser`` whose usage errors exit 1, not argparse's 2.

    Exit 2 is reserved for "below ``--fail-under``", so a CI job can tell a
    regression from a typo'd flag.
    """

    def error(self, message: str) -> Any:
        self.print_usage(sys.stderr)
        print(f"{self.prog}: error: {message}", file=sys.stderr)
        raise SystemExit(CLI_EXIT_FAILURE)


def build_parser() -> argparse.ArgumentParser:
    """Build the parser. Every option default is ``None``, so only flags the
    user actually passed override the config layers."""
    parser = _Parser(
        prog=_PROG,
        description="Run every examples/<category>/<name>/run.py, score it, and "
        "write scorecard.md, results.json and logs/ to a new run directory.",
    )
    parser.add_argument("--model", help="LLM model (default: $LLM_MODEL; no built-in)")
    parser.add_argument("--workers", type=int, help="Parallel workers (default: 4)")
    parser.add_argument(
        "--output-dir", help="Run directory, used verbatim; must be new or empty"
    )
    parser.add_argument("--config", help="JSON file of settings (flags override it)")
    parser.add_argument(
        "--fail-under",
        type=float,
        metavar="PCT",
        help="Exit 2 when the score is below PCT (0-100)",
    )
    add_env_file(parser)
    parser.add_argument(
        "--timeout", type=int, help="Default seconds per example (default: 120)"
    )
    parser.add_argument("--category", help="Only this category (e.g. agents)")
    parser.add_argument(
        "--filter", dest="name_filter", help="Only names containing this substring"
    )
    parser.add_argument(
        "--examples-dir", help="Examples tree to scan (default: examples)"
    )
    parser.add_argument(
        "--python", help="Interpreter for the example scripts (default: this one)"
    )
    parser.add_argument(
        "--list", action="store_true", help="List discovered examples and exit"
    )
    return parser


#: The flags that set a config field of the same name.
_FLAG_FIELDS = (
    "model",
    "workers",
    "timeout",
    "category",
    "name_filter",
    "output_dir",
    "examples_dir",
    "python",
    "fail_under",
)


def _config_from(args: argparse.Namespace) -> ExamplesConfig:
    """Merge defaults < ``--config`` file < the flags the user passed."""
    file_layer = (
        load_config(args.config, config_type=ExamplesConfig) if args.config else None
    )
    flag_layer = {
        name: getattr(args, name)
        for name in _FLAG_FIELDS
        if getattr(args, name) is not None
    }
    return examples_config(file_layer, flag_layer)


def _print_progress(completed: int, total: int, result: ExampleResult) -> None:
    """One line per finished example."""
    label = SCORE_LABELS[result.score]
    fails = f" [{', '.join(result.failures)}]" if result.failures else ""
    timeout = " TIMEOUT" if result.timed_out else ""
    print(
        f"  [{completed:2d}/{total}] {result.name:45s} "
        f"{result.score} ({label:7s}) {result.duration:6.1f}s{timeout}{fails}",
        flush=True,
    )


def _score(args: argparse.Namespace) -> int:
    """List, or run, report and apply ``--fail-under``."""
    config = _config_from(args)
    examples_dir = Path(config.examples_dir).resolve()
    if not examples_dir.is_dir():
        print(f"Examples directory not found: {examples_dir}", file=sys.stderr)
        return CLI_EXIT_FAILURE
    targets = discover_examples(config)
    if not targets:
        print(f"No examples found matching filters in {examples_dir}", file=sys.stderr)
        return CLI_EXIT_FAILURE
    if args.list:
        print(f"Discovered {len(targets)} examples:\n")
        for t in targets:
            mode = "interactive" if t.interactive else "automated"
            stdin = "has stdin" if t.stdin_data else "no stdin"
            print(f"  {t.name:45s} [{mode}, {stdin}]")
        return CLI_EXIT_OK

    model = resolve_model(config.model)
    run_dir = create_output_dir(config, model)
    print("FSM-LLM Evaluation Runner", _RULE, sep="\n")
    print(f"  Model:    {model}")
    print(f"  Workers:  {config.workers}")
    print(f"  Timeout:  {config.timeout}s (default)")
    print(f"  Examples: {len(targets)}")
    print(f"  Output:   {run_dir}")
    print(_RULE, flush=True)
    print()

    report = run_examples(targets, config, model, run_dir, progress=_print_progress)
    score_sum, max_score = score_totals(report.results)
    print(f"\n{_RULE}")
    print(f"  Health Score: {score_sum}/{max_score} = {report.health:.1f}%")
    print(
        f"  Wall time:   {report.wall_time:.1f}s ({len(report.results)} examples, {config.workers} workers)"
    )
    print(f"  Scorecard:   {run_dir / 'scorecard.md'}")
    print(f"  Logs:        {run_dir / 'logs'}/")
    print(f"  JSON:        {run_dir / 'results.json'}")
    print(_RULE)
    if report.interrupted:
        done = f"{len(report.results)} of {len(targets)} examples"
        print(f"Interrupted: partial report for {done} written.", file=sys.stderr)
        return CLI_EXIT_INTERRUPTED
    if config.fail_under is not None and below_percent(
        score_sum, max_score, config.fail_under
    ):
        print(
            f"Health score {report.health:.1f}% is below --fail-under {config.fail_under:g}%",
            file=sys.stderr,
        )
        return EXIT_BELOW_THRESHOLD
    return CLI_EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """Parse ``argv`` and run the scorer; returns the exit code.

    ``argv`` is the arguments without the program name; ``None`` reads
    ``sys.argv[1:]``. ``EvalError``, ``ModelNotConfiguredError`` and a missing
    ``--env-file`` are reported on stderr as one line and exit 1, never raised.
    Raises ``SystemExit`` only from argparse (``--help`` exits 0, a usage error
    exits 1).
    """
    args = build_parser().parse_args(argv)
    try:
        apply_env_file(args)  # before any model is resolved
        return _score(args)
    except (EvalError, ModelNotConfiguredError, FileNotFoundError) as exc:
        print(f"{_PROG}: error: {exc}", file=sys.stderr)
        return CLI_EXIT_FAILURE
    except KeyboardInterrupt:  # before or after the run (it handles its own)
        print(f"{_PROG}: interrupted", file=sys.stderr)
        return CLI_EXIT_INTERRUPTED


if __name__ == "__main__":
    # Enable logging here, at the process entry, never in main(): tests call main in process and must not flip global logging.
    setup_cli_logging("WARNING")
    sys.exit(main())
