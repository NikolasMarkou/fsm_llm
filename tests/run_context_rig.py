"""The shared rig of the RunContext adoption plan (plan 7efd5cb4, roadmap row 1.14).

Two packages need the same doubles (agents, the reasoning engine), so they
live here once: a capturing model double, an ``EventLog`` object over a temp directory, a spy on the
one run loop body (``fsm_llm.engine.api.run._run_rounds``, so every ``run_until_terminal*`` of every
runner is seen once), and a stand-in clock. ``collect_sections(work_dir)`` runs the parity matrix
(PG-agent, PG-reasoning, PG-adapters, PG-api) with NO ``context=`` anywhere and returns plain
JSON data: ``tests/test_fsm_llm/test_run_context_adoption.py`` compares the tree to
``tests/fixtures/run_context_parity_golden.json``, which an out-of-repo script wrote by running
this very function on a ``git archive`` of the plan base 51366ed3 (the golden is the parent's, never
the tree's).

Interface contract:

- ``collect_sections(work_dir) -> dict[str, dict[str, Any]]``: ``{section: {case: record}}``.
  A record is ``{"result": ..., "error": ..., "requests": [...], "events": [...], "runs": [...]}``
  with the keys the case has; every value is JSON data. ``work_dir`` must exist (one sub directory
  per case holds its event log). A case never raises: an error is recorded as ``{"type", "message",
  "cause"}`` data, so a refusal is part of the golden.
- ``events_of(log)``: the stable fields of every event, per conversation in first-seen order;
  ``ts``, ids, ``*_ref`` hashes and timings are dropped, conversation ids become ``c0``, ``c1``...
- ``HookSpy``: ``with HookSpy() as spy`` records one entry per run loop call (``max_steps``,
  whether a time budget was set, whether a ``before_step`` hook was given) and the step numbers that
  hook received; the hook is wrapped, never replaced, so the run is unchanged. ``spy.runs``.
- ``StandInClock``: a ``time`` stand-in whose ``monotonic()`` is one second later on every read
  (``step=0.0``: it never moves).
- ``SettableClock``: a stand-in for ``fsm_llm.engine.fsm.budget._monotonic`` that moves only when a
  row sets ``now`` (patch it in with ``monkeypatch.setattr``).
- ``event_types(log)`` and ``requests_paired(log)``: the event types of a log in ``events_of`` order,
  and whether every ``llm/request`` has its ``llm/response`` or ``provider/error``.
- ``solve_apis()``: ``with solve_apis() as apis`` records the ``API`` of every reasoning solve
  built inside the block; ``apis_idle(apis)``: none of them has a conversation or a frame left.
- ``chain_document(ident="chain")``: the executable envelope of the child FSM ``a -> b -> c``
  (two loop steps; ``a`` extracts ``result``).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

from tests.agent_reads import tool_calls

#: keys that carry a wall clock, an id or a content hash: never part of a parity record
_UNSTABLE_KEYS = frozenset(
    {"ts", "conversation_id", "call_id", "elapsed_ms", "handle", "timestamp", "id"}
)
_TS = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:\.\d+)?(?:Z|[+-]\d\d:\d\d)?")
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _unstable(key: str) -> bool:
    return (
        key in _UNSTABLE_KEYS
        or key.endswith("_ref")
        or key.endswith(("_seconds", "_time", "_ms"))
        or key.startswith("elapsed")
        or key.startswith("execution_time")
    )


def plain(value: Any) -> Any:
    """JSON data of ``value``: unstable keys dropped, text normalised, containers sorted by key."""
    if isinstance(value, dict):
        return {
            str(k): plain(v)
            for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))
            if not _unstable(str(k))
        }
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if isinstance(value, str):
        return _UUID.sub("<uuid>", _TS.sub("<ts>", value))
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return round(value, 6)
    enum_value = getattr(value, "value", None)
    if enum_value is not None and isinstance(enum_value, (str, int)):
        return plain(enum_value)
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return plain(dump())
    return plain(repr(value))


def error_of(exc: BaseException) -> dict[str, Any]:
    """The type, the message and the type chain of the causes of an error, as data."""
    chain: list[str] = []
    cause = exc.__cause__
    while cause is not None and len(chain) < 8:
        chain.append(f"{type(cause).__name__}: {plain(str(cause))}")
        cause = cause.__cause__
    details = getattr(exc, "details", None)
    return {
        "type": type(exc).__name__,
        "message": plain(str(exc)),
        "cause": chain,
        "details": sorted(details) if isinstance(details, dict) else None,
    }


def events_of(log: Any) -> list[dict[str, Any]]:
    """Every event of ``log``, conversation by conversation, as stable data."""
    ids: dict[str, str] = {}
    rows: list[dict[str, Any]] = []
    for cid in sorted(log.conversation_ids(), key=lambda c: _first_ts(log, c)):
        ids[cid] = f"c{len(ids)}"
    for cid, name in ids.items():
        for event in log.read(cid):
            row = plain({k: v for k, v in event.items() if k != "request_seq"})
            row["conversation"] = name
            rows.append(row)
    return rows


def event_types(log: Any) -> list[str]:
    return [e["type"] for e in events_of(log)]


def requests_paired(log: Any) -> bool:
    types = event_types(log)
    ends = types.count("llm/response") + types.count("provider/error")
    return types.count("llm/request") == ends


@contextmanager
def solve_apis() -> Iterator[list[Any]]:
    """The ``API`` of every solve that got as far as building one inside this block."""
    from fsm_llm.reasoning import solving

    made: list[Any] = []

    class Recording(solving.API):  # type: ignore[misc, name-defined]
        @classmethod
        def from_definition(cls, *args: Any, **kwargs: Any) -> Any:
            made.append(super().from_definition(*args, **kwargs))
            return made[-1]

    with mock.patch.object(solving, "API", Recording):
        yield made


def apis_idle(apis: list[Any]) -> bool:
    return all(
        api.list_active_conversations() == [] and dict(api.fsm_manager.instances) == {}
        for api in apis
    )


def chain_document(ident: str = "chain") -> dict[str, Any]:
    from tests.test_fsm_llm import kind_corpus as kc

    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": ident,
        "contract": {"inputs": ["topic"], "outputs": ["result"]},
        "body": {
            "fsm": kc._fsm(
                "Chain",
                "a",
                kc._state(
                    "a",
                    extraction_instructions="Extract the result.",
                    required_context_keys=["result"],
                    response_instructions="A.",
                    transitions=[kc._go("b")],
                ),
                kc._state("b", response_instructions="B.", transitions=[kc._go("c")]),
                kc._state("c", response_instructions="C."),
            )
        },
    }


def _first_ts(log: Any, cid: str) -> tuple[str, str]:
    first = next(iter(log.read(cid)), {})
    return (str(first.get("ts", "")), cid)


class SettableClock:
    """A stand-in for ``fsm_llm.engine.fsm.budget._monotonic``: moves only when told."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class HookSpy:
    """Records every run loop call and the step numbers its ``before_step`` hook received."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []
        self._patch: Any = None

    def __enter__(self) -> HookSpy:
        from fsm_llm.engine.api import run as run_module

        original = run_module._run_rounds
        spy = self

        def spied(
            api: Any,
            conversation_id: str,
            max_steps: int,
            max_seconds: float | None,
            before_step: Callable[[int], Any] | None,
            *rest: Any,
        ) -> Any:
            entry: dict[str, Any] = {
                "max_steps": max_steps,
                "seconds": None if max_seconds is None else "set",
                "hook": before_step is not None,
                "steps": [],
            }
            spy.runs.append(entry)
            hook = before_step
            if before_step is not None:

                def recording(step: int) -> Any:
                    entry["steps"].append(step)
                    return before_step(step)

                hook = recording
            return original(api, conversation_id, max_steps, max_seconds, hook, *rest)

        self._patch = mock.patch.object(run_module, "_run_rounds", spied)
        self._patch.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._patch.stop()


@contextmanager
def frozen_today() -> Iterator[None]:
    """``datetime.date.today()`` answers one recorded day (a prompt may name it)."""
    from tests.test_fsm_llm.kind_corpus import _frozen_today

    with _frozen_today():
        yield


def record_case(
    work_dir: Path,
    name: str,
    body: Callable[[Any], dict[str, Any]],
    *,
    log: bool = True,
) -> dict[str, Any]:
    """Run ``body(event_log_or_None)`` under the hook spy and a fresh event log; never raises.

    ``body`` returns the ``result`` data (and may put ``requests`` beside it); the record adds the
    ``events`` and the ``runs`` of the spy. An exception of ``body`` is recorded as ``error``.
    """
    from fsm_llm.runtime import EventLog

    case_dir = work_dir / name
    case_dir.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {}
    with frozen_today(), HookSpy() as spy:
        if log:
            with EventLog(case_dir / "log") as event_log:
                _fill(record, body, event_log)
                record["events"] = events_of(event_log)
        else:
            _fill(record, body, None)
    record["runs"] = plain(spy.runs)
    return record


def _fill(record: dict[str, Any], body: Callable[[Any], Any], event_log: Any) -> None:
    try:
        record.update(plain(body(event_log)))
    except Exception as exc:  # recorded, never propagated
        record["error"] = error_of(exc)


# ---- PG-agent ---------------------------------------------------------------------------------


def _agent_outcome(result: Any) -> dict[str, Any]:
    """What a ``RunResult`` of an agent says: answer, status, reasons, the tool trace and the iterations."""
    return {
        "answer": result.answer,
        "status": result.status,
        "reason": result.reason,
        "stop_reason": result.detail["stop_reason"],
        "success": result.success,
        "tools": [[c.tool_name, c.parameters] for c in tool_calls(result)],
        "iterations": result.detail["iterations_used"],
        "context_keys": sorted(result.outputs),
    }


def _models() -> dict[str, type]:
    from fsm_llm.core.definitions import ResponseGenerationResponse
    from tests.pattern_runs import ScriptedModel

    class NeverDone(ScriptedModel):
        """``should_terminate`` is never true: only the iteration ceiling ends the run."""

        def extract_field(self, request: Any) -> Any:
            response = super().extract_field(request)
            if request.field_name == "should_terminate":
                return response.model_copy(update={"value": False})
            return response

    class Cut(ScriptedModel):
        """Every reply is cut at ``max_tokens``."""

        def generate_response(self, request: Any) -> Any:
            super().generate_response(request)
            return ResponseGenerationResponse(
                message="Answer: partial",
                reasoning="m",
                truncated=True,
            )

    return {"scripted": ScriptedModel, "never_done": NeverDone, "cut": Cut}


# ---- PG-reasoning -----------------------------------------------------------------------------


@contextmanager
def classifier_budget(steps: int | None) -> Iterator[None]:
    """Solve inside this with a classifier call of *steps* steps (``None``: the file)."""
    from fsm_llm.reasoning import solving

    original = solving.load_fsm

    def patched(name: str) -> dict[str, Any]:
        definition = original(name)
        if steps is not None and name == "orchestrator":
            definition["states"]["classify"]["call"]["max_steps"] = steps
        return definition

    with mock.patch.object(solving, "load_fsm", patched):
        yield


# ---- PG-adapters ------------------------------------------------------------------------------


# ---- PG-api (step 11) -------------------------------------------------------------------------


# ---- the matrix -------------------------------------------------------------------------------
