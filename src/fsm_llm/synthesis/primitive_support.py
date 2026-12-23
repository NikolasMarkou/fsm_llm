"""What the graph and library primitives (``primitives.py``) share: the argument
checks, the size bound, the finding rows and the rule that a definition in a result
is shipped unedited.

``Stop(result)`` raised inside a tool body ends the call with *result*, and
``stops`` turns it into the return value. ``failed`` builds the failure VALUE;
``arg``, ``name_list`` and ``goal_text`` raise ``ToolArgumentError`` (a malformed
argument is an error, not a result). Stored text is untrusted and leaves only
through ``labelled_text`` and ``labelled``.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Callable, Iterable
from typing import Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.runtime import filter_context
from fsm_llm.text import safe_text
from fsm_llm.tools.errors import ToolArgumentError

from .constants import (
    GRAPH_FINDING_CHARS,
    GRAPH_MAX_CHARS,
    GRAPH_MAX_FINDINGS,
    GRAPH_MAX_GOAL_CHARS,
    GRAPH_MAX_NAMES,
    PROCEDURE_UNTRUSTED_LABEL,
)
from .gates import GateFinding, GateReport


class Stop(Exception):
    """A result a tool returns instead of going on (see ``stops``)."""

    def __init__(self, result: dict[str, Any]) -> None:
        super().__init__("stop")
        self.result = result


def stops(body: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    @functools.wraps(body)
    def run(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            return body(*args, **kwargs)
        except Stop as stop:
            return stop.result

    return run


def failed(reason: Reason, **extra: Any) -> dict[str, Any]:
    return {"status": Status.FAILED.value, "reason": reason.value, **extra}


def arg(tool: str, ok: bool, what: str) -> None:
    if not ok:
        raise ToolArgumentError(f"{tool} needs {what}", tool_name=tool)


def name_list(tool: str, what: str, value: Any) -> tuple[str, ...]:
    names = () if value is None else value
    arg(
        tool,
        isinstance(names, (list, tuple))
        and len(names) <= GRAPH_MAX_NAMES
        and all(isinstance(n, str) and n.strip() for n in names),
        f"'{what}' as a list of at most {GRAPH_MAX_NAMES} names",
    )
    return tuple(names)


def goal_text(tool: str, value: Any) -> str:
    arg(tool, isinstance(value, str) and bool(value.strip()), "a non-blank 'goal'")
    return str(value)[:GRAPH_MAX_GOAL_CHARS]


def size_problem(value: Any) -> str | None:
    """``too-large`` or ``bad-document`` (not JSON, or too deep to measure), else
    ``None``."""
    try:
        size = len(json.dumps(value, separators=(",", ":")))
    except (TypeError, ValueError, RecursionError):
        return "bad-document"
    return "too-large" if size > GRAPH_MAX_CHARS else None


def row(
    source: str, code: str, state: str, message: str, repair: str, **extra: str
) -> dict[str, str]:
    return {
        "source": source,
        "code": safe_text(code, 60),
        "state": safe_text(state, 60),
        "message": safe_text(message, GRAPH_FINDING_CHARS),
        "repair_text": repair,
        **extra,
    }


def capped(findings: Iterable[GateFinding], *rows: dict[str, str]) -> dict[str, Any]:
    """``{"findings", "more"}``: the findings of a gate report as rows, then *rows*,
    at most ``GRAPH_MAX_FINDINGS``."""
    cut = GRAPH_FINDING_CHARS
    every = [
        row(f.gate, f.code, f.state, f.message, GateReport((f,)).repair_text(cut))
        for f in findings
    ]
    every += rows
    return {
        "findings": every[:GRAPH_MAX_FINDINGS],
        "more": max(0, len(every) - GRAPH_MAX_FINDINGS),
    }


def shipped(definition: Any) -> dict[str, Any]:
    """*definition* as a result carries it: within the size cap and unchanged by
    ``filter_context``, else the call stops ``malformed_output``/``unsafe-result``
    (never an edited copy of what the caller wrote)."""
    if (
        size_problem(definition)
        or not isinstance(definition, dict)
        or filter_context(definition) != definition
    ):
        raise Stop(failed(Reason.MALFORMED_OUTPUT, code="unsafe-result"))
    return definition


def labelled_text(text: str, limit: int) -> str:
    """Stored procedure *text* as a result carries it: one defanged line under the
    label."""
    return f"{PROCEDURE_UNTRUSTED_LABEL} {safe_text(text, limit)}".rstrip()


def labelled(definition: dict[str, Any]) -> dict[str, Any]:
    """A stored *definition* as a result carries it: the value of one key that IS
    the label, so a prompt that renders the result shows the label first."""
    return {PROCEDURE_UNTRUSTED_LABEL: definition}


def unlabelled(definition: Any) -> Any:
    """The definition inside ``labelled``'s form, or *definition* itself."""
    if isinstance(definition, dict) and set(definition) == {PROCEDURE_UNTRUSTED_LABEL}:
        return definition[PROCEDURE_UNTRUSTED_LABEL]
    return definition


def entry(record: Any) -> dict[str, str]:
    """The identity of a library record: digest, name (stored text, under the
    label), version and lifecycle."""
    return {
        "digest": record.digest,
        "name": labelled_text(record.name, 80),
        "version": record.version,
        "lifecycle": record.lifecycle,
    }
