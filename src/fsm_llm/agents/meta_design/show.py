"""
``show_draft``: a draft drawn as plain text (plan 030aea07, step 10). No model call.

Interface contract
------------------
``show_draft(kind, document) -> str``
  ``kind`` is ``fsm``, ``workflow`` or ``agent`` (``ValueError`` otherwise); ``document`` is
  anything and is never changed. An FSM is the compact ASCII diagram of ``core.visualize``; a
  workflow is its steps, one line each, with the step that starts it marked; an agent is its base
  pattern, its task text and its options. Every name and text of the document is untrusted: it
  is control-stripped and defanged (``checks.plain``) before it is echoed, and the whole text is
  cut at ``MAX_SHOW_CHARS`` with a closing line. A document the drawing cannot read gives one
  plain line that says so; this function never raises for a document.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.core.visualize import visualize_fsm_ascii
from fsm_llm.text import strip_unsafe_text

from .checks import KINDS, plain

__all__ = ["MAX_SHOW_CHARS", "show_draft"]

MAX_SHOW_CHARS = 4000
_NAME = 80
_TEXT = 300
_MAX_STEPS = 60
_MAX_OPTIONS = 40
_CUT = "\n... (cut)"


def _dict(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _fsm(document: Any) -> str:
    try:
        text = visualize_fsm_ascii(_dict(document), "compact")
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        return f"The FSM cannot be drawn: {plain(str(e), _TEXT)}"
    return strip_unsafe_text(text, multiline=True)


def _workflow(document: Any) -> str:
    doc = _dict(document)
    body = _dict(doc.get("body"))
    steps = _dict(body.get("steps"))
    first = body.get("initial_step_id")
    lines = [f"Workflow {plain(doc.get('name'), _NAME) or '(unnamed)'}"]
    if plain(doc.get("description"), _TEXT):
        lines.append(plain(doc.get("description"), _TEXT))
    lines.append(f"Starts at: {plain(first, _NAME) or '(none)'}")
    for i, (sid, raw) in enumerate(steps.items()):
        if i >= _MAX_STEPS:
            lines.append(f"... {len(steps) - _MAX_STEPS} more steps")
            break
        step = _dict(raw)
        kind = plain(step.get("type"), _NAME) or "step"
        run = f" runs {plain(step.get('target'), _NAME)}" if step.get("target") else ""
        nxt = step.get("success_step_id") or step.get("next_step_id")
        then = f" then {plain(nxt, _NAME)}" if nxt else ""
        reads = _dict(step.get("inputs"))
        read = (
            " reads " + ", ".join(plain(k, _NAME) for k in list(reads)[:6])
            if reads
            else ""
        )
        mark = ">" if sid == first else "-"
        lines.append(f"{mark} {plain(sid, _NAME)} ({kind}){run}{read}{then}")
    return "\n".join(lines)


def _agent(document: Any) -> str:
    doc = _dict(document)
    body = _dict(doc.get("body"))
    task = _dict(_dict(doc.get("contract")).get("input_templates")).get("task")
    options = _dict(body.get("options"))
    lines = [
        f"Agent {plain(doc.get('name'), _NAME) or '(unnamed)'}",
        f"Extends: {plain(body.get('extends'), _NAME) or '(none)'}",
        f"Task: {plain(task, _TEXT) or '(none)'}",
    ]
    if not options:
        lines.append("Options: none")
    for i, (key, value) in enumerate(options.items()):
        if i >= _MAX_OPTIONS:
            lines.append(f"... {len(options) - _MAX_OPTIONS} more options")
            break
        lines.append(f"- {plain(key, _NAME)} = {plain(str(value), _NAME)}")
    return "\n".join(lines)


def show_draft(kind: str, document: Any) -> str:
    """``document`` of ``kind`` drawn as plain text; see the module contract."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    drawn = {"fsm": _fsm, "workflow": _workflow, "agent": _agent}[kind](document)
    if len(drawn) > MAX_SHOW_CHARS:
        return drawn[: MAX_SHOW_CHARS - len(_CUT)] + _CUT
    return drawn
