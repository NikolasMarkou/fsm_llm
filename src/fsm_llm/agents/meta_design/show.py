"""``show_draft``: a draft drawn as plain text. No model call.

Interface contract
------------------
``show_draft(kind, document) -> str``
  ``kind`` is ``fsm``, ``workflow`` or ``agent`` (``ValueError`` otherwise); ``document`` is
  anything and is never changed. An FSM is the compact ASCII diagram of ``core.visualize``,
  followed, when it holds ``roles``, by a ``Roles:`` list (name, connection or default model, the
  persona clipped to ``_ROLE_PERSONA``). A workflow is the states of its graph, one line each
  (what a step runs, what it reads, where it goes next), with the starting one marked. An agent is its base pattern, task text and options. Every name and text of the
  document is untrusted: it is control-stripped and defanged (``checks.plain``) before it is
  echoed, and the whole text is cut at ``MAX_SHOW_CHARS`` with a closing line. A document the
  drawing cannot read gives one plain line that says so; this function never raises for a document.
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
_MAX_ROLES = 20
_ROLE_PERSONA = 120
_MAX_OPTIONS = 40
_CUT = "\n... (cut)"


def _dict(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _defanged(value: Any) -> Any:
    """``value`` with every string (and every key) of it as ``checks.plain`` makes it: the same
    function everywhere, so a state id keeps matching the edges that name it."""
    if isinstance(value, str):
        return plain(value, _TEXT)
    if isinstance(value, Mapping):
        return {_defanged(k): _defanged(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_defanged(v) for v in value]
    return value


def _fsm(document: Any) -> str:
    try:
        # The diagram echoes state ids, purposes and edge text, so the document is defanged BEFORE
        # it is drawn: the output of the drawing is not a place text can be cleaned afterwards.
        text = visualize_fsm_ascii(_defanged(_dict(document)), "compact")
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError) as e:
        return f"The FSM cannot be drawn: {plain(str(e), _TEXT)}"
    return strip_unsafe_text(text, multiline=True)


def _roles(document: Any) -> str:
    """The ``Roles:`` appendix of an FSM document, ``""`` when it holds none (so a role-free
    document draws exactly as before)."""
    roles = _dict(_dict(document).get("roles"))
    if not roles:
        return ""
    lines = ["", "Roles:"]
    for i, (name, raw) in enumerate(roles.items()):
        if i >= _MAX_ROLES:
            lines.append(f"... {len(roles) - _MAX_ROLES} more roles")
            break
        role = _dict(raw)
        model = plain(role.get("model"), _NAME) or "default model"
        persona = plain(role.get("persona"), _ROLE_PERSONA)
        lines.append(
            f"- {plain(name, _NAME)} ({model})" + (f": {persona}" if persona else "")
        )
    return "\n".join(lines)


def _workflow(document: Any) -> str:
    doc = _dict(document)
    fsm = _dict(_dict(doc.get("body")).get("fsm"))
    states = _dict(fsm.get("states"))
    first = fsm.get("initial_state")
    lines = [f"Workflow {plain(doc.get('name'), _NAME) or '(unnamed)'}"]
    if plain(doc.get("description"), _TEXT):
        lines.append(plain(doc.get("description"), _TEXT))
    lines.append(f"Starts at: {plain(first, _NAME) or '(none)'}")
    for i, (sid, raw) in enumerate(states.items()):
        if i >= _MAX_STEPS:
            lines.append(f"... {len(states) - _MAX_STEPS} more states")
            break
        state = _dict(raw)
        call = _dict(state.get("call"))
        run = f" runs {plain(call.get('target'), _NAME)}" if call else " ends"
        reads = _dict(call.get("inputs"))
        read = (
            " reads " + ", ".join(plain(k, _NAME) for k in list(reads)[:6])
            if reads
            else ""
        )
        edges = state.get("transitions")
        nxt = (
            _dict(edges[0]).get("target_state")
            if isinstance(edges, list) and edges
            else None
        )
        then = f" then {plain(nxt, _NAME)}" if nxt else ""
        mark = ">" if sid == first else "-"
        lines.append(f"{mark} {plain(sid, _NAME)}{run}{read}{then}")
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
    if kind == "fsm":
        drawn += _roles(document)
    if len(drawn) > MAX_SHOW_CHARS:
        return drawn[: MAX_SHOW_CHARS - len(_CUT)] + _CUT
    return drawn
