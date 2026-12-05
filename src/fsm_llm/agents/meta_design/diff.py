"""
What changed between two drafts of one kind: ``diff_artifacts(kind, old, new) -> ArtifactDiff``.

Pure Python, no model call. The result is data (``ArtifactDiff.changes``, for the monitor) and
a stable bounded plain text (``ArtifactDiff.render()``, for the chat and the ``/diff`` command).

Interface contract
------------------
``diff_artifacts(kind, old, new)``: ``kind`` is ``fsm``, ``workflow`` or ``agent``; ``old`` and
``new`` are documents (dicts) of that kind; anything else is a ``ValueError``. A missing or
wrongly typed part of a document reads as empty, so a half-written draft is diffed and never
raises. The inputs are not changed. An unchanged pair gives an empty diff and
``render()`` equals ``NO_CHANGE_TEXT`` (``No change.``).

What is compared:

- ``fsm``: every top-level key but ``states``, ``initial_state`` and ``roles`` (``name``, ``description``,
  ``persona``, ``version`` and any other, such as ``handler_only_keys``, which decides what the model
  may write: a change there is a change, D-045); the roles (area ``role``: added, removed and
  changed, keyed by role name, with the fields that differ; a state's ``role`` is a field of the
  state, plan 32019baf step 31); the initial state; states
  added, removed and changed (every state key but ``transitions`` is compared, so a text field,
  ``required_context_keys``, a classification or a field extraction is named when it differs);
  edges keyed ``(source, target)``: added, removed and changed (``priority``, ``description``,
  ``gate`` which is the ``requires_context_keys`` and ``logic`` of the conditions, and the
  condition texts, compared without the spacing around commas and brackets: the compiler writes
  ``small,medium`` where a person wrote ``small, medium``, and that is not a change).
- ``workflow``: the header, ``body.initial_step_id`` and the steps added, removed and changed
  (``type``, ``target``, ``inputs`` (what a step reads), ``returns`` and the routing fields).
- ``agent`` (a ``pattern`` document): the header, the base (``body.extends``), the task
  template (``contract.input_templates.task``) and the options added, removed and changed.

The document ``id`` of a workflow or an agent is not compared: the compile writes it from the name
the builder gave and a save sets it to the library name, so it moves with no change of the draft.

Text from a document is untrusted: every echoed name or value goes through ``_echo``
(control characters stripped, ``[ ] < >`` and backticks defanged, cut), also inside
``Change.fields``, so no field of the result needs another scrub before it is printed.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.text import safe_text, strip_unsafe_text

__all__ = [
    "MAX_RENDER_CHARS",
    "NO_CHANGE_TEXT",
    "ArtifactDiff",
    "Change",
    "FieldChange",
    "diff_artifacts",
]

NO_CHANGE_TEXT = "No change."
MAX_RENDER_CHARS = 4000
_VALUE_CHARS = 100  # one echoed value
_TEXT_CHARS = 120  # a task template or a description shown whole
_SUMMARY_CHARS = 260  # one field summary
_MAX_FIELDS = 8  # fields shown per change in render()
_RESERVE = 60  # room kept for the "... N more changes" line
_KINDS = ("fsm", "workflow", "agent")
_MISSING = object()
_KEYED = ("field_name", "name", "id", "step_id", "target_state")
_FSM_OWN = frozenset(
    {"states", "initial_state", "roles"}
)  # compared below, not in the header
_NO_HEADER = frozenset(
    {"id"}
)  # a workflow or an agent id follows the name or the library
_SPACING = re.compile(r"\s*([,;:()\[\]])\s*")


@dataclass(frozen=True)
class FieldChange:
    """One changed field: its (echoed) ``name`` and a one-line ``summary`` of the change."""

    name: str
    summary: str


@dataclass(frozen=True)
class Change:
    """One change. ``area`` is ``header``, ``initial``, ``role``, ``state``, ``edge``, ``step``,
    ``base``, ``task`` or ``option``; ``op`` is ``added``, ``removed`` or ``changed``;
    ``key`` names the thing (a state id, ``source -> target``, a step id, an option name);
    ``fields`` says what differs inside a changed (or what an added edge carries)."""

    area: str
    op: str
    key: str
    fields: tuple[FieldChange, ...] = ()


@dataclass(frozen=True)
class ArtifactDiff:
    """The changes between two drafts of one ``kind``, in a fixed order."""

    kind: str
    changes: tuple[Change, ...] = ()

    @property
    def is_empty(self) -> bool:
        return not self.changes

    def as_dict(self) -> dict[str, Any]:
        """The same changes as plain JSON-ready data (for the monitor)."""
        return {
            "kind": self.kind,
            "changes": [
                {
                    "area": c.area,
                    "op": c.op,
                    "key": c.key,
                    "fields": [
                        {"name": f.name, "summary": f.summary} for f in c.fields
                    ],
                }
                for c in self.changes
            ],
        }

    def render(self, max_chars: int = MAX_RENDER_CHARS) -> str:
        """Plain text, stable for equal input and at most ``max_chars`` long (a cut ends with
        ``... N more changes``). ``No change.`` when empty."""
        if not self.changes:
            return NO_CHANGE_TEXT
        n = len(self.changes)
        head = f"{n} change" + ("" if n == 1 else "s")
        out = [head]
        used = len(head)
        shown = 0
        for change in self.changes:
            block = _render_change(change)
            size = sum(len(line) + 1 for line in block)
            left = n - shown - 1
            reserve = _RESERVE if left else 0
            if used + size + reserve > max_chars:
                break
            out.extend(block)
            used += size
            shown += 1
        if shown < n:
            out.append(f"... {n - shown} more change" + ("" if n - shown == 1 else "s"))
        return "\n".join(out)


_SIGIL = {"added": "+", "removed": "-", "changed": "~"}


def _render_change(change: Change) -> list[str]:
    lines = [f"{_SIGIL[change.op]} {change.area} {change.key}"]
    for f in change.fields[:_MAX_FIELDS]:
        lines.append(f"    {f.name}: {f.summary}")
    extra = len(change.fields) - _MAX_FIELDS
    if extra > 0:
        lines.append(f"    ... {extra} more fields")
    return lines


def diff_artifacts(
    kind: str, old: Mapping[str, Any], new: Mapping[str, Any]
) -> ArtifactDiff:
    """Diff two documents of one kind. See the module docstring for the contract."""
    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    if not isinstance(old, Mapping) or not isinstance(new, Mapping):
        raise ValueError("old and new must be mappings (documents as dicts)")
    if kind == "fsm":
        changes = _diff_fsm(old, new)
    elif kind == "workflow":
        changes = _diff_workflow(old, new)
    else:
        changes = _diff_agent(old, new)
    return ArtifactDiff(kind=kind, changes=tuple(changes))


# ---------------------------------------------------------------- text and values


def _echo(value: object, cap: int = _VALUE_CHARS) -> str:
    """Untrusted text as one safe line: control characters stripped, ``[ ] < >`` and backticks
    defanged (so no echoed text can open a fence), cut at ``cap`` with ``...``."""
    flat = strip_unsafe_text(value if isinstance(value, str) else str(value)).strip()
    out = safe_text(flat, cap).replace("`", "'")
    return out + "..." if len(flat) > cap else out


def _canon(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))


def _same(a: object, b: object) -> bool:
    return _canon(a) == _canon(b)


def _differs(a: object, b: object) -> bool:
    """``a`` and ``b`` differ, either may be ``_MISSING`` (two missing are equal)."""
    if a is _MISSING or b is _MISSING:
        return a is not b
    return not _same(a, b)


def _dict(value: object) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _brief(value: object, cap: int = _VALUE_CHARS) -> str:
    if isinstance(value, str):
        return f"'{_echo(value, cap)}'"
    if isinstance(value, dict):
        return f"an object of {len(value)} keys"
    if isinstance(value, list):
        return f"a list of {len(value)} items"
    return _echo(json.dumps(value, default=str), cap)


def _spaced(text: object) -> object:
    """A condition text without its spacing (runs of white space are one space, none around a
    comma or a bracket): a text that differs only there is the same text."""
    if not isinstance(text, str):
        return text
    return _SPACING.sub(r"\1", " ".join(text.split()))


def _cut(text: str, cap: int = _SUMMARY_CHARS) -> str:
    return text if len(text) <= cap else text[: cap - 3] + "..."


def _is_scalar(value: object) -> bool:
    return not isinstance(value, (dict, list))


def _describe(old: object, new: object) -> str:
    """One line on how ``old`` became ``new`` (either may be ``_MISSING``)."""
    if old is _MISSING:
        return f"added {_brief(new)}"
    if new is _MISSING:
        return f"removed {_brief(old)}"
    if isinstance(old, dict) and isinstance(new, dict):
        return _cut(_key_delta(old, new))
    if isinstance(old, list) and isinstance(new, list):
        return _cut(_list_delta(old, new))
    return _cut(f"{_brief(old)} -> {_brief(new)}")


def _key_delta(old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for k in sorted(set(old) | set(new), key=str):
        name = _echo(k)
        if k not in old:
            parts.append(f"+{name}")
        elif k not in new:
            parts.append(f"-{name}")
        elif not _same(old[k], new[k]):
            if _is_scalar(old[k]) and _is_scalar(new[k]):
                parts.append(f"~{name} ({_brief(old[k], 40)} -> {_brief(new[k], 40)})")
            else:
                parts.append(f"~{name}")
    return ", ".join(parts) or "changed"


def _keyed(items: list[Any]) -> dict[str, Any] | None:
    """The items of a list of objects as a dict by their natural key, or ``None``."""
    if not items or not all(isinstance(i, dict) for i in items):
        return None
    for field in _KEYED:
        if all(isinstance(i.get(field), str) for i in items):
            keyed = {i[field]: i for i in items}
            if len(keyed) == len(items):
                return keyed
    return None


def _list_delta(old: list[Any], new: list[Any]) -> str:
    ko, kn = _keyed(old), _keyed(new)
    if ko is not None and kn is not None:
        return _key_delta(ko, kn)
    if all(_is_scalar(i) for i in old + new):
        co, cn = [_canon(i) for i in old], [_canon(i) for i in new]
        added = [i for i, c in zip(new, cn, strict=True) if c not in co]
        removed = [i for i, c in zip(old, co, strict=True) if c not in cn]
        if not added and not removed:
            return "reordered" if co != cn else "changed"
        parts = [f"+{_brief(i, 40)}" for i in added] + [
            f"-{_brief(i, 40)}" for i in removed
        ]
        return ", ".join(parts)
    return f"changed ({len(old)} -> {len(new)} items)"


def _field_changes(
    old: Mapping[str, Any], new: Mapping[str, Any], skip: Iterable[str] = ()
) -> tuple[FieldChange, ...]:
    """The keys of two objects that differ, in key order, each with one summary line."""
    skipped = set(skip)
    out = []
    for k in sorted((set(old) | set(new)) - skipped, key=str):
        a, b = old.get(k, _MISSING), new.get(k, _MISSING)
        if _differs(a, b):
            out.append(FieldChange(_echo(k), _describe(a, b)))
    return tuple(out)


def _by_op(
    area: str,
    old: Mapping[str, Any],
    new: Mapping[str, Any],
    skip: Iterable[str] = (),
) -> list[Change]:
    """Added, then removed, then changed entries of two keyed objects, each sorted by key."""
    added = [
        Change(area, "added", _echo(k)) for k in sorted(set(new) - set(old), key=str)
    ]
    removed = [
        Change(area, "removed", _echo(k)) for k in sorted(set(old) - set(new), key=str)
    ]
    changed = []
    for k in sorted(set(old) & set(new), key=str):
        o, n = _dict(old[k]), _dict(new[k])
        fields = _field_changes(o, n, skip)
        if fields or (not isinstance(old[k], dict) and not _same(old[k], new[k])):
            if not fields:
                fields = (FieldChange("value", _describe(old[k], new[k])),)
            changed.append(Change(area, "changed", _echo(k), fields))
    return added + removed + changed


def _header(
    old: Mapping[str, Any], new: Mapping[str, Any], keys: Iterable[str]
) -> list[Change]:
    fields = _field_changes(
        {k: old[k] for k in keys if k in old}, {k: new[k] for k in keys if k in new}
    )
    return [Change("header", "changed", "document", fields)] if fields else []


# ---------------------------------------------------------------- fsm


def _edges(states: Mapping[str, Any]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for sid, state in states.items():
        transitions = _dict(state).get("transitions")
        for t in transitions if isinstance(transitions, list) else []:
            if not isinstance(t, dict):
                continue
            conditions = [c for c in t.get("conditions") or [] if isinstance(c, dict)]
            flat = {
                k: v for k, v in t.items() if k not in ("target_state", "conditions")
            }
            flat["gate"] = _canon(
                [
                    {
                        "requires_context_keys": c.get("requires_context_keys"),
                        "logic": c.get("logic"),
                    }
                    for c in conditions
                ]
            )
            flat["condition_text"] = [_spaced(c.get("description")) for c in conditions]
            out.setdefault((str(sid), str(t.get("target_state"))), []).append(flat)
    for lst in out.values():
        lst.sort(
            key=lambda e: (
                _canon(e.get("priority")),
                _canon(e.get("description")),
                _canon(e),
            )
        )
    return out


def _edge_name(source: str, target: str) -> str:
    return f"{_echo(source)} -> {_echo(target)}"


def _diff_edges(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[Change]:
    eo, en = _edges(old), _edges(new)
    added: list[Change] = []
    removed: list[Change] = []
    changed: list[Change] = []
    for key in sorted(set(eo) | set(en)):
        name = _edge_name(*key)
        a, b = eo.get(key, []), en.get(key, [])
        for x, y in zip(a, b, strict=False):
            fields = _field_changes(x, y)
            if fields:
                changed.append(Change("edge", "changed", name, fields))
        for y in b[len(a) :]:
            fields = (
                (FieldChange("priority", _brief(y["priority"])),)
                if "priority" in y
                else ()
            )
            added.append(Change("edge", "added", name, fields))
        for _ in a[len(b) :]:
            removed.append(Change("edge", "removed", name))
    return added + removed + changed


def _diff_fsm(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[Change]:
    out = _header(old, new, sorted((set(old) | set(new)) - _FSM_OWN, key=str))
    if not _same(old.get("initial_state"), new.get("initial_state")):
        out.append(
            Change(
                "initial",
                "changed",
                "initial_state",
                (
                    FieldChange(
                        "initial_state",
                        _describe(
                            old.get("initial_state", _MISSING),
                            new.get("initial_state", _MISSING),
                        ),
                    ),
                ),
            )
        )
    out += _by_op("role", _dict(old.get("roles")), _dict(new.get("roles")))
    so, sn = _dict(old.get("states")), _dict(new.get("states"))
    out += _by_op("state", so, sn, skip=("transitions",))
    out += _diff_edges(so, sn)
    return out


# ---------------------------------------------------------------- workflow and agent


def _diff_workflow(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[Change]:
    bo, bn = _dict(old.get("body")), _dict(new.get("body"))
    out = _header(
        {k: v for k, v in old.items() if k != "body"},
        {k: v for k, v in new.items() if k != "body"},
        sorted((set(old) | set(new)) - {"body"} - _NO_HEADER, key=str),
    )
    if not _same(bo.get("initial_step_id"), bn.get("initial_step_id")):
        out.append(
            Change(
                "initial",
                "changed",
                "initial_step_id",
                (
                    FieldChange(
                        "initial_step_id",
                        _describe(
                            bo.get("initial_step_id", _MISSING),
                            bn.get("initial_step_id", _MISSING),
                        ),
                    ),
                ),
            )
        )
    out += _by_op("step", _dict(bo.get("steps")), _dict(bn.get("steps")))
    return out


def _task(doc: Mapping[str, Any]) -> object:
    return _dict(_dict(doc.get("contract")).get("input_templates")).get(
        "task", _MISSING
    )


def _diff_agent(old: Mapping[str, Any], new: Mapping[str, Any]) -> list[Change]:
    bo, bn = _dict(old.get("body")), _dict(new.get("body"))
    out: list[Change] = []
    if not _same(bo.get("extends"), bn.get("extends")):
        summary = _describe(bo.get("extends", _MISSING), bn.get("extends", _MISSING))
        out.append(
            Change("base", "changed", "extends", (FieldChange("extends", summary),))
        )
    to, tn = _task(old), _task(new)
    if _differs(to, tn):
        before = _brief(to, _TEXT_CHARS) if to is not _MISSING else "none"
        after = _brief(tn, _TEXT_CHARS) if tn is not _MISSING else "none"
        out.append(
            Change(
                "task",
                "changed",
                "task",
                (
                    FieldChange(
                        "text", _cut(f"{before} -> {after}", 2 * _TEXT_CHARS + 20)
                    ),
                ),
            )
        )
    out += _by_op_values("option", _dict(bo.get("options")), _dict(bn.get("options")))
    ho, hn = _strip_for_header(old), _strip_for_header(new)
    out += _header(ho, hn, sorted(set(ho) | set(hn), key=str))
    return out


def _strip_for_header(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The document without what ``_diff_agent`` reports on its own: ``body.extends`` and
    ``body.options`` (left in ``body`` only as other keys) and the task template."""
    out = copy.deepcopy(
        {k: v for k, v in doc.items() if k != "body" and k not in _NO_HEADER}
    )
    body = _dict(doc.get("body"))
    rest = {k: v for k, v in body.items() if k not in ("extends", "options")}
    if rest:
        out["body"] = copy.deepcopy(rest)
    contract = out.get("contract")
    if isinstance(contract, dict) and isinstance(contract.get("input_templates"), dict):
        contract["input_templates"].pop("task", None)
        if not contract["input_templates"]:
            del contract["input_templates"]
    return out


def _by_op_values(
    area: str, old: Mapping[str, Any], new: Mapping[str, Any]
) -> list[Change]:
    """Added, removed and changed entries of two plain mappings (an option has a value, not
    fields): the value change is its one field."""
    out = [
        Change(area, "added", _echo(k), (FieldChange("value", _brief(new[k])),))
        for k in sorted(set(new) - set(old), key=str)
    ]
    out += [
        Change(area, "removed", _echo(k), (FieldChange("value", _brief(old[k])),))
        for k in sorted(set(old) - set(new), key=str)
    ]
    out += [
        Change(
            area,
            "changed",
            _echo(k),
            (FieldChange("value", _describe(old[k], new[k])),),
        )
        for k in sorted(set(old) & set(new), key=str)
        if not _same(old[k], new[k])
    ]
    return out
