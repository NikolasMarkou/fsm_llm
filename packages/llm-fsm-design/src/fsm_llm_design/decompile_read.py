"""The reading half of ``decompile``: a saved document to the builder's compact spec dict.

Each reader checks that the builder COULD have written the document (no ``call`` state in an
FSM, no gate logic outside the closed ``when`` grammar, no step or base the builder does not
offer) and returns the spec dict, or ``None`` after appending one plain reason per refusal to
``why`` (every name defanged by ``quote``). A reader never raises for a document of JSON types,
never changes it, and never judges whether the spec compiles back: that is ``decompile.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.meta.builder.roles import compile_role
from fsm_llm.meta.builders.executables import (
    AGENT_CLOSING,
    INPUT_KEY,
    answer_key,
)
from fsm_llm.meta.builders.fsm import (
    FIELD_EXTRACTION_CLAUSE,
    FIELD_NULL_SENTENCE,
)
from fsm_llm.meta.constants import META_WHEN_OPS

from .checks import plain

__all__ = ["entry_text", "quote", "read_agent", "read_fsm", "read_workflow"]

_NAME_CHARS = 40
_REASON_CHARS = 200
_ORDERED = frozenset({">", ">=", "<", "<="})

_FSM_TOP = frozenset(
    {"name", "description", "initial_state", "version", "states", "persona"}
)
_STATE_KEYS = frozenset({"id", "description", "conversation", "transitions"})
_FORM_KEYS = frozenset(
    {
        "purpose",
        "response_instructions",
        "extraction_instructions",
        "required_context_keys",
        "field_extractions",
    }
)
_KIND_FIELDS = ("call", "synthesize", "llm")
_ENTRY_KEYS = frozenset({"field_name", "field_type", "extraction_instructions"})
_EDGE_KEYS = frozenset({"target_state", "description", "priority", "conditions"})
_COND_KEYS = frozenset({"description", "requires_context_keys", "logic"})


def quote(value: object) -> str:
    """A name from the document, quoted, defanged and capped."""
    return f"'{plain(str(value), _NAME_CHARS)}'"


# --------------------------------------------------------------------------- FSM: document to spec


def entry_text(entry: Mapping[str, Any]) -> str:
    """The text a person or model wrote in one ``field_extractions`` entry: the inverse of
    ``meta.builders.fsm._field_extractions`` (the prefix and the two trailing sentences are
    code's; a text that lacks one of them is read as it stands)."""
    key = str(entry.get("field_name", ""))
    text = str(entry.get("extraction_instructions", "")).strip()
    prefix = f"Extract the '{key}' field."
    if text.startswith(prefix):
        text = text[len(prefix) :].strip()
    if text.endswith(FIELD_NULL_SENTENCE):
        text = text[: -len(FIELD_NULL_SENTENCE)].rstrip()
    if text.endswith(FIELD_EXTRACTION_CLAUSE):
        text = text[: -len(FIELD_EXTRACTION_CLAUSE)].rstrip()
    return text


def _when_of(
    cond: Mapping[str, Any], where: str, why: list[str]
) -> dict[str, Any] | None:
    """The ``when {key, op, value}`` of one condition (the inverse of ``compile_when``), or None
    with a reason appended to ``why`` when the condition is outside the closed grammar."""
    logic, keys = cond.get("logic"), cond.get("requires_context_keys") or []
    if logic is None:
        if not keys:
            why.append(f"{where} has a condition with neither a key nor logic")
            return None
        if not (isinstance(keys, list) and len(keys) == 1 and isinstance(keys[0], str)):
            why.append(
                f"{where} has an existence gate on {len(keys)} keys (a gate takes one key)"
            )
            return None
        return {"key": keys[0], "op": "exists", "value": ""}
    outside = f"{where} has gate logic outside the closed when grammar (key, op, value)"
    if not (isinstance(logic, dict) and len(logic) == 1):
        why.append(outside)
        return None
    ((op, args),) = logic.items()
    if op not in META_WHEN_OPS or op == "exists":
        why.append(f"{outside}: operator {quote(op)}")
        return None
    if not (
        isinstance(args, list)
        and len(args) == 2
        and isinstance(args[0], dict)
        and set(args[0]) == {"var"}
        and isinstance(args[0]["var"], str)
    ):
        why.append(f"{outside}: it is not {{op: [{{var: key}}, operand]}}")
        return None
    key, operand = args[0]["var"], args[1]
    if keys != [key]:
        why.append(
            f"{where} has requires_context_keys that differ from the gate key {quote(key)}"
        )
        return None
    if op == "in":
        if isinstance(operand, list) and all(isinstance(m, str) for m in operand):
            return {"key": key, "op": op, "value": ",".join(operand)}
        why.append(f"{where} has an in gate whose operand is not a list of text")
        return None
    numeric = isinstance(operand, (int, float)) and not isinstance(operand, bool)
    if (op in _ORDERED and numeric) or (
        op not in _ORDERED and isinstance(operand, str)
    ):
        return {"key": key, "op": op, "value": operand}
    wanted = "a number" if op in _ORDERED else "text"
    why.append(f"{where} has a {op} gate whose operand is not {wanted}")
    return None


def _read_state(
    sid: str, st: Any, ids: set[str], why: list[str], roles: bool = False
) -> None:
    """Reasons a state of ``doc`` cannot be written by the builder (none appended when it can).
    ``roles`` is true when the operator enabled roles: ``role`` is then a field of the state."""
    if not isinstance(st, dict):
        why.append(f"state {quote(sid)} is not an object")
        return
    for name in _KIND_FIELDS:
        if st.get(name) is not None:
            why.append(
                f"state {quote(sid)} is a {name} state, which the builder cannot write"
            )
    known = _STATE_KEYS | {"role"} if roles else _STATE_KEYS
    for extra in sorted(set(st) - known - set(_KIND_FIELDS), key=str):
        why.append(
            f"state {quote(sid)} uses the field {quote(extra)}, which the builder cannot write"
        )
    form = st.get("conversation")
    if not isinstance(form, dict):
        why.append(f"state {quote(sid)} has no conversation, which the builder writes")
        form = {}
    for extra in sorted(set(form) - _FORM_KEYS, key=str):
        why.append(
            f"state {quote(sid)} uses the field {quote(extra)}, which the builder cannot write"
        )
    if st.get("id", sid) != sid:
        why.append(f"state {quote(sid)} has the id {quote(st.get('id'))}")
    entries = form.get("field_extractions") or []
    if not isinstance(entries, list):
        why.append(f"state {quote(sid)} has field_extractions that are not a list")
        entries = []
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("field_name"), str)
            or set(entry) - _ENTRY_KEYS
        ):
            why.append(
                f"state {quote(sid)} has a field_extractions entry the builder does not write"
            )
    if entries and form.get("extraction_instructions"):
        why.append(
            f"state {quote(sid)} has extraction text both at state level and per key"
        )
    edges = st.get("transitions") or []
    if not isinstance(edges, list):
        why.append(f"state {quote(sid)} has transitions that are not a list")
        return
    for i, edge in enumerate(edges):
        where = f"state {quote(sid)} edge {i}"
        if not isinstance(edge, dict):
            why.append(f"{where} is not an object")
            continue
        for extra in sorted(set(edge) - _EDGE_KEYS, key=str):
            why.append(
                f"{where} uses the field {quote(extra)}, which the builder cannot write"
            )
        if edge.get("target_state") not in ids:
            why.append(
                f"{where} points at {quote(edge.get('target_state'))}, which is not a state"
            )
        conds = edge.get("conditions") or []
        if not isinstance(conds, list) or len(conds) > 1:
            count = len(conds) if isinstance(conds, list) else "invalid"
            why.append(
                f"{where} has {count} conditions (the builder writes one gate per edge)"
            )
        elif conds:
            if not isinstance(conds[0], dict) or set(conds[0]) - _COND_KEYS:
                why.append(f"{where} has a condition field the builder cannot write")
            else:
                _when_of(conds[0], where, why)


def _read_roles(table: Any, facts: RoleFacts, why: list[str]) -> list[dict[str, Any]]:
    """The ``roles`` list of the spec from the ``roles`` table of a document (the reasons a role
    is not one the builder could write appended to ``why``, every name defanged)."""
    if table is None:
        return []
    if not isinstance(table, dict):
        why.append("the roles of the document are not an object")
        return []
    out: list[dict[str, Any]] = []
    for name, role in table.items():
        if not isinstance(role, dict):
            why.append(f"the role {quote(name)} is not an object")
            continue
        read, errors = compile_role({"name": name, **role}, facts)
        why.extend(plain(e, _REASON_CHARS) for e in errors)
        if read is not None:
            out.append({"name": name, **read})
    return out


def read_fsm(
    doc: Any, why: list[str], roles: RoleFacts | None = None
) -> dict[str, Any] | None:
    """The ``_FSMSpec`` dict of an FSM document, or None with the reasons appended to ``why``.

    ``roles`` (the operator's ``RoleFacts``) lets the document hold ``roles`` and ``state.role``:
    a role is read only when ``compile_role`` accepts it, and a state's ``role`` must name one.
    With ``None`` both are fields the builder cannot write.
    """
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("states"), dict)
        or not doc["states"]
    ):
        why.append("it is not an FSM document with states")
        return None
    # `roles` and `state.role` are read as spec only with the operator's facts and when `compile_role` accepts them; never pass them unjudged or strip them.
    top = _FSM_TOP if roles is None else _FSM_TOP | {"roles"}
    for extra in sorted(set(doc) - top, key=str):
        why.append(
            f"the top-level field {quote(extra)} is one the builder cannot write"
        )
    states: dict[str, Any] = doc["states"]
    initial = doc.get("initial_state")
    if not isinstance(initial, str) or initial not in states:
        why.append(f"the initial state {quote(initial)} is not a state")
    ids = set(states)
    for sid, st in states.items():
        _read_state(sid, st, ids, why, roles is not None)
    out_roles = [] if roles is None else _read_roles(doc.get("roles"), roles, why)
    held = {r["name"] for r in out_roles}
    for sid, st in states.items():
        wears = st.get("role") if isinstance(st, dict) and roles is not None else None
        if wears is not None and not (isinstance(wears, str) and wears in held):
            why.append(
                f"state {quote(sid)} wears the role {quote(wears)}, which is not a role the "
                "builder can write"
            )
    if why:
        return None
    order = [str(initial)] + [s for s in states if s != initial]
    out_states: list[dict[str, Any]] = []
    out_edges: list[dict[str, Any]] = []
    for sid in order:
        st = states[sid]
        form = st["conversation"]
        entries = form.get("field_extractions") or []
        text = form.get("extraction_instructions") or (
            entry_text(entries[0]) if entries else ""
        )
        out_states.append(
            {
                "state_id": sid,
                "description": st.get("description", ""),
                "purpose": form.get("purpose", ""),
                "extraction_instructions": text,
                "response_instructions": form.get("response_instructions") or "",
                "required_context_keys": list(form.get("required_context_keys") or []),
                **(
                    {"role": st["role"]} if roles is not None and st.get("role") else {}
                ),
            }
        )
        for edge in st.get("transitions") or []:
            item: dict[str, Any] = {
                "from_state": sid,
                "target_state": edge["target_state"],
                "description": edge.get("description", ""),
            }
            if edge.get("conditions"):
                item["when"] = _when_of(edge["conditions"][0], "", [])
            out_edges.append(item)
    spec: dict[str, Any] = {
        "name": doc.get("name", ""),
        "description": doc.get("description", ""),
    }
    if doc.get("persona"):
        spec["persona"] = doc["persona"]
    if out_roles:
        spec["roles"] = out_roles
    spec["states"] = out_states
    spec["transitions"] = out_edges
    return spec


# --------------------------------------------------------------------------- workflow and agent


def _step_sources(
    sid: str, inputs: Any, sources: Mapping[str, str], why: list[str]
) -> list[str]:
    """The ``reads`` of one step, from its one input: a key, or a text joined from several."""
    if not isinstance(inputs, dict) or len(inputs) != 1:
        why.append(f"step {quote(sid)} has an input the builder does not write")
        return []
    (expression,) = inputs.values()
    parts = expression.get("cat") if isinstance(expression, dict) else None
    found: list[str] = []
    for part in parts if isinstance(parts, list) else [expression]:
        if not isinstance(part, dict):
            continue  # a label: the round trip judges its words
        key = part.get("var")
        if isinstance(key, str) and key in sources:
            found.append(sources[key])
        else:
            why.append(
                f"step {quote(sid)} reads {quote(key)}, which is neither the request nor the "
                "answer of an earlier step"
            )
    return found


def read_workflow(doc: Any, targets: set[str], why: list[str]) -> dict[str, Any] | None:
    """The ``_WorkflowSpec`` dict of a workflow document, or None with reasons in ``why``.

    ``targets`` are the ids of the executables a step may run. Only the chain of ``call``
    states is read; the round trip judges everything else."""
    body = doc.get("body") if isinstance(doc, dict) else None
    fsm = body.get("fsm") if isinstance(body, dict) else None
    states = fsm.get("states") if isinstance(fsm, dict) else None
    if not isinstance(fsm, dict) or not isinstance(states, dict):
        why.append("it is not a workflow document with a graph of steps")
        return None
    sources = {INPUT_KEY: "input"}
    out: list[dict[str, Any]] = []
    current = fsm.get("initial_state")
    while isinstance(current, str) and current in states:
        state = states[current]
        call = state.get("call") if isinstance(state, dict) else None
        if not isinstance(call, dict) or any(s["id"] == current for s in out):
            break
        target = call.get("target")
        if not isinstance(target, str) or target not in targets:
            why.append(
                f"step {quote(current)} runs {quote(target)}, which is not an "
                "executable the builder offers"
            )
        reads = _step_sources(current, call.get("inputs"), sources, why)
        out.append({"id": current, "run": target, "reads": reads or ["input"]})
        sources[answer_key(current)] = current
        edges = state.get("transitions")
        current = edges[0].get("target_state") if edges else None
    if not out:
        why.append("it has no step to run")
    if why:
        return None
    return {
        "name": doc.get("name", ""),
        "description": doc.get("description", ""),
        "steps": out,
    }


def read_agent(doc: Any, bases: set[str], why: list[str]) -> dict[str, Any] | None:
    """The ``_AgentSpec`` dict of an agent preset document, or None with reasons in ``why``;
    ``bases`` are the ids of the patterns an agent may extend."""
    try:
        template = doc["contract"]["input_templates"]["task"]
        body = doc["body"]
        extends = body["extends"]
    except (KeyError, TypeError):
        why.append("it is not an agent preset (no body.extends or task template)")
        return None
    if not isinstance(template, str) or not isinstance(extends, str):
        why.append("its task template or base pattern is not text")
        return None
    if extends not in bases:
        why.append(f"its base pattern {quote(extends)} is not one the builder offers")
    text = template.rstrip()
    if text.endswith(AGENT_CLOSING):
        text = text[: -len(AGENT_CLOSING)].rstrip()
    options = body.get("options") or {}
    if not isinstance(options, dict):
        why.append("its options are not a mapping")
        return None
    if why:
        return None
    return {
        "name": doc.get("name", ""),
        "description": doc.get("description", ""),
        "extends": extends,
        "task_template": text,
        "options": dict(options),
    }
