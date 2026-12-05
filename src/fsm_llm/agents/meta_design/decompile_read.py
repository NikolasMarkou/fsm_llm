"""
The reading half of ``decompile``: a saved document to the builder's compact spec dict.

Each reader checks that the builder COULD have written the document (the structural refusals:
a ``call`` state, gate logic outside the closed ``when`` grammar, a host-bound workflow field, a
base pattern the builder does not offer) and, when it could, returns the spec as a dict in the
shape ``_FSMSpec``, ``_WorkflowSpec`` or ``_AgentSpec`` validates. It never judges whether the
spec compiles back to the document: that is the round trip of ``decompile.py``.

Interface contract
------------------
``read_fsm(doc, why, roles=None)``, ``read_workflow(doc, targets, why)`` and ``read_agent(doc, bases, why)``
  return the spec dict, or ``None`` after appending one plain reason per refusal to ``why`` (every
  name from the document defanged by ``quote``). ``roles`` (the operator's ``RoleFacts``, plan
  32019baf step 31) lets an FSM document hold ``roles`` and ``state.role``: each role is read as a
  spec only when ``compile_role`` accepts it (so a call-only field, a connection outside the facts or
  a text over a cap leaves the document read-only with that line), and a state's ``role`` must name
  one; with ``None`` both stay fields the builder cannot write. ``targets`` and ``bases`` are the ids of the
  executables a workflow step may run and an agent may extend. They never raise for a document of
  JSON types and never change it.
``entry_text(entry)``
  the text a person or model wrote in one ``field_extractions`` entry, the inverse of
  ``meta_builders.fsm._field_extractions``.
``quote(value)``
  a name from a document, quoted, defanged and capped.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.agents.constants import META_WHEN_OPS
from fsm_llm.agents.meta_builder.roles import compile_role
from fsm_llm.agents.meta_builders.executables import (
    AGENT_CLOSING,
    CLOSING_STEP,
    INPUT_KEY,
)
from fsm_llm.agents.meta_builders.fsm import (
    FIELD_EXTRACTION_CLAUSE,
    FIELD_NULL_SENTENCE,
)
from fsm_llm.core.definitions.executable_workflow import executable_result_prefixes
from fsm_llm.core.verify.roles import RoleFacts

from .checks import plain

__all__ = ["entry_text", "quote", "read_agent", "read_fsm", "read_workflow"]

_NAME_CHARS = 40
_REASON_CHARS = 200
_ORDERED = frozenset({">", ">=", "<", "<="})

_FSM_TOP = frozenset(
    {"name", "description", "initial_state", "version", "states", "persona"}
)
_STATE_KEYS = frozenset(
    {
        "id",
        "description",
        "purpose",
        "transitions",
        "response_instructions",
        "extraction_instructions",
        "required_context_keys",
        "field_extractions",
    }
)
_KIND_FIELDS = ("call", "synthesize", "completion")
_ENTRY_KEYS = frozenset({"field_name", "field_type", "extraction_instructions"})
_EDGE_KEYS = frozenset({"target_state", "description", "priority", "conditions"})
_COND_KEYS = frozenset({"description", "requires_context_keys", "logic"})
_HOST_BOUND = ("registry", "callables")
_WORKFLOW_STEP_TYPES = ("ExecutableStep", "AutoStep")


def quote(value: object) -> str:
    """A name from the document, quoted, defanged and capped."""
    return f"'{plain(str(value), _NAME_CHARS)}'"


# --------------------------------------------------------------------------- FSM: document to spec


def entry_text(entry: Mapping[str, Any]) -> str:
    """The text a person or model wrote in one ``field_extractions`` entry: the inverse of
    ``meta_builders.fsm._field_extractions`` (the prefix and the two trailing sentences are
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
    if st.get("id", sid) != sid:
        why.append(f"state {quote(sid)} has the id {quote(st.get('id'))}")
    entries = st.get("field_extractions") or []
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
    if entries and st.get("extraction_instructions"):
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
    """The ``_FSMSpec`` dict of an FSM document, or None with the reasons appended to ``why``."""
    if (
        not isinstance(doc, dict)
        or not isinstance(doc.get("states"), dict)
        or not doc["states"]
    ):
        why.append("it is not an FSM document with states")
        return None
    # DECISION plan-2026-12-04T145454-32019baf/D-018
    # `roles` and `state.role` are read as spec only with the operator's facts,
    # and each role only when `compile_role` accepts it; with `roles` None they stay fields the
    # builder "cannot write", so the document opens read-only and a save never drops a role. Do NOT
    # pass them through unjudged (a second representation of the definition) and do NOT strip them.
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
        entries = st.get("field_extractions") or []
        text = st.get("extraction_instructions") or (
            entry_text(entries[0]) if entries else ""
        )
        out_states.append(
            {
                "state_id": sid,
                "description": st.get("description", ""),
                "purpose": st.get("purpose", ""),
                "extraction_instructions": text,
                "response_instructions": st.get("response_instructions") or "",
                "required_context_keys": list(st.get("required_context_keys") or []),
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


def _source_map(chain: list[str], upto: int) -> dict[str, str]:
    """Context key to source (``input`` or an earlier step id) for the step at ``upto``."""
    sources = {INPUT_KEY: "input"}
    for sid in chain[:upto]:
        sources[f"{executable_result_prefixes(sid)[1]}_answer"] = sid
    return sources


def _step_sources(
    sid: str, step: Mapping[str, Any], sources: Mapping[str, str], why: list[str]
) -> list[str]:
    """The ``reads`` of one step from its ``inputs`` or ``input_parts`` (one input, D-071)."""
    inputs, parts = step.get("inputs") or {}, step.get("input_parts") or {}
    if not isinstance(inputs, dict) or not isinstance(parts, dict):
        why.append(f"step {quote(sid)} has an input the builder does not write")
        return []
    if len(inputs) == 1 and not parts:
        keys = list(inputs.values())
    elif not inputs and len(parts) == 1:
        (only,) = parts.values()
        keys = (
            [p.get("key") for p in only if isinstance(p, dict)]
            if isinstance(only, list)
            else []
        )
    else:
        why.append(f"step {quote(sid)} has an input the builder does not write")
        return []
    found: list[str] = []
    for key in keys:
        if isinstance(key, str) and key in sources:
            found.append(sources[key])
        else:
            why.append(
                f"step {quote(sid)} reads {quote(key)}, which is neither the request nor the "
                "answer of an earlier step"
            )
    return found


def read_workflow(doc: Any, targets: set[str], why: list[str]) -> dict[str, Any] | None:
    """The ``_WorkflowSpec`` dict of a workflow document, or None with reasons in ``why``."""
    body = doc.get("body") if isinstance(doc, dict) else None
    steps = body.get("steps") if isinstance(body, dict) else None
    if (
        not isinstance(body, dict)
        or not isinstance(steps, dict)
        or not all(isinstance(s, dict) for s in steps.values())
    ):
        why.append("it is not a workflow document with steps")
        return None
    requires = doc.get("requires") or {}
    if isinstance(requires, dict) and requires.get("callables"):
        why.append("it requires callables, which the builder cannot write")
    chain: list[str] = []
    cur = body.get("initial_step_id")
    while (
        isinstance(cur, str)
        and cur in steps
        and steps[cur].get("type") == "ExecutableStep"
        and cur not in chain
    ):
        chain.append(cur)
        cur = steps[cur].get("success_step_id")
    for sid, step in steps.items():
        kind = step.get("type")
        if kind not in _WORKFLOW_STEP_TYPES:
            why.append(
                f"step {quote(sid)} is a {quote(kind)} step, which the builder cannot write"
            )
        elif kind == "AutoStep" and sid != CLOSING_STEP:
            why.append(
                f"step {quote(sid)} is an AutoStep, and the builder writes only its "
                f"closing step {quote(CLOSING_STEP)}"
            )
        elif sid not in chain and kind == "ExecutableStep":
            why.append(
                f"step {quote(sid)} is not on the chain of steps from the first one"
            )
        if kind == "ExecutableStep":
            for field in _HOST_BOUND:
                if step.get(field):
                    why.append(
                        f"step {quote(sid)} sets {field}, a host-bound field the builder cannot write"
                    )
            if step.get("returns"):
                why.append(
                    f"step {quote(sid)} declares returns, which the builder cannot write"
                )
            if step.get("error_step_id"):
                why.append(
                    f"step {quote(sid)} has an error step, which the builder cannot write"
                )
            target = step.get("target")
            if not isinstance(target, str) or target not in targets:
                why.append(
                    f"step {quote(sid)} runs {quote(step.get('target'))}, which is not an "
                    "executable the builder offers"
                )
    if not chain:
        why.append("it has no step to run")
    out: list[dict[str, Any]] = []
    for i, sid in enumerate(chain):
        reads = _step_sources(sid, steps[sid], _source_map(chain, i), why)
        out.append(
            {
                "id": sid,
                "run": steps[sid].get("target", ""),
                "reads": reads or ["input"],
            }
        )
    if why:
        return None
    return {
        "name": doc.get("name", ""),
        "description": doc.get("description", ""),
        "steps": out,
    }


def read_agent(doc: Any, bases: set[str], why: list[str]) -> dict[str, Any] | None:
    """The ``_AgentSpec`` dict of an agent preset document, or None with reasons in ``why``."""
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
