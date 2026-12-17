"""The dialects of the op lane: what an op list is made of, and the six ops of an FSM.

``ops.py`` runs a list of operations (the caps on the list, the voiding rule, the frame of the
prompt); WHICH operations, what their arguments may hold and what each does is an ``OpDialect``.
There are three: ``FsmDialect`` here, ``ops_roles.RolesDialect`` (an FSM with the operator's role
facts) and ``ops_documents.DocumentDialect`` (a workflow or an agent); ``ops.dialect_for`` picks
one. No model call and no state: a dialect is shared between lists.

Interface contract
------------------
``OpDialect``
  ``kind`` is ``fsm``, ``workflow`` or ``agent`` and ``noun`` what a prompt or a message calls the
  draft. ``args`` is the ``{op: (required, optional)}`` table of the accepted ops.
  ``compares_findings`` says whether the check findings of the compiled document are told apart
  from those of the input (an FSM only).
  ``check_spec(spec)`` raises ``ValueError`` for a spec of another shape. ``working_copy(spec)`` is
  the copy the ops are applied to. ``check_op(i, op, errors)`` is true when op #``i`` is an object
  of the table with exactly its arguments, well typed; otherwise the refusal lines are appended to
  ``errors``. ``bad_arg(arg, value)`` is why one argument is refused (the ending of
  'argument X ...'), or None. ``apply(work, op, i, added)`` applies a checked op in place and
  returns the refusal line, ``None`` when the op changed the spec, or an ``_Already`` line;
  ``added`` belongs to ONE list and starts empty.
  ``rules(targets)`` is the op list of the edit prompt and ``response_format(targets)`` the
  structured response of the edit call. ``targets`` are the executables a workflow step may run or
  the patterns an agent may extend; ``scope_targets(registry, only)`` reads them from a registry
  when ``reads_registry`` is true. An FSM has none and reads none.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Sequence
from typing import Any

from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.meta.builder.conditions import compile_when
from fsm_llm.meta.builders.executables import Target
from fsm_llm.meta.constants import META_WHEN_OPS, MetaDefaults
from fsm_llm.meta.exceptions import BuilderError
from fsm_llm.meta.prompts import WHEN_RULES
from fsm_llm.text import safe_text

__all__ = [
    "MAX_ID_CHARS",
    "MAX_KEYS",
    "MAX_OPS",
    "MAX_TEXT_CHARS",
    "OPS",
    "RESPONSE_FORMAT",
    "FsmDialect",
    "OpDialect",
]

OPS = (
    "add_state",
    "update_state",
    "remove_state",
    "add_transition",
    "remove_transition",
    "set_initial_state",
)

# Hard caps on what one reply may carry: a reply over a cap is refused, never cut (D-017).
MAX_OPS = 24
MAX_TEXT_CHARS = 2000
MAX_ID_CHARS = 64
MAX_KEYS = 20

STATE_TEXT_FIELDS = (
    "description",
    "purpose",
    "extraction_instructions",
    "response_instructions",
)
STATE_FIELDS = (*STATE_TEXT_FIELDS, "required_context_keys")

# per op: (required arguments, optional arguments); everything else is refused
_ARGS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "add_state": (("state_id", "description", "purpose"), STATE_FIELDS[2:]),
    "update_state": (("state_id",), STATE_FIELDS),
    "remove_state": (("state_id",), ()),
    "add_transition": (("from_state", "target_state"), ("description", "when")),
    "remove_transition": (("from_state", "target_state"), ()),
    "set_initial_state": (("state_id",), ()),
}
# What the response schema asks beyond what the applier needs: an edge description is text the
# model writes (the applier writes a fallback only when the reply has none).
_SCHEMA_REQUIRED: dict[str, tuple[str, ...]] = {"add_transition": ("description",)}
_WHEN_FIELDS = ("key", "op", "value")

_STRING: dict[str, Any] = {"type": "string"}
_WHEN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "key": _STRING,
        "op": {"type": "string", "enum": list(META_WHEN_OPS)},
        "value": _STRING,
    },
    "required": list(_WHEN_FIELDS),
}
_ARG_SCHEMAS: dict[str, dict[str, Any]] = {
    "state_id": _STRING,
    "description": _STRING,
    "purpose": _STRING,
    "extraction_instructions": _STRING,
    "response_instructions": _STRING,
    "required_context_keys": {"type": "array", "items": _STRING},
    "from_state": _STRING,
    "target_state": _STRING,
    "when": _WHEN_SCHEMA,
}


_ArgTable = dict[str, tuple[tuple[str, ...], tuple[str, ...]]]
_Added = dict[tuple[str, str], int]


def _op_schema(
    name: str, args: _ArgTable, schemas: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    required, optional = args[name]
    properties: dict[str, Any] = {"op": {"type": "string", "enum": [name]}}
    for arg in (*required, *optional):
        properties[arg] = schemas[arg]
    return {
        "type": "object",
        "properties": properties,
        "required": ["op", *required, *_SCHEMA_REQUIRED.get(name, ())],
    }


def _response_format(
    args: _ArgTable, schemas: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """The structured response of the edit call over the ops of ``args`` (the six, or the ten of
    ``ops_roles``): one schema per op, so ``description`` is required on ``add_transition`` and an
    op outside the list cannot be written."""
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "edit_ops",
            "schema": {
                "type": "object",
                "properties": {
                    "note": _STRING,
                    "ops": {
                        "type": "array",
                        "items": {
                            "anyOf": [_op_schema(name, args, schemas) for name in args]
                        },
                    },
                },
                "required": ["note", "ops"],
            },
        },
    }


RESPONSE_FORMAT: dict[str, Any] = _response_format(_ARGS, _ARG_SCHEMAS)


_EXAMPLE = (
    '{"note":"asks for a phone number after the address",'
    '"ops":[{"op":"add_state","state_id":"ask_phone","description":"Ask for the phone number",'
    '"purpose":"Learn the phone number","extraction_instructions":"Extract the phone number as '
    'phone, only if the user states it in this message; otherwise leave it unset",'
    '"response_instructions":"Ask for the phone number","required_context_keys":["phone"]},'
    '{"op":"remove_transition","from_state":"ask_address","target_state":"done"},'
    '{"op":"add_transition","from_state":"ask_address","target_state":"ask_phone",'
    '"description":"Address given","when":{"key":"address","op":"exists","value":""}},'
    '{"op":"add_transition","from_state":"ask_phone","target_state":"done",'
    '"description":"Phone given","when":{"key":"phone","op":"exists","value":""}}]}'
)


def _fsm_rules(more: str) -> str:
    """The op list of an FSM edit prompt, with the order rules and the example; ``more`` are the
    lines of the ops a dialect adds to the six."""
    return (
        "- add_state: state_id, description, purpose, extraction_instructions, "
        "response_instructions, required_context_keys (the keys the state collects). The new "
        "state goes last; give it its edges with add_transition.\n"
        "- update_state: state_id and only the fields to change (description, purpose, "
        "extraction_instructions, response_instructions, required_context_keys).\n"
        "- remove_state: state_id (every edge into it goes with it; its own edges go too; the "
        'initial state cannot be removed), as {"op":"remove_state","state_id":"ask_phone"}.\n'
        "- add_transition: from_state, target_state, description and when {key, op, value}: "
        f"{WHEN_RULES}\n"
        "- remove_transition: from_state, target_state (it removes every edge between them).\n"
        "- set_initial_state: state_id.\n"
        f"{more}"
        "To make an existing edge wait for the user, first remove_transition that edge and then "
        "add_transition it again with the when, in that order (and update_state the state's "
        "extraction_instructions to set the key the when reads): a gated edge added beside the "
        "old edge changes nothing, because the old edge is still taken whenever the gate is not "
        'met. The pair: {"op":"remove_transition","from_state":"story","target_state":"next"}, '
        '{"op":"add_transition","from_state":"story","target_state":"next","description":"The '
        'user asks to go on","when":{"key":"ready_after_story","op":"exists","value":""}}. '
        "Order matters: remove_transition comes BEFORE add_transition for the same two states, "
        "because remove_transition also removes an edge added earlier in the list, and a list "
        "that does that is refused. "
        "A state a transition names must exist when the op runs. An edge that is already in the "
        "FSM is not added again, and naming a state that is not in the FSM above and was not "
        "added by an earlier op refuses the whole list. Use only these ops and only "
        "these arguments.\nExample:\n"
        f"{_EXAMPLE}"
    )


def _state(spec: dict[str, Any], state_id: str) -> dict[str, Any] | None:
    return next((s for s in spec["states"] if s.get("state_id") == state_id), None)


def _plain(value: Any, cap: int = 40) -> str:
    return safe_text(str(value), cap)


def _bad_when(when: Any) -> str | None:
    """Why ``when`` is not a ``{key, op, value}`` object, or None. The gate's meaning (the op
    word, the key, the value) is judged by the assembly's own ``compile_when``."""
    if not isinstance(when, dict):
        return "has the wrong type"
    extra = sorted(set(when) - set(_WHEN_FIELDS), key=str)
    if extra:
        return f"has the field '{_plain(extra[0])}', which is not one of key, op, value"
    for name in ("key", "op"):
        if name in when and not isinstance(when[name], str):
            return f"has a '{name}' that is not text"
    value = when.get("value", "")
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return "has a 'value' that is not text or a number"
    for name, cap in (
        ("key", MetaDefaults.MAX_KEY_CHARS),
        ("value", MetaDefaults.MAX_WHEN_VALUE_CHARS),
    ):
        if isinstance(when.get(name), str) and len(when[name]) > cap:
            return f"has a '{name}' of {len(when[name])} characters; at most {cap}"
    return None


def _gate_key(when: Any) -> Any:
    """What a gate means, for the duplicate-edge compare of ``add_transition``: ``None`` for no
    gate, else the keys and the logic ``compile_when`` writes (so ``18``, ``"18"``, ``"18.0"``,
    ``" 18 "`` and ``"a, b"`` against ``"a,b"`` are one gate). A gate that does not compile
    falls back to its canonical JSON (assembly refuses it later anyway)."""
    if not when:
        return None
    try:
        condition = compile_when(when)
    except BuilderError:
        return json.dumps(when, sort_keys=True, default=str)
    logic = condition.get("logic")
    if logic:
        # ``"18.0"`` compiles to the float 18.0 and ``"18"`` to the int 18: one number, one gate
        logic = {
            op: [var, int(x) if isinstance(x, float) and x.is_integer() else x]
            for op, (var, x) in logic.items()
        }
    return (
        tuple(condition["requires_context_keys"]),
        json.dumps(logic, sort_keys=True),
    )


def _bad_arg(arg: str, value: Any) -> str | None:
    """Why the argument ``arg`` is refused (the ending of 'argument X ...'), or None."""
    if arg == "when":
        return _bad_when(value)
    if arg == "required_context_keys":
        if not isinstance(value, list) or not all(isinstance(k, str) for k in value):
            return "has the wrong type"
        if len(value) > MAX_KEYS:
            return f"has {len(value)} keys; at most {MAX_KEYS}"
        return None
    if not isinstance(value, str):
        return "has the wrong type"
    cap = MAX_TEXT_CHARS if arg in STATE_TEXT_FIELDS else MAX_ID_CHARS
    if len(value) > cap:
        return f"is {len(value)} characters; at most {cap}"
    return None


class _Already(str):
    """The line of an ``add_transition`` that changed nothing because the edge was there: a
    return of ``OpDialect.apply`` that is neither a refusal (a plain ``str``) nor an applied op
    (None)."""


class OpDialect:
    """One op list of the lane; see the module contract."""

    kind: str = "fsm"
    noun: str = "FSM"
    compares_findings: bool = False
    reads_registry: bool = False

    @property
    def args(self) -> _ArgTable:
        raise NotImplementedError

    def check_spec(self, spec: Any) -> None:
        raise NotImplementedError

    def working_copy(self, spec: dict[str, Any]) -> dict[str, Any]:
        return copy.deepcopy(spec)

    def bad_arg(self, arg: str, value: Any) -> str | None:
        raise NotImplementedError

    def apply(
        self, work: dict[str, Any], op: dict[str, Any], i: int, added: _Added
    ) -> str | None:
        raise NotImplementedError

    def rules(self, targets: Sequence[Target]) -> str:
        raise NotImplementedError

    def response_format(self, targets: Sequence[Target]) -> dict[str, Any]:
        raise NotImplementedError

    def scope_targets(
        self, registry: ExecutableRegistry, only: Iterable[str]
    ) -> tuple[Target, ...]:
        return ()

    @staticmethod
    def label(i: int, op: dict[str, Any]) -> str:
        return f"op #{i} ({op['op']})"

    def check_op(self, i: int, op: Any, errors: list[str]) -> bool:
        args = self.args
        if not isinstance(op, dict):
            errors.append(f"op #{i}: not an object")
            return False
        name = op.get("op")
        if not isinstance(name, str) or name not in args:
            errors.append(f"op #{i}: '{_plain(name)}' is not one of {', '.join(args)}")
            return False
        label = self.label(i, op)
        required, optional = args[name]
        allowed = {*required, *optional}
        given = {str(k) for k in op} - {"op"}
        ok = True
        for extra in sorted(given - allowed):
            errors.append(f"{label}: argument '{_plain(extra)}' is not allowed")
            ok = False
        for missing in required:
            if missing not in op:
                errors.append(f"{label}: argument '{missing}' is required")
                ok = False
        for arg in sorted(given & allowed):
            problem = self.bad_arg(arg, op[arg])
            if problem:
                errors.append(f"{label}: argument '{arg}' {problem}")
                ok = False
        return ok


class FsmDialect(OpDialect):
    """The six ops over a compact FSM spec."""

    compares_findings = True

    @property
    def args(self) -> _ArgTable:
        return _ARGS

    def check_spec(self, spec: Any) -> None:
        if (
            not isinstance(spec, dict)
            or not _is_object_list(spec.get("states"))
            or not _is_object_list(spec.get("transitions", []))
        ):
            raise ValueError(
                "spec must be a compact FSM spec with states and transitions"
            )

    def working_copy(self, spec: dict[str, Any]) -> dict[str, Any]:
        work = copy.deepcopy(spec)
        work.setdefault("transitions", [])
        return work

    def bad_arg(self, arg: str, value: Any) -> str | None:
        return _bad_arg(arg, value)

    def rules(self, targets: Sequence[Target]) -> str:
        return _fsm_rules("")

    def response_format(self, targets: Sequence[Target]) -> dict[str, Any]:
        return RESPONSE_FORMAT

    def apply(
        self, work: dict[str, Any], op: dict[str, Any], i: int, added: _Added
    ) -> str | None:
        label = self.label(i, op)
        name = op["op"]
        if name == "add_state":
            return self._add_state(work, op, label)
        if name == "update_state":
            return self._update_state(work, op, label)
        if name == "remove_state":
            return self._remove_state(work, op, label, added)
        if name == "add_transition":
            return self._add_transition(work, op, i, label, added)
        if name == "remove_transition":
            return self._remove_transition(work, op, label, added)
        return self._set_initial_state(work, op, label)

    def _dress(
        self,
        work: dict[str, Any],
        state: dict[str, Any],
        op: dict[str, Any],
        label: str,
    ) -> str | None:
        """What a dialect adds to the state of an ``add_state`` before it joins the spec; the
        refusal line, or None."""
        return None

    def _add_state(
        self, work: dict[str, Any], op: dict[str, Any], label: str
    ) -> str | None:
        state_id = op["state_id"].strip()
        if not state_id:
            return f"{label}: state_id is empty"
        if _state(work, state_id):
            return f"{label}: state '{_plain(state_id)}' already exists"
        new_state = {
            "state_id": state_id,
            "description": op["description"],
            "purpose": op["purpose"],
            "extraction_instructions": op.get("extraction_instructions", ""),
            "response_instructions": op.get("response_instructions", ""),
            "required_context_keys": list(op.get("required_context_keys", [])),
        }
        problem = self._dress(work, new_state, op, label)
        if problem:
            return problem
        work["states"].append(new_state)
        return None

    def _update_state(
        self, work: dict[str, Any], op: dict[str, Any], label: str
    ) -> str | None:
        state_id = op["state_id"].strip()
        state = _state(work, state_id)
        if state is None:
            return f"{label}: state '{_plain(state_id)}' does not exist"
        if not set(op) - {"op", "state_id"}:
            return f"{label}: no field to change"
        for field in STATE_FIELDS:
            if field in op:
                state[field] = (
                    list(op[field]) if field == "required_context_keys" else op[field]
                )
        return None

    def _remove_state(
        self, work: dict[str, Any], op: dict[str, Any], label: str, added: _Added
    ) -> str | None:
        states, edges = work["states"], work["transitions"]
        state_id = op["state_id"].strip()
        if _state(work, state_id) is None:
            return f"{label}: state '{_plain(state_id)}' does not exist"
        if states[0].get("state_id") == state_id:
            return (
                f"{label}: '{_plain(state_id)}' is the initial state; make another state "
                "initial with set_initial_state first"
            )
        work["states"] = [s for s in states if s.get("state_id") != state_id]
        work["transitions"] = [
            t
            for t in edges
            if state_id not in (t.get("from_state"), t.get("target_state"))
        ]
        # the edges of that state are gone, so the memory of having added them goes too (a
        # later remove_transition of such a pair is then "no such edge", not an order problem)
        for pair in [p for p in added if state_id in p]:
            del added[pair]
        return None

    def _add_transition(
        self,
        work: dict[str, Any],
        op: dict[str, Any],
        i: int,
        label: str,
        added: _Added,
    ) -> str | None:
        edges = work["transitions"]
        source, target = op["from_state"].strip(), op["target_state"].strip()
        for end, state_id in (("from_state", source), ("target_state", target)):
            if _state(work, state_id) is None:
                return f"{label}: {end} '{_plain(state_id)}' does not exist"
        # DECISION plan-2026-11-30T235344-030aea07/D-017
        # The op lane is a closed list with hard caps: a reply over a cap or outside the list is a
        # refusal the repair round reads, never a cut text or a dropped op (D-003 of plan 276ef57a).
        # Do NOT widen the list (no set_overview, no raw logic, no `when` beyond key, op, value),
        # do NOT cut an over-long text to fit, and do NOT let one refused op leave the others
        # applied: the whole list is void. An add_transition with no description gets the code text
        # `Go to <target_state>` (the schema asks for the description, so this is the fallback for a
        # provider that does not enforce it; without it the probe's first run ended in the same
        # refusal on 8 of 8 cells), and an edge the ops do not name is never rewritten.
        edge: dict[str, Any] = {
            "from_state": source,
            "target_state": target,
            "description": op.get("description", "").strip() or f"Go to {target}",
        }
        when = op.get("when")
        if when and any(str(v).strip() for v in when.values()):
            edge["when"] = dict(when)
        new_gate = _gate_key(edge.get("when"))
        # DECISION plan-2026-12-02T201646-fbd481b2/D-001
        # An add_transition of an edge that already exists (same ends, same gate as _gate_key
        # compares it) is a reported no-op: the end state it asks for already holds, so it voids
        # nothing and is named to the user as already in the draft. A different gate between the
        # same two states is a NEW edge and is added, not a duplicate. Do NOT widen this no-op to
        # any refusal (an unknown state, an edge to a missing state, a remove_state of a state
        # that never existed: those stay refusals that void the whole list, D-017 and D-003 of
        # plan 276ef57a), and do NOT drop it silently (it is listed in `already`).
        if any(
            (t.get("from_state"), t.get("target_state"), _gate_key(t.get("when")))
            == (source, target, new_gate)
            for t in edges
        ):
            return _Already(
                f"{label}: the edge from '{_plain(source)}' to '{_plain(target)}' with "
                "that gate is already in the FSM; not added again"
            )
        # DECISION plan-2026-11-30T235344-030aea07/D-021
        # Edge order inside a state is the priority order, and a retry edge (a self-loop or an
        # ungated edge) must stay LAST: the first live 27b chat (step 13) lost an "add a state
        # after X" edit three times because the new gated edge was appended behind the old retry
        # loop, which the checker then called a shadowing edge. A gated edge that is not itself a
        # fallback goes in front of the first fallback of its source state. Do NOT sort the whole
        # list or reorder edges the ops do not name.
        added.setdefault((source, target), i)
        if "when" in edge and target != source:
            at = next(
                (
                    n
                    for n, t in enumerate(edges)
                    if t.get("from_state") == source
                    and (t.get("target_state") == source or "when" not in t)
                ),
                len(edges),
            )
            edges.insert(at, edge)
        else:
            edges.append(edge)
        return None

    def _remove_transition(
        self, work: dict[str, Any], op: dict[str, Any], label: str, added: _Added
    ) -> str | None:
        edges = work["transitions"]
        source, target = op["from_state"].strip(), op["target_state"].strip()
        # The closed-list rule of D-017 (the anchor above), applied to the order of two ops
        # (plan fbd481b2, step 7.1; no new anchor token, the rule is that anchor's):
        # `remove_transition` removes EVERY edge between the two states, so one that follows an
        # op of the same list that ADDED an edge between them would remove that edge too and
        # leave the state with no way out; the lane then accepted the version after two repair
        # rounds spent on the hollow state. The whole list is void like any refusal and the line
        # names the order (remove first, then add). Do NOT make the remove spare the new edge
        # (the model said remove the pair), and do NOT refuse the remove of an edge that was
        # only a reported no-op (`already`: nothing was added).
        if (source, target) in added:
            return (
                f"{label}: the edge from '{_plain(source)}' to '{_plain(target)}' was added "
                f"by op #{added[(source, target)]} of this list, and remove_transition "
                "removes every edge between the two states, the new one too; put the "
                "remove_transition BEFORE the add_transition"
            )
        kept = [
            t
            for t in edges
            if not (t.get("from_state") == source and t.get("target_state") == target)
        ]
        if len(kept) == len(edges):
            return f"{label}: there is no edge from '{_plain(source)}' to '{_plain(target)}'"
        work["transitions"] = kept
        return None

    def _set_initial_state(
        self, work: dict[str, Any], op: dict[str, Any], label: str
    ) -> str | None:
        states = work["states"]
        state_id = op["state_id"].strip()
        state = _state(work, state_id)
        if state is None:
            return f"{label}: state '{_plain(state_id)}' does not exist"
        states.remove(state)
        states.insert(0, state)
        return None


def _is_object_list(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(x, dict) for x in value)
