"""A saved document read back as the builder's compact spec: ``decompile(kind, document)``.

A saved FSM, workflow or agent holds the COMPILED form, but the build and refine loop shows a
model the compact spec the builder writes (``_FSMSpec``, ``_WorkflowSpec``, ``_AgentSpec`` in
``agents/meta_builder/specs.py``): a model shown its own spec revises it consistently, a model
shown the compiled form does not. Editing a saved document therefore needs the way back, by code
and with no model. ``decompile_read`` reads the spec; this module checks that it compiles back.

Interface contract
------------------
``decompile(kind, document, *, registry=None, roles=None) -> Decompiled``
  ``kind`` is ``fsm``, ``workflow`` or ``agent`` (an ``ArtifactType`` is accepted); ``document``
  is anything and is never changed. ``registry`` is the ``ExecutableRegistry`` whose executables a
  workflow step may run and an agent may extend (``None``: the built-ins, loaded once per
  process); it is not read for an FSM. ``roles`` is the operator's names-only ``RoleFacts``: only
  with it can an FSM that holds ``roles`` or ``state.role`` open editable. Never raises: a document
  the builder cannot edit is a ``Decompiled`` with ``editable`` false and the reason in words.
``spec_matches(kind, spec, document, *, registry=None, roles=None) -> bool``
  true when ``spec`` (text or dict), compiled through the real assembly, gives ``document``
  (compared as for ``editable``). It proves that a spec KEPT beside a document (a design file
  stores both) is that document's: a pair that does not match must not be edited from the spec.
  Never raises; anything unreadable is false.
``Decompiled``
  frozen. ``kind``; ``spec`` (a dict the spec models validate, ``{}`` when not editable, read-only);
  ``spec_text`` (indented JSON of the spec and nothing else, what ``refine`` shows the model; ``""``
  when not editable); ``editable``; ``editable_reason`` (``""``, else up to three reasons, each
  naming the part of the document, with every name from it defanged and capped).

The round-trip rule (what ``editable`` means)
---------------------------------------------
A document is editable when the spec read from it, compiled again through the REAL assembly
(``AssemblyMixin._assemble_parts``, the path the build judge uses, no model), gives back the
document, compared after normalization: what only code writes is not compared (the version, the
wrapper text of an FSM's per-key extraction, a gate's description, the id of a workflow or agent,
the closing sentence of an agent's task text), nor are edge whitespace of texts and the order of
states. Everything else is: states, edges, gates, priorities, field types, every text a person or
a model wrote and any field the builder never writes. A document that does not round trip opens
read-only and the reason names the first part that differs, so a refine can never silently drop
it. Do NOT widen ``editable`` by dropping a field from the comparison or by guessing a field the
spec cannot say (an edit would then change a saved document in a part nobody looked at), and do
NOT hand-write a second compiler here: the way forward is always the real assembly.

One refusal is not about content: a document (a workflow: only its spec) whose text or spec text
is over ``MetaDefaults.REFINE_ARTIFACT_CHARS`` is not editable (the refine prompt would CUT it silently
and the model would rewrite it with its tail missing).

Text of a document is untrusted: it appears only inside the JSON ``spec_text`` (newlines escaped
there, U+2028, U+2029 and U+0085 too, so no string can spell a prompt fence marker on a line of its
own) or, in a reason, through ``plain``.
"""

from __future__ import annotations

import copy
import functools
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from fsm_llm.agents.constants import MetaBuildOutcome, MetaDefaults
from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.meta_builder.assembly import AssemblyMixin
from fsm_llm.agents.meta_builders.executables import (
    AGENT_CLOSING,
    agent_bases,
    bases_lookup,
    default_registry,
    workflow_targets,
)
from fsm_llm.agents.meta_output import format_artifact_json
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry

from .checks import KINDS, plain
from .decompile_read import (
    entry_text,
    quote,
    read_agent,
    read_fsm,
    read_workflow,
)

__all__ = ["Decompiled", "decompile", "spec_matches", "spec_text"]

_REASON_COUNT = 3
_CODE_HEADER = ("id", "kind", "schema_version")
_REASON_CHARS = 600
_LINE_BREAKS = {
    chr(0x2028): "\\u2028",
    chr(0x2029): "\\u2029",
    chr(0x85): "\\u0085",
}


@dataclass(frozen=True)
class Decompiled:
    """The spec of one document and whether the builder can edit it; see the module contract."""

    kind: str
    spec: dict[str, Any]
    spec_text: str
    editable: bool
    editable_reason: str


def _refused(kind: str, reasons: list[str]) -> Decompiled:
    shown = reasons[:_REASON_COUNT]
    if len(reasons) > _REASON_COUNT:
        shown.append(f"and {len(reasons) - _REASON_COUNT} more")
    reason = "; ".join(shown)[:_REASON_CHARS]
    return Decompiled(kind, {}, "", False, reason or "it cannot be read")


@functools.cache
def _builtin_registry() -> ExecutableRegistry:
    return default_registry()


# --------------------------------------------------------------------------- the round trip


def _s(value: Any) -> Any:
    """``value`` stripped when it is text, ``""`` for None (the compile strips what a person wrote)."""
    return "" if value is None else value.strip() if isinstance(value, str) else value


def _loose(text: str) -> str:
    """An extraction text without its edge whitespace and trailing sentence marks (the compile
    adds a full stop to an unpunctuated text)."""
    return text.strip().rstrip(".!?;: ")


def _extraction(st: Mapping[str, Any]) -> dict[str, Any]:
    """NORM of the extraction of one state: the model's texts, and the per-key entries as
    ``[name, type]`` pairs (``None`` when the text sits at state level)."""
    entries = st.get("field_extractions") or []
    texts = [entry_text(e) for e in entries if isinstance(e, dict)]
    if st.get("extraction_instructions"):
        texts.append(str(st["extraction_instructions"]))
    pairs = [
        [e.get("field_name"), e.get("field_type")]
        for e in entries
        if isinstance(e, dict)
    ]
    return {
        "text": sorted({t for t in map(_loose, texts) if t}),
        "entries": pairs if entries else None,
    }


def _norm_edge(edge: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in edge.items() if k not in ("description", "conditions")}
    out["description"] = _s(edge.get("description"))
    out["conditions"] = [
        {
            **{k: v for k, v in cond.items() if k != "description"},
            "requires_context_keys": list(cond.get("requires_context_keys") or []),
        }
        for cond in edge.get("conditions") or []
    ]
    return out


def _norm_state(sid: str, st: Mapping[str, Any]) -> dict[str, Any]:
    derived = {"transitions", "field_extractions", "extraction_instructions", "id"}
    out = {k: v for k, v in st.items() if k not in derived}
    for field in ("description", "purpose", "response_instructions"):
        out[field] = _s(st.get(field))
    out["id"] = st.get("id", sid)
    out["required_context_keys"] = list(st.get("required_context_keys") or [])
    out["extraction"] = _extraction(st)
    out["transitions"] = [_norm_edge(e) for e in st.get("transitions") or []]
    return out


def _norm_fsm(doc: Mapping[str, Any]) -> dict[str, Any]:
    """NORM of an FSM document: no version, stripped texts, extraction as texts and entry pairs,
    gates without their description, states as a mapping (the order of states is not compared)."""
    out = {k: v for k, v in doc.items() if k not in ("version", "states")}
    for field in ("name", "description", "persona"):
        out[field] = _s(doc.get(field))
    out["states"] = {sid: _norm_state(sid, st) for sid, st in doc["states"].items()}
    if isinstance(
        doc.get("roles"), Mapping
    ):  # the compile strips the text of a role too
        out["roles"] = {
            name: {
                k: _s(v) if k in ("persona", "instructions") else v
                for k, v in r.items()
            }
            if isinstance(r, Mapping)
            else r
            for name, r in doc["roles"].items()
        }
    return out


def _relax_legacy(mine: dict[str, Any], rebuilt: dict[str, Any]) -> None:
    """A state of *mine* with no per-key entries (its extraction text sits at state level, or it has
    none) is rebuilt with one entry per key it collects; for such a state the texts are compared
    and the entry pairs are not.
    """
    for sid, st in mine["states"].items():
        other = rebuilt["states"].get(sid)
        if other is not None and st["extraction"]["entries"] is None:
            other["extraction"]["entries"] = None


def _norm_executable(doc: Mapping[str, Any]) -> dict[str, Any]:
    """NORM of a workflow or agent document: the id is the library's, the format header
    (``kind`` of 1.x, ``schema_version``) is code's, so are a workflow graph's copies of the
    name and description, and an agent's task text is compared without the closing sentence
    code appends."""
    out = copy.deepcopy(dict(doc))
    for field in _CODE_HEADER:
        out.pop(field, None)
    body = out.get("body")
    fsm = body.get("fsm") if isinstance(body, dict) else None
    if isinstance(fsm, dict):
        fsm.pop("name", None)
        fsm.pop("description", None)
    contract = out.get("contract")
    templates = contract.get("input_templates") if isinstance(contract, dict) else None
    if isinstance(templates, dict) and isinstance(templates.get("task"), str):
        task = templates["task"].rstrip()
        templates["task"] = task.removesuffix(AGENT_CLOSING).rstrip()
    return out


_ABSENT = object()


def _brief(value: Any) -> str:
    return (
        "nothing"
        if value is _ABSENT
        else plain(json.dumps(value, ensure_ascii=False), 50)
    )


def _difference(a: Any, b: Any, path: str = "") -> tuple[str, Any, Any] | None:
    """The first difference of two JSON values as ``(path, in a, in b)``, keys read in sorted
    order (so the answer does not depend on the order a file was written in)."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b), key=str):
            where = f"{path}.{key}" if path else str(key)
            if key not in a or key not in b:
                return where, a.get(key, _ABSENT), b.get(key, _ABSENT)
            found = _difference(a[key], b[key], where)
            if found:
                return found
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return path, a, b
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            found = _difference(x, y, f"{path}.{i}" if path else str(i))
            if found:
                return found
        return None
    return None if (a == b and type(a) is type(b)) else (path, a, b)


def _explain(found: tuple[str, Any, Any]) -> str:
    path, mine, rebuilt = found
    where = plain(path or "the document", 80)
    if rebuilt is _ABSENT:
        return f"it sets {where}, which the builder cannot write"
    if mine is _ABSENT:
        return f"it lacks {where}, which the builder always writes"
    return (
        f"{where} is {_brief(mine)} in the document and would be {_brief(rebuilt)} "
        "after an edit"
    )


def _rebuild(
    kind: str,
    spec: dict[str, Any],
    registry: ExecutableRegistry | None,
    roles: RoleFacts | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Compile ``spec`` through the real assembly: ``(document, assembly errors)``; the document
    is None when the spec is not even the right shape. The builder's own completeness errors
    (``validate_complete``) are not assembly errors: a document that does not check is still
    editable, and fixing it is the point."""
    atype = ArtifactType(kind)
    targets: Any = ()
    lookup = None
    if kind != "fsm":
        registry = _builtin_registry() if registry is None else registry
        targets = (
            workflow_targets(registry) if kind == "workflow" else agent_bases(registry)
        )
        lookup = bases_lookup(registry) if kind == "agent" else None
    builder = AssemblyMixin._create_builder(atype, targets, lookup)
    outcome, assembly_errors, _ = AssemblyMixin._assemble_parts(
        builder, atype, json.dumps(spec, ensure_ascii=False), roles
    )
    if outcome == MetaBuildOutcome.MALFORMED:
        return None, list(assembly_errors)
    return builder.to_dict(), list(assembly_errors)


def spec_text(spec: dict[str, Any]) -> str:
    """``spec`` as the builder stores its own text: indented JSON with the Unicode line breaks
    escaped, so a string of the spec can never start a line of the prompt it is shown in."""
    text = json.dumps(spec, indent=2, ensure_ascii=False)
    for char, escaped in _LINE_BREAKS.items():
        text = text.replace(char, escaped)
    return text


def _decompile(
    kind: str,
    document: Any,
    registry: ExecutableRegistry | None,
    roles: RoleFacts | None = None,
) -> Decompiled:
    if kind not in KINDS:
        return _refused(
            kind, [f"the kind {quote(kind)} is not one of {', '.join(KINDS)}"]
        )
    why: list[str] = []
    spec: dict[str, Any] | None
    if kind == "fsm":
        spec = read_fsm(document, why, roles)
    else:
        reg = _builtin_registry() if registry is None else registry
        if kind == "workflow":
            spec = read_workflow(document, {t.id for t in workflow_targets(reg)}, why)
        else:
            spec = read_agent(document, {t.id for t in agent_bases(reg)}, why)
    if spec is None:
        return _refused(kind, why)
    cap = MetaDefaults.REFINE_ARTIFACT_CHARS
    # a workflow graph is many times its spec and a revision shows the spec, never the graph
    size = 0 if kind == "workflow" else len(format_artifact_json(document))
    if size > cap:
        return _refused(
            kind,
            [
                f"the document is {size} characters and a revision shows at most {cap}, so an edit would cut its tail"
            ],
        )
    text = spec_text(spec)
    if len(text) > cap:
        return _refused(
            kind,
            [
                f"its spec is {len(text)} characters and a revision shows at most {cap}, so an edit would cut its tail"
            ],
        )
    rebuilt, errors = _rebuild(kind, spec, registry, roles)
    if rebuilt is None or errors:
        first = plain(errors[0], 200) if errors else "the spec has the wrong shape"
        return _refused(kind, [f"the spec read from it does not build: {first}"])
    if kind == "fsm":
        mine, again = _norm_fsm(document), _norm_fsm(rebuilt)
        _relax_legacy(mine, again)
    else:
        mine, again = _norm_executable(document), _norm_executable(rebuilt)
    found = _difference(mine, again)
    if found:
        return _refused(kind, [_explain(found)])
    return Decompiled(kind, spec, text, True, "")


def decompile(
    kind: str,
    document: Any,
    *,
    registry: ExecutableRegistry | None = None,
    roles: RoleFacts | None = None,
) -> Decompiled:
    """The compact spec of ``document`` and whether the builder can edit it; see the module
    contract. Never raises."""
    name = str(getattr(kind, "value", kind))
    try:
        return _decompile(name, document, registry, roles)
    except (
        Exception
    ) as e:  # a bug here must open a document read-only, never crash a chat
        return _refused(name, [f"it could not be read ({type(e).__name__})"])


def spec_matches(
    kind: str,
    spec: Any,
    document: Any,
    *,
    registry: ExecutableRegistry | None = None,
    roles: RoleFacts | None = None,
) -> bool:
    """Whether ``spec`` compiles to ``document``; see the module contract. Never raises."""
    name = str(getattr(kind, "value", kind))
    try:
        parsed = json.loads(spec) if isinstance(spec, str) else spec
        if name not in KINDS or not isinstance(parsed, dict):
            return False
        rebuilt, errors = _rebuild(name, parsed, registry, roles)
        if rebuilt is None or errors:
            return False
        if name == "fsm":
            mine, again = _norm_fsm(document), _norm_fsm(rebuilt)
            _relax_legacy(mine, again)
        else:
            mine, again = _norm_executable(document), _norm_executable(rebuilt)
        return _difference(mine, again) is None
    except (
        Exception
    ):  # a bug or a hostile pair must read as "does not match", never raise
        return False
