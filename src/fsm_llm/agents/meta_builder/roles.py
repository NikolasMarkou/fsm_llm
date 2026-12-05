"""The safety core of a model-written role (plan 32019baf step 28, D-018, D-019).

A builder writes roles only when the OPERATOR enabled them: ``MetaBuilderAgent(roles=)`` is a
names-only ``RoleFacts`` and never a reply or a request field; with it off a reply's ``roles`` is
ignored like any unknown key. This module is the one place where model-proposed role text becomes a
role of the document: pure functions, no builder, no model call, no I/O (rules in
``docs/agents_in_fsm.md`` "The builders").

Interface contract:

- ``check_role_name(name) -> str``: the stripped name when it is a role NAME (the loader's rule),
  else ``BuilderError``. Defined in ``meta_builders/fsm.py`` and re-exported here.
- ``compile_role(spec, facts) -> (role | None, errors)``: ``spec`` is ONE role as a mapping with the
  keys ``name``, ``persona``, ``instructions``, ``model`` and ``context_scope`` (``{"read_keys":
  [...]}``; ``None`` or ``""`` is unset); ``facts`` the operator's ``RoleFacts`` (``None``: roles
  are off, every role is refused). ``role`` is the plain dict for ``FSMDefinition.roles[name]`` with
  the set fields only, or ``None`` when ANY line was refused (a half role is never written);
  ``errors`` name the role and none is dropped silently. Never raises for a spec of any shape; a
  MALFORMED ``facts`` raises ``ValueError`` from ``read_facts``.
- ``compile_roles(specs, facts) -> (roles, errors)``: the reply's list, in reply order; only the
  first ``MAX_ROLES`` are read (the rest are one refusal line) and a name defined twice refuses
  the second.

Refused, each as an error line and never repaired silently: a bad or repeated name; a key outside
``ROLE_SPEC_FIELDS`` (``tools``, ``approval`` and ``max_seconds`` are call-only and never offered);
a ``model`` that is not a connection of the facts (a provider id, a typo or an invented name never
reaches the document); a ``read_keys`` entry that fails ``check_context_key`` or too many of them;
a ``persona`` or ``instructions`` over the loader's cap or holding a control, format or ANSI
character other than ``\\n`` and ``\\t`` (refused, not cut or stripped); a value of the wrong type.

The result is checked once more by the loader's own ``Role`` model. G5 (``roles-set`` and
``role-set``) and V7 are untouched: the builder is an operator tool and its document is never
model-origin.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import ValidationError

from fsm_llm.agents.constants import MetaDefaults
from fsm_llm.agents.exceptions import BuilderError
from fsm_llm.agents.meta_builders.fsm import check_context_key, check_role_name
from fsm_llm.core.definitions.role import Role
from fsm_llm.core.verify.roles import RoleFacts, read_facts
from fsm_llm.text import strip_unsafe_text

__all__ = [
    "ROLE_SPEC_FIELDS",
    "check_role_name",
    "compile_role",
    "compile_roles",
]

#: The keys of one role a reply may write; anything else is refused.
ROLE_SPEC_FIELDS = ("name", "persona", "instructions", "model", "context_scope")
_NAMES_SHOWN = 8  # how many names a refusal line lists
_SHOWN_CHARS = 64  # how much of a model-written name or key a line quotes


def _shown(value: object) -> str:
    """``value`` as text a message may carry: ``repr`` (control characters escaped), cut."""
    return repr(str(value)[:_SHOWN_CHARS])


def _text(
    label: str, field: str, value: object, cap: int, errors: list[str]
) -> str | None:
    """One role text: stripped, ``None`` when unset, else refused (wrong type, over *cap*,
    control characters) with a line appended to *errors*."""
    if value is None:
        return None
    if not isinstance(value, str):
        errors.append(f"{label} {field} must be text")
        return None
    text = value.strip()
    if not text:
        return None
    if len(text) > cap:
        errors.append(f"{label} {field} is over {cap} characters")
        return None
    # DECISION plan-2026-12-04T145454-32019baf/D-018
    # a role text with a control, format or ANSI character is REFUSED with an
    # error line, never cleaned. Do NOT swap this for `text = strip_unsafe_text(...)`: the document
    # would hold text the model did not write and the repair loop could not correct.
    if strip_unsafe_text(text, multiline=True) != text:
        errors.append(
            f"{label} {field} holds control characters; write plain text "
            "(they are refused, not removed)"
        )
        return None
    return text


def _model(
    label: str, value: object, facts: RoleFacts, errors: list[str]
) -> str | None:
    """``model``: a connection of the operator's facts, else a refusal line."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        errors.append(f"{label} model must be text")
        return None
    name = value.strip()
    if name in facts.connections:
        return name
    shown = ", ".join(facts.connections[:_NAMES_SHOWN])
    errors.append(
        f"{label} model {_shown(name)} is not a connection the operator allows "
        f"({shown or 'none are given'}); leave model out or use one of those names"
    )
    return None


def _scope(label: str, value: object, errors: list[str]) -> dict[str, Any] | None:
    """``context_scope``: only ``read_keys``, each through ``check_context_key``."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        errors.append(f"{label} context_scope must be an object with read_keys")
        return None
    extra = [k for k in value if k != "read_keys"]
    if extra:
        errors.append(
            f"{label} context_scope may hold read_keys only (refused: "
            f"{', '.join(_shown(k) for k in extra[:_NAMES_SHOWN])})"
        )
    keys = value.get("read_keys")
    if keys is None or keys == []:
        return None
    if not isinstance(keys, (list, tuple)):
        errors.append(f"{label} read_keys must be a list of key names")
        return None
    if len(keys) > MetaDefaults.MAX_ROLE_READ_KEYS:
        errors.append(
            f"{label} read_keys has {len(keys)} entries; at most "
            f"{MetaDefaults.MAX_ROLE_READ_KEYS} are allowed"
        )
        return None
    checked: list[str] = []
    for key in keys:
        try:
            checked.append(check_context_key(key))
        except BuilderError as e:
            errors.append(f"{label} read_keys: {e}")
    return {"read_keys": list(dict.fromkeys(checked))} if checked else None


def compile_role(
    spec: object, facts: RoleFacts | None
) -> tuple[dict[str, Any] | None, list[str]]:
    """One role spec to the dict of ``roles[name]``, and the refusal lines (see the contract)."""
    if facts is None:
        return None, ["Roles are not enabled for this builder; no role is written"]
    allowed = read_facts(facts)
    if not isinstance(spec, Mapping):
        return None, ["A role must be an object with a name"]
    try:
        name = check_role_name(spec.get("name"))
    except BuilderError as e:
        return None, [str(e)]
    label = f"Role '{name}'"
    errors: list[str] = []
    unknown = [k for k in spec if k not in ROLE_SPEC_FIELDS]
    if unknown:
        errors.append(
            f"{label} may set {', '.join(ROLE_SPEC_FIELDS[1:])} only "
            f"(refused: {', '.join(_shown(k) for k in unknown[:_NAMES_SHOWN])})"
        )
    fields = {
        "persona": _text(
            label,
            "persona",
            spec.get("persona"),
            MetaDefaults.MAX_ROLE_PERSONA_CHARS,
            errors,
        ),
        "instructions": _text(
            label,
            "instructions",
            spec.get("instructions"),
            MetaDefaults.MAX_ROLE_INSTRUCTIONS_CHARS,
            errors,
        ),
        "model": _model(label, spec.get("model"), allowed, errors),
        "context_scope": _scope(label, spec.get("context_scope"), errors),
    }
    role = {k: v for k, v in fields.items() if v is not None}
    if not errors:
        try:
            Role.model_validate(role)  # the loader's own judgement, as the last word
        except ValidationError as e:
            errors.extend(
                f"{label} {'.'.join(str(p) for p in item['loc'])}: {item['msg']}"
                for item in e.errors()
            )
    return (None, errors) if errors else (role, [])


def compile_roles(
    specs: Iterable[object], facts: RoleFacts | None
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """The ``roles`` table of a reply's role list, and the refusal lines (see the contract)."""
    items = list(specs)
    if facts is None:
        return {}, (
            ["Roles are not enabled for this builder; no role is written"]
            if items
            else []
        )
    roles: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    seen: set[str] = set()
    for spec in items[: MetaDefaults.MAX_ROLES]:
        name = spec.get("name") if isinstance(spec, Mapping) else None
        try:
            name = check_role_name(name)
        except BuilderError as e:
            errors.append(str(e))
            continue
        if name in seen:
            errors.append(f"Role '{name}' is defined twice; only the first is read")
            continue
        seen.add(name)
        role, found = compile_role(spec, facts)
        errors.extend(found)
        if role is not None:
            roles[name] = role
    if len(items) > MetaDefaults.MAX_ROLES:
        errors.append(
            f"The reply defines {len(items)} roles; at most {MetaDefaults.MAX_ROLES} are "
            "allowed and the rest are refused"
        )
    return roles, errors
