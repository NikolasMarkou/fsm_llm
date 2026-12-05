"""The role file: the ONE data-only JSON format that names a host catalog without holding it.

Layer ``core`` (plan 32019baf, step 22, D-019; design record ``docs/agents_in_fsm.md``, section
"The role file"). The monitor (``--roles FILE``) and the builders (``--role-catalog FILE``) must
check a definition against a catalog and must hold no live connection, tool or approval, and a
request can never supply code (D-058 of plan 276ef57a). This file is DATA: it names connections,
tools and approvals, and for a connection says what a host needs to BUILD it (the monitor does;
the builders read the names only). Nothing in it is code and nothing in it authorizes anything.

Trust: the file is operator configuration, as trusted as the process environment. A connection
names WHICH environment variable carries its key (``api_key_env``) and WHERE requests go
(``api_base``), and the monitor sends that variable's value to that host; the format cannot limit
either. Never load a file from another party, and give ``--roles`` and ``--role-catalog`` only a path
the operator typed. A connection with ``api_base`` and no ``api_key_env`` leaves the key to litellm,
whose OpenAI-compatible path falls back to the ambient ``OPENAI_API_KEY`` (``docs/agents_in_fsm.md``,
"The role file").

Format (UTF-8 JSON object; every top-level key is optional; any other key is refused)::

    {
      "connections": {"<name>": {"model": "ollama_chat/qwen3.5:4b",
                                 "temperature": 0.2, "max_tokens": 800,
                                 "api_base": "http://localhost:11434",
                                 "api_key_env": "MY_PROVIDER_KEY"}},
      "tools":       {"<tool name>": {"requires_approval": false,
                                      "read_only": true, "open_world": false}},
      "approvals":   {"<name>": "flagged" | "policy" | "none"}
    }

- ``connections``: a name (``ROLE_NAME_PATTERN``, so a provider id is not a name) to a record
  with ``model`` (REQUIRED: the provider model id, one token, at most ``ROLE_FILE_MODEL_CHARS``)
  and the optional ``temperature`` (a finite number from 0 to 2), ``max_tokens`` (an integer from
  1 to ``ROLE_FILE_MAX_TOKENS``), ``api_base`` (an ``http`` or ``https`` URL with a host and no
  user, password, query or fragment) and ``api_key_env`` (the NAME of the environment variable
  that holds the key, ``[A-Za-z_][A-Za-z0-9_]*``; the key itself is NEVER in the file). Any other
  field, a credential-looking one included, is refused.
- ``tools``: a tool name (``ROLE_TOOL_NAME_PATTERN``) to its flags, as the facts shape of
  ``RoleCatalog.facts()``: ``requires_approval`` is REQUIRED (a boolean, so an omitted gate is
  never read as "no gate"); ``read_only`` and ``open_world`` are a boolean or null and default
  to null (unannotated, which the checker words as unannotated and never as safe). These entries
  are for CHECKING only: a file holds no tool body.
- ``approvals``: a name to one of the three modes of ``core.definitions.role``
  (``ROLE_APPROVAL_MODE_*``); an entry is for checking only. What a consumer can SERVE of these
  is its own rule (the monitor serves none that asks a human).
- A credential pasted into the file is refused by the rule that fits each place, all taken
  from the security package: a field NAME that is secret-looking (``is_forbidden_context_entry``,
  so ``api_key``, ``token``, ``password``, ``secret`` and their forms) at any level; an
  ``api_key_env`` value that has the SHAPE of a credential (the same decision, on the value);
  a ``model`` that starts with a published vendor key prefix (``security.shape_data``). The
  generic shape judge is NOT applied to ``model`` or ``api_base``: it flags real provider ids
  (``claude-sonnet-4-20250514``), so they are judged by structure (one token; a URL with no
  user, password, query or fragment). A key pasted into the path of an ``api_base`` or into a
  ``model`` with no known prefix is not detected: a limit, the file is operator-written. A
  refusal names the part and the rule and NEVER quotes a value; a field name is quoted only
  when it is short and plain.

Interface contract:

- ``read_role_file(path) -> RoleFile``: reads and validates the file. Every failure is ONE
  ``ValueError`` (``"role file: ..."``) naming the class of the problem, never the content and
  never the path: a missing path, a directory or other non-regular file, an unreadable file
  (the ``OSError`` class is named), a file over ``ROLE_FILE_MAX_BYTES``, bytes that are not
  UTF-8, JSON that does not parse (line and column only), a duplicate key at any depth, a
  ``NaN`` or infinite number, an integer of more than 4300 digits (Python's own limit, said in
  one line of this contract), a document nested too deeply, and every rule above.
- ``read_role_document(data) -> RoleFile``: the same rules over an already parsed value (a
  mapping; no file I/O, never mutates ``data``), for a caller that holds the JSON in memory.
- ``read_connection_records(data) -> dict[str, ConnectionRecord]``: the connection rules alone,
  over the value of the ``connections`` key. The monitor builds its interfaces from these
  records, so there is one definition of the format.
- ``RoleFile``: ``connections`` (read-only name to ``ConnectionRecord``, sorted by name) and
  ``facts`` (the ``RoleFacts`` of the same file, so a checker and a builder of interfaces read
  one parse). ``ConnectionRecord``: ``model``, ``temperature``, ``max_tokens``, ``api_base``,
  ``api_key_env`` (frozen; the unset optional ones are ``None``). Neither holds a key, only the
  NAME of the variable that does.

Imports only ``core`` and the kernel (``fsm_llm.constants``), never an interface or a registry.
"""

from __future__ import annotations

import json
import math
import os
import re
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from fsm_llm.constants import is_forbidden_context_entry
from fsm_llm.core.definitions.role import ROLE_NAME_PATTERN, ROLE_TOOL_NAME_PATTERN
from fsm_llm.security.shape_data import _CREDENTIAL_VALUE_PREFIXES

from .roles import RoleFacts, read_facts

__all__ = [
    "ROLE_FILE_MAX_BYTES",
    "ConnectionRecord",
    "RoleFile",
    "read_connection_records",
    "read_role_document",
    "read_role_file",
]

ROLE_FILE_MAX_BYTES = 256 * 1024  # a larger file is not a role file
ROLE_FILE_MAX_NAMES = 256  # per table: connections, tools, approvals
ROLE_FILE_MODEL_CHARS = 200
ROLE_FILE_API_BASE_CHARS = 2048
ROLE_FILE_MAX_TOKENS = 1_000_000
_ENV_NAME_CHARS = 128

_TOP_FIELDS = ("connections", "tools", "approvals")
_CONNECTION_FIELDS = ("model", "temperature", "max_tokens", "api_base", "api_key_env")
_TOOL_FIELDS = ("requires_approval", "read_only", "open_world")

_NAME = re.compile(ROLE_NAME_PATTERN)
_TOOL_NAME = re.compile(ROLE_TOOL_NAME_PATTERN)
_ENV_NAME = re.compile(rf"[A-Za-z_][A-Za-z0-9_]{{0,{_ENV_NAME_CHARS - 1}}}")
_ONE_TOKEN = re.compile(r"[^\s\x00-\x1f\x7f]+")
_PLAIN_FIELD = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]{0,39}")


@dataclass(frozen=True)
class ConnectionRecord:
    """What a host needs to build one connection (names and numbers; never a key)."""

    model: str
    temperature: float | None = None
    max_tokens: int | None = None
    api_base: str | None = None
    api_key_env: str | None = None


@dataclass(frozen=True)
class RoleFile:
    """The result of reading a role file (see the module contract)."""

    connections: Mapping[str, ConnectionRecord]
    facts: RoleFacts


class _RoleFileRefusal(ValueError):
    """The one refusal of a role file: a ``ValueError`` whose text is ``role file: ...``, one
    line, never a byte of the content. A subclass only so ``read_role_file`` can tell its own
    refusals (raised from inside ``json.loads``) from the ``ValueError`` of Python itself."""


def _bad(where: str, problem: str) -> ValueError:
    return _RoleFileRefusal(f"role file: {where} {problem}")


def _secret_shaped(value: str) -> bool:
    # the one secret decision of the security package; ``value_key`` is a name that is
    # neither forbidden by itself nor allow-listed, so the SHAPE of the value decides
    return is_forbidden_context_entry("value_key", value)


def _field(name: object) -> str:
    """A field name for a message: quoted when short and plain, else a placeholder (a name
    that is a pasted secret must not be echoed)."""
    if (
        isinstance(name, str)
        and _PLAIN_FIELD.fullmatch(name)
        and not _secret_shaped(name)
    ):
        return repr(name)
    return "<a field>"


def _unknown(where: str, key: object, value: object) -> ValueError:
    if isinstance(key, str) and is_forbidden_context_entry(key, value):
        return _bad(
            where,
            f"field {_field(key)} looks like an inline credential: a key is never "
            "written in the file (name the environment variable in 'api_key_env')",
        )
    return _bad(where, f"has the unknown field {_field(key)}")


def _mapping(value: object, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _bad(where, "must be an object")
    if len(value) > ROLE_FILE_MAX_NAMES:
        raise _bad(where, f"holds more than {ROLE_FILE_MAX_NAMES} entries")
    return value


def _text(value: object, where: str, limit: int) -> str:
    if not isinstance(value, str) or not value or len(value) > limit:
        raise _bad(where, f"must be a non-empty string of at most {limit} characters")
    if not _ONE_TOKEN.fullmatch(value):
        raise _bad(where, "must be one token with no space or control character")
    return value


def _model(value: object, where: str) -> str:
    text = _text(value, where, ROLE_FILE_MODEL_CHARS)
    if text.lower().startswith(_CREDENTIAL_VALUE_PREFIXES):
        raise _bad(where, "looks like a credential: a key is never written in the file")
    return text


def _api_base(value: object, where: str) -> str:
    text = _text(value, where, ROLE_FILE_API_BASE_CHARS)
    try:
        parts = urlsplit(text)
        parsed = (parts.scheme, parts.hostname, parts.username, parts.password)
    except ValueError:
        raise _bad(where, "is not a valid URL") from None
    if parsed[0] not in ("http", "https") or not parsed[1]:
        raise _bad(where, "must be an http or https URL with a host")
    if parsed[2] is not None or parsed[3] is not None or parts.query or parts.fragment:
        raise _bad(where, "must carry no user, password, query or fragment")
    return text


def _number(value: object, where: str, low: float, high: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise _bad(where, f"must be a finite number from {low:g} to {high:g}")
    return float(value)


def _record(name: str, raw: object) -> ConnectionRecord:
    where = f"connection '{name}'"
    fields = _mapping(raw, where)
    for key, value in fields.items():
        if key not in _CONNECTION_FIELDS:
            raise _unknown(where, key, value)
    if "model" not in fields:
        raise _bad(where, "lacks 'model'")
    temperature = fields.get("temperature")
    max_tokens = fields.get("max_tokens")
    api_key_env = fields.get("api_key_env")
    if max_tokens is not None and (
        not isinstance(max_tokens, int)
        or isinstance(max_tokens, bool)
        or not 1 <= max_tokens <= ROLE_FILE_MAX_TOKENS
    ):
        raise _bad(
            f"{where} 'max_tokens'",
            f"must be an integer from 1 to {ROLE_FILE_MAX_TOKENS}",
        )
    if api_key_env is not None and not (
        isinstance(api_key_env, str) and _ENV_NAME.fullmatch(api_key_env)
    ):
        raise _bad(
            f"{where} 'api_key_env'",
            "must be the NAME of an environment variable (letters, digits, underscore), "
            "never the key itself",
        )
    if api_key_env is not None and _secret_shaped(api_key_env):
        raise _bad(
            f"{where} 'api_key_env'",
            "looks like a credential: give the name of the variable that holds it",
        )
    return ConnectionRecord(
        model=_model(fields["model"], f"{where} 'model'"),
        temperature=None
        if temperature is None
        else _number(temperature, f"{where} 'temperature'", 0.0, 2.0),
        max_tokens=max_tokens,
        api_base=None
        if fields.get("api_base") is None
        else _api_base(fields["api_base"], f"{where} 'api_base'"),
        api_key_env=api_key_env,
    )


def read_connection_records(data: object) -> dict[str, ConnectionRecord]:
    """The records of the ``connections`` table, sorted by name (see the module contract)."""
    table = _mapping(data, "'connections'")
    records: dict[str, ConnectionRecord] = {}
    for name in sorted(table, key=str):
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise _bad(
                "a connection name",
                f"must match {ROLE_NAME_PATTERN} (a letter first, at most 64 characters, "
                "no '/' or ':', so a provider model id is not a name)",
            )
        records[name] = _record(name, table[name])
    return records


def _tool_facts(table: object) -> dict[str, dict[str, Any]]:
    tools: dict[str, dict[str, Any]] = {}
    entries = _mapping(table, "'tools'")
    for name in sorted(entries, key=str):
        if not isinstance(name, str) or not _TOOL_NAME.fullmatch(name):
            raise _bad("a tool name", f"must match {ROLE_TOOL_NAME_PATTERN}")
        where = f"tool '{name}'"
        flags = _mapping(entries[name], where)
        for key, value in flags.items():
            if key not in _TOOL_FIELDS:
                raise _unknown(where, key, value)
        if "requires_approval" not in flags:
            raise _bad(
                where, "lacks 'requires_approval' (an omitted gate is never 'no gate')"
            )
        tools[name] = {
            "requires_approval": flags["requires_approval"],
            "read_only": flags.get("read_only"),
            "open_world": flags.get("open_world"),
        }
    return tools


def _approval_facts(table: object) -> dict[str, Any]:
    approvals = _mapping(table, "'approvals'")
    for name in approvals:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise _bad("an approval name", f"must match {ROLE_NAME_PATTERN}")
    return {name: approvals[name] for name in sorted(approvals)}


def read_role_document(data: object) -> RoleFile:
    """Validate a parsed role file (see the module contract); never mutates *data*."""
    top = _mapping(data, "the document")
    for key, value in top.items():
        if key not in _TOP_FIELDS:
            raise _unknown("the document", key, value)
    records = read_connection_records(top.get("connections", {}))
    # the two tables are read outside the try: their refusals are already the one line
    tools = _tool_facts(top.get("tools", {}))
    approvals = _approval_facts(top.get("approvals", {}))
    try:
        facts = read_facts(
            {"connections": list(records), "tools": tools, "approvals": approvals}
        )
    except ValueError as exc:
        # the flag and mode rules are the facts normaliser's (one definition); its message
        # names the part and quotes only names this reader already validated
        raise _bad(
            "the tables", str(exc).removeprefix("role catalog facts: ")
        ) from None
    return RoleFile(MappingProxyType(records), facts)


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            raise _bad("the document", f"repeats the key {_field(key)}")
        found[key] = value
    return found


def _refuse_constant(_name: str) -> Any:
    raise _bad("the document", "holds a NaN or an infinite number")


def read_role_file(path: str | os.PathLike[str]) -> RoleFile:
    """Read and validate a role file (see the module contract)."""
    try:
        if not stat.S_ISREG(os.stat(path).st_mode):
            raise _bad("the path", "is not a regular file")
        with open(path, "rb") as handle:
            raw = handle.read(ROLE_FILE_MAX_BYTES + 1)
    except OSError as exc:
        raise _bad("the file", f"cannot be read ({type(exc).__name__})") from None
    if len(raw) > ROLE_FILE_MAX_BYTES:
        raise _bad("the file", f"is larger than {ROLE_FILE_MAX_BYTES} bytes")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _bad("the file", "is not UTF-8") from None
    try:
        data = json.loads(
            text, object_pairs_hook=_no_duplicates, parse_constant=_refuse_constant
        )
    except json.JSONDecodeError as exc:
        raise _bad(
            "the file", f"is not valid JSON (line {exc.lineno}, column {exc.colno})"
        ) from None
    except RecursionError:
        raise _bad("the document", "is nested too deeply") from None
    except _RoleFileRefusal:
        raise  # a duplicate key or a NaN: already the one line
    except ValueError:
        # Python's own limit on the digits of an integer (4300): its text is Python's, not the
        # one line of this contract, so it is replaced and never passed on
        raise _bad("the document", "holds a number too long to read") from None
    return read_role_document(data)
