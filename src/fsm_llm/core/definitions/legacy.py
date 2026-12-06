"""The one renamed state field of definition version 5.0, and what reads a 4.x spelling of it.

A leaf of ``core.definitions``: it imports only ``schema`` (the version parser) and never logs.
Plan 31d45e86 (One Graph v3), D-021: the state field ``completion`` is ``llm`` since definition
version 5.0 (the kind is ``llm`` too, ``core.state_kinds``). ``fsm_llm`` reads no old shape
(D-011) with this one exception, which the owner plan allows for plain FSM files: an upgrade
step in the reader.

Interface contract:

- ``REMOVED_STATE_FIELDS``: ``{old name: new name}`` of the state fields renamed at 5.0.
- ``rename_removed_state_fields(data)``: ``data`` is a raw definition dict. Returns a COPY whose
  states hold the new name where they held the old one (key order of each state kept), or
  ``data`` itself when no state holds an old name. Raises ``ValueError`` when one state holds
  both spellings. Never mutates ``data``. This is the structural transform that
  ``fsm-llm-validate --upgrade`` applies (``core.verify.upgrade``).
- ``read_older_definition(data)``: the READER step, run by ``FSMDefinition`` before validation.
  It applies ``rename_removed_state_fields`` only when the dict declares an explicit
  ``version`` that parses and is below 5.0; an omitted version means the default (5.0) and a
  version that does not parse is unknown, so both leave the old name in place for the state
  model to refuse. Raises ``ValueError`` as above.
- ``removed_state_field_problem(data)``: the refusal text for a state dict that still holds a
  removed name, else ``None``; called by ``State`` for every state the reader did not rewrite.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .schema import parse_version

__all__ = [
    "REMOVED_STATE_FIELDS",
    "read_older_definition",
    "removed_state_field_problem",
    "rename_removed_state_fields",
]

REMOVED_STATE_FIELDS: dict[str, str] = {"completion": "llm"}

_RENAMED_AT = (5, 0)


def removed_state_field_problem(data: Any) -> str | None:
    """The refusal for a state mapping that holds a removed field name, else ``None``."""
    if not isinstance(data, Mapping):
        return None
    for old, new in REMOVED_STATE_FIELDS.items():
        if old in data:
            return (
                f"the state field '{old}' was renamed '{new}' in definition version "
                f"{_RENAMED_AT[0]}.{_RENAMED_AT[1]}; write '{new}', or run "
                "`fsm-llm-validate --upgrade FILE` on a file that declares an older version"
            )
    return None


def rename_removed_state_fields(data: dict[str, Any]) -> dict[str, Any]:
    """A copy of ``data`` with every removed state field renamed (``data`` itself if none)."""
    states = data.get("states")
    if not isinstance(states, dict):
        return data
    renamed: dict[str, Any] = {}
    for state_id, state in states.items():
        if not isinstance(state, dict) or not any(
            old in state for old in REMOVED_STATE_FIELDS
        ):
            continue
        for old, new in REMOVED_STATE_FIELDS.items():
            if old in state and new in state:
                raise ValueError(
                    f"state '{state_id}' declares both '{old}' and '{new}'; '{old}' is "
                    f"the old name of '{new}'"
                )
        renamed[state_id] = {
            REMOVED_STATE_FIELDS.get(key, key): value for key, value in state.items()
        }
    if not renamed:
        return data
    return {**data, "states": {**states, **renamed}}


def read_older_definition(data: dict[str, Any]) -> dict[str, Any]:
    """The reader step: rename the removed state fields of a definition that declares 4.x."""
    declared = parse_version(data.get("version")) if "version" in data else None
    if declared is None or declared >= _RENAMED_AT:
        return data
    return rename_removed_state_fields(data)
