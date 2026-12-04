"""The role rules of ``check_fsm``: what a ``roles`` table says that no state uses.

Layer ``core`` (plan 32019baf, step 6; design record ``docs/agents_in_fsm.md``). The loader
(``core.definitions.role.role_problem``) refuses a role that is WRONG; the rules here report a
role that is merely PROBABLY a mistake, as warnings of ``check_fsm``. They live in a module of
their own, beside ``check.py`` and never inside ``FSMValidator.validate()`` (which is never
stricter than the loader). The catalog rules (a connection, a tool or an approval the host does
not have) join this module later (step 8); they read the facts of a host catalog duck-typed,
because core imports nothing above it.

Interface contract:

- ``unused_role_findings(definition) -> list[CheckFinding]``: ``definition`` is a LOADED
  ``FSMDefinition`` (read by ``getattr``: ``roles`` and ``states``). One warning per entry of
  ``roles`` that no state names, in table order, ``state`` empty (a defect of the document, not
  of a state). A definition with no ``roles`` table gives ``[]``, so a definition that declares
  none is checked exactly as before. Repairable: each finding carries its own ``fix``. Never
  raises on a loaded definition.
"""

from __future__ import annotations

from typing import Any

from .check import CheckFinding

__all__ = ["unused_role_findings"]


def unused_role_findings(definition: Any) -> list[CheckFinding]:
    """``unused-role``: an entry of ``roles`` that no state names with ``role``.

    See the module contract. It is a warning and not an error: the loader accepts the table
    (a role may be written ahead of the state that will wear it), and the entry does nothing
    until a state names it. The role name is a loader-checked ASCII identifier, so it is safe
    to quote in the message.
    """
    roles = getattr(definition, "roles", None) or {}
    if not roles:
        return []
    named = {
        getattr(state, "role", None)
        for state in getattr(definition, "states", {}).values()
    }
    return [
        CheckFinding(
            "warning",
            "unused-role",
            "",
            f"role '{name}' is defined in roles and no state names it, so it changes nothing",
            f"set role to '{name}' on the state that should wear it, or delete '{name}' "
            "from roles",
        )
        for name in roles
        if name not in named
    ]
