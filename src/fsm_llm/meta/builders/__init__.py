"""The artifact profiles of the meta-builder: ``fsm`` (the FSM document of a reply) and
``executables`` (the workflow and agent documents and the ``Draft`` record).

Nothing is re-exported: import a name from its defining module. A patch aims at the module
that performs the lookup (``fsm_llm.meta.builders.executables.check_document``).
"""

from __future__ import annotations

__all__: list[str] = []
