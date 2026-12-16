"""The artifact profiles of the meta-builder: the FSM builder and the document profiles.

Modules: ``fsm`` (``FSMArtifactBuilder``, an FSM built piece by piece) and ``executables`` (the
workflow and agent profiles: a compact spec compiled to a checked executable document, and the
``Draft`` record every assembly returns).

This package re-exports ``FSMArtifactBuilder``. A patch aims at the module that performs the
lookup (``fsm_llm.agents.meta_builders.executables.check_document``), never at the package, and a
loguru record is named after its module.
"""

from __future__ import annotations

from .fsm import FSMArtifactBuilder

__all__ = ["FSMArtifactBuilder"]
