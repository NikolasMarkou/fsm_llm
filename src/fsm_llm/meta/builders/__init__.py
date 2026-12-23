"""The artifact profiles of the meta-builder: ``fsm`` (``FSMArtifactBuilder``) and
``executables`` (the workflow and agent documents and the ``Draft`` record).

A patch aims at the module that performs the lookup
(``fsm_llm.meta.builders.executables.check_document``), never at the package.
"""

from __future__ import annotations

from .fsm import FSMArtifactBuilder

__all__ = ["FSMArtifactBuilder"]
