"""FSM definition verification: the validator, the upgrade rewrite and the flow analyses.

This package re-exports the public names of the validator (the one import surface, ``from
fsm_llm.core.verify import FSMValidator``); a private helper is imported from its defining
module, and the console script entry points ``main`` and ``main_cli`` are in ``cli``. The
flow analyses are imported by name from ``fsm_llm.core.verify.flow``.

Modules: ``result`` (``FSMValidationResult``), ``validator`` (``FSMValidator`` and
``validate_fsm_from_file``), ``structure`` (``StructureMixin``: the structure, key and kind
checks), ``graph`` (``GraphMixin``: complexity, cycles, paths), ``upgrade``
(``upgrade_fsm_file``, ``UpgradeResult``), ``cli``, ``flow``, ``check`` (``check_fsm``,
``check_executable`` and ``CheckReport``), ``roles`` and ``role_file`` (role rules and the
role file) and ``executable``, ``executable_pattern`` and ``executable_workflow`` (the load
sequence of an executable envelope: lazy, imported by name, never re-exported here).
"""

from .result import FSMValidationResult
from .upgrade import UpgradeResult, upgrade_fsm_file
from .validator import FSMValidator, validate_fsm_from_file

__all__ = [
    "FSMValidationResult",
    "FSMValidator",
    "UpgradeResult",
    "upgrade_fsm_file",
    "validate_fsm_from_file",
]
