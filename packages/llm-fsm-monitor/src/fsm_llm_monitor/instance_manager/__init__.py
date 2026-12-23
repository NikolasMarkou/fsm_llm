"""Instance manager for fsm_llm_monitor.

``manager`` holds ``InstanceManager`` (the constructor); its methods are in
the mixins ``snapshots``, ``fsm``, ``agent``, ``lifecycle`` and ``pipeline``.
A private name is imported from its defining module, and a patch aims at the
module that performs the lookup (for example
``fsm_llm_monitor.instance_manager.lifecycle.logger``), never at this package.
"""

from .examples import (
    find_examples_dir,
    load_preset_json,
    read_json_file,
    validate_preset_id,
)
from .feed import LogFeed
from .managed import ManagedAgent, ManagedFSM, ManagedInstance
from .manager import InstanceManager
from .snapshots import snapshot_from_api

__all__ = [
    "InstanceManager",
    "LogFeed",
    "ManagedAgent",
    "ManagedFSM",
    "ManagedInstance",
    "find_examples_dir",
    "load_preset_json",
    "read_json_file",
    "snapshot_from_api",
    "validate_preset_id",
]
