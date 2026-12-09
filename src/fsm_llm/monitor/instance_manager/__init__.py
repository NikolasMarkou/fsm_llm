"""Instance manager for fsm_llm.monitor.

Manages multiple concurrent FSM, workflow, and agent instances with
per-instance event collection and lifecycle management.

``manager`` holds ``InstanceManager`` (the constructor); its methods are in
the mixins ``snapshots``, ``fsm``, ``workflow``, ``agent`` and ``lifecycle``.
``managed`` holds the per-instance records, ``handlers`` the observer
handlers, ``registry`` and ``roles`` what the command line flags build,
``workflow_presets`` and ``examples`` the presets, and ``surface`` the
declarations for mypy. A private name is imported from its defining module,
and a patch aims at the module that performs the lookup (for example
``fsm_llm.monitor.instance_manager.lifecycle.logger``), never at this
package.
"""

from .examples import (
    find_examples_dir,
    load_preset_json,
    read_json_file,
    validate_preset_id,
)
from .handlers import (
    monitor_handlers_on,
    register_monitor_handlers,
    unregister_monitor_handlers,
)
from .managed import ManagedAgent, ManagedFSM, ManagedInstance, ManagedWorkflow
from .manager import InstanceManager
from .snapshots import snapshot_from_api

__all__ = [
    "InstanceManager",
    "ManagedAgent",
    "ManagedFSM",
    "ManagedInstance",
    "ManagedWorkflow",
    "find_examples_dir",
    "load_preset_json",
    "monitor_handlers_on",
    "read_json_file",
    "register_monitor_handlers",
    "snapshot_from_api",
    "unregister_monitor_handlers",
    "validate_preset_id",
]
