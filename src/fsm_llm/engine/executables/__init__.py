"""Executables by id: the protocol, the FSM-body adapter, the registry with template retention,
weighted aliases, the executable namespaces and the ``Runner``, the one host of resumable runs
(``runner.py``: start, resume, notify, publish, load).

Imported by name (``from fsm_llm.engine.executables import ExecutableRegistry``);
``import fsm_llm`` loads none of it, and ``fsm_llm.engine.api`` and the engine packages below it
import none of it (an import contract). It imports no extension package: a package declares its
built-ins through the ``executable_sources`` namespace. The tool mount (``ToolExecutable``,
``ToolMount``) is imported by module, ``fsm_llm.engine.executables.primitives``, so this package
keeps its pinned module set.
"""

from .adapters import FsmBodyExecutable, FsmInstance
from .aliases import AliasSpec, is_template_identity, make_alias, pick_route
from .code_backed import CodeBackedExecutable, CodeBackedInstance
from .namespaces import EXECUTABLE_KINDS, EXECUTABLE_SOURCES, adapter_for
from .protocol import (
    DEFAULT_EXECUTABLE_MAX_STEPS,
    Executable,
    ExecutableCollisionError,
    ExecutableError,
    ExecutableEvictedError,
    ExecutableKindError,
    ExecutableNotFoundError,
    Instance,
)
from .registry import (
    MAX_DOCUMENT_BYTES,
    MAX_RETAINED_TEMPLATES,
    ExecutableRegistry,
    ReloadReport,
)
from .resolution import Resolution
from .run_outcome import RunHeldError
from .runner import Runner

__all__ = [
    "DEFAULT_EXECUTABLE_MAX_STEPS",
    "EXECUTABLE_KINDS",
    "EXECUTABLE_SOURCES",
    "MAX_DOCUMENT_BYTES",
    "MAX_RETAINED_TEMPLATES",
    "AliasSpec",
    "CodeBackedExecutable",
    "CodeBackedInstance",
    "Executable",
    "ExecutableCollisionError",
    "ExecutableError",
    "ExecutableEvictedError",
    "ExecutableKindError",
    "ExecutableNotFoundError",
    "ExecutableRegistry",
    "FsmBodyExecutable",
    "FsmInstance",
    "Instance",
    "ReloadReport",
    "Resolution",
    "RunHeldError",
    "Runner",
    "adapter_for",
    "is_template_identity",
    "make_alias",
    "pick_route",
]
