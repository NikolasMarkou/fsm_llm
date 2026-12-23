"""Executables by id: the protocol, the graph adapter, the registry and the ``Runner``.

Imported by name; ``import fsm_llm`` loads none of it. The tool mount is imported by
module, ``fsm_llm.engine.executables.primitives``, so this package keeps its pinned
module set.
"""

from .adapters import FsmInstance, GraphExecutable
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
    "FsmInstance",
    "GraphExecutable",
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
