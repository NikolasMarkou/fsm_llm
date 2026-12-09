"""Aliases the modules of the meta-builder agent share.

``_S`` (the FSM state names), ``_K`` (the context keys) and ``_TYPE_VALUES`` (the artifact type
values).
"""

from __future__ import annotations

from fsm_llm.agents.constants import MetaBuilderStates, MetaContextKeys
from fsm_llm.agents.definitions import ArtifactType

_S = MetaBuilderStates
_K = MetaContextKeys
_TYPE_VALUES = frozenset(t.value for t in ArtifactType)
