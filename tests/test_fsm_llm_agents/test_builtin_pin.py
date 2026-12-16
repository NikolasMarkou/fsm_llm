"""The built-in executables a default registry serves, pinned (plan 156336e1 step 3.1, D-003).

The ids in order, and for every ``pattern`` row its contract, requires, capabilities, template
identity and the monitor's launchable answer, plus the rows of ``InstanceManager.agent_types()``.
A change is a recorded decision, never a side effect of a refactor of the classes behind the ids.
The identity format is part of the identity of a code-backed row; the pin was recorded with the
placeholder value below. Regenerate with ``python -m tests.test_fsm_llm_agents.test_builtin_pin --write``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import fsm_llm.agents  # noqa: F401  (registers the sources)
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.monitor.instance_manager import agent as agent_mod
from tests.test_fsm_llm_monitor.support import _manager

PIN = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "executables"
    / "builtin_pin.json"
)
_IDENTITY_FORMAT = "pin"


def snapshot() -> dict[str, Any]:
    with mock.patch(
        "fsm_llm.engine.executables.code_backed.IDENTITY_FORMAT", _IDENTITY_FORMAT
    ):
        registry = ExecutableRegistry()
        registry.load_sources()
        served = list(registry.list())
        rows = [
            {
                "id": e.id,
                "contract": e.contract.model_dump(mode="json"),
                "requires": e.requires.model_dump(mode="json"),
                "capabilities": sorted(
                    str(getattr(c, "value", c)) for c in e.capabilities
                ),
                "template_identity": e.template_identity,
                "launchable": agent_mod._launchable(e),
            }
            for e in served
            if e.kind == "pattern"
        ]
        return {
            "order": [e.id for e in served],
            "patterns": rows,
            "agent_types": json.loads(
                json.dumps(_manager().agent_types(), default=str, sort_keys=True)
            ),
        }


def test_the_served_built_ins_are_the_pinned_ones() -> None:
    assert snapshot() == json.loads(PIN.read_text(encoding="utf-8"))


if __name__ == "__main__":
    if sys.argv[1:] == ["--write"]:
        PIN.write_text(
            json.dumps(snapshot(), indent=1, sort_keys=True) + "\n", encoding="utf-8"
        )
