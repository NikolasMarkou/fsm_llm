"""Reading a workflow file, and the child environment of the subprocess tests."""

from __future__ import annotations

import os
from typing import Any

import yaml


def load_workflow(text: str) -> dict[str, Any]:
    """`yaml.safe_load`, with the key `on` (which PyYAML reads as `True`) put back."""
    data = yaml.safe_load(text)
    assert isinstance(data, dict), "the workflow is not a mapping"
    if True in data:
        data["on"] = data.pop(True)
    return data


def passthrough_env() -> dict[str, str]:
    """The variables a hand-built child environment keeps (`SYSTEMROOT`, when set)."""
    value = os.environ.get("SYSTEMROOT")
    return {"SYSTEMROOT": value} if value else {}
