"""Every shipped example runs to its end against a model that answers nothing useful.

An example that calls a removed or renamed name, or builds a definition the loader
refuses, fails here. What a real model makes of it is ``scripts/eval_examples.py``.
"""

from __future__ import annotations

import os
import re
import runpy
import sys
from pathlib import Path
from typing import Any

import pytest
from litellm import ModelResponse

from fsm_llm.llm.providers import litellm as provider

pytestmark = pytest.mark.examples

_EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
_SCRIPTS = sorted(_EXAMPLES.glob("*/*/run*.py"))
#: What an example that catches every error prints of a call that was refused: the exit
#: code of such an example is still 0.
_CAUGHT = re.compile(
    r"^\s*(?:Fatal |Unexpected )?error: .*|.*unexpected keyword.*|.*has no attribute.*"
    r"|.*does not accept.*|.*does not take.*",
    re.IGNORECASE | re.MULTILINE,
)


def _reply(**call: Any) -> ModelResponse:
    text = "{}" if call.get("response_format") else "ok"
    message = {"role": "assistant", "content": text}
    return ModelResponse(
        choices=[{"index": 0, "finish_reason": "stop", "message": message}]
    )


async def _areply(**call: Any) -> ModelResponse:
    return _reply(**call)


@pytest.mark.parametrize(
    "script", _SCRIPTS, ids=lambda p: p.relative_to(_EXAMPLES).as_posix()
)
def test_the_example_runs_to_its_end(
    script: Path, monkeypatch: Any, capsys: Any, tmp_path: Path
) -> None:
    monkeypatch.setenv("LLM_MODEL", "ollama_chat/none")
    monkeypatch.setattr(os, "environ", os.environ.copy())  # an example may load a .env
    monkeypatch.setattr(provider, "completion", _reply)
    monkeypatch.setattr(provider, "acompletion", _areply)
    monkeypatch.setattr("builtins.input", lambda prompt="": "quit")
    monkeypatch.setattr(sys, "argv", [str(script)])
    monkeypatch.syspath_prepend(str(script.parent))
    monkeypatch.chdir(tmp_path)
    try:
        runpy.run_path(str(script), run_name="__main__")
    except SystemExit as stop:
        assert not stop.code
    printed = capsys.readouterr()
    said = printed.out + printed.err
    assert not _CAUGHT.findall(said), said[-2000:]
