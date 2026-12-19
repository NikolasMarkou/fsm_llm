"""A role on an ``llm`` state (Tier A over the llm kind, plan 2026-12-18 D-006).

An ``llm`` state may wear a role: its ``persona`` and ``instructions`` are a ``<role>`` section of
its one call, and its ``model`` is the connection that serves it. The section is the one Pass 2
renders, so a role reads the same to a model on either kind. A role-free definition sends the bytes
``test_llm_state.py`` pins.
"""

from __future__ import annotations

from typing import Any

import pytest

from fsm_llm import API, RoleCatalog
from tests.test_fsm_llm.test_llm_state import (
    _SYSTEM,
    _ScriptedLLM,
    _start,
    _to_call_model,
    _tool_fsm,
    _tool_runner,
    tool_call_reply,
)

_ROLE_SECTION = (
    "<role>\n"
    "<role_persona>\n"
    "A careful helper\n"
    "</role_persona>\n"
    "<role_instructions>\n"
    "Answer in one line.\n"
    "</role_instructions>\n"
    "</role>"
)


def _fsm() -> dict[str, Any]:
    """``_tool_fsm`` with the llm state wearing role ``r`` and a roles table."""
    fsm = _tool_fsm(instructions=_SYSTEM)
    fsm["states"]["call_model"]["role"] = "r"
    fsm["roles"] = {
        "r": {
            "model": "conn",
            "persona": "A careful helper",
            "instructions": "Answer in one line.",
        }
    }
    return fsm


def test_a_role_that_offers_none_of_the_functions_refuses_the_turn():
    from fsm_llm.core.definitions.errors import LLMResponseError
    from fsm_llm.tools import ToolRegistry
    from tests.test_fsm_llm.test_llm_state import _tool_fsm

    tools = ToolRegistry()
    tools.register_function(lambda a, b: a + b, name="add", description="Add")
    tools.register_function(lambda w: w, name="lookup", description="Lookup")
    base = _ScriptedLLM(tool_call_reply(("add", {"a": 1, "b": 2})))
    fsm = _tool_fsm(instructions="Call a tool.")
    fsm["states"]["call_model"]["llm"] = {
        "functions": ["add"],
        "instructions": "Call a tool.",
    }
    fsm["states"]["call_model"]["role"] = "r"
    fsm["roles"] = {"r": {"tools": ["lookup"]}}
    api = API.from_definition(
        fsm, llm_interface=base, roles=RoleCatalog({}, tools=tools)
    )
    api.register_handler(_tool_runner())
    conv_id = _start(api)
    _to_call_model(api, conv_id)
    with pytest.raises(LLMResponseError, match="offers none of them"):
        api.advance(conv_id)
