"""A role on an ``llm`` state (Tier A over the llm kind)."""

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
    tool_call_reply,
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
    conv_id = _start(api)
    _to_call_model(api, conv_id)
    with pytest.raises(LLMResponseError, match="offers none of them"):
        api.advance(conv_id)


def test_the_connection_of_the_role_serves_the_call_with_the_text_of_the_role():
    base = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})))
    role_llm = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})))
    api = API.from_definition(
        _fsm(), llm_interface=base, roles=RoleCatalog({"conn": role_llm})
    )
    conv_id = _start(api)
    _to_call_model(api, conv_id)
    api.advance(conv_id)

    (request,) = role_llm.requests
    assert base.requests == []
    system = [m["content"] for m in request.messages if m["role"] == "system"]
    assert system[0] == _SYSTEM
    assert "A careful helper" in system[1] and "Answer in one line." in system[1]
