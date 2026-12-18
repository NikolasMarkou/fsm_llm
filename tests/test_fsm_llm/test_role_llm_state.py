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
from fsm_llm.core.definitions import FSMDefinition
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


def test_an_llm_role_is_a_role_field_of_the_kind():
    from fsm_llm.core.state_kinds import LLM

    assert LLM.role_fields == (
        "persona",
        "instructions",
        "model",
        "tools",
        "context_scope",
    )


def test_an_llm_state_wearing_a_role_loads():
    definition = FSMDefinition(**_fsm())
    assert definition.states["call_model"].role == "r"
    assert definition.roles["r"].model == "conn"


def test_an_llm_role_may_carry_tools():
    """Gospel 2.10: an `llm` role takes `tools` (its `functions` intersected with it)."""
    fsm = _fsm()
    fsm["roles"]["r"] = {"tools": ["lookup"]}
    definition = FSMDefinition(**fsm)
    assert definition.roles["r"].tools == ["lookup"]


def test_an_llm_role_tools_narrow_the_offered_functions():
    from fsm_llm.tools import ToolRegistry
    from tests.test_fsm_llm.test_llm_state import _tool_fsm

    tools = ToolRegistry()
    tools.register_function(lambda a, b: a + b, name="add", description="Add")
    tools.register_function(lambda w: w, name="lookup", description="Lookup")
    base = _ScriptedLLM(tool_call_reply(("add", {"a": 1, "b": 2})))
    fsm = _tool_fsm(instructions="Call a tool.")
    fsm["states"]["call_model"]["llm"] = {
        "functions": ["add", "lookup"],
        "instructions": "Call a tool.",
    }
    fsm["states"]["call_model"]["role"] = "r"
    fsm["roles"] = {"r": {"tools": ["add"]}}
    api = API.from_definition(
        fsm, llm_interface=base, roles=RoleCatalog({}, tools=tools)
    )
    api.register_handler(_tool_runner())
    conv_id = _start(api)
    _to_call_model(api, conv_id)
    api.advance(conv_id)

    (request,) = base.requests
    assert [t["function"]["name"] for t in request.tools] == ["add"]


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


def test_the_role_connection_serves_the_call_and_the_request_holds_the_role_section():
    base = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})))
    role_llm = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})))
    api = API.from_definition(
        _fsm(), llm_interface=base, roles=RoleCatalog({"conn": role_llm})
    )
    api.register_handler(_tool_runner())
    conv_id = _start(api)
    _to_call_model(api, conv_id)
    api.advance(conv_id)

    (request,) = role_llm.requests  # the role's connection served the call
    assert base.requests == []  # the conversation's own interface was not used
    assert {"role": "system", "content": _ROLE_SECTION} in request.messages


def test_a_role_that_routes_a_model_but_says_nothing_adds_no_section():
    """The section is present only when the role has persona or instructions."""
    base = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})))
    role_llm = _ScriptedLLM(tool_call_reply(("add", {"a": 2, "b": 3})))
    fsm = _fsm()
    fsm["roles"]["r"] = {"model": "conn"}
    api = API.from_definition(
        fsm, llm_interface=base, roles=RoleCatalog({"conn": role_llm})
    )
    api.register_handler(_tool_runner())
    conv_id = _start(api)
    _to_call_model(api, conv_id)
    api.advance(conv_id)

    (request,) = role_llm.requests
    assert request.messages[0] == {"role": "system", "content": _SYSTEM}
    assert not any("role_persona" in str(m.get("content")) for m in request.messages)
