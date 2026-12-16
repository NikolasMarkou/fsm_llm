"""``meta_build``: the meta-builder as a primitive a ``call`` state applies in place (plan b437dce8
step 27, D-006, D-011).

A parent graph calls the tool by name and reads the artifact from ``returns``; the model of the build
is the host's, given when the tool is built, never a call input. Offline: the scripted double of this
suite's conftest and the bare ``API``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from fsm_llm import API
from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.core.verify.check import check_executable
from fsm_llm.meta.executable import meta_build_tool
from fsm_llm.testing import ScriptedLLM
from fsm_llm.tools import ToolRegistry
from tests.test_fsm_llm.test_call_executor import _initial_call, _record
from tests.test_fsm_llm.test_call_state import _call, _parent

from .conftest import ScriptedMetaLLM
from .test_meta_conversation import _FSM_SPEC, _spec

REQUEST = "a support chatbot, build it"


async def _run(
    llm: ScriptedMetaLLM, *, context: dict[str, Any] | None = None, inputs=None
):
    """A parent whose first state applies ``meta_build``; returns (api, frame) after one step."""
    config = _call(
        target="meta_build",
        inputs=inputs or ["request"],
        returns={"built": "value.artifact"},
    )
    parent = _initial_call(_parent(config, response_instructions=""))
    tools = ToolRegistry()
    tools.register(meta_build_tool(llm_interface=llm))
    api = API.from_definition(
        parent, llm_interface=ScriptedLLM(default_response="r"), tools=tools
    )
    cid, _ = await api.astart_conversation({"request": REQUEST, **(context or {})})
    frame = api.conversation_stacks[cid][0].conversation_id
    await api.arun_until_terminal(cid, max_steps=6)
    return api, frame


async def test_a_graph_calls_the_builder_and_reads_the_artifact_from_returns() -> None:
    llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
    api, frame = await _run(llm)
    record = _record(api, frame)
    assert (record["status"], record["target"]) == ("ok", "meta_build")
    assert record["value"]["status"] == "ok" and record["value"]["reason"] is None
    built = api.fsm_manager.copy_raw_context_data(frame)["built"]
    assert built["name"] == "SupportBot"
    assert api.fsm_manager.get_conversation_state(frame) == "done"
    assert [r.call_type for r in llm.requests] == ["completion"]  # the build, one call


async def test_the_artifact_type_is_a_caller_input_and_default_is_fsm() -> None:
    llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
    api, frame = await _run(
        llm, context={"artifact_type": "fsm"}, inputs=["request", "artifact_type"]
    )
    assert _record(api, frame)["status"] == "ok"


async def test_an_unknown_artifact_type_is_refused_by_the_schema_and_builds_nothing() -> (
    None
):
    llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
    api, frame = await _run(
        llm, context={"artifact_type": "poem"}, inputs=["request", "artifact_type"]
    )
    record = _record(api, frame)
    assert (record["status"], record["reason"]) == ("failed", "inputs_missing")
    assert llm.requests == []
    assert api.fsm_manager.get_conversation_state(frame) == "apology"


async def test_an_invalid_artifact_ends_failed_and_takes_the_failure_edge() -> None:
    llm = ScriptedMetaLLM(builds=[_spec(_FSM_SPEC, states=[], transitions=[])])
    api, frame = await _run(llm)
    record = _record(api, frame)
    assert (record["status"], record["reason"]) == ("failed", "return_keys_missing")
    assert "built" not in api.fsm_manager.copy_raw_context_data(frame)
    assert api.fsm_manager.get_conversation_state(frame) == "apology"


async def test_a_provider_outage_ends_the_call_failed_without_its_text() -> None:
    llm = ScriptedMetaLLM(builds=[LLMResponseError("provider down secret")])
    api, frame = await _run(llm)
    record = _record(api, frame)
    assert (record["status"], record["reason"]) == ("failed", "unexpected_error")
    assert "secret" not in str(record)
    assert api.fsm_manager.get_conversation_state(frame) == "apology"


def test_the_tool_body_returns_failed_with_no_artifact_for_a_bad_build() -> None:
    llm = ScriptedMetaLLM(builds=[_spec(_FSM_SPEC, states=[], transitions=[])])
    result = meta_build_tool(llm_interface=llm).execute_fn(request=REQUEST)
    assert result == {"status": "failed", "artifact": None, "reason": "compile_failed"}


def test_the_primitive_needs_no_approval_and_names_no_model_input() -> None:
    tool = meta_build_tool(llm_interface=ScriptedMetaLLM())
    assert tool.name == "meta_build" and tool.requires_approval is False
    assert set(tool.parameter_schema["properties"]) == {"request", "artifact_type"}
    assert tool.parameter_schema["required"] == ["request"]


@pytest.mark.parametrize("kwargs", [{}, {"model": ""}, {"model": "  "}])
def test_the_tool_is_refused_without_a_host_interface_or_model(kwargs) -> None:
    with pytest.raises(ValueError, match="llm_interface"):
        meta_build_tool(**kwargs)


def test_a_blank_request_is_refused_before_any_model_call() -> None:
    llm = ScriptedMetaLLM(builds=[json.dumps(_FSM_SPEC)])
    with pytest.raises(Exception, match="non-blank"):
        meta_build_tool(llm_interface=llm).execute_fn(request="   ")
    assert llm.requests == []


def _document(*, tools: list[str], executables: list[str]) -> dict[str, Any]:
    from tests.test_fsm_llm.test_check_executable import _graph

    doc = _graph(("meta_build",))
    doc["requires"] = {"tools": tools or "none", "executables": executables}
    return doc


class TestAModelDocumentNeedsTheAllowList:
    def test_a_model_origin_document_naming_meta_build_is_refused_without_the_entry(
        self,
    ) -> None:
        report = check_executable(
            _document(tools=[], executables=["meta_build"]),
            allow={"executables": []},
        )
        assert not report.is_valid
        assert any("meta_build" in error for error in report.errors)

    def test_the_allow_list_entry_lets_it_through(self) -> None:
        report = check_executable(
            _document(tools=[], executables=["meta_build"]),
            allow={"executables": ["meta_build"]},
        )
        assert report.is_valid, report.errors
