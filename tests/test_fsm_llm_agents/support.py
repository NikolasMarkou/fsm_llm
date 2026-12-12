"""Helpers shared by several test files of this suite. Not collected (no test_ prefix)."""

from __future__ import annotations

import copy
import re
import subprocess
import sys
from typing import Any

from pydantic import BaseModel

from fsm_llm.agents import Agent
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.constants import ContextKeys
from fsm_llm.core.definitions import (
    DataExtractionResponse,
    FieldExtractionRequest,
    FieldExtractionResponse,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
)
from fsm_llm.core.definitions.executable import (
    ExecutableEnvelope,
)
from fsm_llm.core.names import NameRegistry
from fsm_llm.core.verify.executable import read_envelope as parse_executable
from fsm_llm.llm import LLMInterface
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.agent_reads import watch


def _bug_fixes_search(params: dict) -> str:
    return f"Results for: {params.get('query', '')}"


def _bug_fixes_make_registry() -> ToolRegistry:
    """Create a registry with a dummy search tool."""
    registry = ToolRegistry()
    registry.register_function(
        _bug_fixes_search, name="search", description="Search the web"
    )
    return registry


class SequenceMockLLM(LLMInterface):
    """Mock LLM that replays pre-programmed extraction sequences.

    Each call to ``extract_field`` looks up the requested field in the current
    extraction sequence entry.  ``generate_response`` always returns a
    canned string.
    """

    def __init__(
        self,
        extraction_sequence: list[dict[str, Any]],
        response_text: str = "Agent response.",
    ) -> None:
        self._extractions = list(extraction_sequence)
        self._call_index = 0
        self._response_text = response_text
        self._asked_this_cycle: set[str] = set()
        self.model = "mock-model"

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        """Per-field extraction using the current extraction sequence entry.

        The pipeline calls extract_field once per typed field of a state.
        We look up the requested field_name in the current extraction dict.
        The index advances once per extracting step: when a field already
        asked in the current cycle is asked again (a silent step makes no
        ``generate_response`` call to key on).
        """
        if request.field_name in self._asked_this_cycle:
            self._call_index += 1
            self._asked_this_cycle = set()
        self._asked_this_cycle.add(request.field_name)

        if self._call_index < len(self._extractions):
            data = self._extractions[self._call_index]
        else:
            data = {}

        value = data.get(request.field_name)
        return FieldExtractionResponse(
            field_name=request.field_name,
            value=value,
            confidence=1.0 if value is not None else 0.0,
            reasoning="mock field extraction",
            is_valid=value is not None,
        )

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message=self._response_text,
            message_type="response",
            reasoning="mock response",
        )


class _Out(BaseModel):
    title: str = "unset"
    answer: str = ""


def _layer_probe_output(probe: str) -> str:
    """Run *probe* in a fresh isolated interpreter (`-I`) and return what it printed.

    Interface contract: the probe imports one layer package and prints the `fsm_llm`
    modules it loaded above itself; raises `subprocess.CalledProcessError` when the child
    fails and `TimeoutExpired` after 300 s."""
    return subprocess.run(
        [sys.executable, "-I", "-c", probe],
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    ).stdout


class _DecisionLLM(LLMInterface):
    """Mock LLM that answers ``key`` from ``decisions`` in order.

    Every other field, and every ``- "name"`` a bulk prompt lists, gets a
    filler value. One turn's field pass and bulk pass see the same decision;
    the last decision repeats once the list is exhausted.
    """

    def __init__(self, key: str, decisions: list[bool]) -> None:
        self.model = "mock-model"
        self.key = key
        self.decisions = decisions
        self.asked = 0
        self._pending: bool | None = None

    def _next(self) -> bool:
        value = self.decisions[min(self.asked, len(self.decisions) - 1)]
        self.asked += 1
        return value

    def extract_field(self, request: FieldExtractionRequest) -> FieldExtractionResponse:
        name = request.field_name
        value: Any = "text"
        if name == self.key:
            value = self._pending = self._next()
        elif name == ContextKeys.SUBTASKS:
            value = ["subtask"]
        return FieldExtractionResponse(
            field_name=name, value=value, confidence=0.9, reasoning="m", is_valid=True
        )

    def extract_bulk_data(self, request: Any) -> DataExtractionResponse:
        data: dict[str, Any] = {}
        for name in re.findall(r'- "(\w+)"', request.system_prompt):
            if name != self.key:
                data[name] = "text"
            elif self._pending is not None:
                data[name], self._pending = self._pending, None
            else:
                data[name] = self._next()
        return DataExtractionResponse(extracted_data=data)

    def generate_response(
        self, request: ResponseGenerationRequest
    ) -> ResponseGenerationResponse:
        return ResponseGenerationResponse(
            message="ok", message_type="response", reasoning="m"
        )


def _run_recording_states(agent: Any, task: str) -> tuple[Any, list[str]]:
    """Run the agent; return (result, state before each loop turn)."""
    states: list[str] = []

    def _hook(api: Any, conversation_id: str, iteration: int) -> None:
        states.append(api.get_current_state(conversation_id))

    watch(agent, on_step=_hook)
    return agent.run(task), states


def _search(params: dict) -> str:
    return f"Results for: {params.get('query', '')}"


def _calculate(params: dict) -> Any:
    return eval(params.get("expression", "0"))


def _make_registry() -> ToolRegistry:
    """Create a registry with the dummy ``search`` and ``calculate`` tools."""
    registry = ToolRegistry()
    registry.register_function(_search, name="search", description="Search the web")
    registry.register_function(
        _calculate, name="calculate", description="Calculate expression"
    )
    return registry


class _FakeApi:
    """The one seam a handler-registering ``_register_handlers`` call needs."""

    def __init__(self) -> None:
        self.handlers: list[Any] = []

    def register_handler(self, handler: Any) -> None:
        self.handlers.append(handler)


# The capital-of-France run shared by ``test_cut_off_agents.py`` and ``test_internal_key_log.py`` (they read it
# from ``test_advance_driver.py`` until plan f2de25c6 step 7.1 deleted that file with the class loop it pinned).
_TASK = "What is the capital of France?"
_ANSWER = "The capital of France is Paris."

# should_terminate is grounded only by the tool observation ("is Paris"), so
# a run is: think (pick the tool), act (run it), think (conclude), conclude.
_FACTS: dict[str, tuple[object, str]] = {
    "tool_name": ("lookup", "capital"),
    "tool_input": ({"query": "capital of France"}, "capital"),
    "should_terminate": (True, "is Paris"),
}


def _registry(runs: list[str]) -> ToolRegistry:
    registry = ToolRegistry()

    def lookup(query: str) -> str:
        runs.append(query)
        return _ANSWER

    registry.register_function(lookup, name="lookup", description="Look up a fact")
    return registry


# The helpers of ``test_graph_mode_agent.py``, ``test_graph_mode_seams.py`` and ``test_pattern_user_dir.py``, which read
# them from ``test_pattern_agent.py`` until plan f2de25c6 step 7.1.2 deleted that file with the class it pinned.
_PLAIN_FSM = {
    "name": "plain",
    "description": "A plain two state FSM",
    "initial_state": "start",
    "states": {
        "start": {
            "id": "start",
            "description": "Start",
            "purpose": "Start",
            "response_instructions": "Say hello",
            "transitions": [{"target_state": "done", "description": "go"}],
        },
        "done": {"id": "done", "description": "Done", "purpose": "Done"},
    },
}


def _react(**kw: Any) -> Agent:
    return Agent(
        "react",
        runs._tools(flagged=kw.pop("flagged", False)),
        **runs._config(),
        llm_interface=kw.pop("llm", runs.ScriptedModel()),
        **kw,
    )


def _user_doc(doc_id: str = "user.loop") -> dict[str, Any]:
    """The react graph with a new id."""
    doc = pf.load_document("react")
    doc["id"] = doc_id
    doc["body"].get("run", {}).pop("agent_type", None)
    doc["lifecycle"] = "draft"
    return doc


def _plain_doc(doc_id: str = "user.plain") -> dict[str, Any]:
    return {
        "schema": "fsm-llm/executable",
        "kind": "pattern",
        "id": doc_id,
        "name": doc_id,
        "description": "A plain pattern",
        "requires": {"tools": "some", "callables": ["tools"]},
        "body": {"fsm": copy.deepcopy(_PLAIN_FSM)},
    }


def _envelope(doc: dict[str, Any]) -> ExecutableEnvelope:
    envelope = parse_executable(doc)
    assert isinstance(envelope, ExecutableEnvelope)
    return envelope


def _callables(**named: Any) -> NameRegistry[Any]:
    registry: NameRegistry[Any] = NameRegistry("callables")
    for name, value in named.items():
        registry.register(name, value)
    return registry


def _counting_registry(sink: list[str]) -> Any:
    """A registry like ``runs._tools()`` whose one tool records each execution."""
    from fsm_llm.tools import ToolRegistry

    registry = ToolRegistry()

    def search(params: dict[str, Any]) -> str:
        sink.append("search")
        return "found"

    registry.register_function(
        search,
        name="search",
        description="Search",
        parameter_schema={"properties": {"x": {"type": "string"}}},
    )
    return registry
