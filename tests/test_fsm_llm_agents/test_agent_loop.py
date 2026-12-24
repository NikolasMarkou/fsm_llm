from __future__ import annotations

"""The loop helpers of the agents package: ``agents.outcome`` (the forced-stop skip),
``agents.recording`` and the step executor of Plan-and-Execute (``plan_execute_steps.StepTools``).

Plan e2f26d0e step 10.2: ``ThinkTurnLimiter``, ``make_fresh_keys_handler`` and ``concluded_on_evidence`` left with the
handler loop of ``parallel_react``; the graph templates carry the same rules as data (``set``, ``clear`` and the
conclude edge), held by ``test_parallel_react.py`` and ``test_preset_graphs.py``."""


from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.plan_execute_steps import StepTools
from fsm_llm.tools import ToolRegistry, tool


def _echo(params):
    """Echo the input."""
    return f"Echo: {params.get('input', '')}"


def _add(params):
    """Add a and b."""
    return params["a"] + params["b"]


def _make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register_function(_echo, name="echo", description="Echo input")
    registry.register_function(_add, name="add", description="Add numbers")
    return registry


class TestStepTools:
    """``StepTools.execute_tool``."""

    def test_execute_tool_none_selected(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "none",
            ContextKeys.OBSERVATIONS: [],
        }
        result = handlers.execute_tool(context)
        assert result[ContextKeys.TOOL_STATUS] == "skipped"

    def test_execute_tool_nonexistent(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "nonexistent",
            ContextKeys.TOOL_INPUT: {},
            ContextKeys.OBSERVATIONS: [],
        }
        result = handlers.execute_tool(context)
        # An unknown name is a no-tool turn: feedback only, no observation.
        assert result[ContextKeys.TOOL_STATUS] == "skipped"
        assert "nonexistent" in result[ContextKeys.AGENT_FEEDBACK]
        assert ContextKeys.OBSERVATIONS not in result

    def test_execute_tool_builds_trace(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "echo",
            ContextKeys.TOOL_INPUT: {"input": "test"},
            ContextKeys.REASONING: "Testing",
            ContextKeys.OBSERVATIONS: [],
            ContextKeys.AGENT_TRACE: [],
        }
        result = handlers.execute_tool(context)
        trace = result[ContextKeys.AGENT_TRACE]
        assert len(trace) == 1
        assert trace[0]["action"] == "echo({'input': 'test'})"


class TestEmptyToolInputRecovery:
    """CR-02: the task-string recovery only fills a string-compatible param."""

    _TASK = "What is 17 plus 25?"

    def _run(self, fn, schema):
        registry = ToolRegistry()
        registry.register_function(fn, name="spy", parameter_schema=schema)
        handlers = StepTools(registry)
        context = {
            ContextKeys.TOOL_NAME: "spy",
            ContextKeys.TOOL_INPUT: None,
            ContextKeys.TASK: self._TASK,
            ContextKeys.OBSERVATIONS: [],
        }
        return handlers.execute_tool(context)

    def _recovered_query(self, param_schema) -> list[object]:
        received: list[object] = []

        def search(query) -> str:
            received.append(query)
            return "ok"

        schema = {"properties": {"query": param_schema}, "required": ["query"]}
        result = self._run(search, schema)
        assert result[ContextKeys.TOOL_STATUS] == "success"
        return received

    def test_bool_property_schema_recovers_without_error(self):
        # JSON Schema allows `true` as a property schema; base recovered here.
        assert self._recovered_query(True) == [self._TASK]

    def test_string_property_schema_recovers_without_error(self):
        # Flat description shape nested under "properties"; base recovered here.
        assert self._recovered_query("search text") == [self._TASK]


class TestEmptyInputListParamRecovery:
    """D-030: an empty input fills a single list-typed param with ``[task]``."""

    _TASK = "weather in paris"

    def _run(self, tool_def):
        registry = ToolRegistry()
        registry.register(tool_def)
        context = {
            ContextKeys.TOOL_NAME: tool_def.name,
            ContextKeys.TOOL_INPUT: None,
            ContextKeys.TASK: self._TASK,
            ContextKeys.OBSERVATIONS: [],
        }
        return StepTools(registry).execute_tool(context)

    def test_nullable_array_param_runs_with_task_list(self):
        received: list[object] = []

        def search(queries) -> str:
            received.append(queries)
            return "ok"

        registry = ToolRegistry()
        schema = {
            "properties": {"queries": {"type": ["array", "null"]}},
            "required": ["queries"],
        }
        registry.register_function(search, name="spy", parameter_schema=schema)
        context = {
            ContextKeys.TOOL_NAME: "spy",
            ContextKeys.TOOL_INPUT: {},
            ContextKeys.TASK: self._TASK,
            ContextKeys.OBSERVATIONS: [],
        }
        result = StepTools(registry).execute_tool(context)
        assert result[ContextKeys.TOOL_STATUS] == "success"
        assert received == [[self._TASK]]

    def test_int_param_still_fails_naming_param(self):
        received: list[object] = []

        @tool
        def lookup(count: int) -> str:
            """Look up a count."""
            received.append(count)
            return str(count)

        result = self._run(lookup._tool_definition)
        assert received == []
        assert result[ContextKeys.TOOL_STATUS] == "failed"
        assert "'count'" in result[ContextKeys.TOOL_RESULT]


class TestLoopHelperEdges:
    """Edges of the loop helpers that no pattern test reaches (step 88 mutation proof).

    Each case was a surviving mutant of the split: only a 400-program differential
    saw it, no test did.
    """


class TestTraceRecords:
    """Plan f2de25c6 step 7.2 (D-046): the entry builder and the trace record that replaced two pydantic models."""

    def test_a_run_trace_dumps_the_two_facts_and_lists_the_tools_sorted(self):
        from fsm_llm.agents.outcome import RunTrace
        from fsm_llm.tools import ToolCall

        trace = RunTrace(
            tool_calls=[
                ToolCall(tool_name="b", parameters={"q": 1}, reasoning="r"),
                ToolCall(tool_name="a", parameters={}),
                ToolCall(tool_name="b", parameters={}),
            ],
            total_iterations=4,
        )
        assert trace.tools_used == ["a", "b"]
        dumped = trace.dump()
        assert dumped["total_iterations"] == 4
        assert [c["tool_name"] for c in dumped["tool_calls"]] == ["b", "a", "b"]
        assert dumped["tool_calls"][0] == {
            "tool_name": "b",
            "parameters": {"q": 1},
            "reasoning": "r",
        }
        assert RunTrace().dump() == {"tool_calls": [], "total_iterations": 0}
