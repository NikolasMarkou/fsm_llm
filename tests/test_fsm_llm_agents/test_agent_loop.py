from __future__ import annotations

"""The loop helpers of the agents package: ``agents.outcome`` (the forced-stop skip),
``agents.recording`` and the step executor of Plan-and-Execute (``plan_execute_steps.StepTools``).

Plan e2f26d0e step 10.2: ``ThinkTurnLimiter``, ``make_fresh_keys_handler`` and ``concluded_on_evidence`` left with the
handler loop of ``parallel_react``; the graph templates carry the same rules as data (``set``, ``clear`` and the
conclude edge), held by ``test_parallel_react.py`` and ``test_preset_graphs.py``."""


from fsm_llm.agents.constants import ContextKeys, Defaults
from fsm_llm.agents.outcome import forced_stop_skip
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

    def test_execute_tool_success(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "echo",
            ContextKeys.TOOL_INPUT: {"input": "hello"},
            ContextKeys.REASONING: "Testing echo",
            ContextKeys.OBSERVATIONS: [],
        }
        result = handlers.execute_tool(context)

        assert result[ContextKeys.TOOL_STATUS] == "success"
        assert "Echo: hello" in result[ContextKeys.TOOL_RESULT]
        assert len(result[ContextKeys.OBSERVATIONS]) == 1
        assert result[ContextKeys.OBSERVATION_COUNT] == 1

    def test_execute_tool_with_kwargs(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "add",
            ContextKeys.TOOL_INPUT: {"a": 3, "b": 7},
            ContextKeys.OBSERVATIONS: [],
        }
        result = handlers.execute_tool(context)

        assert result[ContextKeys.TOOL_STATUS] == "success"
        assert "10" in result[ContextKeys.TOOL_RESULT]

    def test_execute_tool_none_selected(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "none",
            ContextKeys.OBSERVATIONS: [],
        }
        result = handlers.execute_tool(context)
        assert result[ContextKeys.TOOL_STATUS] == "skipped"

    def test_execute_tool_no_tool_name(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {ContextKeys.TOOL_NAME: None, ContextKeys.OBSERVATIONS: []}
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
        assert "nonexistent" in result[ContextKeys.TOOL_RESULT]
        assert ContextKeys.OBSERVATIONS not in result

    def test_execute_tool_string_input_normalized(self):
        """String tool_input should be normalized to dict."""
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "echo",
            ContextKeys.TOOL_INPUT: "hello world",
            ContextKeys.OBSERVATIONS: [],
        }
        result = handlers.execute_tool(context)
        assert result[ContextKeys.TOOL_STATUS] == "success"

    def test_execute_tool_clears_selection(self):
        """After execution, tool selection keys should be cleared."""
        registry = _make_registry()
        handlers = StepTools(registry)

        context = {
            ContextKeys.TOOL_NAME: "echo",
            ContextKeys.TOOL_INPUT: {"input": "test"},
            ContextKeys.OBSERVATIONS: [],
        }
        result = handlers.execute_tool(context)
        assert result[ContextKeys.TOOL_NAME] is None
        assert result[ContextKeys.TOOL_INPUT] is None

    def test_execute_tool_accumulates_observations(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        existing = ["[Step 1] Previous observation"]
        context = {
            ContextKeys.TOOL_NAME: "echo",
            ContextKeys.TOOL_INPUT: {"input": "test"},
            ContextKeys.OBSERVATIONS: existing,
        }
        result = handlers.execute_tool(context)
        assert len(result[ContextKeys.OBSERVATIONS]) == 2

    def test_execute_tool_prunes_observations(self):
        registry = _make_registry()
        handlers = StepTools(registry)

        # Create more than MAX_OBSERVATIONS existing observations
        existing = [f"[Step {i}] Obs {i}" for i in range(Defaults.MAX_OBSERVATIONS + 5)]
        context = {
            ContextKeys.TOOL_NAME: "echo",
            ContextKeys.TOOL_INPUT: {"input": "test"},
            ContextKeys.OBSERVATIONS: existing,
        }
        result = handlers.execute_tool(context)
        assert len(result[ContextKeys.OBSERVATIONS]) <= Defaults.MAX_OBSERVATIONS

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

    def test_forced_stop_runs_no_tool(self):
        # LOOP-05: after the flag the executor skips the tool and keeps
        # should_terminate True so act -> conclude routes.
        runs: list[str] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda params: runs.append("ran") or "ok", name="echo", description="E"
        )
        handlers = StepTools(registry)
        delta = handlers.execute_tool(
            {
                ContextKeys.TOOL_NAME: "echo",
                ContextKeys.TOOL_INPUT: {"input": "x"},
                ContextKeys.MAX_ITERATIONS_REACHED: True,
                ContextKeys.SHOULD_TERMINATE: True,
            }
        )
        assert runs == []
        assert delta[ContextKeys.SHOULD_TERMINATE] is True
        assert delta[ContextKeys.TOOL_STATUS] == "skipped"
        assert ContextKeys.OBSERVATION_COUNT not in delta

    def test_no_tool_warning_is_carried_as_feedback(self):
        # LOOP-06: tool_result is compacted away before think reads it.
        handlers = StepTools(_make_registry())
        handlers._current_iteration = 2
        delta = handlers.execute_tool({ContextKeys.TOOL_NAME: None})
        assert "WARNING" in delta[ContextKeys.AGENT_FEEDBACK]
        assert delta[ContextKeys.AGENT_FEEDBACK] == delta[ContextKeys.TOOL_RESULT]

    def test_step_numbers_keep_rising_after_observations_are_pruned(self):
        # LOOP-16: numbers come from the unpruned trace, not observations.
        handlers = StepTools(_make_registry())
        trace = [{"iteration": i} for i in range(1, 26)]
        observations = [f"[Step {i}]" for i in range(6, 26)]
        delta = handlers.execute_tool(
            {
                ContextKeys.TOOL_NAME: "echo",
                ContextKeys.TOOL_INPUT: {"input": "x"},
                ContextKeys.OBSERVATIONS: observations,
                ContextKeys.AGENT_TRACE: trace,
            }
        )
        assert delta[ContextKeys.OBSERVATIONS][-1].startswith("[Step 26]")
        assert delta[ContextKeys.AGENT_TRACE][-1]["iteration"] == 26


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

    def test_int_param_never_receives_task_string(self):
        received: list[object] = []

        def add_numbers(a: int, b: int = 0) -> int:
            received.append(a)
            return a + b

        schema = {"properties": {"a": {"type": "integer"}}, "required": ["a"]}
        result = self._run(add_numbers, schema)

        assert self._TASK not in received
        assert result[ContextKeys.TOOL_STATUS] == "failed"
        observation = result[ContextKeys.TOOL_RESULT]
        assert "can only concatenate" not in observation
        assert "'a'" in observation

    def _recovered_query(self, param_schema) -> list[object]:
        received: list[object] = []

        def search(query) -> str:
            received.append(query)
            return "ok"

        schema = {"properties": {"query": param_schema}, "required": ["query"]}
        result = self._run(search, schema)
        assert result[ContextKeys.TOOL_STATUS] == "success"
        return received

    def test_string_param_still_recovers(self):
        assert self._recovered_query({"type": "string"}) == [self._TASK]

    def test_untyped_param_still_recovers(self):
        assert self._recovered_query({}) == [self._TASK]

    def test_union_with_string_param_still_recovers(self):
        assert self._recovered_query({"type": ["string", "null"]}) == [self._TASK]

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

    def test_list_str_param_runs_with_task_list(self):
        received: list[object] = []

        @tool
        def search(queries: list[str]) -> str:
            """Search several queries."""
            received.append(queries)
            return "R:" + "|".join(queries)

        result = self._run(search._tool_definition)
        assert result[ContextKeys.TOOL_STATUS] == "success"
        assert received == [[self._TASK]]
        assert result[ContextKeys.TOOL_RESULT] == f"R:{self._TASK}"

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

    def test_forced_stop_skip_needs_a_strict_true(self, subtests):
        for flag in [1, "true", [1], None, False]:
            with subtests.test(flag=flag):
                assert (
                    forced_stop_skip({ContextKeys.MAX_ITERATIONS_REACHED: flag}) is None
                )
                delta = forced_stop_skip({ContextKeys.MAX_ITERATIONS_REACHED: True})
                assert delta[ContextKeys.SHOULD_TERMINATE] is True


class TestTraceRecords:
    """Plan f2de25c6 step 7.2 (D-046): the entry builder and the trace record that replaced two pydantic models."""

    def test_an_entry_has_the_keys_and_the_timestamp_form_it_always_had(self):
        import re

        from fsm_llm.agents.recording import trace_entry

        entry = trace_entry(3, action="a(['x'])", observation="seen")
        assert list(entry) == [
            "iteration",
            "thought",
            "action",
            "observation",
            "timestamp",
        ]
        assert entry["iteration"] == 3 and entry["thought"] == ""
        assert re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d{1,6})?Z", entry["timestamp"]
        )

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
