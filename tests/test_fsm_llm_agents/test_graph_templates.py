"""The react and reflexion graph templates over tools of other shapes (plan b6b24aef, step 2, D-001, D-005).

``test_graph_pattern_bytes.py`` pins the 16 rows of the shipped ``search`` and ``calc`` (one string
parameter each) against the handler path. These rows run the same documents on a registry the corpus never
had: tools of one, two and three parameters (one of them optional with a default), one with none, one that
needs approval. They show that the one ``call`` state passes the right arguments, that the approval
variant asks once per flagged call and never for an unflagged one, that a refusal runs nothing, and that the
record of a call names the key names of an input and never a value.
"""

from __future__ import annotations

import json
import re
from typing import Any, ClassVar
from unittest import mock

import pytest

from fsm_llm.agents import Agent, pattern_inputs
from fsm_llm.agents.exceptions import AgentError
from fsm_llm.agents.pattern_tools import tool_options
from fsm_llm.core.definitions.executable import InstantiationError
from fsm_llm.core.definitions.executable_instance import (
    TemplateExpansionError,
    instantiate_envelope,
)
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs
from tests.agent_reads import tool_calls

_TASK = "find the thing"
_DOCUMENTS = ("react", "react_approval", "reflexion", "reflexion_approval")


class _Shop:
    """Four tools of other shapes; ``calls`` is what the tools received, ``asks`` the approvals asked."""

    def __init__(self, answer: bool = True) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.asks: list[Any] = []
        self.answer = answer
        registry = ToolRegistry()

        def lookup(query: str) -> str:
            self.calls.append(("lookup", {"query": query}))
            return "found"

        def convert(amount: float, unit: str) -> str:
            self.calls.append(("convert", {"amount": amount, "unit": unit}))
            return "converted"

        def report(title: str, body: str, level: str = "info") -> str:
            self.calls.append(
                ("report", {"title": title, "body": body, "level": level})
            )
            return "reported"

        def ping() -> str:
            self.calls.append(("ping", {}))
            return "pong"

        registry.register_function(
            lookup,
            name="lookup",
            description="one required parameter",
            parameter_schema={
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        registry.register_function(
            convert,
            name="convert",
            description="two required parameters, needs approval",
            parameter_schema={
                "properties": {
                    "amount": {"type": "number"},
                    "unit": {"type": "string"},
                },
                "required": ["amount", "unit"],
            },
            requires_approval=True,
        )
        registry.register_function(
            report,
            name="report",
            description="two required, one optional with a default",
            parameter_schema={
                "properties": {
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                    "level": {"type": "string", "default": "info"},
                },
                "required": ["title", "body"],
            },
        )
        registry.register_function(
            ping,
            name="ping",
            description="no parameter",
            parameter_schema={"properties": {}},
        )
        self.tools = registry

    def approver(self) -> HumanInTheLoop:
        """A callback with no policy: it gates the flagged tools only."""

        def ask(request: Any) -> bool:
            self.asks.append(request)
            return self.answer

        return HumanInTheLoop(approval_callback=ask)


def _run(
    document: str,
    shop: _Shop,
    tool: str,
    tool_input: dict[str, Any],
    *,
    approver: HumanInTheLoop | None = None,
    no_approver: bool = False,
    **script: Any,
) -> tuple[Any, runs.ScriptedModel]:
    model = runs.ScriptedModel(tool, tool_input=tool_input, **script)
    if approver is None and document in ("react", "reflexion") and not no_approver:
        # `Agent` refuses a flagged tool with nobody to ask at construction (D-020 of plan f2de25c6), so a
        # row that is not about that refusal gives it an approver that is never reached for its tool
        approver = HumanInTheLoop(approval_callback=lambda request: False)
    agent = runs.graph_agent(
        runs.graph_doc(document),
        tools=shop.tools,
        approver=approver,
        model=model,
        variants=runs.graph_variants(document),
    )
    return agent.run(_TASK), model


def _envelope(name: str) -> Any:
    envelope, report = load_executable(
        json.loads(runs.graph_doc(name).read_text(encoding="utf-8")),
        resolver=namespace_resolver(),
    )
    assert report.is_valid, report.errors
    return envelope


def _expand(name: str, registry: ToolRegistry, **options: Any) -> Any:
    envelope = _envelope(name)
    declared = envelope.body.options_schema.properties
    values = {
        "tools": tool_options(registry),
        "max_iterations": 5,
        "max_reflections": 3,
        **options,
    }
    definition, _ = instantiate_envelope(
        envelope,
        options={k: v for k, v in values.items() if k in declared},
        variables={
            "think_instructions": "t",
            "context_names": "c",
            "tool_names": "n",
        },
        variants=runs.graph_variants(name),
    )
    return definition


_NAMES = ["lookup", "convert", "report", "ping"]


def _entered(states: Any, tool: str, tool_input: Any) -> tuple[Any, Any]:
    """``(tool_keys, argument object)`` the call state writes when *tool* was selected."""
    data = {"tool_name": tool, "tool_input": tool_input, "task": _TASK}
    sets = states["run_tool"].set
    return evaluate_logic(sets["tool_keys"], data), evaluate_logic(
        sets["tool_input"], data
    )


class TestTheOneCallState:
    def test_one_call_state_chooses_among_the_tool_names(self):
        states = _expand("react", _Shop().tools).states
        calls = {name for name, state in states.items() if state.call is not None}
        assert calls == {"run_tool"}
        call = states["run_tool"].call
        assert call.target is None
        assert (call.choose.key, list(call.choose.targets)) == ("tool_name", _NAMES)
        assert call.choose.fallback is None  # a name outside the list runs nothing
        assert (call.inputs, call.on_failure) == ("tool_input", "call_failed")

    def test_every_state_carries_the_template_id_as_its_origin(self):
        states = _expand("reflexion", _Shop().tools).states
        assert {s.origin for s in states.values()} == {"reflexion_graph"}

    def test_the_arguments_are_the_parameters_the_selected_tool_takes(self):
        states = _expand("react", _Shop().tools).states
        assert _entered(states, "lookup", {"query": "q", "x": 1})[1] == {"query": "q"}
        assert _entered(states, "convert", {"amount": 5, "unit": "km"})[1] == {
            "amount": 5,
            "unit": "km",
        }
        # the optional parameter with a default is passed, with its default
        assert _entered(states, "report", {"title": "T", "body": "B"})[1] == {
            "title": "T",
            "body": "B",
            "level": "info",
        }
        # a tool with no parameter is called with none
        assert _entered(states, "ping", {"z": 1})[1] is None

    def test_the_one_required_string_parameter_falls_back_to_the_task_only(self):
        states = _expand("react", _Shop().tools).states
        for nothing in (None, {}):
            assert _entered(states, "lookup", nothing)[1] == {"query": _TASK}
        # an input without it is not guessed, and two parameters are never guessed
        assert _entered(states, "lookup", {"other": 1})[1] == "missing"
        assert _entered(states, "convert", {})[1] == "missing"

    def test_the_state_records_the_key_names_it_passes(self):
        states = _expand("react", _Shop().tools).states
        assert _entered(states, "report", {})[0] == ["title", "body", "level"]
        assert _entered(states, "ping", {})[0] == []
        assert states["run_tool"].set["no_tool_streak"] == 0

    def test_select_has_one_gated_edge_to_the_call_state(self):
        edges = _expand("react", _Shop().tools).states["select"].transitions
        assert [(e.target_state, e.priority) for e in edges] == [
            ("premature", 1),
            ("no_tool", 2),
            ("run_tool", 3),
        ]
        assert edges[2].conditions[0].logic == {"in": [{"var": "tool_name"}, _NAMES]}

    def test_the_known_tool_lists_are_the_names_of_the_run(self):
        states = _expand("react", _Shop().tools).states
        text = json.dumps(
            [states[s].model_dump(mode="json") for s in ("select", "premature", "warn")]
        )
        assert '["lookup", "convert", "report", "ping"]' in text
        assert "search" not in text

    def test_the_options_reach_the_graph_as_numbers(self):
        shop = _Shop()
        react = _expand("react", shop.tools, max_iterations=9)
        assert "9, 1" in json.dumps(react.states["think"].set)
        reflexion = _expand("reflexion", shop.tools, max_reflections=4)
        assert "4" in json.dumps(reflexion.states["remember"].set)

    def test_the_approval_variant_marks_the_call_state(self):
        plain = _expand("react", _Shop().tools).states
        approval = _expand("react_approval", _Shop().tools).states
        assert "approval_required" not in plain["run_tool"].set
        assert approval["run_tool"].set["approval_required"] is True


class TestTheToolsAreCalledWithTheRightArguments:
    @pytest.mark.parametrize("document", _DOCUMENTS)
    @pytest.mark.parametrize(
        ("tool", "given", "received"),
        [
            ("lookup", {"query": "q"}, {"query": "q"}),
            ("lookup", {}, {"query": _TASK}),
            (
                "report",
                {"title": "T", "body": "B"},
                {"title": "T", "body": "B", "level": "info"},
            ),
            (
                "report",
                {"title": "T", "body": "B", "level": "warn", "extra": 1},
                {"title": "T", "body": "B", "level": "warn"},
            ),
            ("ping", {}, {}),
        ],
    )
    def test_each_shape_of_tool_runs_once_per_call_with_its_arguments(
        self, document, tool, given, received
    ):
        shop = _Shop()
        approval = document.endswith("_approval")
        result, _model = _run(
            document, shop, tool, given, approver=shop.approver() if approval else None
        )
        assert result.detail["stop_reason"] == "answered"
        assert shop.calls, f"{tool} never ran"
        assert all(c == (tool, received) for c in shop.calls)

    @pytest.mark.parametrize("document", ["react_approval", "reflexion_approval"])
    def test_a_flagged_tool_of_two_parameters_gets_both(self, document):
        shop = _Shop()
        result, _model = _run(
            document,
            shop,
            "convert",
            {"amount": 5, "unit": "km"},
            approver=shop.approver(),
        )
        assert result.detail["stop_reason"] == "answered"
        assert shop.calls and all(
            c == ("convert", {"amount": 5, "unit": "km"}) for c in shop.calls
        )

    def test_a_missing_required_parameter_fails_the_call_and_runs_nothing(self):
        shop = _Shop()
        result, _model = _run("react", shop, "report", {"title": "T"})
        assert shop.calls == []
        # the call ended `failed/inputs_missing` and the graph recorded it like a tool that ran and failed
        assert tool_calls(result)[0].tool_name == "report"


class TestApproval:
    @pytest.mark.parametrize("document", ["react_approval", "reflexion_approval"])
    def test_a_flagged_tool_is_asked_once_per_call(self, document):
        shop = _Shop()
        _run(
            document,
            shop,
            "convert",
            {"amount": 5, "unit": "km"},
            approver=shop.approver(),
        )
        assert len(shop.asks) == len(shop.calls) >= 1

    @pytest.mark.parametrize("document", ["react_approval", "reflexion_approval"])
    @pytest.mark.parametrize("tool", ["lookup", "report", "ping"])
    def test_an_unflagged_tool_is_never_asked(self, document, tool):
        shop = _Shop()
        given = {"query": "q"} if tool == "lookup" else {"title": "T", "body": "B"}
        _run(
            document,
            shop,
            tool,
            given if tool != "ping" else {},
            approver=shop.approver(),
        )
        assert shop.calls and shop.asks == []

    @pytest.mark.parametrize("document", ["react_approval", "reflexion_approval"])
    def test_a_refusal_runs_nothing_and_the_run_still_ends(self, document):
        shop = _Shop(answer=False)
        result, _model = _run(
            document,
            shop,
            "convert",
            {"amount": 5, "unit": "km"},
            approver=shop.approver(),
            terminate_at=None,
            pass_at=None,
        )
        assert shop.calls == []
        assert shop.asks
        assert (result.status, result.detail["stop_reason"]) == (
            "aborted",
            "max_iterations",
        )

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_flagged_tool_with_no_approver_never_runs(self, document):
        shop = _Shop()

        def run() -> Any:
            return _run(
                document,
                shop,
                "convert",
                {"amount": 5, "unit": "km"},
                approver=None,
                no_approver=True,
                terminate_at=None,
                pass_at=None,
            )

        # `Agent` fails closed earlier than the template: nobody could be asked, so it never starts
        with pytest.raises(AgentError, match="nobody can approve"):
            run()
        assert shop.calls == []
        assert shop.asks == []


class TestNoInputValueIsRecorded:
    """D-001 of plan b6b24aef: the observation and the trace entry hold names, never values."""

    _SECRET = "sk-live-0123456789abcdefABCDEF"

    @staticmethod
    def _context(request: dict[str, Any]) -> dict[str, Any]:
        prompt = request["system_prompt"]
        found = re.search(
            r"<current_context><!\[CDATA\[\n(.*?)\n\]\]></current_context>",
            prompt,
            re.S,
        )
        assert found, "the reply shows no context"
        return json.loads(found.group(1))

    @staticmethod
    def _texts(model: runs.ScriptedModel) -> list[dict[str, Any]]:
        return [runs._request_text(call, req) for call, req in model.log]

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_secret_in_an_input_is_in_no_observation_trace_or_refusal_text(
        self, document
    ):
        shop = _Shop()
        _result, model = _run(
            document, shop, "report", {"title": self._SECRET, "body": "B"}
        )
        assert shop.calls[0][1]["title"] == self._SECRET  # the tool did get it
        reply = [t for t in self._texts(model) if t["label"] == "reply"][-1]["request"]
        context = self._context(reply)
        for key in ("observations", "agent_trace", "agent_feedback", "refused_actions"):
            assert self._SECRET not in json.dumps(context.get(key)), key
        assert context["observations"][0].startswith(
            "[Step 1] Tool: report | Input: your earlier tool_input (keys "
            "['title', 'body', 'level'], values not repeated here) | Result: "
        )
        entry = context["agent_trace"][0]
        assert entry["tool_input_keys"] == ["title", "body", "level"]
        assert "tool_input" not in entry
        assert entry["action"] == "report(['title', 'body', 'level'])"

    def test_a_refusal_text_names_the_keys_too(self):
        shop = _Shop(answer=False)
        _result, model = _run(
            "react_approval",
            shop,
            "convert",
            {"amount": 5, "unit": self._SECRET},
            approver=shop.approver(),
            terminate_at=None,
            pass_at=None,
        )
        assert shop.calls == [] and shop.asks
        # the extraction requests after the refusal show the feedback text in their context
        shown = [
            t["request"]["context"]["agent_feedback"]
            for t in self._texts(model)
            if "agent_feedback" in t["request"].get("context", {})
        ]
        assert shown
        assert all("convert(['amount', 'unit'])" in text for text in shown)
        assert all(self._SECRET not in text for text in shown)


class TestBounds:
    def _many(self, n: int, params: int) -> ToolRegistry:
        registry = ToolRegistry()
        for i in range(n):
            props = {f"p{j}": {"type": "string"} for j in range(params)}
            registry.register_function(
                lambda **kw: "r",
                name=f"t{i}",
                description="d",
                parameter_schema={"properties": props, "required": list(props)},
            )
        return registry

    def test_any_number_of_tools_is_one_call_state(self, subtests):
        for name in ["react", "reflexion"]:
            for tools, params in [(1, 3), (40, 3), (256, 8)]:
                with subtests.test(name=name, tools=tools, params=params):
                    states = _expand(name, self._many(tools, params)).states
                    assert len(states["run_tool"].call.choose.targets) == tools
                    assert len(states) == len(_expand(name, self._many(1, 0)).states)

    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_a_registry_that_expands_too_far_is_refused_by_code(self, name):
        with pytest.raises(
            TemplateExpansionError, match=r"too_many_nodes|output_too_large"
        ):
            _expand(name, self._many(256, 40))

    def test_a_hand_given_empty_tools_option_is_no_valid_graph(self):
        """The agent never builds it (``tool_options`` refuses an empty registry); by hand the load does:
        no call state is reachable, so the instantiated body is refused (no empty ``$each`` runs)."""
        with pytest.raises(InstantiationError, match="not a valid FSM definition"):
            instantiate_envelope(
                _envelope("react"),
                options={"tools": [], "max_iterations": 5},
                variables={
                    "think_instructions": "t",
                    "context_names": "c",
                    "tool_names": "n",
                },
            )

    def test_a_missing_tools_option_falls_back_to_the_default_example_tool(self):
        envelope = _envelope("react")
        definition, _ = instantiate_envelope(
            envelope,
            variables={
                "think_instructions": "t",
                "context_names": "c",
                "tool_names": "n",
            },
        )
        assert list(definition.states["run_tool"].call.choose.targets) == [
            "example_tool"
        ]

    def test_an_option_value_shaped_like_a_variable_is_never_substituted(self):
        # substituted, the name would be a good call target; left as it is, it is no name
        envelope = _envelope("react")
        named = [{"name": "{{tool_names}}", "keys": [], "parameters": []}]
        with pytest.raises(InstantiationError, match="string_pattern_mismatch"):
            instantiate_envelope(
                envelope,
                options={"tools": named, "max_iterations": 5},
                variables={
                    "think_instructions": "t",
                    "context_names": "c",
                    "tool_names": "substituted",
                },
            )


class TestToolsOfAnyNameAndNumber:
    """Names that are call targets but no state ids, names that differ by case, 1 and 40 tools."""

    @staticmethod
    def _registry(*names: str, calls: list[Any]) -> ToolRegistry:
        registry = ToolRegistry()
        for name in names:
            registry.register_function(
                lambda x, _name=name: calls.append((_name, x)) or "r",
                name=name,
                description="d",
                parameter_schema={"properties": {"x": {"type": "string"}}},
            )
        return registry

    def _selected(
        self, names: tuple[str, ...], tool: str, pattern: str = "react"
    ) -> tuple[Any, list[Any]]:
        calls: list[Any] = []
        model = runs.ScriptedModel(tool)
        # a short tool section: forty tools are over the instruction limit of the prompt
        with mock.patch.dict(
            pattern_inputs._TOOL_TEXTS, {"think_instructions": lambda *a, **k: "T"}
        ):
            agent = Agent(
                pattern,
                tools=self._registry(*names, calls=calls),
                **runs._config(),
                llm_interface=model,
            )
            return agent.run(_TASK), calls

    def test_the_selected_tool_runs_and_no_other(self, subtests):
        for pattern in ["react", "reflexion"]:
            for names, tool in [
                (("web-search",), "web-search"),
                (("a-b-c", "run_tool", "select"), "a-b-c"),
                (("2", "conclude"), "2"),
                (tuple(f"t{i}" for i in range(40)), "t39"),
                (("Search", "search"), "search"),
                (("search", "Search"), "Search"),
            ]:
                with subtests.test(pattern=pattern, names=names, tool=tool):
                    result, calls = self._selected(names, tool, pattern)
                    assert result.success
                    assert calls and set(calls) == {(tool, "1")}
                    assert set(result.detail["tools_used"]) == {tool}

    def test_a_name_in_another_case_is_no_tool(self):
        result, calls = self._selected(("search",), "Search")
        assert calls == [] and result.detail["stop_reason"] == "stalled"

    def test_more_parameters_than_a_call_passes_are_refused_by_name(self):
        registry = ToolRegistry()
        props = {f"p{i}": {"type": "string"} for i in range(65)}
        registry.register_function(
            lambda **kw: "r",
            name="wide",
            description="d",
            parameter_schema={"properties": props, "required": list(props)},
        )
        with pytest.raises(AgentError, match="wide"):
            tool_options(registry)

    def test_an_untyped_parameter_with_no_value_runs_nothing(self):
        calls: list[Any] = []
        registry = ToolRegistry()
        registry.register_function(
            lambda u, v: calls.append((u, v)),
            name="pair",
            description="d",
            parameter_schema={"properties": {"u": {}, "v": {}}},
        )
        model = runs.ScriptedModel("pair", tool_input={"u": 1})
        result = Agent("react", registry, **runs._config(), llm_interface=model).run(
            _TASK
        )
        assert calls == []
        assert "failed (inputs_missing)" in result.outputs["observations"][0]


class TestTheRefusalRecordFollowsTheCall:
    """D-013 of plan 86494fb1: ``refused_actions`` says "was not performed", so it never names a call
    (the same tool with the same arguments) that ran, before or after the refusal."""

    _ARGS: ClassVar[dict[str, Any]] = {"amount": 5, "unit": "km"}
    _RECORD = (
        "convert(['amount', 'unit']): was refused by the human approver and was not "
        "performed."
    )

    def _run(
        self,
        pattern: str,
        answers: list[bool],
        later_inputs: tuple[dict[str, Any], ...] = (),
        fails: bool = False,
    ) -> tuple[_Shop, Any, str]:
        """The shop, the result and the context section of the final reply. *answers* answers the asks
        in order (then the last one again); ask N sets the input the model extracts next."""
        shop = _Shop()
        if fails:

            def convert(amount: float, unit: str) -> str:
                shop.calls.append(("convert", {"amount": amount, "unit": unit}))
                raise RuntimeError("down")

            shop.tools.get("convert").execute_fn = convert
        model = runs.ScriptedModel(
            "convert", tool_input=self._ARGS, terminate_at=None, pass_at=None
        )
        later = iter(later_inputs)

        def ask(request: Any) -> bool:
            shop.asks.append(request)
            model.tool_input = next(later, model.tool_input)
            return answers[min(len(shop.asks), len(answers)) - 1]

        result = Agent(
            pattern,
            tools=shop.tools,
            **runs._config(),
            llm_interface=model,
            hitl=HumanInTheLoop(approval_callback=ask),
        ).run(_TASK)
        reply = [
            t["request"]
            for t in TestNoInputValueIsRecorded._texts(model)
            if t["label"] == "reply"
        ][-1]
        context = TestNoInputValueIsRecorded._context(reply)
        return shop, result, json.dumps(context.get("refused_actions") or [])

    @pytest.mark.parametrize("pattern", ["react", "reflexion"])
    def test_a_call_refused_and_then_approved_is_no_longer_called_refused(
        self, pattern
    ):
        shop, result, shown = self._run(pattern, [False, True])
        assert len(shop.asks) > 1 and shop.calls
        assert shown == "[]"
        assert not result.outputs.get("refused_actions")

    @pytest.mark.parametrize("pattern", ["react", "reflexion"])
    def test_a_refused_repeat_of_a_call_that_ran_adds_no_record(self, pattern):
        shop, result, shown = self._run(pattern, [True, False])
        assert len(shop.calls) == 1 and len(shop.asks) > 1
        assert shown == "[]"
        assert not result.outputs.get("refused_actions")

    def test_a_call_that_ran_and_failed_is_not_called_refused_either(self):
        shop, _result, shown = self._run("react", [False, True, False], fails=True)
        assert shop.calls
        assert shown == "[]"

    def test_the_same_keys_with_other_values_keep_the_record(self):
        other = {"amount": 7, "unit": "km"}
        shop, result, shown = self._run("react", [False, True], (other,))
        assert {c[1]["amount"] for c in shop.calls} == {7}
        assert result.outputs["refused_actions"] == [self._RECORD]
        assert self._RECORD in json.loads(shown)

    def test_a_call_that_was_only_refused_keeps_its_one_record(self):
        shop, result, _shown = self._run("react", [False])
        assert shop.calls == [] and len(shop.asks) > 1
        assert result.outputs["refused_actions"] == [self._RECORD]
