"""The react and reflexion graph templates over tools of other shapes (plan b6b24aef, step 2, D-001, D-005).

``test_graph_pattern_bytes.py`` pins the 16 rows of the shipped ``search`` and ``calc`` (one string
parameter each) against the handler path. These rows run the same documents on a registry the corpus never
had: tools of one, two and three parameters (one of them optional with a default), one with none, one that
needs approval. They show that the generated ``call`` states pass the right arguments, that the approval
variant asks once per flagged call and never for an unflagged one, that a refusal runs nothing, and that the
record of a call names the key names of an input and never a value.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from fsm_llm.agents.pattern_tools import tool_options
from fsm_llm.core.definitions.executable import InstantiationError
from fsm_llm.core.definitions.executable_instance import (
    TemplateExpansionError,
    instantiate_envelope,
)
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables.namespaces import namespace_resolver
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.tools import ToolRegistry
from tests import pattern_runs as runs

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
    **script: Any,
) -> tuple[Any, runs.ScriptedModel]:
    model = runs.ScriptedModel(tool, tool_input=tool_input, **script)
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


class TestTheGeneratedStates:
    def test_a_run_state_per_tool_and_no_choose_state(self):
        shop = _Shop()
        states = _expand("react", shop.tools).states
        assert {s for s in states if s.startswith("run_")} == {
            "run_lookup",
            "run_convert",
            "run_report",
            "run_ping",
        }
        assert "run_tool" not in states
        for name in ("lookup", "convert", "report", "ping"):
            call = states[f"run_{name}"].call
            assert call.target == name
            assert call.choose is None
            assert call.on_failure == "call_failed"
            assert states[f"run_{name}"].id == f"run_{name}"

    def test_every_state_carries_the_template_id_as_its_origin(self):
        states = _expand("reflexion", _Shop().tools).states
        assert {s.origin for s in states.values()} == {"reflexion_graph"}

    def test_the_inputs_of_a_state_are_the_parameters_the_tool_takes(self):
        states = _expand("react", _Shop().tools).states
        assert set(states["run_lookup"].call.inputs) == {"query"}
        assert set(states["run_convert"].call.inputs) == {"amount", "unit"}
        # the optional parameter with a default is passed, with its default
        assert set(states["run_report"].call.inputs) == {"title", "body", "level"}
        assert states["run_report"].call.inputs["level"] == {
            "if": [
                {"!=": [{"var": "tool_input.level"}, None]},
                {"var": "tool_input.level"},
                "info",
            ]
        }
        # a tool with no parameter is called with none: the list form of no inputs
        assert tuple(states["run_ping"].call.inputs) == ()
        assert states["run_convert"].call.inputs["amount"] == {
            "var": "tool_input.amount"
        }

    def test_the_one_required_string_parameter_falls_back_to_the_task_only(self):
        states = _expand("react", _Shop().tools).states
        assert states["run_lookup"].call.inputs["query"] == {
            "if": [
                {"!!": [{"var": "tool_input"}]},
                {"var": "tool_input.query"},
                {"var": "task"},
            ]
        }
        # two required parameters are never guessed from the task
        assert "task" not in json.dumps(states["run_convert"].call.inputs)

    def test_a_state_records_the_key_names_it_passes(self):
        states = _expand("react", _Shop().tools).states
        assert states["run_report"].set["tool_keys"] == ["title", "body", "level"]
        assert states["run_ping"].set["tool_keys"] == []
        assert states["run_lookup"].set["no_tool_streak"] == 0

    def test_select_has_one_gated_edge_per_tool_with_its_own_priority(self):
        edges = _expand("react", _Shop().tools).states["select"].transitions
        tool_edges = [e for e in edges if e.target_state.startswith("run_")]
        assert [e.target_state for e in tool_edges] == [
            "run_lookup",
            "run_convert",
            "run_report",
            "run_ping",
        ]
        assert [e.priority for e in tool_edges] == [3, 4, 5, 6]
        for edge, name in zip(
            tool_edges, ("lookup", "convert", "report", "ping"), strict=True
        ):
            assert edge.conditions[0].logic == {"==": [{"var": "tool_name"}, name]}
        assert [e.target_state for e in edges[:2]] == ["premature", "no_tool"]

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

    def test_the_approval_variant_marks_every_generated_call_state(self):
        plain = _expand("react", _Shop().tools).states
        approval = _expand("react_approval", _Shop().tools).states
        for name in ("lookup", "convert", "report", "ping"):
            assert "approval_required" not in plain[f"run_{name}"].set
            assert approval[f"run_{name}"].set["approval_required"] is True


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
        assert result.stop_reason == "answered"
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
        assert result.stop_reason == "answered"
        assert shop.calls and all(
            c == ("convert", {"amount": 5, "unit": "km"}) for c in shop.calls
        )

    def test_a_missing_required_parameter_fails_the_call_and_runs_nothing(self):
        shop = _Shop()
        result, _model = _run("react", shop, "report", {"title": "T"})
        assert shop.calls == []
        # the call ended `failed/inputs_missing` and the graph recorded it like a tool that ran and failed
        assert result.trace.tool_calls[0].tool_name == "report"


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
        assert (result.status, result.stop_reason) == ("aborted", "max_iterations")

    @pytest.mark.parametrize("document", ["react", "reflexion"])
    def test_a_flagged_tool_with_no_approver_never_runs(self, document):
        shop = _Shop()
        _run(
            document,
            shop,
            "convert",
            {"amount": 5, "unit": "km"},
            approver=None,
            terminate_at=None,
            pass_at=None,
        )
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

    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_twenty_tools_expand_within_the_bounds(self, name):
        states = _expand(name, self._many(20, 3)).states
        assert len([s for s in states if s.startswith("run_")]) == 20

    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_the_most_tools_the_option_takes_still_expand(self, name):
        states = _expand(name, self._many(256, 3)).states
        assert len([s for s in states if s.startswith("run_")]) == 256

    @pytest.mark.parametrize("name", ["react", "reflexion"])
    def test_a_registry_that_costs_too_many_evaluations_is_refused_by_code(self, name):
        with pytest.raises(TemplateExpansionError, match="too_many_evaluations"):
            _expand(name, self._many(256, 8))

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
        assert "run_example_tool" in definition.states

    def test_an_option_value_with_template_syntax_is_refused(self):
        envelope = _envelope("react")
        poisoned = [
            {"name": "{{task}}", "keys": [], "parameters": []},
        ]
        with pytest.raises(TemplateExpansionError, match="option_marker") as caught:
            instantiate_envelope(
                envelope,
                options={"tools": poisoned, "max_iterations": 5},
                variables={
                    "think_instructions": "t",
                    "context_names": "c",
                    "tool_names": "n",
                },
            )
        assert "{{task}}" not in str(caught.value)
