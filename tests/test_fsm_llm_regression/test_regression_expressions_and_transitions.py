"""Regression tests for plan 5 verified bugs in fsm_llm."""

import json
import sys
from unittest.mock import MagicMock, patch

import pytest

# ── B1: converse() catches all ValueError ─────────────────────


class TestConverseValueErrorCatchAll:
    """B1: converse() should not replace arbitrary ValueErrors with 'Conversation not found'."""

    def test_internal_valueerror_preserved(self):
        """A ValueError from process_message should propagate with original message."""
        from fsm_llm.engine.api.conversation import API
        from fsm_llm.engine.api.events import open_event_log

        api = API.__new__(API)
        api._stack_lock = __import__("threading").Lock()
        api.conversation_stacks = {"conv-1": [MagicMock(fsm_conversation_id="conv-1")]}
        api._last_accessed = {}
        # __new__ bypasses __init__: every API has an event log, in memory by default
        api._event_log, api._owns_event_log = open_event_log(None)

        mock_manager = MagicMock()
        mock_manager.process_message.side_effect = ValueError(
            "context_update must be a dictionary"
        )
        api.fsm_manager = mock_manager

        with pytest.raises(ValueError, match="context_update must be a dictionary"):
            api.converse("hello", "conv-1")


# ── B2: max_history_size=0 never trims ────────────────────────


class TestHistorySizeZero:
    """B2: Conversation with max_history_size=0 should keep exchanges empty."""

    def test_exchanges_dont_accumulate_at_size_zero(self):
        from fsm_llm.core.definitions import Conversation

        conv = Conversation(max_history_size=0)
        conv.add_user_message("hello")
        conv.add_system_message("hi")
        conv.add_user_message("how are you")
        conv.add_system_message("good")
        # With max_history_size=0, exchanges should not accumulate
        assert len(conv.exchanges) == 0


# ── B3: priority > 500 always BLOCKED ─────────────────────────


class TestHighPriorityTransition:
    """B3: A single unconditional transition with priority > 500 should not be BLOCKED."""

    def test_single_transition_priority_600_is_deterministic(self):
        from fsm_llm.core.definitions import State, Transition
        from fsm_llm.core.transition_evaluator import (
            TransitionEvaluator,
            TransitionEvaluatorConfig,
        )

        evaluator = TransitionEvaluator(config=TransitionEvaluatorConfig())
        state = State(
            id="s1",
            description="Test state",
            conversation={
                "purpose": "Testing",
            },
            transitions=[
                Transition(target_state="s2", description="Go forward", priority=600)
            ],
        )
        from fsm_llm.core.definitions import FSMContext

        result = evaluator.evaluate_transitions(state, FSMContext())
        assert result.result_type.value == "deterministic", (
            f"Expected deterministic but got {result.result_type.value}"
        )

    def test_single_transition_priority_900_is_deterministic(self):
        from fsm_llm.core.definitions import State, Transition
        from fsm_llm.core.transition_evaluator import (
            TransitionEvaluator,
            TransitionEvaluatorConfig,
        )

        evaluator = TransitionEvaluator(config=TransitionEvaluatorConfig())
        state = State(
            id="s1",
            description="Test state",
            conversation={
                "purpose": "Testing",
            },
            transitions=[Transition(target_state="s2", description="Go", priority=900)],
        )
        from fsm_llm.core.definitions import FSMContext

        result = evaluator.evaluate_transitions(state, FSMContext())
        assert result.result_type.value == "deterministic"


# ── B6: Empty message returns raw JSON ────────────────────────


class TestEmptyMessageFallback:
    """B6: Empty string message should not cause raw JSON to be returned."""

    def test_empty_message_does_not_return_raw_json(self):
        """data.get('message') == '' should NOT return raw JSON as the chat message."""
        from fsm_llm.llm import LiteLLMInterface

        interface = LiteLLMInterface.__new__(LiteLLMInterface)
        interface.model = "test"

        json_str = json.dumps({"message": "", "reasoning": "brief"})
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = json_str

        result = interface._parse_response_generation_response(mock_response)
        assert result.message != json_str, (
            f"Message should not be raw JSON: {result.message!r}"
        )


# ── B7: and/or return bool instead of values ──────────────────


class TestAndOrReturnValues:
    """B7: and/or should return actual values per JsonLogic spec, not True/False."""

    def test_or_returns_first_truthy_value(self):
        from fsm_llm.core.expressions import evaluate_logic

        result = evaluate_logic({"or": [0, "default"]}, {})
        assert result == "default", f"Expected 'default', got {result!r}"

    def test_or_coalesce_pattern(self):
        from fsm_llm.core.expressions import evaluate_logic

        result = evaluate_logic({"or": [{"var": "x"}, "fallback"]}, {})
        assert result == "fallback", f"Expected 'fallback', got {result!r}"

    def test_and_returns_last_truthy_value(self):
        from fsm_llm.core.expressions import evaluate_logic

        result = evaluate_logic({"and": [1, 2, 3]}, {})
        assert result == 3, f"Expected 3, got {result!r}"

    def test_and_returns_first_falsy_value(self):
        from fsm_llm.core.expressions import evaluate_logic

        result = evaluate_logic({"and": [1, 0, 3]}, {})
        assert result == 0, f"Expected 0, got {result!r}"


# ── B8: > and >= crash on chained comparisons ─────────────────


class TestGreaterThanChaining:
    """B8: > and >= should support chained comparisons like < and <=."""

    def test_greater_than_three_operands(self):
        from fsm_llm.core.expressions import evaluate_logic

        result = evaluate_logic({">": [3, 2, 1]}, {})
        assert result is True, f"Expected True for 3 > 2 > 1, got {result!r}"

    def test_greater_or_equal_three_operands(self):
        from fsm_llm.core.expressions import evaluate_logic

        result = evaluate_logic({">=": [3, 2, 2]}, {})
        assert result is True, f"Expected True for 3 >= 2 >= 2, got {result!r}"

    def test_greater_than_chained_false(self):
        from fsm_llm.core.expressions import evaluate_logic

        result = evaluate_logic({">": [3, 2, 5]}, {})
        assert result is False, f"Expected False for 3 > 2 > 5, got {result!r}"


# ── B9: Handler system metadata leaks into LLM prompts ────────


class TestHandlerMetadataLeak:
    """B9: handler metadata under internal-prefix keys is filtered by get_user_visible_data.

    D-003 (plan 0068b055): the bare key ``system`` is no longer special-cased;
    it is an ordinary key. Metadata belongs under ``_``/``system_``/``internal_``.
    """

    def test_system_key_filtered_from_visible_data(self):
        from fsm_llm.core.definitions import FSMContext

        ctx = FSMContext()
        ctx.data["name"] = "Alice"
        ctx.data["system_x"] = {"handlers": {"PRE_PROCESSING": [{"name": "h1"}]}}
        ctx.data["_x"] = "hidden"
        ctx.data["internal_x"] = "hidden"
        ctx.data["system"] = "visible"

        visible = ctx.get_user_visible_data()
        for hidden in ("system_x", "_x", "internal_x"):
            assert hidden not in visible, (
                f"Handler metadata under {hidden!r} should not appear in user-visible data"
            )
        assert visible == {"name": "Alice", "system": "visible"}


# ── B14: Validator cycle normalization broken ─────────────────


class TestCycleNormalization:
    """B14: Same cycle from different starting points should be deduplicated."""

    def test_cycle_dedup_from_different_starts(self):
        from fsm_llm.core.definitions import FSMDefinition, State, Transition
        from fsm_llm.core.verify import FSMValidator

        # Create a simple cycle: A -> B -> C -> A
        fsm_def = FSMDefinition(
            name="test_cycle",
            description="Test cycle detection",
            initial_state="A",
            states={
                "A": State(
                    id="A",
                    description="State A",
                    conversation={
                        "purpose": "A",
                    },
                    transitions=[Transition(target_state="B", description="to B")],
                ),
                "B": State(
                    id="B",
                    description="State B",
                    conversation={
                        "purpose": "B",
                    },
                    transitions=[Transition(target_state="C", description="to C")],
                ),
                "C": State(
                    id="C",
                    description="State C",
                    conversation={
                        "purpose": "C",
                    },
                    transitions=[
                        Transition(target_state="A", description="to A"),
                        Transition(target_state="end", description="to end"),
                    ],
                ),
                "end": State(
                    id="end",
                    description="End",
                    conversation={
                        "purpose": "Done",
                    },
                    state_type="terminal",
                ),
            },
        )
        info = FSMValidator(fsm_def.model_dump()).validate().info
        assert [m for m in info if m.startswith("Cycle")] == [
            "Cycle detected: A → B → C"
        ]


class TestEveryLoopIsReportedOnce:
    """One line per strongly connected component, whatever the number of its simple cycles."""

    @staticmethod
    def _cycles(edges, count):
        from fsm_llm.core.verify import FSMValidator

        states = {
            f"s{i}": {
                "id": f"s{i}",
                "description": "d",
                "transitions": [
                    {"target_state": f"s{j}", "description": "go"}
                    for j in edges.get(i, [])
                ],
            }
            for i in range(count)
        }
        fsm = {
            "name": "g",
            "description": "d",
            "initial_state": "s0",
            "states": states,
        }
        result = FSMValidator(fsm).validate()
        assert result.is_valid, result.errors
        return [m for m in result.info if "ycle" in m], result.warnings

    def test_parallel_transitions_and_self_loops_each_give_one_line(self):
        lines, _ = self._cycles({0: [1, 1], 1: [0, 2], 2: [2, 3]}, 4)
        assert lines == ["Cycle detected: s0 → s1", "Cycle detected: s2"]

    def test_a_trap_is_a_warning_and_no_info_line(self):
        lines, warnings = self._cycles({0: [1, 3], 1: [2], 2: [1]}, 4)
        assert lines == []
        assert [w for w in warnings if "Trap" in w and "'s1', 's2'" in w]

    def test_a_long_chain_with_a_back_edge_stays_iterative(self):
        count = 3000
        edges = {i: [i + 1] for i in range(count - 1)}
        edges[count - 2] = [0, count - 1]
        lines, _ = self._cycles(edges, count)
        assert len(lines) == 1 and lines[0].count("→") == count - 2

    def test_a_dense_graph_is_one_line(self):
        count = 14
        edges = {i: [j for j in range(count) if j != i] for i in range(count - 1)}
        lines, _ = self._cycles(edges, count)
        assert lines == ["Cycle detected: s0 → s1"]


# ── B10: Transition info ignored in response prompt ───────────


class TestTransitionInfoInPrompt:
    """B10: _build_final_state_context_section should include transition info."""

    def test_transition_info_included_when_transition_occurred(self):
        from fsm_llm.context.layout import ResponseGenerationPromptBuilder
        from fsm_llm.core.definitions import State

        builder = ResponseGenerationPromptBuilder()
        state = State(
            id="confirm",
            description="Confirm details",
            conversation={
                "purpose": "Confirm",
            },
        )
        sections = builder._build_final_state_context_section(
            state, transition_occurred=True, previous_state="collect_info"
        )
        joined = "\n".join(sections)
        assert "collect_info" in joined, (
            "Previous state should appear in prompt when transition occurred"
        )


# ── B20: --version requires --fsm ────────────────────────────


class TestVersionFlag:
    """B20: --version should work without --fsm argument."""

    def test_version_without_fsm(self):
        """python -m fsm_llm --version should not require --fsm."""
        from fsm_llm.__main__ import main_cli

        with pytest.raises(SystemExit) as exc_info:
            with patch.object(sys, "argv", ["prog", "--version"]):
                main_cli()
        # Should exit 0 (success) not 2 (argparse error)
        assert exc_info.value.code == 0, (
            f"Expected exit code 0 for --version, got {exc_info.value.code}"
        )


# ── B11: Incomplete XML tag sanitization ──────────────────────


class TestXMLTagSanitization:
    """B11: Critical prompt tags should be sanitized in user input."""

    def test_user_message_tag_sanitized(self):
        from fsm_llm.context.layout import BasePromptBuilder

        builder = BasePromptBuilder.__new__(BasePromptBuilder)
        # These tags are used in prompts and should be escaped
        text = "<user_message>injected</user_message>"
        result = builder._sanitize_text_for_prompt(text)
        assert "<user_message>" not in result, "user_message tag should be sanitized"

    def test_response_instructions_tag_sanitized(self):
        from fsm_llm.context.layout import BasePromptBuilder

        builder = BasePromptBuilder.__new__(BasePromptBuilder)
        text = "<response_instructions>evil</response_instructions>"
        result = builder._sanitize_text_for_prompt(text)
        assert "<response_instructions>" not in result

    def test_extracted_data_tag_sanitized(self):
        from fsm_llm.context.layout import BasePromptBuilder

        builder = BasePromptBuilder.__new__(BasePromptBuilder)
        text = "<extracted_data>injected</extracted_data>"
        result = builder._sanitize_text_for_prompt(text)
        assert "<extracted_data>" not in result
