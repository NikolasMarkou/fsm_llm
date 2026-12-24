"""
Robust test suite for the FSM-LLM API class with enhanced 2-pass architecture.

This test file uses proper FSMDefinition objects and handles Pydantic default values
to ensure tests match real-world usage scenarios with complex stacking and workflows.
"""

from typing import Any
from unittest.mock import Mock

import pytest

from fsm_llm.core.definitions import (
    FSMDefinition,
    FSMError,
    ResponseGenerationResponse,
    State,
    Transition,
    TransitionCondition,
)
from fsm_llm.engine.api.conversation import API
from fsm_llm.llm import LLMInterface
from tests.test_fsm_llm.support import configure_mock_extract_field

# ======================================================================
# ROBUST FIXTURES WITH COMPLETE FSM DEFINITIONS
# ======================================================================


@pytest.fixture
def mock_llm_interface():
    """Fixture for a mocked LLM interface using the new 2-pass architecture."""
    mock_interface = Mock(spec=LLMInterface)

    # Default response generation response
    mock_response_generation = ResponseGenerationResponse(
        message="Hello TestUser! Nice to meet you.",
        reasoning="Generated greeting using extracted name",
    )

    # Set up method returns
    mock_interface.generate_response.return_value = mock_response_generation

    configure_mock_extract_field(mock_interface, {"name": "TestUser"})

    return mock_interface


# ======================================================================
# ADVANCED FIXTURES
# ======================================================================


@pytest.fixture
def multi_step_form_fsm():
    """Complex multi-step form FSM for elaborate testing."""
    states = {
        "welcome": State(
            id="welcome",
            description="Welcome state",
            conversation={
                "purpose": "Welcome user and start form",
                "response_instructions": "Welcome the user warmly and explain the form process",
            },
            transitions=[
                Transition(
                    target_state="personal_info",
                    description="Start personal info collection",
                    priority=1,
                )
            ],
        ),
        "personal_info": State(
            id="personal_info",
            description="Personal information collection",
            conversation={
                "purpose": "Collect name and email",
                "required_context_keys": ["name", "email"],
                "extraction_instructions": "Extract the user's name and email address",
                "response_instructions": "Ask for name and email separately. Validate email format.",
            },
            transitions=[
                Transition(
                    target_state="preferences",
                    description="Move to preferences after personal info",
                    conditions=[
                        TransitionCondition(
                            description="Personal info complete",
                            requires_context_keys=["name", "email"],
                        )
                    ],
                    priority=1,
                ),
                Transition(
                    target_state="validation_error",
                    description="Handle validation errors",
                    priority=2,
                ),
            ],
        ),
        "preferences": State(
            id="preferences",
            description="Preferences collection",
            conversation={
                "purpose": "Collect user preferences",
                "required_context_keys": ["communication_method", "interests"],
                "extraction_instructions": "Extract communication preferences and interests",
                "response_instructions": "Ask about communication preferences and interests",
            },
            transitions=[
                Transition(
                    target_state="confirmation",
                    description="Move to confirmation",
                    conditions=[
                        TransitionCondition(
                            description="Preferences collected",
                            requires_context_keys=["communication_method", "interests"],
                        )
                    ],
                    priority=1,
                ),
                Transition(
                    target_state="personal_info",
                    description="Go back to personal info",
                    priority=2,
                ),
            ],
        ),
        "validation_error": State(
            id="validation_error",
            description="Validation error handling",
            conversation={
                "purpose": "Handle and recover from validation errors",
                "response_instructions": "Apologize for the error and guide user to correct the issue",
            },
            transitions=[
                Transition(
                    target_state="personal_info",
                    description="Retry personal info",
                    priority=1,
                ),
                Transition(target_state="help", description="Get help", priority=2),
            ],
        ),
        "help": State(
            id="help",
            description="Help state",
            conversation={
                "purpose": "Provide help to user",
                "response_instructions": "Provide helpful guidance and support options",
            },
            transitions=[
                Transition(
                    target_state="personal_info",
                    description="Return to form",
                    priority=1,
                ),
                Transition(target_state="exit", description="Exit form", priority=2),
            ],
        ),
        "confirmation": State(
            id="confirmation",
            description="Confirmation state",
            conversation={
                "purpose": "Confirm all collected information",
                "response_instructions": "Show collected information and ask for confirmation",
            },
            transitions=[
                Transition(
                    target_state="complete",
                    description="Confirm and complete",
                    priority=1,
                ),
                Transition(
                    target_state="preferences",
                    description="Go back to edit",
                    priority=2,
                ),
            ],
        ),
        "complete": State(
            id="complete",
            description="Completion state",
            conversation={
                "purpose": "Form completed successfully",
                "response_instructions": "Thank the user and confirm successful completion",
            },
            transitions=[],  # Terminal
        ),
        "exit": State(
            id="exit",
            description="Exit state",
            conversation={
                "purpose": "User exited form",
                "response_instructions": "Acknowledge the exit and offer future assistance",
            },
            transitions=[],  # Terminal
        ),
    }

    return FSMDefinition(
        name="Multi-Step Form FSM",
        description="Complex form with validation and error handling",
        version="4.0",
        initial_state="welcome",
        persona="A helpful form assistant that guides users through data collection",
        states=states,
    )


@pytest.fixture
def decision_tree_fsm():
    """Decision tree FSM for testing branching logic."""
    states = {
        "root": State(
            id="root",
            description="Root decision point",
            conversation={
                "purpose": "Determine user's primary need",
                "required_context_keys": ["primary_need"],
                "extraction_instructions": "Identify the user's primary need or request type",
                "response_instructions": "Ask the user to specify their primary need",
            },
            transitions=[
                Transition(
                    target_state="technical_support",
                    description="Technical issues",
                    priority=1,
                ),
                Transition(
                    target_state="billing_inquiry",
                    description="Billing questions",
                    priority=2,
                ),
                Transition(
                    target_state="general_info",
                    description="General information",
                    priority=3,
                ),
            ],
        ),
        "technical_support": State(
            id="technical_support",
            description="Technical support branch",
            conversation={
                "purpose": "Handle technical issues",
                "required_context_keys": ["issue_type"],
                "extraction_instructions": "Identify the specific type of technical issue",
                "response_instructions": "Ask for details about the technical issue",
            },
            transitions=[
                Transition(
                    target_state="advanced_tech",
                    description="Complex technical issue",
                    priority=1,
                ),
                Transition(
                    target_state="basic_tech",
                    description="Basic technical issue",
                    priority=2,
                ),
                Transition(
                    target_state="escalation", description="Escalate issue", priority=3
                ),
            ],
        ),
        "billing_inquiry": State(
            id="billing_inquiry",
            description="Billing inquiry branch",
            conversation={
                "purpose": "Handle billing questions",
                "required_context_keys": ["billing_question_type"],
                "extraction_instructions": "Identify the type of billing question",
                "response_instructions": "Ask about the specific billing concern",
            },
            transitions=[
                Transition(
                    target_state="payment_issue",
                    description="Payment problems",
                    priority=1,
                ),
                Transition(
                    target_state="account_inquiry",
                    description="Account questions",
                    priority=2,
                ),
                Transition(
                    target_state="refund_request",
                    description="Refund requests",
                    priority=3,
                ),
            ],
        ),
        "general_info": State(
            id="general_info",
            description="General information",
            conversation={
                "purpose": "Provide general information",
                "response_instructions": "Provide helpful general information",
            },
            transitions=[
                Transition(
                    target_state="complete",
                    description="Information provided",
                    priority=1,
                )
            ],
        ),
        "advanced_tech": State(
            id="advanced_tech",
            description="Advanced tech",
            conversation={
                "purpose": "Advanced tech support",
                "response_instructions": "Provide advanced technical support",
            },
            transitions=[],
        ),
        "basic_tech": State(
            id="basic_tech",
            description="Basic tech",
            conversation={
                "purpose": "Basic tech support",
                "response_instructions": "Provide basic technical support",
            },
            transitions=[],
        ),
        "escalation": State(
            id="escalation",
            description="Escalation",
            conversation={
                "purpose": "Escalate to specialist",
                "response_instructions": "Escalate to a technical specialist",
            },
            transitions=[],
        ),
        "payment_issue": State(
            id="payment_issue",
            description="Payment issue",
            conversation={
                "purpose": "Handle payment issues",
                "response_instructions": "Help resolve payment issues",
            },
            transitions=[],
        ),
        "account_inquiry": State(
            id="account_inquiry",
            description="Account inquiry",
            conversation={
                "purpose": "Handle account questions",
                "response_instructions": "Answer account-related questions",
            },
            transitions=[],
        ),
        "refund_request": State(
            id="refund_request",
            description="Refund request",
            conversation={
                "purpose": "Process refund requests",
                "response_instructions": "Process the refund request",
            },
            transitions=[],
        ),
        "complete": State(
            id="complete",
            description="Complete",
            conversation={
                "purpose": "Process complete",
                "response_instructions": "Confirm completion and offer further assistance",
            },
            transitions=[],
        ),
    }

    return FSMDefinition(
        name="Decision Tree FSM",
        description="Complex decision tree for customer service",
        version="4.0",
        initial_state="root",
        states=states,
    )


@pytest.fixture
def sub_form_fsm():
    """Sub-FSM for testing nested form workflows."""
    states = {
        "collect_address": State(
            id="collect_address",
            description="Address collection",
            conversation={
                "purpose": "Collect detailed address information",
                "required_context_keys": ["street", "city", "zip_code"],
                "extraction_instructions": "Extract street address, city, and zip code",
                "response_instructions": "Ask for complete address information",
            },
            transitions=[
                Transition(
                    target_state="validate_address",
                    description="Validate collected address",
                    conditions=[
                        TransitionCondition(
                            description="All address fields present",
                            requires_context_keys=["street", "city", "zip_code"],
                        )
                    ],
                    priority=1,
                )
            ],
        ),
        "validate_address": State(
            id="validate_address",
            description="Address validation",
            conversation={
                "purpose": "Validate address format and existence",
                "response_instructions": "Validate the address and provide feedback",
            },
            transitions=[
                Transition(
                    target_state="address_complete",
                    description="Address valid",
                    priority=1,
                ),
                Transition(
                    target_state="collect_address",
                    description="Address invalid, retry",
                    priority=2,
                ),
            ],
        ),
        "address_complete": State(
            id="address_complete",
            description="Address collection complete",
            conversation={
                "purpose": "Address successfully collected and validated",
                "response_instructions": "Confirm address collection is complete",
            },
            transitions=[],  # Terminal
        ),
    }

    return FSMDefinition(
        name="Address Sub-Form",
        description="Sub-form for collecting and validating addresses",
        version="4.0",
        initial_state="collect_address",
        states=states,
    )


# ======================================================================
# COMPLEX FSM STACKING TESTS
# ======================================================================


class TestAdvancedFSMStacking:
    """A host push hands the child only the inputs it names and a host pop gives the parent
    only the keys it names, as a ``call`` state does."""

    @staticmethod
    def _api(fsm, llm) -> API:
        llm.generate_response.return_value = ResponseGenerationResponse(
            message="Processing..."
        )
        return API(fsm_definition=fsm, llm_interface=llm)

    def test_the_child_gets_only_the_named_inputs(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation(
            {"user_id": "u1", "session_id": "s1", "private_data": "stays"}
        )
        api.push_fsm(conv_id, sub_form_fsm, inputs=["user_id"])
        assert len(api.conversation_stacks[conv_id]) == 2
        assert api.get_data(conv_id) == {"user_id": "u1"}

    def test_a_push_with_no_inputs_hands_nothing_over(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1"})
        api.push_fsm(conv_id, sub_form_fsm)
        assert api.get_data(conv_id) == {}

    def test_inputs_may_be_expressions_over_the_current_frame(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1", "count": 2})
        api.push_fsm(
            conv_id,
            sub_form_fsm,
            inputs={
                "owner": {"var": "user_id"},
                "form_section": "address",
                "many": {">": [{"var": "count"}, 1]},
            },
        )
        assert api.get_data(conv_id) == {
            "owner": "u1",
            "form_section": "address",
            "many": True,
        }

    def test_a_missing_input_refuses_the_push_and_leaves_the_stack(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1"})
        with pytest.raises(FSMError, match="input it names is missing"):
            api.push_fsm(conv_id, sub_form_fsm, inputs=["user_id", "absent"])
        assert len(api.conversation_stacks[conv_id]) == 1
        assert not api._pending_push_ids and not api._temp_fsm_definitions

    def test_an_input_a_call_could_not_declare_is_refused(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1"})
        for declared in (["_internal"], ["api_key"], {"x": {"no_such_op": [1]}}):
            with pytest.raises(ValueError):
                api.push_fsm(conv_id, sub_form_fsm, inputs=declared)
        assert len(api.conversation_stacks[conv_id]) == 1

    def test_the_parent_gets_back_only_the_named_returns(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1", "kept": "parent"})
        api.push_fsm(conv_id, sub_form_fsm, inputs=["user_id"])
        api.update_context(
            conv_id, {"address": "1 Main St", "kept": "child", "scratch": "x"}
        )
        response = api.pop_fsm(conv_id, returns={"address_data": "address"})
        assert "address_data" in response
        assert api.get_data(conv_id) == {
            "user_id": "u1",
            "kept": "parent",
            "address_data": "1 Main St",
        }

    def test_a_pop_with_no_returns_hands_nothing_back(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1"})
        api.push_fsm(conv_id, sub_form_fsm, inputs=["user_id"])
        api.update_context(conv_id, {"user_id": "changed", "added": "child"})
        assert api.pop_fsm(conv_id) == "Resumed previous conversation."
        assert api.get_data(conv_id) == {"user_id": "u1"}

    def test_a_missing_return_refuses_the_pop_and_keeps_the_frame(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1"})
        api.push_fsm(conv_id, sub_form_fsm)
        api.update_context(conv_id, {"address": "1 Main St"})
        with pytest.raises(FSMError, match="returns name is missing"):
            api.pop_fsm(conv_id, returns={"a": "address", "b": "absent"})
        assert len(api.conversation_stacks[conv_id]) == 2
        api.pop_fsm(conv_id)
        assert api.get_data(conv_id) == {"user_id": "u1"}  # nothing was merged

    def test_independent_conversations_stack_independently(
        self, multi_step_form_fsm, sub_form_fsm, decision_tree_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id1, _ = api.start_conversation({"user": "Alice"})
        conv_id2, _ = api.start_conversation({"user": "Bob"})
        api.push_fsm(conv_id1, sub_form_fsm, inputs=["user"])
        api.push_fsm(conv_id2, decision_tree_fsm, inputs=["user"])
        assert len(api.conversation_stacks[conv_id1]) == 2
        assert len(api.conversation_stacks[conv_id2]) == 2
        assert api.get_data(conv_id1) == {"user": "Alice"}
        assert api.get_data(conv_id2) == {"user": "Bob"}

    def test_a_nested_workflow_returns_through_every_frame(
        self, multi_step_form_fsm, sub_form_fsm, decision_tree_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "complex_user"})
        api.push_fsm(conv_id, sub_form_fsm, inputs=["user_id"])
        api.push_fsm(conv_id, decision_tree_fsm, inputs=["user_id"])
        assert len(api.conversation_stacks[conv_id]) == 3

        api.update_context(conv_id, {"verdict": "requires_technical_support"})
        api.pop_fsm(conv_id, returns={"validation_result": "verdict"})
        assert len(api.conversation_stacks[conv_id]) == 2

        api.update_context(conv_id, {"address_status": "needs_validation"})
        api.pop_fsm(
            conv_id,
            returns={
                "validation_result": "validation_result",
                "address_status": "address_status",
            },
        )
        assert api.get_data(conv_id) == {
            "user_id": "complex_user",
            "validation_result": "requires_technical_support",
            "address_status": "needs_validation",
        }

    def test_error_handling_in_stacked_fsms(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = API(fsm_definition=multi_step_form_fsm, llm_interface=mock_llm_interface)
        conv_id, _ = api.start_conversation()
        with pytest.raises((FSMError, ValueError), match="Cannot pop from FSM stack"):
            api.pop_fsm(conv_id)
        with pytest.raises((FSMError, ValueError), match="Conversation not found"):
            api.push_fsm("non_existent_id", sub_form_fsm)

    def test_the_removed_options_are_refused_by_name(
        self, multi_step_form_fsm, sub_form_fsm, mock_llm_interface
    ):
        api = self._api(multi_step_form_fsm, mock_llm_interface)
        conv_id, _ = api.start_conversation({"user_id": "u1"})
        removed_push: dict[str, Any] = {
            "context_to_pass": {"a": 1},
            "return_context": {"a": 1},
            "shared_context_keys": ["user_id"],
            "preserve_history": True,
            "inherit_context": False,
        }
        for name, value in removed_push.items():
            with pytest.raises(TypeError, match=name):
                api.push_fsm(conv_id, sub_form_fsm, **{name: value})
        with pytest.raises(TypeError):
            api.push_fsm(conv_id, sub_form_fsm, {"a": 1})  # no positional options
        assert len(api.conversation_stacks[conv_id]) == 1
        api.push_fsm(conv_id, sub_form_fsm)
        for name, value in {
            "context_to_return": {"a": 1},
            "merge_strategy": "update",
        }.items():
            with pytest.raises(TypeError, match=name):
                api.pop_fsm(conv_id, **{name: value})
        with pytest.raises(TypeError):
            api.pop_fsm(conv_id, {"a": 1})
        assert len(api.conversation_stacks[conv_id]) == 2
        assert not hasattr(__import__("fsm_llm"), "ContextMergeStrategy")


# ======================================================================
# A6 — KeyboardInterrupt / SystemExit must not orphan the user turn
# ======================================================================


# ======================================================================
# F-SU-02: the prompt history window follows max_history_size
# ======================================================================
