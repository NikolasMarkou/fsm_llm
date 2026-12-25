"""Context keys, defaults and the error and log message templates of the agents."""

from __future__ import annotations

from fsm_llm.constants import CONTEXT_KEY_AGENT_TRACE, DEFAULT_TEMPERATURE
from fsm_llm.llm import DEFAULT_MAX_TOKENS
from fsm_llm.tools.constants import ContextKeys as _ToolContextKeys
from fsm_llm.tools.constants import Defaults as _ToolDefaults


class ContextKeys(_ToolContextKeys):
    """Standard context keys used across the agents package."""

    # Task
    TASK = "task"

    # ParallelReact: the list of calls one think turn selects.
    TOOL_CALLS = "tool_calls"
    REASONING = "reasoning"
    SHOULD_TERMINATE = "should_terminate"

    # Tool execution results
    TOOL_RESULT = "tool_result"
    TOOL_ERROR = "tool_error"
    TOOL_STATUS = "tool_status"

    # Observations accumulated across iterations
    OBSERVATIONS = "observations"
    OBSERVATION_COUNT = "observation_count"

    # No pattern writes or reads it and no state extracts it: the
    # answer is the speaking state's reply or a pattern answer key. Kept in
    # RUN_OUTPUT_KEYS, so a caller cannot put a ready-made answer into the
    # context the final state's prompt shows.
    FINAL_ANSWER = "final_answer"
    CONFIDENCE = "confidence"

    # Budget tracking
    ITERATION_COUNT = "iteration_count"
    MAX_ITERATIONS_REACHED = "max_iterations_reached"
    # Why a run was forced to stop (a ``StopReason`` value), written only by
    # the state or primitive that forced it (stall, forced pass); unset on a forced stop
    # means ``StopReason.MAX_ITERATIONS``.
    # Public, never internal-prefixed: `API.get_data` drops internal keys, so the label of a forced pass would be lost; callers never supply it.
    FORCED_STOP_REASON = "forced_stop_reason"
    # Why the last loop turn did nothing (an executor warning, a HITL denial),
    # for the next think turn's prompt. Not a transient key: the compactor
    # would delete it before think reads it.
    AGENT_FEEDBACK = "agent_feedback"
    # Gated calls a human approver refused in this run and that did not run: a
    # list of sentences (tool, key names of the call, "was refused ... and was
    # not performed"), written by the `denied` states of a graph. Kept to the
    # end of the run and read by the conclude prompt.
    # Never report a denial through `agent_feedback` (cleared on think exit) or as an observation (it counts as evidence); word each entry as a final fact, not a pending item.
    REFUSED_ACTIONS = "refused_actions"

    # Internal run key (internal prefix, so it never reaches a prompt or `final_context`).
    REPLAN_COUNT = "_replan_count"

    # HITL
    APPROVAL_REQUIRED = "approval_required"
    APPROVAL_GRANTED = "approval_granted"
    # Reserved: the engine's grant lives in memory (`engine/api/primitive_approval.py`) and
    # nothing writes or reads these two. Caller context may still never supply them
    # (`RUN_OUTPUT_KEYS`), so a policy that reads the context cannot be fed one.
    DRIVER_APPROVAL = "_approval_granted"
    APPROVALS_SPENT = "_approvals_spent"

    # Agent trace
    AGENT_TRACE = CONTEXT_KEY_AGENT_TRACE

    # Reflexion
    EVALUATION_PASSED = "evaluation_passed"
    EVALUATION_SCORE = "evaluation_score"
    EVALUATION_FEEDBACK = "evaluation_feedback"
    EPISODIC_MEMORY = "episodic_memory"
    REFLECTION_COUNT = "reflection_count"
    REFLECTION = "reflection"
    LESSONS = "lessons"

    # Plan-and-Execute
    PLAN_STEPS = "plan_steps"
    CURRENT_STEP_INDEX = "current_step_index"
    STEP_RESULTS = "step_results"
    ALL_STEPS_COMPLETE = "all_steps_complete"
    STEP_FAILED = "step_failed"
    STEP_RESULT = "step_result"
    CURRENT_STEP_DESCRIPTION = "current_step_description"
    # The plan a replan revises (stash, see RESULT_DROPPED_CONTEXT_KEYS).
    PREVIOUS_PLAN_STEPS = "previous_plan_steps"

    # REWOO
    EVIDENCE = "evidence"
    # One entry per executed plan step: {"id", "tool_name", "success"}. The
    # verdict of the document reads it (at least one True), not the evidence mapping.
    EVIDENCE_STATUS = "evidence_status"
    PLAN_BLUEPRINT = "plan_blueprint"
    # True once the plan extraction was cut off at max_tokens, so no tool ran
    # (written only by REWOO's plan executor; a run output).
    PLAN_CUT_OFF = "plan_cut_off"
    # The trace entries the plan executor returns; `solve` merges them into `agent_trace`
    # (a `call` state may not write that name). A stash, see RESULT_DROPPED_CONTEXT_KEYS.
    REWOO_TRACE = "rewoo_trace"
    # The record of the tool a plan step just ran (``rewoo`` and ``plan_execute``), and whether a call
    # is ready to run. The graph drops both before its last reply.
    ACT_RESULT = "act_result"
    PLAN_PENDING = "plan_pending"

    # Evaluator-Optimizer
    GENERATED_OUTPUT = "generated_output"
    EVALUATION_RESULT = "evaluation_result"
    REFINEMENT_FEEDBACK = "refinement_feedback"
    REFINEMENT_COUNT = "refinement_count"
    PREVIOUS_OUTPUT = "previous_output"

    # The record of the ``remember`` call state of the memory variant of ``react`` (a stash, see
    # RESULT_DROPPED_CONTEXT_KEYS).
    REMEMBER_RESULT = "remember_result"
    # The record and the verdict of the ``verify`` call state of the verify variant of ``react`` (stashes, see
    # RESULT_DROPPED_CONTEXT_KEYS).
    VERIFY_RESULT = "verify_result"
    VERIFICATION = "verification"

    # Maker-Checker
    QUALITY_SCORE = "quality_score"
    DRAFT_OUTPUT = "draft_output"
    CHECKER_FEEDBACK = "checker_feedback"
    CHECKER_PASSED = "checker_passed"
    REVISION_COUNT = "revision_count"
    PREVIOUS_DRAFT = "previous_draft"

    # Prompt Chaining
    CHAIN_STEP_INDEX = "chain_step_index"
    CHAIN_STEP_RESULT = "chain_step_result"
    CHAIN_RESULTS = "chain_results"
    GATE_PASSED = "gate_passed"

    # Self-Consistency
    SAMPLES = "samples"
    SAMPLE_ENTRIES = "sample_entries"
    AGGREGATED_ANSWER = "aggregated_answer"
    ANSWER_TRUNCATED = "answer_truncated"

    # Orchestrator-Workers
    SUBTASKS = "subtasks"
    WORKER_RESULTS = "worker_results"
    # Subtasks over max_workers that never ran; kept out of worker_results.
    SKIPPED_SUBTASKS = "skipped_subtasks"
    WORKER_DELEGATION = "worker_delegation"  # what one round tells ``collect``
    ALL_COLLECTED = "all_collected"

    # Debate
    PROPOSITION = "proposition"
    CRITIQUE = "critique"
    COUNTER_ARGUMENT = "counter_argument"
    JUDGE_VERDICT = "judge_verdict"
    DEBATE_ROUNDS = "debate_rounds"
    CURRENT_ROUND = "current_round"
    CONSENSUS_REACHED = "consensus_reached"

    # ADaPT
    ATTEMPT_RESULT = "attempt_result"
    ATTEMPT_SUCCEEDED = "attempt_succeeded"
    SUBTASK_RESULTS = "subtask_results"
    # How a decomposition's subtasks combine: "AND" (all) or "OR" (any).
    OPERATOR = "operator"
    CURRENT_DEPTH = "current_depth"


class Defaults(_ToolDefaults):
    """Default configuration values."""

    TEMPERATURE = DEFAULT_TEMPERATURE
    MAX_TOKENS = DEFAULT_MAX_TOKENS
    MAX_ITERATIONS = 10
    TIMEOUT_SECONDS = 300.0
    MCP_TIMEOUT_SECONDS = 30.0
    REMOTE_TOOL_TIMEOUT_SECONDS = 120.0  # RemoteAgentTool's HTTP call
    MAX_OBSERVATIONS = 20
    MAX_TASK_PREVIEW_LENGTH = 200
    # Cap on the ``instructions`` setting of an agent. They are prefixed to prompt slots that
    # core caps at 5000 chars; a ReAct think slot grows with the tool list, so
    # long instructions plus a large registry can still fail the FSM load.
    MAX_INSTRUCTIONS_LENGTH = 2000

    # Multiplier for computing hard iteration ceiling from max_iterations.
    # Each agent cycle uses multiple FSM transitions; this factor provides
    # headroom so the FSM can finish its current cycle before the budget
    # check fires.
    FSM_BUDGET_MULTIPLIER = 3
    # Native function calling (the ``native_fc`` file): core steps per model
    # loop turn (the model, its calls read, run and written down) and the steps allowed on
    # top of them (the forced-tool and repair turns, each with the state that
    # applies its reply, and the edge to the outcome). Step ceiling = per turn x max_iterations + post-loop.
    NATIVE_FC_STEPS_PER_TURN = 4
    NATIVE_FC_POST_LOOP_STEPS = 12

    # Reflexion
    MAX_REFLECTIONS = 3

    # Plan-and-Execute
    MAX_PLAN_STEPS = 10
    MAX_REPLANS = 2

    # Self-Consistency
    SAMPLE_TEMPERATURE_RANGE = (0.5, 1.0)

    # Orchestrator
    MAX_WORKERS = 5

    # ADaPT
    # Subtasks run per decomposition; extra ones are dropped with a WARNING.
    ADAPT_MAX_SUBTASKS = 8

    # AgentServer: agent runs in flight at once; one more request gets 503.
    SERVER_MAX_CONCURRENT = 8


class ErrorMessages:
    """Standard error messages."""

    EXECUTE_WITHOUT_GATED = (
        "{registry}.execute does not accept the keyword argument 'gated': a "
        "ToolRegistry subclass must keep the signature "
        "execute(tool_call, *, gated=False) (agents pass gated=True for a call "
        "an approver granted, so it is never re-run)"
    )
    PROMPT_CACHE_WITH_INTERFACE = (
        "enable_prompt_cache=True cannot apply to an injected "
        "llm_interface: response caching is a setting (litellm caching=True) "
        "of the interface core builds, and an injected interface owns its own "
        "settings. Enable caching on the interface you inject, or drop "
        "llm_interface"
    )
    # The answer when no speaking state replied (base and PromptChain).
    NO_ANSWER = "Agent could not determine an answer."
    EMPTY_CHAIN = "Cannot create prompt chain agent with empty chain"
    PROMPT_SLOT_OVERFLOW = (
        "Agent prompt too long: {slot} exceeds core's {limit}-character "
        "instruction limit. It holds the agent instructions ({instructions} "
        "characters) and, in tool-using patterns, the tool catalogue ({tools} "
        "tools). Shorten the instructions setting, "
        "shorten tool descriptions or register fewer tools."
    )


class LogMessages:
    """Standard log message templates."""

    TOOL_SELECTED = "Selected tool: {name} with input: {input}"
    TOOL_EXECUTED = "Tool '{name}' executed successfully"
    TOOL_FAILED = "Tool '{name}' failed: {error}"
    PLAN_STEP = "Executing plan step {current}/{total}: {description}"
