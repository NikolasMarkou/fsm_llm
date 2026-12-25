"""State names and native function-calling names of every agent pattern FSM."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Agent FSM state names
# ---------------------------------------------------------------------------
# Each class names every state of its pattern's FSM; never write a state id as a string literal in a builder (a rename leaves a reader of the old id).


class PromptChainStates:
    """States in the Prompt Chaining agent FSM (dynamic)."""

    OUTPUT = "output"
    STEP_PREFIX = "step_"


class SelfConsistencyStates:
    """States in the Self-Consistency agent FSM."""

    GENERATE = "generate"


class NativeFCStates:
    """States in the native function-calling FSM (the ``native_fc`` file)."""

    READ_REPLY = "read_reply"
    RUN_TOOLS = "run_tools"
    RECORD_TURN = "record_turn"
    FORCE_FINAL = "force_final"
    READ_FORCED = "read_forced"
    RUN_FORCED = "run_forced"
    RECORD_FORCED = "record_forced"
    REPAIR = "repair"
    CHECK_REPAIR = "check_repair"
    CONCLUDE = "conclude"
    DONE_OK = "done_ok"
    DONE_FORCED = "done_forced"
    DONE_FAILED = "done_failed"
    # States past the model loop's deadline check: a run that reached one
    # finishes even when the wall clock is spent (core's
    # ``seconds_exempt_states``). Only ``call_model`` starts a loop model turn,
    # so the clock is checked before each one.
    SECONDS_EXEMPT = frozenset(
        {
            READ_REPLY,
            RUN_TOOLS,
            RECORD_TURN,
            FORCE_FINAL,
            READ_FORCED,
            RUN_FORCED,
            RECORD_FORCED,
            REPAIR,
            CHECK_REPAIR,
            CONCLUDE,
            DONE_OK,
            DONE_FORCED,
            DONE_FAILED,
        }
    )


class NativeFCContextKeys:
    """Context keys of the native function-calling FSM.

    ``MODEL_REPLY``, ``FORCED_REPLY`` and ``REPAIR_REPLY`` are the result keys
    of the three llm states (core treats them as handler-only). The
    three message keys are the transcripts those states send (internal: no
    prompt, extraction or ``get_data`` reaches them). Every other key is
    written only by the native primitives (``agents/native_fc_turns.py``).
    """

    # The run's transcript: the task as a user turn, then one paired
    # tool exchange per tool turn (``call_model`` sends it).
    TRANSCRIPT = "_native_messages"
    # Copies of the transcript plus one nudge user turn, sent by the
    # post-loop forced-tool and repair turns only.
    FORCE_MESSAGES = "_native_force_messages"
    REPAIR_MESSAGES = "_native_repair_messages"
    # Records of llm states.
    MODEL_REPLY = "model_reply"
    FORCED_REPLY = "forced_reply"
    REPAIR_REPLY = "repair_reply"
    # The calls of the reply just read, as the graph applies them, and what they returned.
    CALLS = "native_calls"
    RESULTS = "native_results"
    # The run's answer: the final turn's text, or a repair that parsed.
    ANSWER = "native_answer"
    # How the model loop ended (a ``NativeLoopEnd`` value); "" while it runs.
    LOOP_END = "loop_end"
    # Post-loop routing, written when the loop ends.
    FORCE_PENDING = "force_final_pending"
    REPAIR_PENDING = "repair_pending"
    # Carried to ``conclude`` and left out of ``final_context``: the trace being built, the
    # stop reason and the cut-off record of the answering turn.
    TRACE = "native_trace"
    STOP = "native_stop"
    CUT = "native_cut"


class NativeLoopEnd:
    """Values of ``NativeFCContextKeys.LOOP_END``."""

    # A tool-call-free model turn: the run concluded on its own.
    FINAL = "final"
    # A garbled tool-call turn (provider error or non-object arguments).
    MALFORMED = "malformed"
    # ``max_iterations`` tool turns ran without a final turn.
    EXHAUSTED = "exhausted"


# Keys a native run owns, which a caller's context never seeds. The result keys
# are listed as core ``handler_only_keys`` too; the others are `returns` of the
# graph and cannot be (the file's primitives write them).
NATIVE_FC_HANDLER_ONLY_KEYS: tuple[str, ...] = (
    NativeFCContextKeys.MODEL_REPLY,
    NativeFCContextKeys.FORCED_REPLY,
    NativeFCContextKeys.REPAIR_REPLY,
    NativeFCContextKeys.ANSWER,
    NativeFCContextKeys.LOOP_END,
    NativeFCContextKeys.FORCE_PENDING,
    NativeFCContextKeys.REPAIR_PENDING,
)
