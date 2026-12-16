"""Meta-builder FSM (``build_meta_builder_fsm``)."""

from __future__ import annotations

from typing import Any

from fsm_llm.agents.fsm_definitions._common import _by_id, _edge, _finalize_fsm, _state
from fsm_llm.meta import prompts
from fsm_llm.meta.constants import (
    META_HANDLER_ONLY_KEYS,
    MetaBuilderStates,
    MetaBuildOutcome,
    MetaContextKeys,
)


def _flag_condition(key: str, description: str) -> dict[str, Any]:
    """Condition that passes only when ``key`` holds the boolean ``True``.

    Strict ``===``: core's ``==`` also passes ``1``, ``1.0``, ``"true"`` and
    ``"True"`` against ``True``.
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-022: the meta gates compare
    # with `===`. Do NOT relax them to `==`: core's `==` treats "true", "True",
    # 1 and 1.0 as True, so any non-bool value that reached a gate key would
    # start a build or a type switch. See decisions.md D-022.
    return {
        "description": description,
        "requires_context_keys": [key],
        "logic": {"===": [{"var": key}, True]},
    }


def build_meta_builder_fsm() -> dict[str, Any]:
    """Build the meta-builder FSM: start, collect, build, build_failed, done.

    Contract: returns an FSM definition dict that loads as
    ``FSMDefinition`` (no arguments; the artifact type, requirements and
    build request live in context, never in the definition). States
    (``MetaBuilderStates``):

    - ``start`` (initial, silent): routes the first message, no model call.
      ``-> build`` p10 when ``build_requested`` is True, else
      ``-> collect`` p900.
    - ``collect`` (speaking, no extraction): the reply asks for details and
      ends with the build prompt; it sees only ``artifact_type``,
      ``requirements`` and ``validation_errors``. ``-> build`` p20 on
      ``build_requested``, otherwise BLOCKED (stay).
    - ``build`` (silent llm state): one structured completion over
      ``_build_messages`` with the response format in
      ``_build_response_format``, result in ``build_reply``. ``-> done`` p10
      when ``build_outcome == "valid"``, else ``-> build_failed`` p900.
    - ``build_failed`` (silent): ``-> build`` p20 on ``build_requested``,
      ``-> collect`` p900.
    - ``done`` (terminal, silent).

    The driver writes ``artifact_type`` (the caller's profile) at the start and
    ``requirements``, ``latest_request`` and ``build_requested`` before each
    turn; handlers write the build request on ``build`` entry and
    ``build_outcome``, ``artifact``, ``validation_errors`` and
    ``review_presentation`` from ``build_reply``. All of those are
    ``handler_only_keys`` (``META_HANDLER_ONLY_KEYS``). Never raises.
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-011: five states with the
    # artifact type in context, and the build as a core llm state.
    # Do NOT split this into per-artifact-type states (three copies of the
    # same transitions), do NOT make the build an LLM call inside a handler
    # (a second call path beside Pass 1, outside rollback and the meter), and
    # do NOT replace the driver-computed gate key (build_requested)
    # with a per-turn classifier: JsonLogic has no phrase
    # predicate and a classifier per turn adds the calls A-ISSUE-011 removed.
    # The gate key and the build verdict stay handler-only so the model
    # cannot forge them. See decisions.md D-011.
    # DECISION plan-2026-12-15T161217-156336e1/D-017
    # The artifact type is the caller's (`start(artifact_type=)`, `--type`): there is no `classify`
    # state and no type switch. Do NOT bring a classification back (the type of a build is the
    # operator's choice, a keyword or a model guess flipped a session to another type), and do NOT
    # make `start` a speaking state: a speaking initial state makes `start_conversation` call the
    # model for a greeting, which the silent initial state of the old `classify` never did.
    states_ = MetaBuilderStates
    keys = MetaContextKeys
    build_requested = _flag_condition(
        keys.BUILD_REQUESTED, "The user asked to build the artifact now"
    )
    states = _by_id(
        _state(
            states_.START,
            "Route the first message of the session",
            "Build right away when asked to, else collect the requirements",
            [
                _edge(
                    states_.BUILD,
                    "The user asked to build right away",
                    10,
                    build_requested,
                ),
                _edge(states_.COLLECT, "Collect the artifact's requirements", 900),
            ],
            extraction_instructions="",
        ),
        _state(
            states_.COLLECT,
            "Gather the artifact's requirements from the user",
            (
                "Acknowledge each detail, ask about what is unclear and "
                "invite the user to say 'build it'"
            ),
            [
                _edge(
                    states_.BUILD,
                    "The user asked to build the artifact",
                    20,
                    build_requested,
                ),
            ],
            response_instructions=prompts.build_meta_collect_response_instructions(),
            extraction_instructions="",
            context_scope={
                "read_keys": [
                    keys.ARTIFACT_TYPE,
                    keys.REQUIREMENTS,
                    keys.VALIDATION_ERRORS,
                ]
            },
        ),
        _state(
            states_.BUILD,
            "Generate the artifact spec in one structured call",
            (
                "Ask the model for the whole artifact spec as JSON matching "
                "the per-type schema"
            ),
            [
                _edge(
                    states_.DONE,
                    "The assembled artifact validated",
                    10,
                    {
                        "description": "The build produced a valid artifact",
                        "requires_context_keys": [keys.BUILD_OUTCOME],
                        "logic": {
                            "===": [{"var": keys.BUILD_OUTCOME}, MetaBuildOutcome.VALID]
                        },
                    },
                ),
                _edge(
                    states_.BUILD_FAILED,
                    "The build did not produce a valid artifact",
                    900,
                ),
            ],
            llm={
                "response_format_key": keys.BUILD_RESPONSE_FORMAT,
                "messages_key": keys.BUILD_MESSAGES,
                "result_key": keys.BUILD_REPLY,
            },
        ),
        _state(
            states_.BUILD_FAILED,
            "The last build failed validation",
            ("Route the user's next message: build again or collect more details"),
            [
                _edge(
                    states_.BUILD, "The user asked to build again", 20, build_requested
                ),
                _edge(
                    states_.COLLECT, "Collect more details before the next build", 900
                ),
            ],
            extraction_instructions="",
        ),
        _state(
            states_.DONE,
            "The artifact is built and valid",
            "End the session with the valid artifact",
        ),
    )
    fsm = _finalize_fsm(
        "meta_builder",
        (
            "Meta-builder: collect requirements, build the artifact of the "
            "caller's type with one structured completion"
        ),
        states_.START,
        (
            "A concise assistant that helps users design FSM-LLM artifacts: "
            "FSMs, workflows and agents"
        ),
        states,
    )
    fsm["handler_only_keys"] = list(META_HANDLER_ONLY_KEYS)
    return fsm
