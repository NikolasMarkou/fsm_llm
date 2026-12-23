"""Meta-builder FSM (``build_meta_builder_fsm``)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fsm_llm.agents.constants import FRAMEWORK_ONLY_KEYS
from fsm_llm.meta import prompts
from fsm_llm.meta.constants import (
    META_HANDLER_ONLY_KEYS,
    MetaBuilderStates,
    MetaBuildOutcome,
    MetaContextKeys,
)


def _finalize_fsm(
    name: str,
    description: str,
    initial_state: str,
    persona: str,
    states: dict[str, Any],
) -> dict[str, Any]:
    """The top-level FSM definition dict of the meta-builder (``states`` stored by reference).

    ``description`` is STATIC text, exactly as given: caller text (the task)
    never enters definition text, so the definition has one ``fsm_id`` whatever the task.
    """
    return {
        "name": name,
        "description": description,
        "initial_state": initial_state,
        "persona": persona,
        "states": states,
        "handler_only_keys": list(FRAMEWORK_ONLY_KEYS),
    }


def _edge(
    target: str,
    description: str,
    priority: int,
    *conditions: dict[str, Any],
    empty: bool = False,
) -> dict[str, Any]:
    """One transition dict, the only spelling of the edge shape here.

    ``conditions`` is absent when none are given, unless ``empty`` asks for the
    explicit ``"conditions": []``: core loads ``[]`` and an absent list as
    different transitions and mints a different ``fsm_id``, so a helper must not
    unify them.
    """
    edge: dict[str, Any] = {
        "target_state": target,
        "description": description,
        "priority": priority,
    }
    if conditions or empty:
        edge["conditions"] = list(conditions)
    return edge


def _state(
    state_id: str,
    description: str,
    purpose: str,
    transitions: Sequence[dict[str, Any]] = (),
    *,
    response_instructions: str = "",
    required: Sequence[str] | None = None,
    fields: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """One state dict, the only spelling of the state shape here.

    ``required`` adds ``required_context_keys`` (an empty list is kept). ``fields`` adds
    ``field_extractions`` and an empty state-level ``extraction_instructions``: typed
    per-field values and no bulk call. ``extra`` adds any other state key.
    """
    state: dict[str, Any] = {
        "id": state_id,
        "description": description,
        "purpose": purpose,
    }
    if required is not None:
        state["required_context_keys"] = list(required)
    if fields is not None:
        state["extraction_instructions"] = ""
        state["field_extractions"] = fields
    state.update(extra)
    state["response_instructions"] = response_instructions
    state["transitions"] = list(transitions)
    return state


def _by_id(*states: dict[str, Any]) -> dict[str, Any]:
    """The ``states`` mapping of an FSM: each state under its own ``id``
    (the loader requires ``state.id == key``), in the order given."""
    return {state["id"]: state for state in states}


def _flag_condition(key: str, description: str) -> dict[str, Any]:
    """Condition that passes only when ``key`` holds the boolean ``True``."""
    # The meta gates compare with `===`, never `==`: core's `==` treats "true", "True", 1 and 1.0 as True, so a non-bool value would start a build.
    return {
        "description": description,
        "requires_context_keys": [key],
        "logic": {"===": [{"var": key}, True]},
    }


def build_meta_builder_fsm() -> dict[str, Any]:
    """Build the meta-builder FSM: start, collect, build, build_failed, done.

    It takes no arguments: the artifact type, requirements and build request live
    in context, never in the definition. Only ``collect`` speaks; ``build`` is a
    silent llm state (one structured completion). The driver writes the type, the
    requirements and the build flag, handlers write the build request and the
    verdict, and all of those keys are ``handler_only_keys``.
    """
    # Five states with the artifact type in context and the build as a core llm state: no per-type states, no LLM call in a handler, no per-turn classifier; gate key and verdict stay handler-only.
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
