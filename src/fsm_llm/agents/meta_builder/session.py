"""The turn-by-turn session of the meta-builder agent (plan d454fd62 step 90; the old ``agents/meta_builder.py``, same dotted path).

``start`` opens a session and never builds, ``send`` adds a user turn (``_turn``: ``converse``, then one
``advance`` when it is due; ``_build_turn`` reports the build outcome; ``_record_failed_build`` routes a
failed build step to ``build_failed``; ``_collect_fallback`` is the canned reply when the reply call
failed). ``_with_build_prompt`` (module level) closes every collect reply with ``META_BUILD_PROMPT``
(D-024, D-025). ``refine`` revises a finished build; ``adopt`` seeds a finished session from a draft
(D-005 of plan 030aea07). ``SessionMixin`` holds the methods.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from typing import Any

from fsm_llm import API
from fsm_llm.agents.constants import (
    META_BUILD_CALL_FAILED,
    META_BUILD_PROMPT,
    MetaBuildOutcome,
    MetaDefaults,
    MetaErrorMessages,
)
from fsm_llm.agents.definitions import ArtifactType
from fsm_llm.agents.exceptions import BuilderError, MetaBuilderError
from fsm_llm.agents.meta_output import format_artifact_json
from fsm_llm.agents.meta_prompts import build_welcome_message
from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.logging import logger
from fsm_llm.text import safe_text

from .hints import _normalize_message
from .names import _K, _S, _TYPE_VALUES
from .results import _ACCEPTED
from .surface import _MetaBuilderSurface

# Variance a model's own copy of the sentence may carry and still count as
# it: any quote style, markdown emphasis, "you are", case and whitespace.
_QUOTES = str.maketrans(
    {"‘": "'", "’": "'", '"': "'", "“": "'", "”": "'", "*": None, "_": None}
)


def _prompt_text(text: str) -> str:
    """``text`` normalized for finding the build prompt in it."""
    return _normalize_message(text, _QUOTES).replace("you are", "you're")


_BUILD_PROMPT_CORE = _prompt_text(META_BUILD_PROMPT).rstrip(".!")


def _with_build_prompt(reply: str) -> str:
    """A collect reply that carries ``META_BUILD_PROMPT`` exactly once.

    A reply already containing the sentence anywhere (up to the variance
    above, so a paragraph after it does not count as a missing sentence) is
    returned unchanged; otherwise the sentence is appended as a new final
    line.
    """
    if _BUILD_PROMPT_CORE in _prompt_text(reply):
        return reply
    body = reply.rstrip()
    return f"{body}\n{META_BUILD_PROMPT}" if body else META_BUILD_PROMPT


def _presentation(data: dict[str, Any]) -> str:
    """The review text of a finished build; a build kept with warnings has none, so its warnings."""
    text = data.get(_K.REVIEW_PRESENTATION)
    if text:
        return str(text)
    warnings = (data.get(_K.BUILD_PROGRESS) or {}).get("warnings") or []
    lines = "\n".join(f"  - {w}" for w in warnings)
    return f"The build stands, with these warnings:\n{lines}" if warnings else ""


class SessionMixin(_MetaBuilderSurface):
    """The turn-by-turn session: start, send, one user turn, the build turn and the canned fallbacks."""

    def start(
        self,
        initial_message: str = "",
        *,
        artifact_type: ArtifactType | str | None = None,
    ) -> str:
        """Initialize a builder session; never builds.

        ``artifact_type`` fixes the type the classification cannot change, as ``run`` does for
        its argument; ``MetaBuilderError`` for an unknown value (nothing is started).

        With a message, the first turn classifies it and returns the
        generated collect reply, whatever the message says ("build it"
        included); without one, the welcome text.
        """
        if self._api is not None:
            raise MetaBuilderError(MetaErrorMessages.CONVERSATION_ALREADY_STARTED)
        hints = self._turn_hints("", [], build_requested=False)
        if artifact_type is not None:
            try:
                hints[_K.FIXED_TYPE] = ArtifactType(artifact_type).value
            except ValueError as e:
                raise MetaBuilderError(
                    f"Unknown artifact type: {artifact_type!r}"
                ) from e
        api = self._create_api()
        # The session is set only once the conversation exists: a failed
        # start leaves the object unstarted, so ``start`` can be retried.
        self._conversation_id, _ = api.start_conversation(initial_context=hints)
        self._api = api
        if not initial_message:
            return build_welcome_message()
        return self._turn(initial_message, build_requested=False)

    def send(self, message: str) -> str:
        """Send a message in a turn-by-turn session."""
        self._session()
        if self.is_complete():
            raise MetaBuilderError("Session has already completed")

        self._turn_count += 1
        if self._turn_count > self.meta_config.max_turns:
            raise MetaBuilderError(
                f"Maximum turns ({self.meta_config.max_turns}) exceeded"
            )
        return self._turn(message, build_requested=None)

    # DECISION plan-2026-11-28T175224-276ef57a/D-064
    # A refine is a NEW run on a fresh API: the stored requirements, the type FIXED
    # (`_fixed_artifact_type`), the current build as the model's OWN spec (`build_spec`; shown
    # the compiled artifact instead, a 9b wrote its keys one state off: 3 of 6 states inconsistent
    # against 0, see decisions) and the change as data in the build prompt,
    # through the one `_build_loop` (its repair, seconds and outage rules). The session is swapped
    # only when the result is accepted (valid or warning-only). Do NOT edit the meta FSM or
    # reuse the finished conversation (`done` is terminal), do NOT put the change in the
    # requirement text or let it pick the type, do NOT replace the artifact with a refine that
    # failed, and do NOT skip `_build_loop` for a cheaper single call.
    def refine(self, message: str) -> str:
        """Change a finished build: one more build run from its stored request.

        Needs a started, complete session (``MetaBuilderError`` otherwise, or for an empty change
        or when ``max_turns`` is spent: a refine is one turn). The reply says whether the change
        was applied. On an invalid or malformed result, a provider outage or a reply that could
        not be assembled the session is untouched and the old artifact stands; otherwise the new
        run replaces the session, the change joins its requirements and ``get_result`` is the
        refined artifact.
        """
        self._session()
        if not self.is_complete():
            raise MetaBuilderError("Build is not complete; build first, then refine")
        change = message.strip()
        data = self._session_data()
        artifact, kind = data.get(_K.ARTIFACT), data.get(_K.ARTIFACT_TYPE)
        if not change or not isinstance(artifact, dict) or kind not in _TYPE_VALUES:
            raise MetaBuilderError(
                "Nothing to refine: give a change to a finished build"
            )
        self._turn_count += 1
        if self._turn_count > self.meta_config.max_turns:
            raise MetaBuilderError(
                f"Maximum turns ({self.meta_config.max_turns}) exceeded"
            )
        requirements = list(data.get(_K.REQUIREMENTS) or [])
        # the classifier turn and `latest_request` get the SAME defanged, capped line as the build
        # prompt (D-064); the stored requirement stays the user's own words, as the first request
        line = safe_text(change, MetaDefaults.REFINE_CHANGE_CHARS)
        fresh = self._create_api()
        problems: list[str] = []
        new: dict[str, Any] = {}
        try:
            hints = self._turn_hints(line, requirements, build_requested=True)
            hints[_K.FIXED_TYPE] = kind
            hints[_K.REFINE_ARTIFACT] = data.get(_K.BUILD_SPEC) or format_artifact_json(
                artifact
            )
            hints[_K.REFINE_CHANGE] = change
            conversation_id, _ = fresh.start_conversation(initial_context=hints)
            fresh.converse(line, conversation_id)  # classify -> build, as `run`
            self._build_loop(fresh, conversation_id)
            new = fresh.get_data(conversation_id)
            if new.get(_K.BUILD_OUTCOME) not in _ACCEPTED:
                problems = list(new.get(_K.VALIDATION_ERRORS) or ["no valid build"])
        except (BuilderError, LLMResponseError) as e:
            logger.warning(f"Refine ended without a new build: {e}")
            problems = [str(e)]
        except BaseException:
            fresh.close()
            raise
        if problems:
            fresh.close()
            lines = "\n".join(f"  - {p}" for p in problems)
            return f"The change was not applied; the build is unchanged:\n{lines}"
        fresh.update_context(
            conversation_id, {_K.REQUIREMENTS: [*requirements, change]}
        )
        old, self._api, self._conversation_id = self._api, fresh, conversation_id
        self._result = self._result_from(fresh.get_data(conversation_id))
        if old is not None:
            old.close()
        presentation = _presentation(new)
        return (
            f"Refine complete: the change was applied.\n\n{presentation}\n\n"
            f"The artifact JSON has been updated."
        )

    def adopt(
        self,
        artifact: dict[str, Any],
        *,
        artifact_type: ArtifactType | str,
        spec: str | None = None,
        requirements: Iterable[str] = (),
        warnings: Iterable[str] = (),
        is_valid: bool = True,
    ) -> None:
        """Seed a finished session from a draft, as if a build had just completed with it.

        Afterwards ``is_complete`` is true, ``get_result`` and ``get_draft`` give the draft and
        ``refine`` revises it: from ``spec`` when one is given (the model's own spec text, the
        same thing a build stores), else from the compiled artifact, as a build with no stored
        spec does. ``requirements`` are the stored request lines; with none, one fixed line
        written by code is stored (``MetaDefaults.ADOPT_REQUIREMENT``), never a user's words.

        Replaces whatever session there was (an empty agent, a collecting one, a complete one or
        a failed build) with a fresh one; the agent is not re-entrant, so call it only when no
        ``send`` or ``refine`` is running. It makes no model call, counts no turn of
        ``max_turns`` and starts the count again at zero (it builds a fresh session, so a design
        chat that adopts the current version before every change never meets the cap: D-043). Raises ``MetaBuilderError`` for an unknown type, an artifact that is not a
        JSON object or whose text passes ``REFINE_ARTIFACT_CHARS``, a spec past that cap or more
        than ``ADOPT_MAX_ITEMS`` requirements or warnings, always before the session changes; a
        requirement or warning past ``REFINE_CHANGE_CHARS`` is cut to it.
        """
        # DECISION plan-2026-11-30T235344-030aea07/D-005
        # The one seam that seeds a session from outside (undo, redo and load of the design
        # chat). Do NOT reach into `_api` or `_session_data` from a driver, do NOT copy the
        # body of `refine` there (a second path around `_build_loop`, D-064 of plan 276ef57a),
        # and do NOT reuse the finished conversation (`done` is terminal): this builds a fresh
        # `API` and writes the keys `refine` and `get_result` read. The requirements are code's
        # line unless the caller gives its own; a loaded document never becomes a user's words.
        try:
            kind = ArtifactType(artifact_type)
        except ValueError as e:
            raise MetaBuilderError(f"Unknown artifact type: {artifact_type!r}") from e
        if not isinstance(artifact, dict):
            raise MetaBuilderError("The artifact to adopt must be a JSON object")
        try:
            text = format_artifact_json(artifact)
        except (TypeError, ValueError) as e:
            raise MetaBuilderError(f"The artifact to adopt is not JSON: {e}") from e
        cap = MetaDefaults.REFINE_ARTIFACT_CHARS
        if len(text) > cap:
            raise MetaBuilderError(
                f"The artifact is {len(text)} characters; a revision shows at most {cap}"
            )
        if spec is not None and not isinstance(spec, str):
            raise MetaBuilderError("The spec to adopt must be text")
        if spec and len(spec) > cap:
            raise MetaBuilderError(
                f"The spec is {len(spec)} characters; a revision shows at most {cap}"
            )
        lines = {
            name: self._adopt_lines(name, values)
            for name, values in (("requirements", requirements), ("warnings", warnings))
        }
        stored = lines["requirements"] or [MetaDefaults.ADOPT_REQUIREMENT]
        fresh = self._create_api()
        try:
            conversation_id, _ = fresh.start_conversation(
                initial_context=self._turn_hints("", stored, build_requested=False)
            )
            fresh.update_context(
                conversation_id,
                {
                    _K.ARTIFACT_TYPE: kind.value,
                    _K.ARTIFACT: copy.deepcopy(artifact),
                    _K.BUILD_SPEC: spec or "",
                    _K.BUILD_OUTCOME: (
                        MetaBuildOutcome.VALID if is_valid else MetaBuildOutcome.INVALID
                    ),
                    _K.VALIDATION_ERRORS: [],
                    _K.BUILD_PROGRESS: {
                        "percentage": 100.0,
                        "missing": [],
                        "warnings": lines["warnings"],
                    },
                },
            )
            result = self._result_from(fresh.get_data(conversation_id))
        except BaseException:
            fresh.close()
            raise
        old, self._api, self._conversation_id = self._api, fresh, conversation_id
        self._result = result
        self._turn_count = 0
        if old is not None:
            old.close()

    @staticmethod
    def _adopt_lines(name: str, values: Iterable[str]) -> list[str]:
        """``values`` as a list of text lines, each cut to ``REFINE_CHANGE_CHARS``; refused when
        one is not text or there are more than ``ADOPT_MAX_ITEMS``."""
        items = [values] if isinstance(values, str) else list(values)
        if len(items) > MetaDefaults.ADOPT_MAX_ITEMS:
            raise MetaBuilderError(
                f"Too many {name} to adopt: {len(items)} (at most {MetaDefaults.ADOPT_MAX_ITEMS})"
            )
        if not all(isinstance(item, str) for item in items):
            raise MetaBuilderError(f"The {name} to adopt must be text lines")
        return [item[: MetaDefaults.REFINE_CHANGE_CHARS] for item in items if item]

    def _session(self) -> tuple[API, str]:
        """The started session's API and conversation id."""
        if self._api is None or self._conversation_id is None:
            raise MetaBuilderError(MetaErrorMessages.CONVERSATION_NOT_STARTED)
        return self._api, self._conversation_id

    def _session_data(self) -> dict[str, Any]:
        """The session's public context, ``{}`` without a session."""
        if self._api is None or self._conversation_id is None:
            return {}
        data: dict[str, Any] = self._api.get_data(self._conversation_id)
        return data

    def _turn(self, message: str, *, build_requested: bool | None) -> str:
        """One user turn: ``converse``, then one ``advance`` when it is due.

        The turn ends in ``classify`` after a type switch (the message-free
        step classifies ``latest_request`` and the collect reply follows) or
        in ``build`` (the step makes the build call).
        """
        api, conversation_id = self._session()
        requirements = [*(self._session_data().get(_K.REQUIREMENTS) or []), message]
        api.update_context(
            conversation_id,
            self._turn_hints(message, requirements, build_requested=build_requested),
        )
        try:
            reply = api.converse(message, conversation_id)
            state = api.get_current_state(conversation_id)
            if state == _S.CLASSIFY:
                step = api.advance(conversation_id)
                reply = step.response or ""
                state = step.state_after
        except LLMResponseError as e:
            # The turn was rolled back; the requirement is kept in context.
            logger.warning(f"Collect reply failed, using the canned reply: {e}")
            return self._collect_fallback(message)
        if state == _S.COLLECT:
            # DECISION plan-2026-10-01T093600-944e2692/D-025: the build prompt
            # is appended to the reply the user gets, not to core's stored
            # reply. Do NOT rewrite `Conversation.exchanges` from here (no
            # public core API does it; reaching into the instance would be a
            # driver-side history editor) and do NOT add more prompt wording
            # instead (the 4b model drops the sentence regardless, D-024).
            # History keeps what the model wrote. See decisions.md D-025.
            return _with_build_prompt(reply)
        if state != _S.BUILD:
            return reply
        return self._build_turn(api, conversation_id)

    def _build_turn(self, api: API, conversation_id: str) -> str:
        """The build step of a ``send``; the reply reports its outcome."""
        try:
            self._build_loop(api, conversation_id)
        except BuilderError as e:
            logger.error(f"Build execution failed: {e}")
            self._record_failed_build(api, conversation_id, e)
        data = api.get_data(conversation_id)
        # DECISION plan-2026-11-28T175224-276ef57a/D-076
        # A repair round that broke a valid build leaves the earlier build's outputs written back
        # (`_keep_build`) while the conversation sits in `build_failed`, not `done`. The session is
        # complete for that build, as `run` and `refine` already treat it: do NOT judge completion
        # by the FSM state alone (the dashboard threw the valid build away and said "Build failed"),
        # and do NOT re-run the build to reach `done`.
        if not self.is_complete() and data.get(_K.BUILD_OUTCOME) in _ACCEPTED:
            self._result = self._result_from(data)
        if self.is_complete():
            presentation = _presentation(data)
            return (
                f"Build complete!\n\n{presentation}\n\n"
                f"The artifact JSON has been generated."
            )

        # Build produced validation errors — keep session open.
        errors = data.get(_K.VALIDATION_ERRORS) or ["Build failed"]
        error_list = "\n".join(f"  - {e}" for e in errors)
        return (
            f"I couldn't complete the build yet:\n{error_list}\n\n"
            f"Please provide the missing information, then say 'build it' again."
        )

    @staticmethod
    def _record_failed_build(
        api: API, conversation_id: str, error: BuilderError
    ) -> None:
        """Route a ``build`` state whose step failed to ``build_failed``.

        The failed step left the conversation in ``build`` with no result.
        Recording the failure as the result (``kind`` ``call_failed``) makes
        the next step a no-call step that takes the ``build_failed`` edge, so
        the session continues like any failed build.
        """
        # DECISION plan-2026-10-01T093600-944e2692/D-023: the failure is
        # recorded as the build state's result so the FSM's own edge takes the
        # session to `build_failed`. Do NOT leave the conversation in `build`
        # (the next `converse` there would make a build call whatever the user
        # said) and do NOT jump states with `set_conversation_state` (a
        # transition outside the FSM's rules). See decisions.md D-023.
        cause = error.__cause__
        message = (
            f"The build call failed: {error}"
            if isinstance(cause, LLMResponseError)
            else f"The build reply could not be assembled: {error}"
        )
        api.update_context(
            conversation_id,
            {
                _K.BUILD_REPLY: {
                    "kind": META_BUILD_CALL_FAILED,
                    "text": message,
                    "calls": [],
                },
                _K.BUILD_OUTCOME: MetaBuildOutcome.INVALID,
                _K.VALIDATION_ERRORS: [message],
            },
        )
        api.advance(conversation_id)

    def _collect_fallback(self, message: str) -> str:
        """The canned collect reply used when the reply call failed."""
        value = self._session_data().get(_K.ARTIFACT_TYPE)
        artifact_type = (
            ArtifactType(value)
            if value in _TYPE_VALUES
            else self._detect_type_fallback(message)
        )
        return (
            f"Got it: added to your {artifact_type.value.upper()} spec. "
            f"You can keep adding details. {META_BUILD_PROMPT}"
        )
