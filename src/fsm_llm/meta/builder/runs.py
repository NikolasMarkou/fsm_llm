"""The single-shot API of the meta-builder agent and the build it shares with a session
(``RunMixin``).

``run`` starts a conversation and lets the engine run the meta document to its end. ``_build``
is that engine run for one build; a build call that did not answer or a primitive that failed is
a ``BuilderError``, recorded as the ``build`` state's result so the document routes it.
"""

from __future__ import annotations

from itertools import count
from typing import Any

from fsm_llm import API
from fsm_llm.aio import aoffload
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import LLMResponseError, RunBudgetExceededError
from fsm_llm.core.definitions.results import form_record, last_failure_reason
from fsm_llm.logging import logger
from fsm_llm.meta.constants import (
    MetaBuildOutcome,
    MetaLogMessages,
)
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderResult
from fsm_llm.meta.exceptions import BuilderError, MetaValidationError

from .names import _K, _S
from .surface import _MetaBuilderSurface

# Never time a state but `build`: the seconds budget may stop a run only before a build call, so a reply already made is always judged.
_UNTIMED = (_S.START, _S.COLLECT, _S.REQUEST, _S.JUDGE, _S.BUILD_FAILED, _S.DONE)


class RunMixin(_MetaBuilderSurface):
    """The single-shot API: ``run`` and the build shared with the turn-by-turn session."""

    async def arun(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
        *,
        artifact_type: ArtifactType | str | None = None,
    ) -> MetaBuilderResult:
        """``run`` on a worker thread (inline under ``run_sync``), so the executable awaits it
        like an ``Agent``: a cancelled await returns at once and the build keeps running to its
        end."""
        return await aoffload(
            self.run, task, initial_context, artifact_type=artifact_type
        )

    def run(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
        *,
        artifact_type: ArtifactType | str | None = None,
    ) -> MetaBuilderResult:
        """Build an artifact from ``task`` in one go; the run is complete afterwards, valid or
        not.

        One build call (``artifact_type`` is the caller's profile, default ``fsm``), then up
        to ``max_repair_rounds`` more while the checks fault the build. ``initial_context``
        is accepted for the agent call shape and not used. Raises ``ValueError`` for an
        unknown ``artifact_type``, ``BuilderError`` when the build call failed (chained from
        ``LLMResponseError``) or its reply could not be assembled, and
        ``MetaValidationError`` when the model returned no artifact of the schema.
        """
        kind = ArtifactType(
            ArtifactType.FSM if artifact_type is None else artifact_type
        )
        logger.info(MetaLogMessages.META_STARTED.format(model=self.meta_config.model))
        api = self._create_api()
        try:
            hints = self._turn_hints(task, [task], kind, build_requested=True)
            conversation_id, _ = api.start_conversation(initial_context=hints)
            self._build(api, conversation_id)
            data = api.get_data(conversation_id)
        finally:
            api.close()
        if data.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.MALFORMED:
            errors = list(data.get(_K.VALIDATION_ERRORS) or [])
            raise MetaValidationError("; ".join(errors), errors=errors)
        self._result = self._result_from(data)
        return self._result

    def _build(self, api: API, conversation_id: str) -> None:
        """Let the engine run one build, to ``done`` or to rest in ``build_failed``.

        Raises ``BuilderError`` when nothing was judged: the first build call failed (chained
        from ``LLMResponseError``) or a primitive failed. After a judged build the failure is
        recorded and that build stands.
        """
        failure = self._drive(api, conversation_id, observed=True)
        if failure is None:
            return
        if api.get_data(conversation_id).get(_K.BUILD_OUTCOME) is None:
            raise failure
        logger.warning(f"A repair round ended the build: {failure}")
        self._record_failed_build(api, conversation_id, failure, judged=True)

    def _drive(
        self, api: API, conversation_id: str, *, observed: bool = False
    ) -> BuilderError | None:
        """One bounded engine run from the conversation's state; what stopped it short of a
        verdict, else ``None``. ``observed`` tells ``stage_hook`` of each build call."""
        config = self.meta_config
        hook = self.stage_hook if observed else None
        rounds = count()

        def before_step(_: int) -> None:
            if hook and api.get_current_state(conversation_id) == _S.BUILD:
                hook(next(rounds), config.max_repair_rounds)

        try:
            api.run_until_terminal(
                conversation_id,
                max_steps=8 + 2 * config.max_repair_rounds,
                # With no repair round the seconds could refuse only the first call, so they are off: never let them stop a build that made no call.
                max_seconds=config.max_repair_seconds
                if config.max_repair_rounds
                else None,
                seconds_exempt_states=_UNTIMED,
                before_step=before_step,
                dwell_steps=2,
            )
        except LLMResponseError as e:
            # A provider outage is an error, never `""` or an empty spec: `""` means only that the model answered with nothing.
            failure = BuilderError(f"The build call failed: {e!s}")
            failure.__cause__ = e
            return failure
        except RunBudgetExceededError as e:
            return BuilderError(f"The build ran out of its budget: {e!s}")
        # Only a failed primitive counts here: a reply the provider marked malformed is a failed `build` record too, and the judge has judged it.
        data = api.get_data(conversation_id)
        reason = last_failure_reason(
            {key: data[key] for key in data if key != _K.BUILD_REPLY}
        )
        if reason is None:
            return None
        return BuilderError(f"The build reply could not be assembled ({reason.value})")

    def _record_failed_build(
        self, api: API, conversation_id: str, error: BuilderError, *, judged: bool
    ) -> None:
        """Route a build that ``error`` stopped to ``build_failed``.

        The failure becomes the ``build`` state's record (reason ``provider_error``), so a
        conversation still in ``build`` makes no call and takes that edge. With no ``judged``
        build to stand, the failure is also the verdict.
        """
        # The failure is recorded as the build state's own record so the document's edge goes to `build_failed` and the next build blanks it; never jump with `set_conversation_state`.
        message = str(error)
        delta: dict[str, Any] = {
            _K.BUILD_REPLY: form_record(
                _S.BUILD,
                Status.FAILED,
                Reason.PROVIDER_ERROR,
                {"text": message, "calls": []},
            )
        }
        if not judged:
            delta[_K.BUILD_OUTCOME] = MetaBuildOutcome.INVALID
            delta[_K.VALIDATION_ERRORS] = [message]
        api.update_context(conversation_id, delta)
        self._drive(api, conversation_id)
