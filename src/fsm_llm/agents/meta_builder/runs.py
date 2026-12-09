"""The single-shot API of the meta-builder agent and its build step (``RunMixin``).

``run`` is one type classification and the build call. ``_advance_build`` runs the step of the
``build`` state and maps a provider outage or a failed assembly handler to ``BuilderError``.
``_build_loop`` is the bounded repair loop around it, shared by ``run`` and the build turn of a
session.
"""

from __future__ import annotations

import time
from typing import Any

from fsm_llm import API
from fsm_llm.agents.constants import (
    META_BUILD_OUTPUT_KEYS,
    MetaBuildOutcome,
    MetaDefaults,
    MetaLogMessages,
)
from fsm_llm.agents.definitions import ArtifactType, MetaBuilderResult
from fsm_llm.agents.exceptions import BuilderError, MetaValidationError
from fsm_llm.agents.meta_prompts import repair_message
from fsm_llm.aio import aoffload
from fsm_llm.core.definitions import LLMResponseError
from fsm_llm.core.verify.check import check_fsm, with_fix
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.handlers import HandlerExecutionError
from fsm_llm.logging import logger

from .names import _K
from .surface import _MetaBuilderSurface

# The clock of the repair loop's seconds bound (a module name so a test can replace it).
_clock = time.monotonic
_WORSE = (MetaBuildOutcome.INVALID, MetaBuildOutcome.MALFORMED)


class RunMixin(_MetaBuilderSurface):
    """The single-shot API: ``run`` and the ``build`` step shared with the turn-by-turn session."""

    async def arun(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
        *,
        artifact_type: ArtifactType | str | None = None,
    ) -> MetaBuilderResult:
        """``run`` on a worker thread (inline under ``run_sync``), so the executable awaits it like an
        ``Agent``: a cancelled await returns at once and the build keeps running to its end (the cancel
        hazard of every code-backed agent until Phase 5 rewrites the meta-builder)."""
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
        """Build an artifact from ``task`` in one go.

        One type classification and the
        build call (``artifact_type`` fixes the type the classification cannot change: core
        classifies every turn of ``classify``, so the call is made and its answer unused); an FSM build the checks fault is repaired for up to
        ``max_repair_rounds`` more calls (``_build_loop``). ``initial_context`` is
        accepted for the agent call shape and not used. The run is complete
        afterwards, valid or not.

        Raises:
            ValueError: ``artifact_type`` names no artifact type (nothing was sent).
            BuilderError: the build call failed (chained from core's
                ``LLMResponseError``), or its reply could not be assembled.
            MetaValidationError: the model returned no artifact of the
                schema: a JSON schema, or a field of the wrong type
                (``errors`` lists each problem).
        """
        fixed = None if artifact_type is None else ArtifactType(artifact_type)
        logger.info(MetaLogMessages.META_STARTED.format(model=self.meta_config.model))
        api = self._create_api()
        try:
            hints = self._turn_hints(task, [task], build_requested=True)
            if fixed is not None:
                hints[_K.FIXED_TYPE] = fixed.value
            conversation_id, _ = api.start_conversation(initial_context=hints)
            # classify -> build (entry writes the request), then the build call.
            api.converse(task, conversation_id)
            self._build_loop(api, conversation_id)
            data = api.get_data(conversation_id)
        finally:
            api.close()
        if data.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.MALFORMED:
            errors = list(data.get(_K.VALIDATION_ERRORS) or [])
            raise MetaValidationError("; ".join(errors), errors=errors)
        self._result = self._result_from(data)
        return self._result

    def _build_loop(self, api: API, conversation_id: str) -> None:
        """The build call of the ``build`` state, then repair rounds while the checks fault the artifact.

        A round writes the model's last reply and ``repair_message`` of the findings into the
        repair history, sets the build trigger and takes ``build_failed -> build`` (one step), and the
        next ``_advance_build`` makes the call. Another round follows only when the rounds
        and the seconds allow it, which the loop decides BEFORE each call (and tells the
        judge through ``REPAIR_OPEN``, so a warning-only reply takes the failure edge too).
        An outage in a round ends the loop with the last build kept, and a round that ends worse
        (an invalid or malformed reply) than an earlier valid build leaves that build as the
        result (``best``: the latest one judged ``repair``, valid with warnings). The rounds and
        seconds used go to ``build_progress``. Raises ``BuilderError`` when the FIRST call fails.
        """
        # DECISION plan-2026-11-28T175224-276ef57a/D-016: the repair is the existing
        # `build_failed -> build -> call` edge, driven from here and bounded by rounds and
        # seconds. Do NOT add a state or an edge to the meta FSM (the kind-equality
        # baseline and the anchors D-011, D-023, D-035 of plan 944e2692 pin it), do NOT make a
        # second call path (every repair is core's build step), do NOT keep a round counter or
        # a history on the agent (it lives in the context, and the history is reset by every
        # user turn in `_turn_hints`), and do NOT retry an outage (one failed call ends the
        # loop). See decisions.md D-016.
        config = self.meta_config
        started, last_call = _clock(), 0.0
        history: list[dict[str, str]] = []
        previous: dict[str, Any] | None = None
        best: dict[str, Any] | None = None
        while True:
            rounds = len(history) // 2
            more = (
                rounds < config.max_repair_rounds
                and _clock() - started + last_call < config.max_repair_seconds
            )
            api.update_context(conversation_id, {_K.REPAIR_OPEN: more})
            if self.stage_hook is not None:
                self.stage_hook(rounds, config.max_repair_rounds)
            called = _clock()
            try:
                self._advance_build(api, conversation_id)
            except BuilderError as e:
                if previous is None:
                    raise
                logger.warning(f"Repair round {rounds} ended the build loop: {e}")
                self._keep_build(api, conversation_id, previous, e)
                break
            last_call = _clock() - called
            data = api.get_data(conversation_id)
            if data.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.REPAIR:
                best = data
            if not more or data.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.VALID:
                break
            reply = data.get(_K.BUILD_REPLY)
            text = reply.get("text") if isinstance(reply, dict) else None
            echoed = text if isinstance(text, str) else ""
            history = [
                *history,
                {
                    "role": "assistant",
                    "content": echoed[: MetaDefaults.REPAIR_REPLY_CHARS]
                    or "(no reply)",
                },
                {
                    "role": "user",
                    "content": repair_message(self._repair_text(data, self._roles)),
                },
            ]
            # Not a user turn: no type switch, and the trigger the failure edge reads.
            api.update_context(
                conversation_id,
                {
                    _K.REPAIR_HISTORY: history,
                    _K.BUILD_REQUESTED: True,
                    _K.TYPE_SWITCH: False,
                },
            )
            api.advance(
                conversation_id
            )  # build_failed -> build: the entry writes the request
            previous = data
        data = api.get_data(conversation_id)
        if best is not None and data.get(_K.BUILD_OUTCOME) in _WORSE:
            logger.warning("The last round broke the build: the earlier one stands")
            self._keep_build(api, conversation_id, best, None)
            data = api.get_data(conversation_id)
        progress = data.get(_K.BUILD_PROGRESS)
        if isinstance(progress, dict):
            api.update_context(
                conversation_id,
                {
                    _K.BUILD_PROGRESS: {
                        **progress,
                        "repair_rounds_used": len(history) // 2,
                        "repair_seconds": round(_clock() - started, 1),
                    }
                },
            )

    @staticmethod
    def _repair_text(data: dict[str, Any], roles: RoleFacts | None = None) -> str:
        """The findings of the judged build ``data``, one per line, for ``repair_message``.

        The assembly's own errors when it found any (the checks would only add the cascade of
        a dropped item, as the judge does), else the check's lines of the assembled FSM. A
        workflow or agent has only errors: the judge's verdict already holds the check of the
        document (``validate_complete``), so its lines are the report. ``roles`` is the operator's
        facts: the SAME ones the judge passed to ``check_fsm(catalog=)``, or the lines the model is
        told to fix would disagree with the verdict.
        """
        errors = list(dict.fromkeys(data.get(_K.VALIDATION_ERRORS) or []))
        artifact = data.get(_K.ARTIFACT)
        if (
            data.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.MALFORMED
            or not isinstance(artifact, dict)
            or data.get(_K.ARTIFACT_TYPE) != "fsm"
        ):
            return "\n".join(map(with_fix, errors))
        report = check_fsm(artifact, catalog=roles)
        own = [e for e in errors if e not in {*report.errors, *report.warnings}]
        return "\n".join(map(with_fix, own)) if own else report.repair_text()

    def _keep_build(
        self,
        api: API,
        conversation_id: str,
        previous: dict[str, Any],
        error: BuilderError | None,
    ) -> None:
        """After a failed repair round: the failed step is recorded (``build_failed``, only
        for an ``error``: a judged round already took that edge) and the outputs of the
        build before it are written back, so the last result stands."""
        if error is not None:
            self._record_failed_build(api, conversation_id, error)
        api.update_context(
            conversation_id,
            {k: previous.get(k) for k in META_BUILD_OUTPUT_KEYS if k != _K.BUILD_REPLY},
        )

    @staticmethod
    def _advance_build(api: API, conversation_id: str) -> None:
        """Run the ``build`` state's step (the build call and the assembly).

        Raises:
            BuilderError: the build call failed or the assembly handler
                raised; the step was rolled back, so the conversation is
                still in ``build`` with no result.
        """
        try:
            api.advance(conversation_id)
        except LLMResponseError as e:
            # DECISION plan-2026-07-20T040150-876e7164/D-006 [STALE]: a provider
            # outage is an error, never an empty answer. Do NOT turn it into
            # `""` or an empty spec: `run()` would then emit a stub artifact
            # as if the build had merely underperformed. `""` keeps its one
            # meaning: the model answered with nothing (an invalid build).
            raise BuilderError(f"Meta-builder LLM call failed: {e!s}") from e
        except HandlerExecutionError as e:
            raise BuilderError(
                f"Meta-builder could not assemble the build reply: {e!s}"
            ) from e
