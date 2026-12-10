"""The handler registration helpers of ``Agent`` (``RegistrationMixin``): the lifecycle handlers every run registers
(a pure move of ``agents/base/registration.py``, plan f2de25c6 step 7.2 D-015)."""

from __future__ import annotations

from typing import Any

from fsm_llm import API
from fsm_llm.agents.constants import (
    ContextKeys,
    HandlerNames,
    HandlerPriorities,
)
from fsm_llm.agents.settings import AgentSettings
from fsm_llm.agents.summarization import make_observation_summarizer
from fsm_llm.context import ContextCompactor
from fsm_llm.handlers import HandlerTiming
from fsm_llm.logging import logger


class RegistrationMixin:
    """The handler registration helpers of ``Agent``."""

    config: AgentSettings

    def _register_lifecycle_handlers(self, api: API, agent_type: str) -> None:
        """Register the ERROR, context-compactor and summarizer handlers.

        Shared by every run (``Agent`` registers them in ``setup``), so every run
        path registers the exact same lifecycle handlers.
        """

        def _error_handler(ctx: dict[str, Any]) -> dict[str, Any]:
            logger.warning(
                f"Agent error in {agent_type}: state={ctx.get('_current_state', '?')}"
            )
            return {}

        api.register_handler(
            api.create_handler(HandlerNames.ERROR)
            .with_priority(HandlerPriorities.ERROR)
            .at(HandlerTiming.ERROR)
            .do(_error_handler)
        )

        compactor = ContextCompactor(
            transient_keys={
                ContextKeys.TOOL_RESULT,
                ContextKeys.TOOL_STATUS,
                ContextKeys.TOOL_ERROR,
            },
        )
        api.register_handler(
            api.create_handler(HandlerNames.CONTEXT_COMPACTOR)
            .with_priority(HandlerPriorities.END_CONVERSATION)
            .at(HandlerTiming.PRE_PROCESSING)
            .do(compactor.compact)
        )

        # Opt-in observation summarization (config.auto_summarize_after).
        # No-op for agents that don't accumulate observations.
        if self.config.auto_summarize_after:
            summarizer = make_observation_summarizer(self.config.auto_summarize_after)
            api.register_handler(
                api.create_handler(HandlerNames.OBSERVATION_SUMMARIZER)
                .with_priority(HandlerPriorities.END_CONVERSATION)
                .at(HandlerTiming.PRE_PROCESSING)
                .do(summarizer)
            )
