"""``SendMixin``: what surrounds the one provider call of ``LiteLLMInterface`` (observer, usage
meter, cut-off warning).

``_send`` and ``_asend`` stay in ``providers/litellm.py``: they hold the provider lookups a
test patches, and ``observer.is_observed`` reads the class that defines them. This module
imports neither litellm nor ``providers/litellm.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fsm_llm.core.definitions import FINISH_REASON_LENGTH
from fsm_llm.llm.observer import (
    SendHandle,
    abegin_send,
    aend_send,
    fail_send,
)
from fsm_llm.llm.parsing import _finish_reason
from fsm_llm.llm.usage import _meter_of, _UsageMeter, usage_kind
from fsm_llm.logging import logger


class SendMixin:
    """``_abegin_send``, ``_failed_send`` and ``_afinished_send``: what comes before, after a
    failure of, and after a success of the one provider call of ``_asend``."""

    if TYPE_CHECKING:
        # Provided by ``LiteLLMInterface`` (declared for mypy only).
        model: str

    async def _abegin_send(
        self, call_params: dict[str, Any], call_type: str
    ) -> tuple[str, _UsageMeter, SendHandle | None]:
        """What comes BEFORE the provider call: the usage kind, the meter, the observer token.

        ``abegin_send`` fails closed, so a refusing observer stops the call before it
        is made.
        """
        kind, meter = self._kind_and_meter(call_params, call_type)
        token = await abegin_send(call_params, call_type=call_type)
        return kind, meter, token

    def _kind_and_meter(
        self, call_params: dict[str, Any], call_type: str
    ) -> tuple[str, _UsageMeter]:
        # The usage meter is per instance and fed by the send family only: no process-global counter, no counting in public methods, no usage read off a stream.
        return usage_kind(call_type, bool(call_params.get("stream"))), _meter_of(self)

    def _failed_send(
        self,
        meter: _UsageMeter,
        kind: str,
        token: SendHandle | None,
        exc: BaseException,
    ) -> None:
        """A request that raised: one call and one error on the meter, then the observer."""
        meter.record_error(kind)
        fail_send(token, exc)

    async def _afinished_send(
        self,
        meter: _UsageMeter,
        kind: str,
        token: SendHandle | None,
        call_params: dict[str, Any],
        call_type: str,
        response: Any,
    ) -> Any:
        """A request that returned: the meter, the observer, the cut-off warning; the reply."""
        meter.record(kind, None if call_params.get("stream") else response)
        await aend_send(token, response)
        return self._warn_if_cut(call_params, call_type, response)

    def _warn_if_cut(
        self, call_params: dict[str, Any], call_type: str, response: Any
    ) -> Any:
        # finish_reason "length" is read here, once per non-streamed reply: warn, never raise, and never add a second check beside this one.
        if (
            not call_params.get("stream")
            and _finish_reason(response) == FINISH_REASON_LENGTH
        ):
            logger.warning(
                f"Reply from '{call_params.get('model', self.model)}' "
                f"({call_type}) was cut off at "
                f"max_tokens={call_params.get('max_tokens')}; raise max_tokens "
                "(or LLM_MAX_TOKENS) if the full reply is needed"
            )
        return response
