"""A request refused for an over-cap prompt is its own error and its own reason (plan 276ef57a, D-048).

A 27b strategy run died on "Prompt too large: the system prompt is 34605 characters but a request
carries at most 30000" and the run said ``failed/provider_error``: no request was sent and no
provider was involved. ``PromptTooLargeError`` (still an ``LLMResponseError``) is what
``_PromptRequest.checked`` raises, ``llm.failures.reason_of_llm_error`` maps it to
``Reason.PROMPT_TOO_LARGE`` and the executable adapter reports it. Rows assert the wire strings
(``"prompt_too_large"``), so a tree without the member fails on the value, not on an import.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    FSMError,
    LLMResponseError,
    ResponseGenerationRequest,
)
from fsm_llm.core.definitions import errors as errors_module
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.llm.failures import reason_of_llm_error
from tests.test_fsm_llm.test_executable_adapters import _context, _doc, _llm


class _OtherLLMError(LLMResponseError):
    """An LLMResponseError of another kind: still a provider-side failure."""


def _over_cap(**fields: Any) -> BaseException:
    with pytest.raises(LLMResponseError) as info:
        ResponseGenerationRequest.checked(
            system_prompt=fields.pop("system_prompt", "p" * 40000),
            user_message=fields.pop("user_message", "hi"),
            **fields,
        )
    return info.value


class TestTheError:
    def test_an_over_cap_system_prompt_raises_the_named_error(self) -> None:
        error = _over_cap()
        assert type(error).__name__ == "PromptTooLargeError"
        assert isinstance(error, LLMResponseError) and isinstance(error, FSMError)
        assert "the system prompt is 40000 characters" in str(error)

    def test_an_over_cap_user_message_raises_the_named_error(self) -> None:
        error = _over_cap(system_prompt="p", user_message="m" * 12000)
        assert type(error).__name__ == "PromptTooLargeError"
        assert "the user message is 12000 characters" in str(error)

    def test_the_error_is_chained_from_the_validation_error(self) -> None:
        assert isinstance(_over_cap().__cause__, ValidationError)

    def test_another_validation_error_still_propagates_unchanged(self) -> None:
        with pytest.raises(ValidationError):
            ResponseGenerationRequest.checked(system_prompt="", user_message="hi")

    def test_the_class_lives_in_the_errors_module_and_the_package(self) -> None:
        from fsm_llm.core import definitions

        assert definitions.PromptTooLargeError is errors_module.PromptTooLargeError
        assert "PromptTooLargeError" in definitions.__all__


class TestTheReason:
    def test_a_prompt_too_large_error_maps_to_its_own_reason(self) -> None:
        reason = reason_of_llm_error(_over_cap())  # type: ignore[arg-type]
        assert reason.value == "prompt_too_large"
        assert reason is Reason.PROMPT_TOO_LARGE

    def test_every_other_llm_error_stays_provider_error(self) -> None:
        for error in (LLMResponseError("down"), _OtherLLMError("down")):
            assert reason_of_llm_error(error) is Reason.PROVIDER_ERROR

    def test_the_message_is_never_read(self) -> None:
        # a provider could say anything: only the class decides
        error = LLMResponseError("Prompt too large: the system prompt is 9 characters")
        assert reason_of_llm_error(error) is Reason.PROVIDER_ERROR


class TestARunThatHitsTheCap:
    def _run(self, topic: str) -> Any:
        exe = ExecutableRegistry().add_document(_doc("fsm"))
        return exe.run({"topic": topic}, context=_context(_llm()))

    def test_an_fsm_body_ends_failed_prompt_too_large_with_the_type_only(self) -> None:
        result = self._run("t" * 40000)
        assert result.status is Status.FAILED
        assert result.reason is not None and result.reason.value == "prompt_too_large"
        assert result.detail["error"] == "PromptTooLargeError"
        # the largest entries are named by size in the message; the detail keeps the type only
        assert "topic" not in repr(result.detail)

    def test_a_run_under_the_cap_is_unchanged(self) -> None:
        result = self._run("t" * 2000)
        assert result.status is Status.OK and result.reason is None
