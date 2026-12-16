"""What an executor may ask of the turn pipeline: ``_PipelineServices`` (a ``Protocol``).

The kind executors live BELOW ``engine/turn/`` (the pipeline imports them, never the reverse),
so an executor cannot name ``MessagePipeline``. It receives the pipeline as the ``pipeline``
argument of ``extract`` and ``after_transition`` and reads the members listed here, nothing
else.

Interface contract: a structural type, never instantiated and never imported at run time by
``engine/turn/`` (mypy checks that ``MessagePipeline`` satisfies it, because the turn calls
``executor.extract(self, ...)``). A member is added here only when an executor reads it; a
member nothing reads is removed. ``_apply_context_scope`` is a static method of the pipeline
(Pass 2 owns it); the others are the pipeline's attributes and methods of the same name.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from fsm_llm.context.layout import (
    DataExtractionPromptBuilder,
    FieldExtractionPromptBuilder,
)
from fsm_llm.core.definitions import (
    ClassificationPromptConfig,
    ClassificationSchema,
    FSMDefinition,
    FSMInstance,
    Role,
    State,
)
from fsm_llm.engine.classification import Classifier
from fsm_llm.engine.kinds.primitives import ToolSource
from fsm_llm.engine.kinds.targets import TargetResolver
from fsm_llm.handlers import HandlerTiming
from fsm_llm.llm import LLMInterface


class _PipelineServices(Protocol):
    """The services of the turn pipeline that the kind executors use."""

    # The conversation's own interface: the llm executor, the classifier and the
    # tie-break use it as it is (a role's model never serves them).
    llm_interface: LLMInterface
    data_extraction_prompt_builder: DataExtractionPromptBuilder
    field_extraction_prompt_builder: FieldExtractionPromptBuilder
    fsm_resolver: Callable[[str], FSMDefinition]
    # The resolver of the `call` kind, read by its executor (plan baa37f40, D-021); None when
    # the pipeline was given none.
    target_resolver: TargetResolver | None
    # The one tool source of the pipeline (`tools=`, else the role catalog's registry), the
    # primitives a `call` state may name (plan 31d45e86, step 6); None when there is none.
    tools: ToolSource | None

    # The resolver and tool source of one conversation: the two above, or a program frame's
    # own (`MessagePipeline.scope_for`). The call and parallel executors read this.
    def scope_for(
        self, conversation_id: str
    ) -> tuple[TargetResolver | None, ToolSource | None]: ...

    # The interface of the extraction calls of a state: the conversation's own, or the one its
    # role names (plan 32019baf, step 10). The conversation executor reads this, never
    # `llm_interface`.
    def llm_for(self, instance: FSMInstance, state: State) -> LLMInterface: ...

    # The role of a state in the definition of its instance (None: no role); the conversation
    # executor reads it for the `context_scope` its calls pass to `_apply_context_scope`.
    def role_for(self, instance: FSMInstance, state: State) -> Role | None: ...

    # The role NAME that labels the model calls of a state: its own, else the ambient role of its
    # frame (a record in the event log, never an input of a decision).
    def role_label(self, instance: FSMInstance, state: State) -> str | None: ...

    @staticmethod
    def _apply_context_scope(
        context: dict[str, Any],
        state: State,
        conversation_id: str,
        context_keys: list[str] | None = None,
        *,
        role: Role | None = None,
    ) -> dict[str, Any]: ...

    def _build_classifier_context(
        self,
        instance: FSMInstance,
        state: State,
        conversation_id: str,
        context_keys: list[str] | None = None,
        *,
        user_message: str | None,
    ) -> dict[str, Any]: ...

    def _get_classifier(
        self,
        schema: ClassificationSchema,
        prompt_config: ClassificationPromptConfig | None,
        *,
        model: str | None = None,
    ) -> Classifier: ...

    def execute_handlers(
        self,
        instance: FSMInstance,
        timing: HandlerTiming,
        *,
        current_state: str | None = None,
        target_state: str | None = None,
        updated_keys: set[str] | None = None,
        error_context: dict[str, Any] | None = None,
    ) -> None: ...

    def get_state(
        self, instance: FSMInstance, conversation_id: str | None = None
    ) -> State: ...
