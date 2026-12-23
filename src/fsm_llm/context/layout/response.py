"""The Pass-2 response-generation prompt builder."""

import textwrap
from dataclasses import dataclass
from typing import Any

from fsm_llm.core.definitions import FSMDefinition, FSMInstance, Role, State
from fsm_llm.logging import logger

from .base import BasePromptBuilder, BasePromptConfig


@dataclass(frozen=True)
class ResponsePromptConfig(BasePromptConfig):
    """Configuration for response generation prompts."""

    # Content inclusion
    include_extracted_data: bool = True

    # Response customization
    enable_response_guidelines: bool = True
    enable_persona_guidance: bool = True


class ResponseGenerationPromptBuilder(BasePromptBuilder):
    """Builds the Pass 2 system prompt: the reply written from the final state."""

    config: ResponsePromptConfig

    def __init__(self, config: ResponsePromptConfig | None = None):
        super().__init__(config or ResponsePromptConfig())

    def build_response_prompt(
        self,
        instance: FSMInstance,
        state: State,
        fsm_definition: FSMDefinition,
        extracted_data: dict[str, Any] | None = None,
        transition_occurred: bool = False,
        previous_state: str | None = None,
        user_message: str | None = "",
        plain_text_response: bool = False,
        context: dict[str, Any] | None = None,
        rejected_corrections: dict[str, Any] | None = None,
        extraction_failed: bool = False,
        nested_frame: bool = False,
        role: Role | None = None,
    ) -> str:
        """Build the system prompt for response generation.

        An argument that adds nothing leaves the prompt byte for byte as it is without it.

        Args:
            user_message: ``None`` is a step without a user message (``API.advance``):
                the prompt then asks for the state's output and for no acknowledgement
                of a message or a state change. A string, ``""`` included (the
                greeting), builds the conversational prompt.
            plain_text_response: Ask for plain user-facing text instead of the
                ``{"message", "reasoning"}`` JSON envelope (the streaming path).
            context: Optional context view for ``<current_context>``, already scoped
                by ``context_scope.read_keys``. ``None`` uses ``instance.context.data``.
            rejected_corrections, extraction_failed: see
                ``_build_rejected_corrections_section``.
            nested_frame: The instance is a pushed frame (its parent goes on after
                the pop): a state with no transitions is then not the last reply.
            role: The ``Role`` the state wears, or ``None``. Only a role that sets
                ``persona`` or ``instructions`` adds a ``<role>`` section.
        """
        logger.debug(f"Building response generation prompt for state: {state.id}")

        # Build comprehensive prompt sections
        sections = []

        # Task definition (enhanced for response generation)
        sections.extend(self._build_response_task_section(user_message=user_message))

        # Response generation wrapper
        sections.append("<response_generation>")

        # Persona (if available and enabled)
        if self.config.include_persona and self.config.enable_persona_guidance:
            sections.extend(self._build_persona_section(instance, fsm_definition))

        # Final state context
        sections.extend(
            self._build_final_state_context_section(
                state, transition_occurred, previous_state, user_message=user_message
            )
        )

        # The role of the state (operator text; a suffix of the state context, so the FSM
        # persona above and everything before it keep their bytes)
        sections.extend(self._build_role_section(role))

        # User message context
        sections.extend(self._build_user_message_section(user_message or ""))

        # Extracted data context
        if self.config.include_extracted_data and extracted_data:
            sections.extend(self._build_extracted_data_section(extracted_data))

        # Refused corrections (empty on every benign turn: no bytes added)
        if rejected_corrections or extraction_failed:
            sections.extend(
                self._build_rejected_corrections_section(
                    rejected_corrections or {}, extraction_failed
                )
            )

        # Conversation history
        if self.config.include_conversation_history:
            sections.extend(self._build_enhanced_history_section(instance))

        # Current context data (scoped view when the pipeline supplies one)
        sections.extend(self._build_enhanced_context_section(instance, context))

        # Response format
        sections.extend(
            self._build_response_format_section(
                plain_text_response, user_message=user_message
            )
        )

        # Guidelines
        if self.config.enable_response_guidelines:
            sections.extend(
                self._build_response_guidelines_section(
                    user_message=user_message,
                    terminal=not state.transitions and not nested_frame,
                )
            )

        sections.append("</response_generation>")

        prompt = "\n".join(sections)
        logger.debug(f"Response generation prompt built ({len(prompt)} characters)")

        return prompt

    def _build_response_task_section(
        self, *, user_message: str | None = ""
    ) -> list[str]:
        """Build the task section; ``user_message=None`` gets the no-message wording."""
        # A step with no user message gets its own wording (the conversational one made the model thank nobody); key it on `None`, never on `""` (the greeting and `converse("")` stay byte-identical).
        if user_message is None:
            return self._build_task_section("""
            You are the Response Generation component of a state machine run.
            No user message was sent on this step. Your responsibility is to:
            - Write the output of the current state, as its <response_instructions> describe it,
            - Base it on the context given below,
            - Open the output with its content: nobody has just spoken, so do not greet, thank or reply to anyone, and do not comment on a state change,
            - Maintain the <persona> when one is given.
            """)
        return self._build_task_section("""
            You are the Response Generation component in a conversational AI system.
            Your responsibility is to:
            - Generate appropriate user-facing responses based on the <persona>,
            - Respond based on the current conversation state and context,
            - Acknowledge any new information that was extracted from user input,
            - Guide the conversation naturally toward the current state's purpose.
            - Maintain consistent persona and conversational flow.
            """)

    def _build_persona_section(
        self, instance: FSMInstance, fsm_definition: FSMDefinition
    ) -> list[str]:
        """Build the ``<persona>`` section, or nothing when there is no persona."""
        persona = instance.persona or fsm_definition.persona
        if not persona:
            return []

        return ["<persona>", self._sanitize_text_for_prompt(persona), "</persona>", ""]

    def _build_role_section(self, role: Role | None) -> list[str]:
        """Build the ``<role>`` section: the persona and instructions of the state's role.

        ``[]`` for ``None`` and for a role with neither. Else ``<role>`` holding
        ``<role_persona>`` and/or ``<role_instructions>``, each sanitized like
        ``<persona>``.
        """
        # Role text is a `<role>` section of Pass 2 only, after the state context: do NOT replace the persona section (it moves the prefix bytes of the conversation) or put role text in Pass 1.
        if role is None or not (role.persona or role.instructions):
            return []
        sections = ["<role>"]
        if role.persona:
            sections.extend(
                [
                    "<role_persona>",
                    self._sanitize_text_for_prompt(role.persona),
                    "</role_persona>",
                ]
            )
        if role.instructions:
            sections.extend(
                [
                    "<role_instructions>",
                    textwrap.dedent(
                        self._sanitize_text_for_prompt(role.instructions)
                    ).strip(),
                    "</role_instructions>",
                ]
            )
        sections.extend(["</role>", ""])
        return sections

    def _build_final_state_context_section(
        self,
        state: State,
        transition_occurred: bool,
        previous_state: str | None = None,
        *,
        user_message: str | None = "",
    ) -> list[str]:
        """Build the ``<final_state_context>`` section.

        ``user_message=None`` (a step without a user message) leaves out the
        ``<transition_info>`` line: there is nobody to acknowledge it to.
        """
        form = state.conversation
        if form is None:
            raise ValueError(
                f"state '{state.id}' has no conversation, so it has no reply"
            )
        sections = [
            "<final_state_context>",
            f"<current_state>{state.id}</current_state>",
            f"<purpose>{self._sanitize_text_for_prompt(form.purpose)}</purpose>",
        ]

        # Add response-specific instructions
        if form.response_instructions:
            sections.extend(
                [
                    "<response_instructions>",
                    textwrap.dedent(
                        self._sanitize_text_for_prompt(form.response_instructions)
                    ).strip(),
                    "</response_instructions>",
                ]
            )

        # Add information still needed
        if form.required_context_keys:
            sections.append("<information_still_needed>")
            sections.append(
                "If any of these are still needed, naturally work toward collecting them:"
            )
            for key in form.required_context_keys:
                natural_key = self._humanize_key(key)
                sections.append(f"- {natural_key}")
            sections.append("</information_still_needed>")

        if transition_occurred and previous_state and user_message is not None:
            sections.append(
                f"<transition_info>Just transitioned from '{previous_state}' to '{state.id}'. "
                f"Acknowledge this transition naturally.</transition_info>"
            )

        sections.extend(["</final_state_context>", ""])

        return sections

    def _build_user_message_section(self, user_message: str) -> list[str]:
        """Build the ``<user_message>`` section, or nothing for an empty message."""
        if not user_message:
            return []

        return [
            "<user_message>",
            f"<original_input>{self._sanitize_text_for_prompt(user_message)}</original_input>",
            "</user_message>",
            "",
        ]

    def _build_extracted_data_section(
        self, extracted_data: dict[str, Any]
    ) -> list[str]:
        """Build the ``<extracted_data>`` section from the security-filtered data."""
        if not extracted_data:
            return []

        # The SAME security filter as <current_context>: an extracted `password` must not be echoed to Pass 2, so never pass `extracted_data` through unfiltered.
        data = self._filter_context_for_security(extracted_data)
        if not data:
            return []

        return self._json_cdata_block("extracted_data", data, "extracted data")

    def _build_rejected_corrections_section(
        self, rejected_corrections: dict[str, Any], extraction_failed: bool = False
    ) -> list[str]:
        """Build the ``<rejected_corrections>`` block.

        It tells Pass 2 that a change the user asked for was refused and the stored
        value stands (else the reply says "updated" about data that never changed).
        ``extraction_failed`` adds ONE plain line before the block: a restated value
        "may not" have been stored (a per-field call of the same turn can have
        succeeded).
        """
        notice = (
            [
                "The automatic re-extraction of the user's latest message failed, "
                "so a value the user restated or corrected may NOT have been "
                "stored; do not claim it was updated.",
                "",
            ]
            if extraction_failed
            else []
        )
        data = self._filter_context_for_security(rejected_corrections)
        if not data:
            return notice
        data_json = self._dump_json(
            data, "rejected corrections", indent=1, separators=(",", ": ")
        )
        if data_json is None:
            return notice
        return [
            *notice,
            "<rejected_corrections>",
            "The user asked for these values but they were NOT applied; the "
            "stored value stands. Tell the user the value was not changed and do "
            "not claim it was updated.",
            "<![CDATA[",
            self._escape_cdata(data_json),
            "]]>",
            "</rejected_corrections>",
            "",
        ]

    def _build_response_format_section(
        self, plain_text: bool = False, *, user_message: str | None = ""
    ) -> list[str]:
        """Build the response format section.

        ``plain_text=True`` replaces the JSON envelope with a plain-text
        instruction (the streaming path). ``user_message=None`` keeps both formats
        and drops their conversational notes.
        """
        if user_message is None:
            if plain_text:
                return [
                    "<response_format>",
                    "Respond with plain text only: the output itself.",
                    "",
                    "Important:",
                    "\t- Do NOT use JSON, curly braces, or markdown code fences",
                    "\t- Do NOT include your reasoning or any field names",
                    "</response_format>",
                    "",
                ]
            return self._build_response_format(
                json_schema="""
            {
                "message": "The output text",
                "reasoning": "Brief internal reasoning (optional)"
            }""",
                field_descriptions=[
                    "`message` is REQUIRED and contains the complete output text.",
                    "`reasoning` is OPTIONAL and explains your decisions (not part of the output).",
                ],
                notes=[
                    "Important:",
                    "Return ONLY valid JSON - no markdown code fences, no additional text",
                    "The output goes inside `message`; never reply with the bare text",
                ],
            )
        if plain_text:
            # The streaming path yields raw deltas, so its prompt must not demand the JSON envelope (it leaked to the user and into history); do NOT strip the envelope from the token stream or unwrap only at persist time.
            return [
                "<response_format>",
                "Respond with plain text only: the natural, user-facing reply.",
                "",
                "Important:",
                "\t- Do NOT use JSON, curly braces, or markdown code fences",
                "\t- Do NOT include your reasoning or any field names",
                "\t- Acknowledge new information when appropriate",
                "\t- Guide toward the current state's purpose when needed",
                "</response_format>",
                "",
            ]
        return self._build_response_format(
            json_schema="""
            {
                "message": "Your natural response to the user",
                "reasoning": "Brief internal reasoning (optional)"
            }""",
            field_descriptions=[
                "`message` is REQUIRED and contains the natural, user-facing response text.",
                "`reasoning` is OPTIONAL and explains your response decisions (not shown to user).",
            ],
            notes=[
                "Important:",
                "Return ONLY valid JSON - no markdown code fences, no additional text",
                "Acknowledge new information when appropriate",
                "Guide toward the current state's purpose when needed",
            ],
        )

    def _build_response_guidelines_section(
        self, *, user_message: str | None = "", terminal: bool = False
    ) -> list[str]:
        """Build the guidelines section.

        ``user_message=None`` gets guidelines with no acknowledgement or follow-up
        question. ``terminal`` (the state the reply is written for has no
        transitions) swaps the follow-up line for the closing line.
        """
        if user_message is None:
            return self._build_guidelines("""
            Response Generation Guidelines:
            - Follow the <response_instructions>: they say what the output is.
            - The output opens with content: no greeting, no thanks, no praise and no remark about the step itself.
            - Maintain consistent persona based on the <persona>.
            - Don't mention technical system details or internal states.
            """)
        # A terminal state of the ROOT frame must not invite an answer: read `terminal` from the post-transition state, do NOT forbid questions outright, and leave non-terminal and no-message prompts byte equal.
        # Only the root frame ends the conversation: do NOT give the closing line to a nested frame (its parent continues) and do NOT read the stack depth here.
        follow_up = (
            "This is the last reply: the conversation ends after it and the user "
            "cannot answer. Confirm what was done and say goodbye. Do not ask a "
            "question and do not offer more help, unless the <response_instructions> "
            "tell you to."
            if terminal
            else "Ask follow-up questions if more information is needed."
        )
        return self._build_guidelines(f"""
            Response Generation Guidelines:
            - Acknowledge new information the user has provided when it's significant.
            - Guide the conversation toward the current state's purpose when appropriate.
            - {follow_up}
            - Maintain consistent persona based on the <persona>.
            - Don't mention technical system details or internal states to users.
            """)
