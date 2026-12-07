"""
PromptChainAgent -- Fixed sequential pipeline with validation gates.

Chains a user-defined list of LLM steps, each with optional validation
gates that can short-circuit the pipeline on failure.

The machine is the graph template ``patterns/prompt_chain.json`` run by the graph mode of
``PatternAgent`` (plan 791517ca step 7): no handler. A step is a speaking state; a gated step is
followed by a silent ``call`` state that applies its ``validation_fn`` as a tool
(``pattern_callables``), and the state after it records the verdict. The rules the removed gate
handler held are the notes above ``PromptChainAgent``; the document must keep them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

from fsm_llm.agents.constants import ContextKeys, ErrorMessages
from fsm_llm.core.definitions import AgentError

from .base import artifact_text
from .definitions import AgentConfig, ChainStep
from .pattern_agent import PatternAgent
from .pattern_callables import GATE_KEYS_OPTION, checked_extra_keys
from .pattern_chain import chain_options


# The rules of `patterns/prompt_chain.json` (a JSON file holds no comment, so they live here):
#
# DECISION plan-2026-09-29T103145-06a5ec0a/D-038: the verdict of step i is applied on ENTRY to the
# state after it, after the step's `chain_step_result` was recorded: a false verdict writes
# `forced_stop_reason` gate_failed and KEEPS `chain_step_result`, so that state's turn skips its
# extraction (skip-if-set) and its stop edge routes to `output`. Do NOT clear the result on a failed
# gate, do NOT route on `gate_passed` (the verdict value is the host's) and do NOT apply the record on
# an edge of the step itself.
#
# DECISION plan-2026-12-07T050529-791517ca/D-012: a gate that raises records NOTHING (no result, no
# index, no `gate_passed`, no clear) and the chain goes on: the next state reuses the result. This is
# the behaviour of the handler path, kept as it was; do NOT change it inside this document without a
# decision of its own. See decisions.md D-012.
#
# DECISION plan-2026-12-07T050529-791517ca/D-013: a gate tool is reached by the literal target of its
# own `call` state only, with named inputs, and every state entered after a gate has a
# `context_scope` so the call record (which names the tool) stays out of its prompts. Do NOT give a
# gate a whole-context input and do NOT let a model's value pick a target. See decisions.md D-013.
class PromptChainAgent(PatternAgent):
    """
    Sequential prompt chaining agent.

    Executes a fixed pipeline of LLM steps in order, with optional
    validation gates between steps that can terminate early on failure.

    A ``validation_fn`` receives a copy of ``chain_step_result`` (when the step
    produced one), ``task`` and the keys named in ``validation_context_keys``
    that have a value, and nothing else of the run's context.

    Usage::

        from fsm_llm.agents import PromptChainAgent, ChainStep

        chain = [
            ChainStep(
                step_id="outline",
                name="Generate outline",
                extraction_instructions="Extract a structured outline as JSON.",
                response_instructions="Present the outline clearly.",
            ),
            ChainStep(
                step_id="draft",
                name="Write draft",
                extraction_instructions="Extract the full draft text.",
                response_instructions="Write a complete draft from the outline.",
                validation_fn=lambda ctx: len(ctx.get("chain_step_result", "")) > 50,
            ),
        ]

        agent = PromptChainAgent(chain=chain)
        result = agent.run("Write an essay about climate change.")
        print(result.answer)
    """

    # No `tools` argument: `create_agent` raises for tools given to a chain (`accepts_tools`).
    takes_tools: ClassVar[bool] = False

    # Run outputs caller context may not seed (D-052 of plan 06a5ec0a).
    _run_output_keys = frozenset(
        {
            ContextKeys.CHAIN_STEP_INDEX,
            ContextKeys.CHAIN_STEP_RESULT,
            ContextKeys.CHAIN_RESULTS,
            ContextKeys.GATE_PASSED,
        }
    )

    def __init__(
        self,
        chain: list[ChainStep],
        config: AgentConfig | None = None,
        validation_context_keys: Sequence[str] = (),
        **api_kwargs: Any,
    ) -> None:
        """
        Initialize a prompt chain agent.

        :param chain: Ordered list of ChainStep definitions (read once, here)
        :param config: Agent configuration (defaults to AgentConfig())
        :param validation_context_keys: Context keys handed to every ``validation_fn``
            beside the step result and the task; public, not secret-looking names only
        :param api_kwargs: Additional kwargs passed to fsm_llm.API
        """
        if not chain:
            raise AgentError(ErrorMessages.EMPTY_CHAIN)
        # checked here too: the template could not even expand some bad names
        extra_keys = checked_extra_keys(
            validation_context_keys,
            option=GATE_KEYS_OPTION,
            fixed=(ContextKeys.CHAIN_STEP_RESULT, ContextKeys.TASK),
        )
        from .pattern_files import load_envelope  # lazy: reads the file

        chain = list(chain)
        super().__init__(
            load_envelope("prompt_chain"),
            config=config,
            options={**chain_options(chain), GATE_KEYS_OPTION: extra_keys},
            callables={"validation_fns": [step.validation_fn for step in chain]},
            **api_kwargs,
        )
        self.chain = chain

    def _budget_kwargs(self) -> dict[str, Any]:
        """Hard ceiling on iterations based on chain length (the ``max_iterations`` option)."""
        return {"max_iterations": self._options["max_iterations"]}

    def _extract_answer(
        self,
        final_context: dict[str, Any],
        responses: list[str],
        extra_keys: list[str] | None = None,
    ) -> str:
        """The last chain step result, else the last non-empty reply."""
        # DECISION plan-2026-11-05T134105-5ed71cf2/D-010: any non-empty last
        # result or reply is the answer. Do NOT re-add a minimum length: it
        # dropped "Paris"/"42" and shipped the failure sentence as success.
        chain_results = final_context.get(ContextKeys.CHAIN_RESULTS, [])
        last = artifact_text(chain_results[-1]).strip() if chain_results else ""
        return last or super()._extract_answer(final_context, responses)

    def _answer_source_keys(
        self, final_context: dict[str, Any], extra_answer_keys: list[str] | None
    ) -> list[str] | None:
        """Where ``_extract_answer`` reads the answer (see the base)."""
        chain_results = final_context.get(ContextKeys.CHAIN_RESULTS, [])
        if chain_results and artifact_text(chain_results[-1]).strip():
            return [ContextKeys.CHAIN_STEP_RESULT]
        return None
