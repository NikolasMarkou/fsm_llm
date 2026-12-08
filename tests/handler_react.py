"""The HANDLER react loop as a test subject (plan b6b24aef step 5; moved here by plan 86494fb1 step 6).

``react`` and its subclasses are graph templates. The handler ReAct loop ships no more: its document is the
test fixture ``fixtures/react_base.json``, kept so the handler library (which user pattern files may still
bind) stays under test: its handlers, its HITL gate, its limiter and its context keys. It is a test subject
only: nothing in ``src`` names it, and a caller of ``fsm_llm`` gets the graph.

Interface contract:

- ``react_base_document() -> dict``: the document as a fresh dict. ``react_base_envelope()``: it, loaded.
- ``build_react_fsm(registry, task_description="", include_approval_state=False, use_classification=False,
  output_schema=None, context_keys=()) -> dict``: the FSM of one handler run, instantiated from it.
- ``HandlerReactAgent(tools, config=None, hitl=None, use_classification=False, **api_kwargs)``: a
  ``ReactAgent`` over the document, with ``run`` and ``run_stream`` of ``ReactAgent`` unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from fsm_llm.agents.base import caller_prompt_keys
from fsm_llm.agents.constants import Defaults
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.agents.react import ReactAgent
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.engine.executables.namespaces import GENERATORS, namespace_resolver
from fsm_llm.tools import ToolRegistry

_PATH = Path(__file__).parent / "fixtures" / "react_base.json"


def react_base_document() -> dict[str, Any]:
    return json.loads(_PATH.read_text(encoding="utf-8"))


@cache
def react_base_envelope() -> PatternEnvelope:
    import fsm_llm.agents  # noqa: F401  (registers the handler library the file binds)

    envelope, report = load_executable(
        react_base_document(),
        resolver=namespace_resolver(),
        generators=GENERATORS.get,
    )
    assert isinstance(envelope, PatternEnvelope) and report.is_valid, report.errors
    return envelope


def build_react_fsm(
    registry: ToolRegistry,
    task_description: str = "",
    include_approval_state: bool = False,
    use_classification: bool = False,
    output_schema: type | None = None,
    context_keys: Sequence[str] = (),
) -> dict[str, Any]:
    return pattern_fsm(
        react_base_envelope(),
        tools=registry,
        task_description=task_description,
        approval=bool(include_approval_state),
        options={"classification": bool(use_classification)},
        output_schema=output_schema,
        context_keys=context_keys,
    )


class HandlerReactAgent(ReactAgent):
    """``ReactAgent`` over the handler document."""

    def __init__(
        self,
        tools: ToolRegistry,
        config: Any = None,
        hitl: Any = None,
        use_classification: bool = False,
        **api_kwargs: Any,
    ) -> None:
        PatternAgent.__init__(
            self,
            react_base_envelope(),
            tools=tools,
            config=config,
            hitl=hitl,
            options={"classification": bool(use_classification)},
            **api_kwargs,
        )
        self.use_classification = use_classification

    def _fsm_for_run(
        self, task: str, initial_context: dict[str, Any] | None
    ) -> dict[str, Any]:
        return build_react_fsm(
            self.tools,
            task_description=task[: Defaults.MAX_TASK_PREVIEW_LENGTH],
            include_approval_state=self._hitl_active,
            use_classification=self.use_classification,
            output_schema=self.config.output_schema,
            context_keys=caller_prompt_keys(initial_context),
        )
