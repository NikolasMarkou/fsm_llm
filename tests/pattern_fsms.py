"""The FSM dict of eleven shipped pattern files, instantiated the way ``Agent`` does (``reflexion``: the graph).

``fsm_llm.agents.fsm_definitions`` held a ``build_<x>_fsm`` wrapper for each of these patterns
(and ``build_native_fc_fsm`` for ``native_fc``) that no source module read (plan 32019baf step 41,
plan 156336e1 step 2); the tests still read the dict a pattern
file makes, so the wrappers live here, with the signatures and the bodies they had.

Interface contract: each function takes the arguments of the builder it replaced and returns
the FSM dict (``pattern_fsm`` over ``load_envelope(<id>)``); a disallowed context key raises
``ValueError`` from ``pattern_fsm``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fsm_llm.agents import Agent
from fsm_llm.agents.definitions import ChainStep
from fsm_llm.agents.fsm_definitions.debate import debate_texts
from fsm_llm.agents.fsm_definitions.maker_checker import maker_checker_texts
from fsm_llm.agents.fsm_definitions.native_fc import native_fc_options
from fsm_llm.agents.pattern_chain import chain_options
from fsm_llm.agents.pattern_files import load_envelope
from fsm_llm.agents.pattern_inputs import pattern_fsm
from fsm_llm.tools import ToolRegistry
from tests.agent_reads import fsm_for_run


def build_native_fc_fsm(
    tool_schemas: Sequence[dict[str, Any]],
    *,
    instructions: str,
    force_final_tool: str | None = None,
    repair: bool = False,
) -> dict[str, Any]:
    """The FSM of a ``native_fc`` run: the file over the options of ``native_fc_options`` (the
    forced and repair states exist only when due) and *instructions* as the system message."""
    return pattern_fsm(
        load_envelope("native_fc"),
        tools=None,
        options=native_fc_options(tool_schemas, force_final_tool, repair),
        variables={"system_message": instructions},
    )


def build_evalopt_fsm() -> dict[str, Any]:
    return pattern_fsm(load_envelope("evaluator_optimizer"), tools=None)


def build_prompt_chain_fsm(chain: Sequence[ChainStep]) -> dict[str, Any]:
    """The FSM of a chain: the graph template ``patterns/prompt_chain.json`` instantiated for it."""
    return pattern_fsm(
        load_envelope("prompt_chain"), tools=None, options=chain_options(chain)
    )


def build_adapt_fsm(
    max_depth: int = 3, context_keys: Sequence[str] = ()
) -> dict[str, Any]:
    return pattern_fsm(
        load_envelope("adapt"),
        tools=None,
        options={"max_depth": max_depth},
        context_keys=context_keys,
    )


def build_self_consistency_fsm(
    temperatures: Sequence[float] = (0.5, 0.75, 1.0), max_workers: int = 1
) -> dict[str, Any]:
    """The graph of a self-consistency run (the one-state sample FSM is ``SAMPLE_FSM``)."""
    return pattern_fsm(
        load_envelope("self_consistency"),
        tools=None,
        options={"temperatures": list(temperatures), "max_workers": max_workers},
    )


def build_parallel_react_fsm(
    registry: ToolRegistry,
    task_description: str = "",
    output_schema: type | None = None,
    context_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """The FSM of a ``parallel_react agent`` run over *registry*: the graph template instantiated for it."""
    return pattern_fsm(
        load_envelope("parallel_react"),
        tools=registry,
        task_description=task_description,
        output_schema=output_schema,
        context_keys=context_keys,
    )


def build_orchestrator_fsm(context_keys: Sequence[str] = ()) -> dict[str, Any]:
    return pattern_fsm(
        load_envelope("orchestrator"), tools=None, context_keys=context_keys
    )


def build_plan_execute_fsm(
    registry: ToolRegistry | None = None, task_description: str = ""
) -> dict[str, Any]:
    return pattern_fsm(
        load_envelope("plan_execute"),
        tools=registry,
        task_description=task_description,
    )


def build_rewoo_fsm(
    registry: ToolRegistry, task_description: str = "", context_keys: Sequence[str] = ()
) -> dict[str, Any]:
    return pattern_fsm(
        load_envelope("rewoo"),
        tools=registry,
        task_description=task_description,
        context_keys=context_keys,
    )


def build_react_fsm(
    registry: ToolRegistry,
    task_description: str = "",
    include_approval_state: bool = False,
    context_keys: Sequence[str] = (),
    use_classification: bool = False,
) -> dict[str, Any]:
    """The FSM a ``react agent`` run over *registry* uses (the shipped graph); a registry with no
    tool is refused, as a run does."""
    from fsm_llm.agents import HumanInTheLoop

    hitl = None
    if include_approval_state:
        hitl = HumanInTheLoop(
            approval_policy=lambda call, context: True,
            approval_callback=lambda request: True,
        )
    agent = Agent(
        "react",
        registry,
        model="mock-model",
        llm_interface=object(),
        hitl=hitl,
        classification=use_classification,
    )
    return fsm_for_run(agent, task_description, dict.fromkeys(context_keys, 1))


def build_reflexion_fsm(
    registry: ToolRegistry,
    task_description: str = "",
    include_approval_state: bool = False,
    context_keys: Sequence[str] = (),
) -> dict[str, Any]:
    """The shipped GRAPH reflexion (plan b6b24aef step 5) instantiated for *registry*, as a run does.

    The handler reflexion this name used to build is gone; the graph is ``pattern_fsm`` over the options
    and the ``tool_names`` text the agent derives (``agents.pattern_graph.graph_fsm``).
    """
    from fsm_llm.agents.constants import Defaults

    return pattern_fsm(
        load_envelope("reflexion"),
        tools=registry,
        task_description=task_description,
        approval=bool(include_approval_state),
        options={
            "max_iterations": Defaults.MAX_ITERATIONS,
            "max_reflections": Defaults.MAX_REFLECTIONS,
        },
        context_keys=context_keys,
        variables={"tool_names": ", ".join(t.name for t in registry.list_tools())},
    )


def build_debate_fsm(
    proposer_persona: str = "",
    critic_persona: str = "",
    judge_persona: str = "",
    max_rounds: int = 3,
) -> dict[str, Any]:
    return pattern_fsm(
        load_envelope("debate"),
        tools=None,
        options={"max_rounds": max_rounds},
        variables=debate_texts(
            proposer_persona, critic_persona, judge_persona, max_rounds
        ),
    )


def build_maker_checker_fsm(
    maker_instructions: str,
    checker_instructions: str,
    max_revisions: int | None = None,
    max_iterations: int | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if max_revisions is not None:
        options.update(cap=True, max_revisions=max_revisions)
    if max_iterations is not None:
        options["max_iterations"] = max_iterations
    return pattern_fsm(
        load_envelope("maker_checker"),
        tools=None,
        options=options,
        variables=maker_checker_texts(maker_instructions, checker_instructions),
    )
