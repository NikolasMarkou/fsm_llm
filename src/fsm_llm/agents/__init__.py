"""
FSM-LLM Agents
==============

Agent patterns (ReAct and the others, see ``create_agent``), tools,
Human-in-the-Loop approval, memory and MCP/A2A integration, built on the
FSM-LLM core.

Basic Usage:
    from fsm_llm.agents import Agent, ToolRegistry

    registry = ToolRegistry()
    registry.register_function(my_tool, name="search", description="Search")

    agent = Agent("react", registry)
    result = agent.run("What is the population of France?")
    print(result.answer)

With HITL:
    from fsm_llm.agents import Agent, ToolRegistry, HumanInTheLoop

    hitl = HumanInTheLoop(
        approval_policy=lambda call, ctx: call.tool_name == "send_email",
        approval_callback=my_approval_handler,
    )
    agent = Agent("react", registry, hitl=hitl)
"""

from __future__ import annotations

from functools import partial
from typing import Any

from fsm_llm.agents.constants import StopReason

# The package of the FSM builders loads first: the pattern modules read its helpers, and it reaches
# them back through the meta-builder, a cycle that only this order resolves.
from fsm_llm.agents.fsm_definitions import build_meta_builder_fsm  # noqa: F401
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.engine.executables import ExecutableNotFoundError, ExecutableRegistry
from fsm_llm.engine.executables.namespaces import (
    EXECUTABLE_KINDS,
    EXECUTABLE_SOURCES,
    PATTERN_AGENTS,
)
from fsm_llm.policy import (
    ApprovalCallback,
    ApprovalDeniedError,
    ApprovalPolicy,
    ApprovalRequest,
    EscalationCallback,
    HumanInTheLoop,
)
from fsm_llm.tools import (
    ToolAnnotations,
    ToolCall,
    ToolDefinition,
    ToolExecutionError,
    ToolNotFoundError,
    ToolRegistry,
    ToolResult,
    registry_from,
    tool,
)

from .__version__ import __version__
from .adapt import ADaPTAgent
from .agent import Agent
from .agent_skills import create_skill_tools
from .auto_memory import (
    AutoMemoryReactAgent,
    augment_task_with_memories,
    remember_interaction,
)
from .base import BaseAgent
from .debate import DebateAgent
from .definitions import (
    AgentConfig,
    AgentResult,
    AgentStep,
    AgentTrace,
    ArtifactType,
    BuildProgress,
    ChainStep,
    EvaluationResult,
    MetaBuilderConfig,
    MetaBuilderResult,
    MetaDraft,
)
from .evaluator_optimizer import EvaluatorOptimizerAgent
from .exceptions import (
    AgentTimeoutError,
    BudgetExhaustedError,
    BuilderError,
    MetaBuilderError,
    MetaValidationError,
    OutputError,
)
from .maker_checker import MakerCheckerAgent
from .mcp import MCPToolProvider
from .memory_persistence import (
    MemorySessionStore,
    load_working_memory,
    save_working_memory,
)
from .memory_tools import create_memory_tools
from .meta_builder import MetaBuilderAgent
from .meta_builders import (
    AgentArtifactBuilder,
    ArtifactBuilder,
    FSMArtifactBuilder,
    WorkflowArtifactBuilder,
)
from .meta_output import format_artifact_json, format_summary, save_artifact
from .native_fc import NativeFunctionCallingReactAgent
from .okf import (
    OKFMemoryBackend,
    create_okf_tools,
    export_agent_result,
    export_semantic_memory,
)
from .orchestrator import OrchestratorAgent
from .parallel_react import ParallelReactAgent
from .plan_execute import PlanExecuteAgent
from .prompt_chain import PromptChainAgent
from .python_tools import (
    PythonToolDefinition,
    PythonToolLoader,
    PythonToolLoadReport,
)
from .react import ReactAgent
from .reasoning_react import ReasoningReactAgent
from .reflexion import ReflexionAgent
from .remote import AgentServer, RemoteAgentTool
from .rewoo import REWOOAgent
from .self_consistency import SelfConsistencyAgent
from .semantic_memory import (
    MemoryEntry,
    SemanticMemoryStore,
    create_semantic_memory_tools,
)
from .semantic_tools import SemanticToolRegistry
from .summarization import make_observation_summarizer
from .swarm import SwarmAgent
from .tool_registries import CachingToolRegistry, RetryingToolRegistry
from .verified_react import VerifiedReactAgent

# Pattern name -> what `create_agent` calls with its keywords: the one table is the `pattern_agents`
# namespace (plan a555dcfe D-030), filled here in this order. A file pattern is `Agent` with the
# id bound (one object per id: a name registry refuses one object under two names); `swarm` and
# `meta_builder` are code, the two ids no file stands behind (plan f2de25c6 step 5.1).
for _name, _class in (
    ("react", partial(Agent, "react")),
    ("rewoo", partial(Agent, "rewoo")),
    ("debate", partial(Agent, "debate")),
    ("plan_execute", partial(Agent, "plan_execute")),
    ("prompt_chain", partial(Agent, "prompt_chain")),
    ("self_consistency", partial(Agent, "self_consistency")),
    ("orchestrator", partial(Agent, "orchestrator")),
    ("adapt", partial(Agent, "adapt")),
    ("evaluator_optimizer", partial(Agent, "evaluator_optimizer")),
    ("maker_checker", partial(Agent, "maker_checker")),
    ("reflexion", partial(Agent, "reflexion")),
    ("meta_builder", MetaBuilderAgent),
    ("swarm", SwarmAgent),
    ("parallel_react", partial(Agent, "parallel_react")),
    ("native_fc", partial(Agent, "native_fc")),
    ("verified_react", partial(Agent, "verified_react")),
    ("auto_memory", partial(Agent, "auto_memory")),
    ("reasoning_react", partial(Agent, "reasoning_react")),
):
    PATTERN_AGENTS.register(
        _name, _class, override=True
    )  # override: a reload re-registers


def create_agent(
    pattern: str = "react",
    tools: list | ToolRegistry | None = None,
    *,
    registry: ExecutableRegistry | None = None,
    **settings,
):
    """Create an agent in one line.

    Args:
        pattern: Agent pattern: "react" (default), "debate", "rewoo", ... (the ids of the
            ``pattern_agents`` namespace), or the id of a pattern file held by ``registry``.
        tools: A list of ``@tool`` functions, plain functions or
            ``ToolDefinition`` objects, or a ToolRegistry.
        registry: An ``ExecutableRegistry`` holding user pattern files. A built-in id never
            consults it (a registry without ``react`` still builds ``react``, and a user file
            named like a built-in does not replace it); any other id must name a pattern
            executable of it and builds an ``Agent`` over its file, which refuses an
            unapprovable flagged tool at creation like ``react`` does.
        **settings: The keywords of ``Agent`` (``hitl``, ``llm_interface``, ``model``,
            ``max_iterations``, ``instructions``, the options of the file, ...), or those of
            ``SwarmAgent`` or ``MetaBuilderAgent`` for the two ids that are code. There is no
            ``config=`` and no ``system_prompt=``: a keyword the pattern does not take is a
            ``TypeError`` naming it.

    Raises:
        ValueError: Unknown pattern (the message lists the valid ones; built-in names
            are matched after ``strip().lower()``, so ``"Debate "`` is the
            debate pattern).
        TypeError: ``tools`` given to a pattern that takes none, or a keyword it does not take.

    Returns:
        An ``Agent`` for every file pattern (``run`` returns a core ``RunResult``), a
        ``SwarmAgent`` for ``swarm`` and a ``MetaBuilderAgent`` for ``meta_builder``.

    Example::

        from fsm_llm.agents import create_agent, tool

        @tool
        def search(query: str) -> str:
            \"\"\"Search the web.\"\"\"
            return "results"

        agent = create_agent("react", [search], instructions="Cite sources.")
        result = agent("What is the capital of France?")
    """
    # DECISION plan-2026-09-30T062855-07ad3f8c/D-041 [supersedes
    # plan-2026-09-29T103145-06a5ec0a/D-012]: the first argument is a pattern
    # name and nothing else. Do NOT guess that a long or spaced first argument
    # is a system prompt (the removed shim): it raises below, and the caller
    # passes ``instructions=``. Keep the normalisation: "debate " and " React"
    # name a pattern. See decisions.md D-041.
    if isinstance(pattern, str) and pattern.strip().lower() in PATTERN_AGENTS:
        pattern = pattern.strip().lower()

    # DECISION plan-2026-11-24T043150-a555dcfe/D-030
    # One class table: `PATTERN_AGENTS`. A built-in id builds its class and the registry is NOT
    # consulted; any other id is a pattern FILE of `registry`. Do NOT keep a second dict of ids
    # beside the namespace, do NOT let a registry entry replace a built-in id (override is a
    # collision, never a feature), do NOT add a rule here for a user file: its refusals are those
    # of `Agent` (flagged tool with no gate, a gate with nobody to approve) at creation.
    build = PATTERN_AGENTS.get(pattern) if isinstance(pattern, str) else None
    envelope = None
    if build is None:
        envelope = _pattern_file(pattern, registry)
        if envelope is None:
            known = {*PATTERN_AGENTS.list()}
            if registry is not None:
                known.update(e.id for e in registry.list(kind="pattern"))
            raise ValueError(f"Unknown pattern {pattern!r}. Available: {sorted(known)}")
        build = partial(Agent, envelope)

    tool_registry = None
    if isinstance(tools, ToolRegistry):
        tool_registry = tools
    elif tools is not None:
        tool_registry = registry_from(tools)

    # DECISION plan-2026-09-29T103145-06a5ec0a/D-003: route tools by what the pattern takes. Do NOT
    # inject `tools` into every pattern: a tool-less pattern (debate, self_consistency, ...)
    # forwarded it to litellm (PAT-12).
    if tool_registry is not None and "tools" not in settings:
        if _takes_tools(build, pattern, envelope):
            settings["tools"] = tool_registry
        elif len(tool_registry):  # an empty list is no tools given (F-AP-14)
            raise TypeError(
                f"Pattern '{pattern}' ({_built_name(build)}) does not take tools; "
                f"remove the tools argument"
            )

    return build(**settings)


def _built_name(build: Any) -> str:
    """The name of what ``create_agent`` builds for a pattern: ``Agent`` for a file, else its class."""
    return (
        "Agent" if isinstance(build, partial) else getattr(build, "__name__", "agent")
    )


def _takes_tools(build: Any, pattern: object, envelope: PatternEnvelope | None) -> bool:
    """Whether ``create_agent`` hands *pattern* the tools it was given: an ``Agent`` whose file
    claims tools (``requires.tools`` other than ``none``) or reads them in a private step
    (``pattern_inputs.OPTIONAL_TOOLS``); ``reasoning_react`` always; never ``swarm`` or
    ``meta_builder``."""
    if not isinstance(build, partial):
        return False
    if pattern == "reasoning_react":
        return True
    from .pattern_files import load_envelope
    from .pattern_inputs import OPTIONAL_TOOLS

    found = envelope or load_envelope(str(pattern))
    return found.requires.tools != "none" or found.id in OPTIONAL_TOOLS


def _pattern_file(
    name: object, registry: ExecutableRegistry | None
) -> PatternEnvelope | None:
    """The envelope of the pattern file *name* held by *registry*, or ``None`` (no registry, no
    such id, or an executable of another kind or with no file behind it)."""
    if registry is None or not isinstance(name, str):
        return None
    try:
        found = registry.get(name)
    except ExecutableNotFoundError:
        return None
    envelope = getattr(found, "envelope", None)
    return envelope if isinstance(envelope, PatternEnvelope) else None


def _builtin_executables() -> list:
    """The ``agents`` source of ``executable_sources``: one executable per pattern.

    Lazy on purpose: ``agents.executables`` is imported on the first call. Importing this package
    loads ``fsm_llm.engine.executables`` (the namespaces live there) and must not load
    ``agents.executables``.
    """
    from .executables import builtin_executables

    return builtin_executables()


def _builtin_presets() -> list:
    """The ``agent_presets`` source: the shipped presets that no agent class stands behind
    (``code-review``, ``summarize``, ``data-extraction``). Lazy like the ``agents`` source.
    """
    from .executables import preset_executables

    return preset_executables()


def _pattern_adapter(envelope, **options):
    """The ``pattern`` kind of ``executable_kinds``, so a registry that loads a pattern file gets its
    executable. Lazy like the sources: importing this package never imports ``agents.executables``.
    """
    from .executables import pattern_adapter

    return pattern_adapter(envelope, **options)


# `override=True`: re-importing the package (a reload) replaces the factory, never collides.
EXECUTABLE_SOURCES.register("agents", _builtin_executables, override=True)
EXECUTABLE_SOURCES.register("agent_presets", _builtin_presets, override=True)
EXECUTABLE_KINDS.register("pattern", _pattern_adapter, override=True)

__all__ = [
    # Main classes
    "Agent",
    "BaseAgent",
    "ReactAgent",
    "REWOOAgent",
    "EvaluatorOptimizerAgent",
    "MakerCheckerAgent",
    "ReflexionAgent",
    "PlanExecuteAgent",
    "PromptChainAgent",
    "SelfConsistencyAgent",
    "DebateAgent",
    "OrchestratorAgent",
    "ADaPTAgent",
    "MetaBuilderAgent",
    "SwarmAgent",
    "ParallelReactAgent",
    "VerifiedReactAgent",
    "NativeFunctionCallingReactAgent",
    "make_observation_summarizer",
    "ToolRegistry",
    "SemanticToolRegistry",
    "CachingToolRegistry",
    "RetryingToolRegistry",
    "HumanInTheLoop",
    # Phase 2: MCP, Remote
    "MCPToolProvider",
    "AgentServer",
    "RemoteAgentTool",
    "ReasoningReactAgent",
    # Decorator + factory + Python tool loading
    "tool",
    "PythonToolDefinition",
    "PythonToolLoader",
    "PythonToolLoadReport",
    "create_agent",
    "create_memory_tools",
    "MemorySessionStore",
    "save_working_memory",
    "load_working_memory",
    "SemanticMemoryStore",
    "MemoryEntry",
    "create_semantic_memory_tools",
    "AutoMemoryReactAgent",
    "augment_task_with_memories",
    "remember_interaction",
    # OKF knowledge bundles
    "OKFMemoryBackend",
    "create_okf_tools",
    "export_agent_result",
    "export_semantic_memory",
    # Agent Skills folders
    "create_skill_tools",
    # Meta-builder
    "ArtifactBuilder",
    "FSMArtifactBuilder",
    "WorkflowArtifactBuilder",
    "AgentArtifactBuilder",
    "format_artifact_json",
    "format_summary",
    "save_artifact",
    # Models
    "ToolDefinition",
    "ToolAnnotations",
    "ToolCall",
    "ToolResult",
    "AgentStep",
    "AgentTrace",
    "AgentConfig",
    "AgentResult",
    "StopReason",
    "ArtifactType",
    "BuildProgress",
    "MetaBuilderConfig",
    "MetaBuilderResult",
    "MetaDraft",
    "ApprovalRequest",
    "ChainStep",
    "EvaluationResult",
    # Type aliases
    "ApprovalCallback",
    "ApprovalPolicy",
    "EscalationCallback",
    # Exceptions
    "AgentError",
    "MetaBuilderError",
    "BuilderError",
    "MetaValidationError",
    "OutputError",
    "ToolExecutionError",
    "ToolNotFoundError",
    "BudgetExhaustedError",
    "ApprovalDeniedError",
    "AgentTimeoutError",
    # Version
    "__version__",
]
