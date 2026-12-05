"""``MetaBuilderAgent``, the shell of the meta-builder agent (plan d454fd62 step 90; the old ``agents/meta_builder.py``, same dotted path).

The class is a shell (construction and the session attributes) composed of six mixins:
``HintsMixin`` (``hints.py``), ``HandlersMixin`` (``handlers.py``), ``AssemblyMixin`` (``assembly.py``),
``RunMixin`` (``runs.py``), ``SessionMixin`` (``session.py``) and ``ResultsMixin`` (``results.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from fsm_llm import API
from fsm_llm.agents.base import reject_misplaced_kwargs
from fsm_llm.agents.definitions import (
    AgentConfig,
    ArtifactType,
    MetaBuilderConfig,
    MetaBuilderResult,
    default_agent_config,
)
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.core.verify.roles import RoleFacts, read_facts
from fsm_llm.engine.executables import ExecutableRegistry

from .assembly import AssemblyMixin
from .handlers import HandlersMixin
from .hints import HintsMixin
from .results import ResultsMixin
from .runs import RunMixin
from .session import SessionMixin


class MetaBuilderAgent(
    HintsMixin, HandlersMixin, AssemblyMixin, RunMixin, SessionMixin, ResultsMixin
):
    """Meta-builder: classify the artifact type, collect, then build.

    A build is one structured completion (the ``build`` state of the meta
    FSM) whose JSON spec is assembled on a fresh builder and validated in
    Python. In turn-by-turn mode, ``send()`` collects requirements until a
    build trigger ("build it"); ``start()`` never builds. A build with
    validation errors keeps the session open for another try. ``is_valid``
    on a workflow or agent result means the compiled executable document passes
    ``check_executable`` (it loads; it is not proven to give a good answer).

    ``api_kwargs`` go to the core ``API`` (``llm_interface=`` injects the
    interface every model call goes through; other names are LLM call
    kwargs). ``model``, ``temperature`` and ``max_tokens`` belong on
    ``MetaBuilderConfig`` and raise ``TypeError`` here.

    Usage (single-shot)::

        agent = MetaBuilderAgent()
        result = agent.run("Build a customer support chatbot with 3 states")
        print(result.artifact_json)

    Usage (turn-by-turn)::

        agent = MetaBuilderAgent()
        response = agent.start()
        while not agent.is_complete():
            response = agent.send(input("> "))
        result = agent.get_result()
    """

    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        registry: ExecutableRegistry | None = None,
        allow_executables: Iterable[str] = (),
        roles: RoleFacts | None = None,
        **api_kwargs: Any,
    ) -> None:
        reject_misplaced_kwargs(type(self).__name__, api_kwargs)
        if api_kwargs.get("context") is not None:  # no step seam to honour it
            raise TypeError(
                "MetaBuilderAgent does not accept context= (not a RunContext run)"
            )
        # A plain AgentConfig (create_agent, the builder) becomes a
        # MetaBuilderConfig here; see MetaBuilderConfig.from_agent_config.
        self.meta_config = (
            default_agent_config(api_kwargs.get("llm_interface"), MetaBuilderConfig)
            if config is None
            else MetaBuilderConfig.from_agent_config(config)
        )
        self._api_kwargs = api_kwargs
        self.stage_hook: Callable[[int, int], None] | None = None
        # The executables a workflow step may run and the patterns an agent may extend come from
        # this registry (the built-ins when none is given, loaded on the first workflow or agent
        # build); ``allow_executables`` keeps only the named ids as workflow step targets.
        self._registry = registry
        self._only = tuple(dict.fromkeys(allow_executables))
        # Roles (plan 32019baf step 29, D-018, D-019): ``None`` (the default) keeps every prompt,
        # schema and output as it was and ignores a reply's ``roles``; names-only ``RoleFacts``
        # from the OPERATOR turns the role authoring of an FSM build on. Never a reply or request
        # field. Read once here, so malformed facts fail now and the agent holds plain data.
        self._roles = None if roles is None else read_facts(roles)
        # a name that is no target fails now, not in the middle of a build
        if self._only:
            try:
                self._targets_for(ArtifactType.WORKFLOW)
            except ValueError as e:
                raise MetaBuilderError(str(e)) from e

        # The turn-by-turn session (``start``) and the result of ``run``.
        self._api: API | None = None
        self._conversation_id: str | None = None
        self._result: MetaBuilderResult | None = None
        # Sends so far, the ``max_turns`` budget (driver bookkeeping).
        self._turn_count = 0
