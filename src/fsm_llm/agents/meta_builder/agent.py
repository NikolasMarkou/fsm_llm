"""``MetaBuilderAgent``: construction and session state of the meta-builder agent.

The behaviour comes from six mixins: ``HintsMixin`` (``hints.py``), ``HandlersMixin``
(``handlers.py``), ``AssemblyMixin`` (``assembly.py``), ``RunMixin`` (``runs.py``),
``SessionMixin`` (``session.py``) and ``ResultsMixin`` (``results.py``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from fsm_llm import API
from fsm_llm.agents.definitions import (
    ArtifactType,
    MetaBuilderConfig,
    MetaBuilderResult,
    config_for_interface,
)
from fsm_llm.agents.exceptions import MetaBuilderError
from fsm_llm.agents.outcome import reject_misplaced_kwargs
from fsm_llm.core.verify.roles import RoleFacts, read_facts
from fsm_llm.engine.executables import ExecutableRegistry

from .assembly import AssemblyMixin
from .handlers import HandlersMixin
from .hints import HintsMixin
from .results import ResultsMixin
from .runs import RunMixin
from .session import SessionMixin

# DECISION plan-2026-12-09T152531-f2de25c6/D-035
# A keyword of an ``Agent`` that the meta-builder does not read is refused BY NAME, at the
# constructor (and so through ``create_agent("meta_builder", ...)``): it would otherwise land in
# ``api_kwargs`` and reach the provider as an unknown request setting, a silent no-op or a provider
# error far from the cause. ``_CONFIG_OWNED`` belong on ``MetaBuilderConfig``; ``_UNREAD`` are the
# settings of an ``Agent`` the meta-builder never uses (the removed spellings of
# ``MetaBuilderConfig``). Do NOT let either through to ``api_kwargs`` and do NOT turn the lists
# into a whitelist: ``seed``, ``caching``, ``handlers``, ``llm_interface`` are real passthrough.
_CONFIG_OWNED = ("model", "temperature", "max_tokens", "timeout_seconds")
_UNREAD = (
    "max_iterations",
    "instructions",
    "enable_prompt_cache",
    "max_history_size",
    "transition_config",
    "output_schema",
    "reflect_every_n",
    "auto_summarize_after",
    "verification_fn",
    "force_final_tool",
)


def _refuse_keywords(name: str, api_kwargs: dict[str, Any]) -> None:
    """Raise ``TypeError`` naming a keyword the meta-builder cannot take (see the anchor above).

    Contract: *api_kwargs* is what the constructor received beyond its named keywords; returns
    ``None`` when no name is refused. The misplaced HITL and tool keywords are refused by the
    shared ``reject_misplaced_kwargs`` after this check.
    """
    owned = [k for k in _CONFIG_OWNED if k in api_kwargs]
    if owned:
        raise TypeError(
            f"{name} does not accept {owned} as keyword arguments; set them on "
            f"MetaBuilderConfig instead, e.g. {name}(config=MetaBuilderConfig({owned[0]}=...))"
        )
    unread = [k for k in _UNREAD if k in api_kwargs]
    if unread:
        raise TypeError(
            f"{name} does not accept {unread}: the meta-builder does not read "
            f"{'it' if len(unread) == 1 else 'them'} and it would reach the provider unchecked"
        )


class MetaBuilderAgent(
    HintsMixin, HandlersMixin, AssemblyMixin, RunMixin, SessionMixin, ResultsMixin
):
    """Meta-builder: collect the requirements of the caller's artifact type, then build.

    A build is one structured completion (the ``build`` state of the meta
    FSM) whose JSON spec is assembled on a fresh builder and validated in
    Python. In turn-by-turn mode, ``send()`` collects requirements until a
    build trigger ("build it"); ``start()`` never builds. A build with
    validation errors keeps the session open for another try. ``is_valid``
    on a workflow or agent result means the compiled executable document passes
    ``check_executable`` (it loads; it is not proven to give a good answer).

    ``api_kwargs`` go to the core ``API`` (``llm_interface=`` injects the
    interface every model call goes through; other names are LLM call
    kwargs). ``model``, ``temperature``, ``max_tokens`` and ``timeout_seconds`` belong on
    ``MetaBuilderConfig``, and the settings of an ``Agent`` it never reads (``instructions``,
    ``max_iterations``, ...) are not accepted: each raises ``TypeError`` naming it.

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
        config: MetaBuilderConfig | None = None,
        *,
        registry: ExecutableRegistry | None = None,
        allow_executables: Iterable[str] = (),
        roles: RoleFacts | None = None,
        **api_kwargs: Any,
    ) -> None:
        _refuse_keywords(type(self).__name__, api_kwargs)
        reject_misplaced_kwargs(type(self).__name__, api_kwargs)
        if api_kwargs.get("context") is not None:  # no step seam to honour it
            raise TypeError(
                "MetaBuilderAgent does not accept context= (not a RunContext run)"
            )
        if config is not None and not isinstance(config, MetaBuilderConfig):
            raise TypeError(
                f"MetaBuilderAgent(config=) takes a MetaBuilderConfig, got "
                f"{type(config).__name__}: the settings of an Agent are not its settings"
            )
        self.meta_config = (
            config_for_interface(MetaBuilderConfig, api_kwargs.get("llm_interface"))
            if config is None
            else config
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
