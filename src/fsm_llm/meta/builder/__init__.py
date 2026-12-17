"""MetaBuilderAgent: builds an FSM, workflow or agent artifact from a description.

The agent drives the meta-builder FSM (``build_meta_builder_fsm``) on a core ``API``:
``start`` (silent, routes the first message), ``collect`` (the reply that gathers
requirements, Pass 2), ``build`` (one structured completion that returns the whole
artifact spec as JSON), ``build_failed`` and ``done``. Every model call is core's: this package
makes no LLM call of its own.

The conversation is the one source of session state: the FSM state says whether the build is
done, and the context holds the artifact type (the caller's, ``fsm`` by default), the requirements
and every build output (the assembled artifact, its validation errors, progress and summary).
Python keeps what an FSM cannot express: the keyword hint computed from each message
(``build_requested``) and written before the turn, the handlers that write the build request and
assemble each build reply into a ``Draft``, the send counter behind ``max_turns``
and the canned texts (welcome, build complete, build failed, collect fallback and the build
prompt that closes every collect reply when the model dropped it).

Modules:

- ``agent``: ``MetaBuilderAgent`` (construction and the session attributes), composed of the five
  mixins below
- ``hints``: ``HintsMixin``, the build-trigger hint, a pure function of one message
- ``handlers``: ``HandlersMixin``, the core ``API`` over the meta FSM and its two handlers
- ``assembly``: ``assemble_reply``, one build reply assembled into a ``Draft``
- ``judge``: ``judge_reply`` and ``repair_text``, the verdict on a build reply and what a repair
  round says about it
- ``runs``: ``RunMixin``, ``run`` and the build step
- ``session``: ``SessionMixin``, the turn-by-turn session and the build prompt
- ``results``: ``ResultsMixin``, completion, the result, the monitor's state, ``run_interactive``
- ``specs``: the typed specs of a build reply
- ``conditions``: ``compile_when``, a model-written ``{key, op, value}`` gate compiled to a
  loader-valid condition
- ``roles``: the one place model-proposed role text becomes a role of the document
- ``names``: the aliases the modules share (``_S``, ``_K``, ``_TYPE_VALUES``)
- ``surface``: ``_MetaBuilderSurface``, the declarations the mixins share (mypy only)

A private name is imported from its defining module
(``fsm_llm.meta.builder.hints._normalize_message``). A patch aims at the module that
performs the lookup (``fsm_llm.meta.builder.handlers.API``), never at this package. A
loguru record is named after its module, not after ``fsm_llm.meta.builder``.
"""

from __future__ import annotations

from fsm_llm.meta.definitions import MetaBuilderConfig

from .agent import MetaBuilderAgent

__all__ = ["MetaBuilderAgent", "MetaBuilderConfig"]
