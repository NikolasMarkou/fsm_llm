"""The per-turn engine: ``MessagePipeline``, the 2-pass message processing.

Modules:

- ``message_pipeline.py``: ``MessagePipeline``, the shell (constructor, ``get_state``, the role
  seams and the handler bridge ``execute_handlers``), composed of the mixins below.
- ``driver.py``: the turn and stream turn drivers, for a message and for ``advance``.
- ``pass1.py``: the one Pass-1 seam (extraction through the state's executor, then the
  transition).
- ``transitions.py``: rule evaluation, the classifier tie-break and cache, the state transition.
- ``arrival.py``: what happens when a state is entered.
- ``pass2.py``: the reply generation, the greeting and the stream variant.
- ``events.py``: the executor, extraction and transition events of the event log.
- ``records.py``: the turn snapshot and record and small module-level helpers.
- ``surface.py``: the mypy-only declarations the mixins share.

The Pass-1 extraction of a conversation state is NOT here: its executor owns it
(``fsm_llm.engine.kinds.conversation``) and reaches the pipeline only through the
``_PipelineServices`` protocol. This package imports ``fsm_llm.engine.kinds``, never the
reverse.

A private name is imported from its defining module and a patch aims at the module that
performs the lookup (``fsm_llm.engine.turn.transitions.Classifier``), never at this package.
"""

from .message_pipeline import MessagePipeline

__all__ = ["MessagePipeline"]
