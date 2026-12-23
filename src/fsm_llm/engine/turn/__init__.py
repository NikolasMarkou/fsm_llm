"""The per-turn engine: ``MessagePipeline``, the 2-pass message processing.

The Pass-1 extraction of a conversation state is NOT here: its executor owns it
(``fsm_llm.engine.kinds.conversation``) and reaches the pipeline only through the
``_PipelineServices`` protocol. This package imports ``fsm_llm.engine.kinds``, never the
reverse.

A private name is imported from its defining module and a patch aims at the module that
performs the lookup (``fsm_llm.engine.turn.transitions.Classifier``), never at this package.
"""

from .message_pipeline import MessagePipeline

__all__ = ["MessagePipeline"]
