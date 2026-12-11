"""State executors: what the kind of a state does in Pass 1 of a turn.

The turn pipeline (``engine/turn/``) is kind-agnostic: at its Pass-1 seam it asks
``executor_for(state, executors)`` for the state's executor and calls it.

Kinds and their executors:

- ``conversation``: field, bulk and classification extraction (``conversation/``).
- ``llm``: one ``LLMInterface.complete`` call over a consumer-owned transcript (``llm.py``).
- ``call``: no model call; Pass 1 writes a request or a refusal record that ``settle``
  (``engine/api/calls.py``) applies after the turn (``call.py``); ``parallel`` likewise
  (``parallel.py``).
- ``wait``: no model call; Pass 1 (or the arrival) writes the ``running`` record that ``settle``
  ends when a matching notice is queued (``wait.py``, ``engine/api/notices.py``).
- ``synthesize``: no executor here. Its spec sets ``requires_executor``, so an engine with no
  executor of that kind refuses a definition holding such a state with
  ``MissingExecutorError``. A host passes ``fsm_llm.synthesis.SynthesizeExecutor`` through
  ``API(executors=...)``; it is not in the module table because an engine layer may not import
  the synthesis subpackage.

Modules: ``base.py`` (``StateExecutor``), ``services.py`` (``_PipelineServices``, what an
executor may ask of the pipeline), ``registry.py`` (the module table and the lookup),
``records.py`` (records and digests the turn pipeline also reads), ``call_records.py``,
``call_inputs.py``, ``requests.py`` (the plain values ``settle`` and an executor that sets
``serves_requests`` exchange), ``targets.py`` and ``primitives.py`` (the seams through which a
``call`` state reaches a registry or a tool source it may not import).

Interface contract:

- ``extract(pipeline, instance, user_message, conversation_id, state)``: the Pass-1
  extraction, a ``DataExtractionResponse``. ``pipeline`` is the calling ``MessagePipeline``
  seen through ``_PipelineServices``: the executor reads the members listed there and nothing
  else. ``state`` is the instance's current state. Must set
  ``instance.last_extraction_response`` to what it returns and take no snapshot of its own
  (Pass 1 runs outside the atomicity blocks of the turn; the anchors in
  ``engine/turn/driver.py`` hold the rule). May raise ``LLMResponseError``.
- ``cleans_extracted``: whether the extracted data goes through ``clean_context_keys`` before
  it is committed.
- ``after_transition(pipeline, instance, user_message, conversation_id, extraction_response,
  previous_state, new_state)``: called once after a transition INTO a state of the kind (not
  for an agent-managed FSM); may update ``extraction_response`` and the context; returns
  ``None``.
- Async twins: the async turn calls ``aextract`` and ``aafter_transition``, the sync turn the
  sync names. An executor with only the sync methods works in both modes (the default twin runs
  the sync one on a worker thread), with two limits, neither of which warns: after a cancel
  that thread runs on with the live instance and may still write into the conversation, so an
  executor that must be cancel-safe overrides ``aextract``; and a subclass of
  ``ConversationExecutor`` or ``LLMExecutor`` that overrides only the sync ``extract`` or
  ``after_transition`` is bypassed by the async turn (the inherited native twin is found
  first), so override the ``a`` twin too.
- ``executor_for(state, executors=None)``: the lookup; see its docstring.
- ``register_executor(kind_name, executor)``: add or replace the executor of a kind in the
  MODULE table, which every pipeline in the process reads (a test kind registers its own beside
  its ``KindSpec`` and removes it again).
- ``check_executors(executors)``: validate the ``executors=`` argument (``ExecutorsArg``) of
  ``MessagePipeline``, ``FSMManager`` and ``API`` and return a read-only copy. That map belongs
  to one pipeline, is never written after construction (safe to read from any thread) and
  overrides the module table for that pipeline only; the spec registry
  (``state_kinds.KINDS``) stays static and process-wide.

This package sits BELOW ``engine/turn/``: it never imports the turn, the manager, the API or
the session store (``.importlinter``, ``engine-kinds-imports-no-turn-or-manager-or-api``). A
helper that the turn and an executor both need lives here. A private name is imported from its
defining module and a patch aims at the module that performs the lookup, never at this package.
Nothing here is exported from ``fsm_llm``.
"""

from .base import StateExecutor
from .call import CallExecutor
from .conversation import ConversationExecutor
from .llm import LLMExecutor
from .registry import ExecutorsArg, check_executors, executor_for, register_executor

__all__ = [
    "CallExecutor",
    "LLMExecutor",
    "ConversationExecutor",
    "ExecutorsArg",
    "StateExecutor",
    "check_executors",
    "executor_for",
    "register_executor",
]
