"""
FSM-LLM: a 2-pass architecture for Large Language Model Finite State Machines.

This package provides a framework for building stateful conversational AI
systems using a 2-pass architecture that generates responses after transition
evaluation, so every reply comes from the state the conversation is in.
"""

from __future__ import annotations

import warnings

from .__version__ import __version__

# --------------------------------------------------------------
# Context Utilities
# --------------------------------------------------------------
from .context import ContextCompactor

# --------------------------------------------------------------
# Enhanced Prompt Building Components
# --------------------------------------------------------------
from .context.layout import (
    DataExtractionPromptBuilder,
    DataExtractionPromptConfig,
    FieldExtractionPromptBuilder,
    FieldExtractionPromptConfig,
    ResponseGenerationPromptBuilder,
    ResponsePromptConfig,
    build_classification_json_schema,
    build_classification_system_prompt,
)

# --------------------------------------------------------------
# Core Definitions and Models
# --------------------------------------------------------------
from .core.definitions import (
    # Message-free step result
    AdvanceResult,
    # Exception classes
    BuildError,
    # Classification models
    ClassificationError,
    ClassificationExtractionConfig,
    ClassificationPromptConfig,
    ClassificationResponseError,
    ClassificationResult,
    ClassificationSchema,
    # Completion models (LLMInterface.complete)
    CompletionRequest,
    CompletionResponse,
    # Context and conversation management
    ContextScope,
    Conversation,
    ConversationBusyError,
    # 2-pass architecture models
    DataExtractionResponse,
    # Field extraction models
    FieldExtractionConfig,
    FieldExtractionRequest,
    FieldExtractionResponse,
    FSMContext,
    FSMDefinition,
    FSMDefinitionNotFoundError,
    FSMError,
    FSMInstance,
    HierarchicalResult,
    HierarchicalSchema,
    IntentDefinition,
    IntentScore,
    InvalidTransitionError,
    # Usage counter snapshots (LiteLLMInterface.usage)
    LLMCallCounts,
    LLMResponseError,
    LLMStateConfig,
    LLMUsage,
    MissingExecutorError,
    ModelNotConfiguredError,
    ModelToolCall,
    MultiClassificationResult,
    OKFError,
    ResponseGenerationRequest,
    ResponseGenerationResponse,
    RunBudgetExceededError,
    SkillError,
    # Core FSM models
    State,
    StateNotFoundError,
    Transition,
    TransitionCondition,
    TransitionEvaluation,
    TransitionEvaluationError,
    TransitionEvaluationResult,
    TransitionOption,
    typed_field_extraction,
)

# --------------------------------------------------------------
# Expression Evaluation
# --------------------------------------------------------------
from .core.expressions import evaluate_logic

# --------------------------------------------------------------
# Utility Functions
# --------------------------------------------------------------
from .core.loaders import load_fsm_definition, load_fsm_from_file

# --------------------------------------------------------------
# Transition Evaluation Components
# --------------------------------------------------------------
from .core.transition_evaluator import TransitionEvaluator, TransitionEvaluatorConfig

# --------------------------------------------------------------
# Validation Components
# --------------------------------------------------------------
from .core.verify import FSMValidationResult, FSMValidator, validate_fsm_from_file

# --------------------------------------------------------------
# Visualization Components
# --------------------------------------------------------------
from .core.visualize import (
    FSMGraph,
    FSMGraphEdge,
    FSMGraphNode,
    build_fsm_graph,
    to_dot,
    to_mermaid,
    visualize_fsm_ascii,
    visualize_fsm_from_file,
)

# --------------------------------------------------------------
# Main API Components
# --------------------------------------------------------------
from .engine.api.conversation import API
from .engine.api.stack import ContextMergeStrategy

# --------------------------------------------------------------
# Intent Classification
# --------------------------------------------------------------
from .engine.classification import (
    Classifier,
    HandlerFn,
    HierarchicalClassifier,
)
from .engine.fsm.manager import FSMManager
from .engine.intent_router import IntentRouter

# --------------------------------------------------------------
# Session Persistence
# --------------------------------------------------------------
from .engine.roles import RoleCatalog
from .engine.session import FileSessionStore, SessionState, SessionStore

# --------------------------------------------------------------
# Explicit .env loading (opt-in; importing fsm_llm reads no .env file)
# --------------------------------------------------------------
from .env import load_env

# --------------------------------------------------------------
# Handler System Components
# --------------------------------------------------------------
from .handlers import (
    BaseHandler,
    FSMHandler,
    HandlerBuilder,
    HandlerErrorMode,
    HandlerExecutionError,
    HandlerSystem,
    HandlerSystemError,
    HandlerTiming,
    clear_keys_on_entry,
    create_handler,
)

# --------------------------------------------------------------
# LLM Interface Components
# --------------------------------------------------------------
from .llm import LiteLLMEmbedder, LiteLLMInterface, LLMInterface, tool_exchange
from .llm.json_extraction import extract_json_from_text
from .logging import enable_debug_logging, setup_logging

# --------------------------------------------------------------
# Working Memory
# --------------------------------------------------------------
from .memory import (
    BUFFER_CORE,
    BUFFER_ENVIRONMENT,
    BUFFER_METADATA,
    BUFFER_REASONING,
    BUFFER_SCRATCH,
    DEFAULT_BUFFERS,
    DEFAULT_HIDDEN_BUFFERS,
    WorkingMemory,
)

# --------------------------------------------------------------
# Public API Definition
# --------------------------------------------------------------

__all__ = [
    # Version
    "__version__",
    # Core API
    "API",
    "ContextMergeStrategy",
    "FSMManager",
    # Explicit .env loading
    "load_env",
    # Core definitions
    "FSMDefinition",
    "FSMInstance",
    "FSMContext",
    "State",
    "Transition",
    "TransitionCondition",
    "ContextScope",
    "LLMStateConfig",
    "Conversation",
    # 2-pass architecture components
    "DataExtractionResponse",
    "ResponseGenerationRequest",
    "ResponseGenerationResponse",
    "TransitionOption",
    "TransitionEvaluation",
    "TransitionEvaluationResult",
    "AdvanceResult",
    # Field extraction
    "FieldExtractionConfig",
    "FieldExtractionRequest",
    "FieldExtractionResponse",
    "typed_field_extraction",
    # Classification (first-class)
    "ClassificationExtractionConfig",
    "Classifier",
    "HierarchicalClassifier",
    "IntentRouter",
    "HandlerFn",
    "IntentDefinition",
    "ClassificationSchema",
    "ClassificationResult",
    "IntentScore",
    "MultiClassificationResult",
    "HierarchicalSchema",
    "HierarchicalResult",
    "ClassificationPromptConfig",
    "build_classification_json_schema",
    "build_classification_system_prompt",
    # LLM interfaces
    "LLMInterface",
    "LiteLLMInterface",
    "LiteLLMEmbedder",
    "CompletionRequest",
    "CompletionResponse",
    "ModelToolCall",
    "tool_exchange",
    "LLMUsage",
    "LLMCallCounts",
    # Enhanced prompt builders
    "DataExtractionPromptBuilder",
    "ResponseGenerationPromptBuilder",
    "FieldExtractionPromptBuilder",
    "DataExtractionPromptConfig",
    "ResponsePromptConfig",
    "FieldExtractionPromptConfig",
    # Transition evaluation
    "TransitionEvaluator",
    "TransitionEvaluatorConfig",
    # Handler system
    "HandlerSystem",
    "FSMHandler",
    "BaseHandler",
    "HandlerBuilder",
    "HandlerTiming",
    "HandlerErrorMode",
    "create_handler",
    "clear_keys_on_entry",
    # Context utilities
    "ContextCompactor",
    # Working memory
    "BUFFER_CORE",
    "BUFFER_ENVIRONMENT",
    "BUFFER_METADATA",
    "BUFFER_REASONING",
    "BUFFER_SCRATCH",
    "DEFAULT_BUFFERS",
    "DEFAULT_HIDDEN_BUFFERS",
    "WorkingMemory",
    # Roles (the host objects behind the names of a definition's roles)
    "RoleCatalog",
    # Session persistence
    "FileSessionStore",
    "SessionState",
    "SessionStore",
    # Utilities
    "load_fsm_definition",
    "load_fsm_from_file",
    "extract_json_from_text",
    "evaluate_logic",
    # Validation
    "FSMValidator",
    "validate_fsm_from_file",
    "FSMValidationResult",
    # Visualization
    "visualize_fsm_ascii",
    "visualize_fsm_from_file",
    "FSMGraph",
    "FSMGraphNode",
    "FSMGraphEdge",
    "build_fsm_graph",
    "to_mermaid",
    "to_dot",
    # Exceptions
    "FSMError",
    "BuildError",
    "MissingExecutorError",
    "ModelNotConfiguredError",
    "FSMDefinitionNotFoundError",
    "ConversationBusyError",
    "RunBudgetExceededError",
    "StateNotFoundError",
    "InvalidTransitionError",
    "LLMResponseError",
    "TransitionEvaluationError",
    "ClassificationError",
    "ClassificationResponseError",
    "HandlerSystemError",
    "HandlerExecutionError",
    "OKFError",
    "SkillError",
    # Logging
    "setup_logging",
    # Debug helpers
    "enable_debug_logging",
    "disable_warnings",
]

# --------------------------------------------------------------
# Subpackages
# --------------------------------------------------------------

# DECISION plan-2026-09-29T044048-3a032517/D-003
# The subpackages fsm_llm.{agents,reasoning,workflows,monitor,eval} are
# NOT imported here and NOT listed in __all__. They import core as
# `from fsm_llm import API`, so an eager import from this module would hit a
# partially initialised fsm_llm, and monitor would drag in fastapi on
# core-only installs. Do NOT add eager imports or a module __getattr__
# loader; `from fsm_llm import agents` already works via the submodule
# import protocol.


# --------------------------------------------------------------
# Development and Debug Helpers
# --------------------------------------------------------------


def disable_warnings():
    """Disable framework warnings."""
    # DECISION plan-2026-09-29T044048-3a032517/D-007
    # C10: the module pattern is a prefix match, so a bare "fsm_llm" would
    # also silence lookalike siblings such as fsm_llm_contrib. Match the
    # package and its submodules only; the submodules include the five
    # subpackages (fsm_llm.agents, fsm_llm.workflows, ...), which are part of
    # the framework. Do NOT drop the "(\.|$)" boundary and do NOT add a
    # per-subpackage exclusion list.
    warnings.filterwarnings("ignore", category=UserWarning, module=r"fsm_llm(\.|$)")


# --------------------------------------------------------------
# Module Metadata
# --------------------------------------------------------------

__title__ = "fsm-llm"
__description__ = "Finite State Machines infused with Large Language Models"
__url__ = "https://github.com/NikolasMarkou/fsm_llm"
__author__ = "Nikolas Markou"
__email__ = "nikolasmarkou@gmail.com"
__license__ = "Apache-2.0"
__copyright__ = "Copyright 2025"
