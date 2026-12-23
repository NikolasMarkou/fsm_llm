"""Exception hierarchy of the meta-builder. The root ``MetaBuilderError`` is an ``AgentError``."""

from __future__ import annotations

from typing import Any

from fsm_llm.core.definitions import AgentError, BuildError


class MetaBuilderError(AgentError):
    """Base exception for all meta-builder-related errors."""

    pass


class BuilderError(MetaBuilderError, BuildError):
    """Error during artifact building (invalid state/step/tool operations).

    Also a core ``BuildError`` so one ``except BuildError`` covers every
    builder; ``.errors`` is ``[message]`` and ``.action`` names the refused operation.
    """

    def __init__(self, message: str, action: str | None = None, **kwargs: Any):
        super().__init__(message, **kwargs)
        self.action = action


class MetaValidationError(MetaBuilderError):
    """Error during artifact validation."""

    def __init__(
        self,
        message: str,
        errors: list[str] | None = None,
        **kwargs: Any,
    ):
        super().__init__(message, **kwargs)
        self.errors = errors or []


class OutputError(MetaBuilderError):
    """Error during artifact output/serialization."""

    def __init__(self, message: str, path: str | None = None, **kwargs: Any):
        super().__init__(message, **kwargs)
        self.path = path
