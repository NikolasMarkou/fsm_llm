"""
Evaluation settings: one validated model, JSON config files, layered merging.

Every setting has a default, so ``EvalConfig()`` is a complete configuration.
Each layer is a plain dict of only the keys it sets; ``merge_config`` folds
them, later layers winning, and validates once. Unknown keys are rejected.
A tool with settings of its own subclasses ``EvalConfig`` and names the
subclass as ``config_type``.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_origin

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from .constants import DEFAULT_OUTPUT_ROOT, DEFAULT_TRIALS, DEFAULT_WORKERS
from .exceptions import EvalConfigError

#: ``API`` arguments that ``llm_kwargs`` may not set: the evaluation owns them
#: (the first six), or they take Python objects a JSON config cannot express
#: (``handlers``, ``transition_config``, ``session_store``).
_RESERVED_LLM_KWARGS = frozenset(
    {
        "fsm_definition",
        "definition",
        "path",
        "llm_interface",
        "model",
        "temperature",
        "max_tokens",
        "handlers",
        "transition_config",
        "session_store",
    }
)


class EvalConfig(BaseModel):
    """Settings of an evaluation run (all optional).

    ``model`` ``None`` means ``$LLM_MODEL``, read when the run starts by
    ``llm.resolve_model`` (the one resolver: with neither set the run raises
    ``ModelNotConfiguredError``; there is no default).

    The LLM settings ``temperature`` and ``max_tokens`` (``None`` keeps the
    framework default) and ``llm_kwargs`` are passed as extra keyword
    arguments to ``fsm_llm.API`` (litellm options such as ``api_base`` or
    ``api_key``, or ``API`` options such as ``max_history_size``). A dict
    field such as ``llm_kwargs`` merges key by key across layers; it may not
    set the FSM, model, temperature or max tokens. None of the LLM settings
    apply when an ``llm_interface_factory`` is given.
    """

    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    workers: int = Field(default=DEFAULT_WORKERS, ge=1)
    output_root: str = DEFAULT_OUTPUT_ROOT
    output_dir: str | None = None
    fail_under: float | None = Field(default=None, ge=0, le=100)
    trials: int = Field(default=DEFAULT_TRIALS, ge=1)
    temperature: float | None = Field(default=None, ge=0)
    max_tokens: int | None = Field(default=None, ge=1)
    llm_kwargs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("llm_kwargs")
    @classmethod
    def _no_reserved_llm_kwargs(cls, value: dict[str, Any]) -> dict[str, Any]:
        reserved = sorted(_RESERVED_LLM_KWARGS & set(value))
        if reserved:
            raise ValueError(
                f"llm_kwargs may not set {reserved}; use the dedicated settings"
            )
        return value


def _validated(
    layer: Mapping[str, Any], source: str, config_type: type[EvalConfig]
) -> EvalConfig:
    """Validate one layer, turning pydantic's error into ``EvalConfigError``."""
    try:
        return config_type.model_validate(dict(layer))
    except ValidationError as exc:
        raise EvalConfigError(
            f"invalid evaluation config ({source}): {exc}",
            details={"source": source},
        ) from exc


def load_config(
    path: str | Path, *, config_type: type[EvalConfig] = EvalConfig
) -> dict[str, Any]:
    """Read a JSON config file and return the layer it sets.

    The file must hold one JSON object whose keys are ``config_type`` fields; it
    is validated on its own, so errors name the file. Returns only the keys the
    file sets (a layer for ``merge_config``). Raises ``EvalConfigError`` for a
    missing, unreadable or non-UTF-8 file, invalid JSON, a non-object, an
    unknown key, or a bad value.
    """
    config_path = Path(path)
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError) as exc:
        raise EvalConfigError(f"cannot read config file {config_path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise EvalConfigError(f"config file {config_path} is not JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalConfigError(f"config file {config_path} must hold a JSON object")
    _validated(data, str(config_path), config_type)
    return data


def merge_config(
    *layers: Mapping[str, Any] | None, config_type: type[EvalConfig] = EvalConfig
) -> EvalConfig:
    """Fold config layers over the defaults, later layers winning.

    Each layer is a mapping of ``config_type`` field names to values; ``None``
    layers are skipped. Scalar fields are replaced; the dict fields merge key
    by key, so a later layer can override one entry without restating the
    others. Returns a ``config_type``. Raises ``EvalConfigError`` on an unknown
    key or a bad value.
    """
    tables = {
        name
        for name, field in config_type.model_fields.items()
        if get_origin(field.annotation) is dict
    }
    merged: dict[str, Any] = {}
    for layer in layers:
        for key, value in (layer or {}).items():
            if key in tables and isinstance(value, Mapping):
                merged[key] = {**merged.get(key, {}), **value}
            else:
                merged[key] = value
    return _validated(merged, "merged layers", config_type)
