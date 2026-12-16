"""The executable side of a dataset case: find the executable, run it once.

Ids come from the executable registry (its ``executable_sources`` entry points), so this
module imports no extension package and a built-in pattern, preset or strategy needs no code
here. The run goes through the ``Executable`` protocol under a ``RunContext``.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fsm_llm.constants import DEFAULT_RUN_MAX_SECONDS
from fsm_llm.engine.api.conversation import API
from fsm_llm.engine.context import API_SETTINGS, RunContext
from fsm_llm.engine.executables import Executable, ExecutableRegistry
from fsm_llm.llm import LiteLLMInterface, LLMInterface, resolve_model

from .config import EvalConfig
from .constants import JSON_SUFFIX

if TYPE_CHECKING:
    from .cases import ConversationCase


def is_document_path(name: str) -> bool:
    """True when a case's ``executable`` names an envelope file and not a registry id."""
    return name.lower().endswith(JSON_SUFFIX)


def resolve_executable(name: str) -> tuple[Executable, ExecutableRegistry]:
    """The executable ``name`` and the registry it runs under.

    Interface contract (callers: ``cases.load_cases``, :func:`run_executable`):
        - A new registry per call, holding the built-ins of the ``executable_sources``
          namespace; a ``name`` ending in ``.json`` is read as one envelope document and added
          to it (so a preset file finds its base), any other ``name`` is an exact id.
        - Raises ``ExecutableError`` for an unknown id, an invalid document or a document whose
          id a built-in has, ``OSError`` for a file that cannot be read and ``ValueError`` for
          one that is not UTF-8 JSON.
    """
    registry = ExecutableRegistry()
    registry.load_sources()
    if is_document_path(name):
        document = json.loads(Path(name).read_text(encoding="utf-8"))
        return registry.add_document(document), registry
    return registry.get(name), registry


def _interface(
    config: EvalConfig, factory: Callable[[], LLMInterface] | None
) -> tuple[LLMInterface, dict[str, Any]]:
    """The trial's interface and the ``API`` settings of its run, from the eval config.

    ``config.llm_kwargs`` is split: what a ``RunContext`` may carry goes to ``api_settings``,
    any other ``API`` parameter is refused (it would not reach the run) and the rest goes to
    ``LiteLLMInterface``. With a factory none of it is read, as for a conversation case.
    """
    if factory is not None:
        return factory(), {}
    kwargs = dict(config.llm_kwargs)
    settings = {key: kwargs.pop(key) for key in API_SETTINGS if key in kwargs}
    own = set(inspect.signature(LiteLLMInterface.__init__).parameters)
    refused = sorted(
        set(kwargs) & (set(inspect.signature(API.__init__).parameters) - own)
    )
    if refused:
        raise ValueError(
            f"llm_kwargs {refused} are API settings that a run of an executable does not "
            f"take; it takes {list(API_SETTINGS)} and LLM settings"
        )
    for key in ("temperature", "max_tokens"):
        if getattr(config, key) is not None:
            kwargs[key] = getattr(config, key)
    return LiteLLMInterface(model=resolve_model(config.model), **kwargs), settings


def run_executable(
    case: ConversationCase,
    config: EvalConfig,
    factory: Callable[[], LLMInterface] | None,
    stop: Callable[[], bool] | None,
) -> dict[str, Any]:
    """Run the executable of ``case`` once and return the ``TrialResult`` fields it gives.

    Interface contract (caller: ``cases.run_case_trial``, once per trial). Never raises for
    a failing run. A fresh registry, executable and interface (``factory()``, else one built
    from ``config``); the run is ``Executable.run(case.inputs, context=RunContext(...))`` with
    ``case.max_seconds`` (default ``DEFAULT_RUN_MAX_SECONDS``) as its time budget and no
    tools, callables, approver or event log. A run that returned gives ``status``,
    ``reason``, ``context`` (its outputs) and ``responses`` (its answer), whatever the
    status; an exception, or a true ``stop()`` before the run, gives ``error`` alone.
    """
    assert case.executable is not None
    try:
        if stop is not None and stop():
            return {"error": "stopped before the run"}
        executable, registry = resolve_executable(case.executable)
        llm, settings = _interface(config, factory)
        context = RunContext(
            llm_interface=llm,
            registry=registry,
            max_seconds=case.max_seconds or DEFAULT_RUN_MAX_SECONDS,
            api_settings=settings or None,
        )
        run = executable.run(case.inputs, context=context)
    except Exception as exc:  # one trial's failure is data, never a crashed run
        return {"error": f"{type(exc).__name__}: {exc}"}
    return {
        "status": run.status.value,
        "reason": run.reason.value if run.reason else None,
        "context": dict(run.outputs),
        "responses": [run.answer] if run.answer else [],
    }
