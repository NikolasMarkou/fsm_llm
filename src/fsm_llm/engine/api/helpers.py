"""Module-level helpers the ``API`` mixins share: the error wrapping, the ended-cache read, the
``handle_conversation_errors`` decorator, the checks a definition passes where it enters an
``API``, the ``RunContext`` adoption and ``llm_settings_for``.

A helper that reads the API takes ``_ApiSurface`` (the mypy-only declarations of
``surface.py``) because a mixin passes ``self``, which is not typed as an ``API``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import wraps
from typing import TYPE_CHECKING, Any, TypeVar, cast

from fsm_llm.core.definitions import (
    ConversationBusyError,
    FSMDefinition,
    FSMError,
    MissingExecutorError,
    RunBudgetExceededError,
)
from fsm_llm.core.definitions.role import catalog_need
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.engine.fsm.manager import FSMManager
from fsm_llm.engine.kinds import StateExecutor, executor_for
from fsm_llm.engine.kinds.targets import TargetResolver, non_frame_kind
from fsm_llm.llm import LLMInterface, implements_complete
from fsm_llm.logging import logger

if TYPE_CHECKING:
    from fsm_llm.engine.roles import RoleCatalog

    from .surface import _ApiSurface

# Result type of one `_read_or_ended` read.
_ReadT = TypeVar("_ReadT")


def _unexpected_error(error: Exception, log_text: str, error_text: str) -> FSMError:
    """The ``FSMError`` that stands for an unexpected ``error`` at an ``API`` entry.

    Contract: logs ``"<log_text>: <error>"`` at ERROR and returns
    ``FSMError("<error_text>: <error>")``; the caller raises it ``from error``.
    The one place that defines this wrapping for ``_turn_errors``,
    ``handle_conversation_errors``, ``push_fsm``, ``pop_fsm`` and
    ``start_conversation`` (each keeps its own pass-through clause; ``ValueError``
    and ``FSMError`` pass through unchanged at every one of them).
    """
    logger.error(f"{log_text}: {error!s}")
    return FSMError(f"{error_text}: {error!s}")


def _read_or_ended(
    api: _ApiSurface,
    conversation_id: str,
    read: Callable[[FSMManager, str], _ReadT],
    cache_key: str,
    default: _ReadT,
) -> _ReadT:
    """Read from the live conversation, else from the ended-conversation cache.

    Contract (``get_data``, ``get_current_state``, ``get_conversation_history``):
    ``read(api.fsm_manager, frame_id)`` is the manager call for the top frame.
    Its result is returned. ``ConversationBusyError`` always re-raises. Any other
    ``ValueError``/``KeyError``/``FSMError`` is answered from the cache entry's
    ``cache_key`` (``default`` when absent) only when the conversation is gone
    and an entry exists; otherwise it re-raises. ``has_conversation_ended`` keeps
    its own ladder: it answers ``False``, not an error, for a gone conversation
    with no entry. A module function, not a method (see the anchor on ``_turn_errors``).
    """
    # DECISION plan-2026-09-22T080837-8b258a25/D-004
    # All four getters: busy re-raises first; any other error answers from
    # the ended cache ONLY if `_conversation_gone` (stack or instance torn
    # down). Do NOT fall back on a live conversation: a StateNotFoundError
    # there is a real failure, not "ended". Do NOT drop the catch-all:
    # teardown mid-read raises a not-found FSMError. See D-004, D-039.
    try:
        current_fsm_id = api._get_current_fsm_conversation_id(conversation_id)
        return read(api.fsm_manager, current_fsm_id)
    except ConversationBusyError:
        raise
    except (ValueError, KeyError, FSMError):
        cached = api._ended_cache_entry(conversation_id)
        if cached and api._conversation_gone(conversation_id):
            return cast(_ReadT, cached.get(cache_key, default))
        raise


def handle_conversation_errors(
    method_or_error_msg: Callable[..., Any] | str | None = None,
):
    """Decorator for handling common conversation-related errors in FSM_LLM methods.

    Can be used in two ways:
    1. @handle_conversation_errors - uses the method name in error messages
    2. @handle_conversation_errors("Custom error message") - uses the provided message
    """

    def decorator(method):
        @wraps(method)
        def wrapper(self, conversation_id, *args, **kwargs):
            error_message = (
                method_or_error_msg
                if isinstance(method_or_error_msg, str)
                else f"Failed in {method.__name__}"
            )

            try:
                return method(self, conversation_id, *args, **kwargs)
            except (ValueError, FSMError):
                raise
            except Exception as e:
                raise _unexpected_error(
                    e, f"Error in {method.__name__}", error_message
                ) from e

        return wrapper

    # Handle both @handle_conversation_errors and @handle_conversation_errors("msg")
    if callable(method_or_error_msg):
        return decorator(method_or_error_msg)
    return decorator


def _require_classifier_interface(
    fsm_def: FSMDefinition, llm_interface: LLMInterface
) -> None:
    """Refuse a definition whose classification the interface cannot send.

    Contract: raises ``ValueError`` when ``fsm_def`` has a
    ``classification_extractions`` entry that classifies through the
    conversation's interface (no ``model`` override, or one equal to the
    interface's ``model``) and ``llm_interface`` does not implement
    ``complete`` (``llm.implements_complete``). Returns ``None`` otherwise.
    Checked once per definition (construction, push) instead of failing
    every turn.
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-031: refuse here, once. Do
    # NOT downgrade this to a logged ERROR (library logging is off by
    # default, so it is silent) or rely on the per-turn catch (a missing
    # `complete` raises NotImplementedError, a RuntimeError the pipeline's
    # soft-fail tuple turns into a stay). See D-031.
    if implements_complete(llm_interface):
        return
    injected_model = getattr(llm_interface, "model", None)
    for state in fsm_def.states.values():
        for entry in state.classification_extractions or []:
            if entry.model is None or entry.model == injected_model:
                raise ValueError(
                    f"State '{state.id}' classifies '{entry.field_name}' "
                    f"through the conversation's interface, and "
                    f"{type(llm_interface).__name__} does not implement "
                    "complete (LLMInterface.complete)"
                )


def _require_state_executors(
    fsm_def: FSMDefinition, executors: Mapping[str, StateExecutor]
) -> None:
    """Refuse a definition holding a state whose kind needs an executor this API lacks.

    Contract: ``executors`` is the checked per-instance map (``check_executors``). For every
    state whose kind has ``KindSpec.requires_executor`` set, asks ``executor_for``, the one
    lookup rule, which raises ``MissingExecutorError`` naming the state id, the kind and the
    remedy when neither the map nor the module table holds an executor of the kind. Returns
    ``None`` otherwise; ``synthesize`` and ``wait`` are the built-in kinds that set the flag, so
    an ``API`` with no executor of such a kind refuses a definition holding a state of it (a bare
    ``API`` always refuses a synthesize state: the module table holds no executor of it).
    Checked once per definition (construction, push, the frames of fork and resume) beside
    ``_require_classifier_interface``, instead of failing at the first turn; a bare
    ``FSMManager`` has no such site and fails at its first Pass 1 through ``executor_for``.
    """
    for state in fsm_def.states.values():
        if kind_of(state).requires_executor:
            executor_for(state, executors)


def _require_target_resolver(
    fsm_def: FSMDefinition, targets: TargetResolver | None
) -> None:
    """Refuse a definition holding a state that resolves its target when this API has no resolver.

    Contract: ``targets`` is the checked resolver of the ``API`` (``API(targets=)``) or
    ``None``. For the first state whose kind has ``KindSpec.requires_targets`` set (``call``)
    and no resolver, raises ``MissingExecutorError`` naming the state id, the kind, the
    resolver and the remedy. Returns ``None`` otherwise. Called beside
    ``_require_state_executors`` at its four sites (construction, ``push_fsm``, the frames of
    ``fork`` and ``resume``); a bare ``FSMManager`` has no such site and the call executor
    refuses at its first Pass 1.
    """
    if targets is not None:
        return
    for state in fsm_def.states.values():
        spec = kind_of(state)
        if spec.requires_targets:
            raise MissingExecutorError(
                f"State '{state.id}' is of kind '{spec.name}', which resolves its target "
                "through a TargetResolver and this API has none: pass "
                "targets=<a TargetResolver, for example an ExecutableRegistry> to API",
                state_id=state.id,
                kind=spec.name,
            )


#: ``missing`` of the refusal, by the code of the catalog rule that found the defect.
_MISSING_BY_CODE = {
    "role-connection-unknown": "connection",
    "role-tool-unknown": "tool",
    "role-approval-unknown": "approval",
    "role-flagged-tool-no-approval": "approval_for_tool",
}


def _role_refusal(
    fsm_def: FSMDefinition, role: str, message: str, details: dict[str, Any]
) -> MissingExecutorError:
    """The ``MissingExecutorError`` of one role defect: the first state wearing *role* is named."""
    state = next((s for s in fsm_def.states.values() if s.role == role), None)
    return MissingExecutorError(
        message,
        state_id=None if state is None else state.id,
        kind=None if state is None else kind_of(state).name,
        details={"role": role, **details},
    )


def _require_role_catalog(fsm_def: FSMDefinition, roles: RoleCatalog | None) -> None:
    """Refuse a role the catalog cannot back: no catalog, an unknown name, a flagged tool unasked."""
    if roles is None:
        for name, role in fsm_def.roles.items():
            need = catalog_need(role.model, role.approval, role.tools)
            if need is not None:
                raise _role_refusal(
                    fsm_def,
                    name,
                    f"Role '{name}' names {need[0]} '{need[1]}' and this API has no "
                    "RoleCatalog: pass roles=<a RoleCatalog holding it> to API",
                    {"missing": "catalog", "needs": need[0], "name": need[1]},
                )
        return
    from fsm_llm.core.verify.roles import catalog_findings  # lazy: loads the checker

    for finding in catalog_findings(fsm_def, roles):
        if finding.severity == "error":
            raise _role_refusal(
                fsm_def,
                finding.role,
                f"{finding.message} (refused by API(roles=)): {finding.fix}",
                {
                    "missing": _MISSING_BY_CODE.get(finding.code, finding.code),
                    "name": finding.subject,
                },
            )


def _require_role_targets(
    fsm_def: FSMDefinition, targets: TargetResolver | None
) -> None:
    """Refuse a role on a ``call`` state one of whose declared targets resolves to anything.

    No call target serves a role, so a frame, a pattern and a workflow target under a role are
    all refused (``missing="role_target"``). A target that resolves to nothing is not judged (the
    call ends ``failed/unknown_target`` at run time).
    """
    if targets is None:
        return  # `_require_target_resolver` refuses the call state first
    for state in fsm_def.states.values():
        spec = kind_of(state)
        if state.role is None or not spec.requires_targets or spec.config_field is None:
            continue
        config = getattr(state, spec.config_field)
        # the raw hook reads JSON shapes (a list, not the tuple a loaded model holds)
        declared = spec.raw_declared_targets(
            {spec.config_field: config.model_dump(mode="json")}
        )
        for target in declared:
            if target is None:
                continue
            resolves_as = None
            if targets.resolve_target(target) is not None:
                resolves_as = "frame"
            else:
                resolves_as = non_frame_kind(targets, target)
            if resolves_as is not None:
                raise _role_refusal(
                    fsm_def,
                    state.role,
                    f"State '{state.id}' wears role '{state.role}' and calls target "
                    f"'{target}', which resolves as a {resolves_as}: no call target serves a "
                    "role (delegated mode was removed and role frames do not exist yet)",
                    {
                        "missing": "role_target",
                        "name": target,
                        "resolves_as": resolves_as,
                    },
                )


def _require_roles(
    fsm_def: FSMDefinition, roles: RoleCatalog | None, targets: TargetResolver | None
) -> None:
    """Refuse a definition whose roles this API cannot serve, where the definition enters it.

    Contract: ``roles`` is the checked catalog of the ``API`` (``API(roles=)``) or ``None``;
    ``targets`` the checked resolver or ``None``. A definition with no ``roles`` table returns
    at once (nothing is imported). Otherwise raises ``MissingExecutorError`` whose ``details``
    always hold ``role`` (the role name) and ``missing`` (what is lacking), plus ``name`` and,
    where it applies, ``needs`` or ``resolves_as``; ``state_id`` and ``kind`` name the first
    state wearing the role. In this order: (1) a role that names a connection, an approval or a
    tool and no catalog was given (``missing="catalog"``); (2) and (3) the error findings of
    ``core.verify.roles.catalog_findings`` over ``roles.facts()``, the SAME rules ``check_fsm``
    reports, first in table order (``connection``, ``tool``, ``approval``, ``approval_for_tool``);
    (4) a state of a kind that resolves a target, wearing a role, one of whose declared
    targets resolves as a frame, a ``pattern`` or a ``workflow`` (``missing="role_target"``): no
    call target serves a role. A persona-only role needs no catalog. A target that resolves
    to nothing is not judged (the call ends ``failed/unknown_target`` at run time). Called
    beside ``_require_target_resolver`` at its four sites (construction, ``push_fsm``, the frames
    of ``fork`` and ``resume``) and after it, so a call state with no resolver is refused as
    that first.
    """
    if not fsm_def.roles:
        return
    _require_role_catalog(fsm_def, roles)
    _require_role_targets(fsm_def, targets)


def llm_settings_for(api_kwargs: Mapping[str, Any], **settings: Any) -> dict[str, Any]:
    """The LLM settings a caller may pass to ``API`` beside ``api_kwargs``.

    Interface contract (callers: every subpackage that builds an ``API`` from
    its own config plus a caller's ``API`` keyword arguments: the agents'
    ``AgentRunContext._create_api``, the meta-builder, the reasoning engine):
        - ``api_kwargs``: the caller's extra ``API`` keyword arguments.
        - ``settings``: the subpackage's own LLM settings for the interface
          ``API`` builds (``model``, ``temperature``, ``max_tokens``, ...).
        - Returns a copy of ``settings`` when ``api_kwargs`` injects no
          ``llm_interface``; ``{}`` when it does: the injected interface owns
          its model and sampling settings, and ``API`` refuses them beside it.
        - Never raises.
    """
    # DECISION plan-2026-10-01T093600-944e2692/D-038: a subpackage's own
    # config defaults (the model/temperature/max_tokens of an agent's settings, which always
    # carry a value) configure only the interface core builds. Do NOT pass
    # them beside an injected interface (API refuses them, D-038), and do NOT
    # copy this rule into each subpackage. A setting the CALLER passes beside
    # its interface still reaches API and is refused there. See D-038.
    if api_kwargs.get("llm_interface") is not None:
        return {}
    return dict(settings)


_CONTEXT_NAMES = "resolve_llm step_hook event_log registry cancel budget max_steps max_seconds".split()


# DECISION plan-2026-11-26T022222-7efd5cb4/D-013
# `API` reads a context ONLY by these names (the `check_targets` precedent) and imports nothing of
# `engine.context`. A context beside a keyword naming the same thing is REFUSED, never merged. Do NOT
# import `RunContext` at run time, read `callables` (no host object, no grant) or fold its limits
# into the lifetime `TurnBudget` (they narrow each run-loop call).
def adopt_run_context(
    context: Any, *, llm_interface: Any, event_log: Any, targets: Any
) -> tuple[Any, ...]:
    """Check *context*; return the ``(llm_interface, event_log, targets)`` ``API`` uses: each
    keyword, else what the context offers. ``TypeError`` for a context lacking a needed name,
    ``ValueError`` when both supply one.
    """
    if context is None:
        return llm_interface, event_log, targets
    called = ("resolve_llm", "step_hook")  # names the API calls: present is not enough
    if missing := [
        n
        for n in _CONTEXT_NAMES
        if not hasattr(context, n)
        or (n in called and not callable(getattr(context, n)))
    ]:
        raise TypeError(
            f"context must provide {', '.join(missing)} (callable: resolve_llm, step_hook), "
            f"got {type(context).__name__}"
        )
    # A clash that needs no model is refused BEFORE `resolve_llm()` runs: it may call a user
    # factory, and a factory that raises must not mask the clash message.
    clashes = [
        n
        for n, offered, given in (
            ("event_log", context.event_log, event_log),
            ("targets", context.registry, targets),
        )
        if None not in (offered, given)
    ]
    if clashes:
        raise ValueError(
            f"API(context=...) already supplies {clashes}: drop the keyword"
        )
    offered_llm = context.resolve_llm()
    if None not in (offered_llm, llm_interface):
        raise ValueError(
            "API(context=...) already supplies ['llm_interface']: drop the keyword"
        )
    return (
        llm_interface if llm_interface is not None else offered_llm,
        event_log if event_log is not None else context.event_log,
        targets if targets is not None else context.registry,
    )


def adopt_context_tools(context: Any, tools: Any) -> Any:
    """The tool source ``API`` uses: the keyword, or the context's ``tools``; a clash is a ``ValueError``.

    Contract: read by NAME with a default (``getattr(context, "tools", None)``), so a context
    without the attribute offers none; ``None`` context returns *tools*.
    One source: a context that offers tools beside a keyword refuses, as for the event log.
    """
    offered = None if context is None else getattr(context, "tools", None)
    if offered is not None and tools is not None:
        raise ValueError(
            "API(context=...) already supplies ['tools']: drop the keyword"
        )
    return tools if tools is not None else offered


def refuse_stopped_context(context: Any) -> None:
    """A set token or a spent ledger of *context* raises before a model call; nothing is charged."""
    if context is None:
        return
    context.cancel.raise_if_cancelled()
    if (budget := context.budget) and (spent := budget.spent()):
        limit = getattr(budget, f"max_{spent}")
        error = RunBudgetExceededError(spent, limit, budget.steps_taken)
        error.args = (f"The context's {spent} budget of {limit} is spent: not started",)
        raise error


def _narrowed(name: str, given: Any, ceiling: Any) -> Any:
    if None not in (given, ceiling) and given > ceiling:
        raise ValueError(f"{name}={given!r} is above the context's {ceiling!r}")
    return ceiling if given is None else given


def context_run(context: Any, max_steps: int, max_seconds: float | None) -> Any:
    """``(max_steps, max_seconds, hook)`` of ONE run-loop call: each limit the smaller of the
    caller's and the context's (a larger caller value is a ``ValueError``), the hook a fresh
    ``context.step_hook()``; ``None`` passes the limits through with no hook."""
    if context is None:
        return max_steps, max_seconds, None
    seconds = _narrowed("max_seconds", max_seconds, context.max_seconds)
    return (
        _narrowed("max_steps", max_steps, context.max_steps),
        seconds,
        context.step_hook(),
    )
