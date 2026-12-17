"""Routes: meta-agent builder sessions. Parsing, the worker threads and the HTTP mapping are
here; which sessions exist, which are busy and what counts against the caps is
``builder_sessions.BuilderSessions``, shared with the dashboard push (``websocket.py`` sweeps
stale sessions)."""

from __future__ import annotations

import asyncio
import functools
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException

from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger
from fsm_llm.meta.builder.agent import MetaBuilderAgent as _RealMetaBuilderAgent
from fsm_llm.meta.definitions import ArtifactType
from fsm_llm.meta.design import (
    DesignSession,
    ReplyKind,
    SavedDesign,
    find_design,
    find_saved,
    list_saved_sessions,
)

from ..constants import MAX_ABANDONED_BUILDERS, MAX_BUILDER_SESSIONS
from ..definitions import (
    BuilderCommandRequest,
    BuilderSendRequest,
    BuilderStartRequest,
)
from . import builder_sessions
from .application import app, get_manager
from .design_wire import RelativeSavePort, design_body, parse_command
from .support import (
    _GATED,
    _LLM_OPERATION_TIMEOUT,
    LIBRARY_TIMEOUT_DETAIL,
    LLM_TIMEOUT_DETAIL,
    _bounded,
    _raise_http,
    library_root,
    role_facts,
    timeout_detail,
)

# Builder builds run a multi-step LLM loop — needs more time
_BUILDER_OPERATION_TIMEOUT = 300.0
# The repair rounds of a build stop this long before the send route gives up: the loop's
# seconds check is predictive and leaves out the collect reply of the same send, so a
# bound equal to the route's would let a cold model end in a 504 while the worker finishes.
_REPAIR_MARGIN_SECONDS = 60.0
_MIN_REPAIR_SECONDS = 30.0

# --- Builder (Meta-Agent) ---

_NO_SESSION = "Builder session not found"
_ARTIFACT_TYPES = tuple(t.value for t in ArtifactType)


def _get_builder_internal_state(agent: Any) -> dict[str, Any]:
    """Safely extract internal state from a builder agent using public API."""
    try:
        result: dict[str, Any] = agent.get_internal_state()
        return result
    except Exception as e:
        logger.debug(f"Builder internal state unavailable: {e}")
        return {"phase": "unknown", "turn_count": 0}


async def _cleanup_stale_builder_sessions() -> None:
    """Remove builder sessions unused for longer than the TTL (never one with
    a send in flight)."""
    await builder_sessions._builder_store.sweep()


def _build_start_agent(req: BuilderStartRequest) -> Any:
    """The meta-agent a start runs: HTTP 501 without the extension, 400 with no model."""
    try:
        from fsm_llm.meta.builder import (
            MetaBuilderAgent as MetaAgent,
        )
        from fsm_llm.meta.builder import (
            MetaBuilderConfig as MetaAgentConfig,
        )
    except ImportError:
        raise HTTPException(
            status_code=501,
            detail="fsm_llm.agents meta-builder not available",
        ) from None

    try:
        model = resolve_model(req.model)  # unset: no default, the one message
    except ModelNotConfiguredError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None

    config_kwargs: dict[str, Any] = {
        "model": model,
        "temperature": req.temperature,
        "max_tokens": req.max_tokens,
        "max_repair_seconds": max(
            _MIN_REPAIR_SECONDS, _BUILDER_OPERATION_TIMEOUT - _REPAIR_MARGIN_SECONDS
        ),
    }

    config = MetaAgentConfig(**config_kwargs)
    # With a library, a workflow or agent build is offered the targets of the server's own registry
    # (the library's documents included); the registry is the attached one, never loaded here (this
    # runs on the loop) and never a request field.
    mgr = get_manager()
    kwargs: dict[str, Any] = {}
    if mgr.library is not None and mgr.executables is not None:
        kwargs["registry"] = mgr.executables
    # DECISION plan-2026-12-04T145454-32019baf/D-018
    # roles are offered to the builder only with the catalog the operator
    # attached at start-up (`--roles FILE`, names only); without one the builder is roles-off and
    # its prompts are byte-identical. Do NOT read roles, facts or a catalog from the request body,
    # a header or a reply: a request field that enables roles is the D-058 class hole.
    if (facts := role_facts()) is not None:
        kwargs["roles"] = facts
    return MetaAgent(config=config, **kwargs)


# DECISION plan-2026-11-30T235344-030aea07/D-023
# A builder session is a DesignSession when its agent is a real MetaBuilderAgent: the session
# wraps THAT agent (built by `_build_start_agent`, so the config, the registry and every existing
# patch of the builder class are untouched) and is the object stored in `BuilderSessions`. Any
# other object (a double, a MagicMock) is stored as it is and keeps the older behaviour, with no
# `design` in its replies. Do NOT build a second agent inside the session (it would not see the
# route's config or a test's patch), do NOT keep a side table of sessions beside
# `BuilderSessions` (two tables could disagree about which sessions exist or are busy), and
# do NOT let a route read the agent of a design session: it is read through the session.
def _design_of(agent: Any, mgr: Any) -> Any:
    """The session a start stores: a ``DesignSession`` around a real meta-agent, else the object."""
    if not isinstance(agent, _RealMetaBuilderAgent):
        return agent
    library = mgr.library
    registry = mgr.executables if library is not None else None
    facts = (
        role_facts()
    )  # the start-up catalog only, the same facts the agent was built with
    return DesignSession(
        agent=agent,
        roles=facts,
        registry=registry,
        library_dir=library,
        # the page's Save writes through the session (D-048): the server's own reserved ids, and
        # a result that names the file relative to the library
        save_port=(
            RelativeSavePort(
                library,
                registry=registry,
                reserved_ids=mgr.library_reserved_ids,
                roles=facts,
            )
            if library is not None
            else None
        ),
    )


async def _find_saved(req: BuilderStartRequest) -> Any:
    """The saved artifact (``library_name``) or the kept design session (``resume_name``) a start
    names, ``None`` for a plain start; 404 with no library or no such name, 400 for a name or file the
    library refuses and for both names at once. Nothing is held while it reads."""
    if req.resume_name is not None:
        if req.library_name is not None or req.kind is not None:
            raise HTTPException(
                status_code=400,
                detail="resume_name cannot be combined with library_name or kind",
            )
        return await _bounded(
            asyncio.to_thread(
                find_design, library_root("resume a design session"), req.resume_name
            ),
            "resume a design session",
            LIBRARY_TIMEOUT_DETAIL,
        )
    if req.library_name is None:
        if req.kind is not None:
            raise HTTPException(
                status_code=400, detail="kind is read with library_name only"
            )
        return None
    root = library_root("open a saved artifact")
    return await _bounded(
        asyncio.to_thread(find_saved, root, req.library_name, req.kind),
        "open a saved artifact",
        LIBRARY_TIMEOUT_DETAIL,
    )


@app.post("/api/builder/start", dependencies=_GATED)
async def api_builder_start(req: BuilderStartRequest) -> dict[str, Any]:
    """Start a new builder session using the meta-agent.

    ``library_name`` (with ``kind`` when the name is both an FSM and an executable) opens a SAVED
    artifact of the library as version 1 of a design session instead of starting a chat: the
    lookup is by name through the confined library readers (404, 400 as the library routes
    answer), makes no model call, and the reply carries the artifact and its ``design``.
    ``resume_name`` reopens a design session kept in the library (``/api/builder/sessions`` lists
    them): the versions, the undo position and the owned names come back and every document is
    checked again; a file the format refuses is a 400 with the plain reason, a missing one a 404,
    and it cannot be combined with ``library_name`` or ``kind``. ``artifact_type`` is the
    profile of a new chat (empty: ``fsm``); another value is a 400.
    """
    if req.artifact_type and req.artifact_type not in _ARTIFACT_TYPES:
        raise HTTPException(
            status_code=400,
            detail=f"artifact_type must be one of: {', '.join(_ARTIFACT_TYPES)}",
        )
    saved = await _find_saved(req)
    await _cleanup_stale_builder_sessions()
    store = builder_sessions._builder_store
    try:
        token = await store.reserve(
            max_sessions=MAX_BUILDER_SESSIONS, max_running=MAX_ABANDONED_BUILDERS
        )
    except builder_sessions.SessionCapReached:
        raise HTTPException(
            status_code=429,
            detail=f"too many builder sessions (max {MAX_BUILDER_SESSIONS})",
        ) from None
    except builder_sessions.RunningCapReached as e:
        raise HTTPException(
            status_code=429,
            detail=(
                f"{e.running} builds are still running "
                f"(max {MAX_ABANDONED_BUILDERS}); try again when one ends"
            ),
        ) from None

    try:
        agent = _design_of(_build_start_agent(req), get_manager())
        if saved is not None and not isinstance(agent, DesignSession):
            raise HTTPException(
                status_code=501, detail="Design sessions are not available here."
            )
    except BaseException as e:
        store.drop_start(token)  # no await in this arm: a cancel is raised
        if isinstance(e, Exception):
            _raise_http(e, "start builder")  # logged, and a JSON detail
        raise

    # a saved artifact opens as version 1 (no model call); otherwise the chat begins
    if isinstance(saved, SavedDesign):
        begin = functools.partial(agent.open_design, saved)
    elif saved is not None:
        begin = functools.partial(agent.open_saved, saved)
    elif req.artifact_type:
        # a keyword: the first positional of `start` is the first user message
        begin = functools.partial(agent.start, "", artifact_type=req.artifact_type)
    else:
        begin = functools.partial(agent.start, "")
    work = asyncio.ensure_future(asyncio.to_thread(begin))
    try:
        response = await asyncio.wait_for(
            asyncio.shield(work), timeout=_LLM_OPERATION_TIMEOUT
        )
    except TimeoutError:
        store.detach_start(token, work)
        raise HTTPException(status_code=504, detail=LLM_TIMEOUT_DETAIL) from None
    except Exception as e:
        store.drop_start(token)  # the worker is over
        logger.error(f"Builder start failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    except BaseException:  # cancelled: the thread runs on
        store.detach_start(token, work)
        raise

    if isinstance(saved, SavedDesign) and response.kind is ReplyKind.REFUSED:
        store.drop_start(token)  # a version could not be read: no session is made
        raise HTTPException(status_code=400, detail=response.text)

    session_id = await store.commit(token, agent)

    if isinstance(agent, DesignSession):
        return {
            "session_id": session_id,
            **design_body(agent, response, _get_builder_internal_state(agent)),
        }

    return {
        "session_id": session_id,
        "response": response,
        "is_complete": agent.is_complete(),
        "internal_state": _get_builder_internal_state(agent),
    }


def _is_design(agent: Any) -> bool:
    return isinstance(agent, DesignSession)


async def _claim_session(session_id: str, *, design_only: bool = False) -> Any:
    """Take the one slot of a session: its agent.

    404 for an unknown id, 409 when a send or a command already holds the slot (the agent of a busy
    session is not asked anything), and, with ``design_only``, 400 for a session that is not a
    design session. The caller releases with ``_release_slot`` when its worker ends
    (``_await_slot`` does that for a timeout or a cancel).
    """
    try:
        return await builder_sessions._builder_store.claim(
            session_id, _is_design if design_only else None
        )
    except builder_sessions.UnknownSession:
        raise HTTPException(status_code=404, detail=_NO_SESSION) from None
    except builder_sessions.SessionBusy:
        raise HTTPException(
            status_code=409, detail="Builder session is processing another message"
        ) from None
    except builder_sessions.SessionNotEligible:
        raise HTTPException(
            status_code=400, detail="This builder session has no design commands"
        ) from None


async def _release_slot(session_id: str, agent: Any) -> None:
    """Give the slot of a session back and stamp its last use (a deleted session stays deleted)."""
    await builder_sessions._builder_store.release(session_id, agent)


async def _await_slot(
    session_id: str, agent: Any, label: str, step: Callable[..., Any], *args: Any
) -> Any:
    """Run ``step(*args)`` in a worker thread for a session whose slot was claimed; its result.

    The bound is ``_BUILDER_OPERATION_TIMEOUT`` (504 past it). A timeout or a cancel leaves the
    worker running and the session busy until it really ends (the store then releases it), so a
    second request can never run on the non-re-entrant agent; a failure releases the slot and is a
    500 with the generic detail. On success the CALLER releases, after it has read the agent for
    its reply.
    """
    store = builder_sessions._builder_store
    work = asyncio.ensure_future(asyncio.to_thread(step, *args))
    try:
        return await asyncio.wait_for(
            asyncio.shield(work), timeout=_BUILDER_OPERATION_TIMEOUT
        )
    except TimeoutError:
        store.release_when_done(session_id, agent, work)
        raise HTTPException(
            status_code=504,
            detail=timeout_detail(_BUILDER_OPERATION_TIMEOUT, "Builder operation"),
        ) from None
    except Exception as e:
        await _release_slot(session_id, agent)
        logger.error(f"Builder {label} failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    except BaseException:
        # Cancelled: the worker thread keeps running, so the session is
        # released when it ends (as for a timeout), never left busy for good.
        store.release_when_done(session_id, agent, work)
        raise


async def _reply_and_release(
    session_id: str, agent: Any, reply: Any, label: str
) -> dict[str, Any]:
    """The body of a finished send or command; the slot is released after the agent was read."""
    try:
        if isinstance(agent, DesignSession):
            return design_body(agent, reply, _get_builder_internal_state(agent))
        return {"response": reply, **_agent_fields(agent)}
    except Exception as e:
        logger.error(f"Builder {label} failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    finally:
        await _release_slot(session_id, agent)


@app.post("/api/builder/send", dependencies=_GATED)
async def api_builder_send(req: BuilderSendRequest) -> dict[str, Any]:
    """Send a message to an existing builder session.

    Concurrent sends to the same session are rejected (409) — the underlying
    MetaBuilderAgent is not re-entrant and a second in-flight send would corrupt
    its state. The
    session of a design session is its own router: before the first build a message
    is a turn of the chat, after it one change (an edit through the op lane), and the
    reply carries the ``design`` object.
    """
    agent = await _claim_session(req.session_id)

    # The worker thread cannot be stopped on timeout; the session stays busy
    # until it really finishes, so a second send can never run concurrently
    # on the non-re-entrant agent.
    response = await _await_slot(req.session_id, agent, "send", agent.send, req.message)
    return await _reply_and_release(req.session_id, agent, response, "send")


@app.post("/api/builder/command", dependencies=_GATED)
async def api_builder_command(req: BuilderCommandRequest) -> dict[str, Any]:
    """Run one design command of a builder session: ``show``, ``diff``, ``check``, ``undo``,
    ``redo``, ``goto``, ``fix``, ``try``, ``adopt``,
    ``save`` or ``save_session`` (``design_wire.COMMANDS``; ``save`` writes the draft to the library
    through the session and may answer ``refused`` with a ``reason``, ``save_session`` keeps the session in the library, neither calls a model).

    Returns what a send returns (``reply``, ``reply_kind``, ``design`` and the result fields of the
    current version). A command that could not do what it was asked (nothing to undo, no such
    version, a read-only draft) is a 200 whose ``reply_kind`` is ``refused``. 400 for an unknown
    command, a bad argument or a session that is not a design session, 404 for an unknown
    session, 409 while a send or another command runs. Every command takes the same slot and
    bound as a send: only ``fix`` (and ``try`` of an FSM, which
    chats with the draft) calls a model.
    """
    call = parse_command(req.command, req.args)  # a bad request takes no slot
    agent = await _claim_session(req.session_id, design_only=True)
    reply = await _await_slot(req.session_id, agent, "command", call, agent)
    return await _reply_and_release(req.session_id, agent, reply, "command")


@app.get("/api/builder/progress/{session_id}", dependencies=_GATED)
async def api_builder_progress(session_id: str) -> dict[str, Any]:
    """The stage of the call a session runs, for a page that polls while it waits.

    ``progress`` is ``null`` when the session runs no call (and always for a session that is not
    a design session), else ``{stage, detail, seconds, stage_seconds}``: a word of the fixed
    vocabulary of ``meta.design.progress.STAGES``, a detail of the form ``round 1 of 2`` (or empty) and the seconds the call and the stage have run. Nothing in it
    is model text. 404 for an unknown session, as the other builder routes answer.
    """
    # DECISION plan-2026-11-30T235344-030aea07/D-032
    # This route reads the ``Progress`` holder of a design session and nothing else: it does not
    # claim the busy slot (a send or a command holds it for the whole call, and the stage is
    # wanted exactly then), does not call the agent (not re-entrant, mutated by the worker) and
    # does not wait for the session. The builder lock is held for one dict lookup, never across
    # an await. Do NOT take the slot or ``_claim_session`` here (it would answer 409 while the
    # call runs, the one moment it is asked), and do NOT read ``agent.get_internal_state()``
    # for a stage (it is the LAST finished build, and the agent is being mutated).
    found = await builder_sessions._builder_store.lookup(session_id)
    if found is None:
        raise HTTPException(status_code=404, detail=_NO_SESSION)
    agent, _ = found
    stage = agent.progress.current() if isinstance(agent, DesignSession) else None
    return {"session_id": session_id, "progress": stage}


@app.get("/api/builder/sessions", dependencies=_GATED)
async def api_builder_sessions() -> dict[str, Any]:
    """The design sessions kept in the library, newest first: ``{sessions: [{name, kind, versions,
    saved_at}]}`` (``saved_at`` is ``YYYY-MM-DDTHH:MM:SSZ``). A file the format refuses is not listed.
    404 ``library not configured`` without ``--library``. No model call; read in a worker thread
    under the library bound, one confined read of at most 100 small files."""
    # DECISION plan-2026-11-30T235344-030aea07/D-038
    # The design sessions of a library are listed and resumed by NAME only, through the confined
    # readers of ``core.design_library`` (``list_saved_sessions``, ``find_design``); the lookup of a
    # resume runs BEFORE the one session slot is taken, so a missing or refused file is a 404 or a
    # 400 and never an empty session, and a request names no path. A file the format refuses is
    # not listed. Do NOT list from the page's own path, do NOT read the folder on the loop thread,
    # and do NOT create a session for a resume the file refused.
    root = library_root("list design sessions")
    rows = await _bounded(
        asyncio.to_thread(list_saved_sessions, root),
        "list design sessions",
        LIBRARY_TIMEOUT_DETAIL,
    )
    return {"sessions": rows}


def _builder_result_fields(agent: Any) -> dict[str, Any]:
    """The built artifact of a completed builder agent (no exception text)."""
    try:
        build_result = agent.get_result()
        return {
            "artifact": build_result.artifact,
            "artifact_json": build_result.artifact_json,
            "artifact_type": build_result.artifact_type.value,
            "is_valid": build_result.is_valid,
            "runnable": build_result.is_valid,  # always is_valid, kept for the wire
            "validation_errors": build_result.validation_errors,
            "validation_warnings": build_result.validation_warnings,
            "repair_rounds_used": build_result.repair_rounds_used,
        }
    except Exception as e:
        logger.error(f"Builder result extraction failed: {e}")
        return {
            "artifact": {},
            "artifact_json": "{}",
            "artifact_type": "unknown",
            "is_valid": False,
            "runnable": False,
            "validation_errors": ["Result extraction failed"],
            "validation_warnings": [],
            "repair_rounds_used": 0,
            "error": "Result extraction failed",
        }


def _agent_fields(agent: Any) -> dict[str, Any]:
    """What a send and a result read say of a plain agent: whether it is complete, its internal
    state (for live monitoring) and, once complete, the result (the session stays, D-025)."""
    fields: dict[str, Any] = {
        "is_complete": agent.is_complete(),
        "internal_state": _get_builder_internal_state(agent),
    }
    if agent.is_complete():
        fields.update(_builder_result_fields(agent))
    return fields


@app.get("/api/builder/result/{session_id}", dependencies=_GATED)
async def api_builder_result(session_id: str) -> dict[str, Any]:
    """Get the current state of a builder session; a completed one also carries its
    result (artifact, errors, warnings, repair rounds) until it expires (D-025). A design
    session also carries its ``design`` object (the result fields are those of its current
    version).

    While a send is in flight the agent is being mutated by a worker thread,
    so only ``{"busy": true}`` is reported.
    """
    found = await builder_sessions._builder_store.lookup(session_id)
    if found is None:
        raise HTTPException(status_code=404, detail=_NO_SESSION)
    agent, busy = found
    if busy:
        return {"session_id": session_id, "busy": True}

    if isinstance(agent, DesignSession):
        return {
            "session_id": session_id,
            "busy": False,
            **design_body(agent, None, _get_builder_internal_state(agent)),
        }

    return {"session_id": session_id, "busy": False, **_agent_fields(agent)}


@app.delete("/api/builder/{session_id}", dependencies=_GATED)
async def api_builder_delete(session_id: str, force: bool = False) -> dict[str, Any]:
    """Delete a builder session (409 while a send is in flight, unless ``force``).

    A forced delete drops the session at once but cannot stop the worker thread:
    the model call runs on and the id stays busy until it ends (a release
    never puts the session back). Meanwhile it still counts against the session
    cap and against ``MAX_ABANDONED_BUILDERS`` (``start`` answers 429, D-054).
    """
    try:
        removed = await builder_sessions._builder_store.delete(session_id, force=force)
    except builder_sessions.SessionBusy:
        raise HTTPException(
            status_code=409, detail="Builder session is processing a message"
        ) from None
    return {"deleted": removed}
