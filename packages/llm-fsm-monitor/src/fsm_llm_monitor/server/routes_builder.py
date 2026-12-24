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

from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger
from fsm_llm.meta.definitions import ArtifactType, MetaBuilderConfig
from fsm_llm_design import (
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

# A builder build runs a multi-step LLM loop and needs more time
_BUILDER_OPERATION_TIMEOUT = 300.0
# The repair rounds of a build stop this long before the send route gives up: the loop's
# seconds check is predictive and leaves out the collect reply of the same send, so a
# bound equal to the route's would let a cold model end in a 504 while the worker finishes.
_REPAIR_MARGIN_SECONDS = 60.0
_MIN_REPAIR_SECONDS = 30.0

# --- Builder (Meta-Agent) ---

_NO_SESSION = "Builder session not found"
_ARTIFACT_TYPES = tuple(t.value for t in ArtifactType)


def _get_builder_internal_state(session: DesignSession) -> dict[str, Any]:
    """The state report of the session's agent, or a fixed one when it cannot be read."""
    try:
        return session.get_internal_state()
    except Exception as e:
        logger.debug(f"Builder internal state unavailable: {e}")
        return {"phase": "unknown", "turn_count": 0}


async def _cleanup_stale_builder_sessions() -> None:
    """Remove builder sessions unused for longer than the TTL (never one with
    a send in flight)."""
    await builder_sessions._builder_store.sweep()


def _new_session(req: BuilderStartRequest) -> DesignSession:
    """The design session a start opens, for the model of the request (else ``LLM_MODEL``)."""
    mgr = get_manager()
    library = mgr.library
    # The attached registry (the library's documents included), never loaded here (this runs on the loop) and never a request field.
    registry = mgr.executables if library is not None else None
    # Roles reach the builder only from the catalog the operator attached at start-up (`--roles FILE`, names only), never from a request body, a header or a reply.
    roles = role_facts()
    return DesignSession(
        config=MetaBuilderConfig(
            model=resolve_model(req.model),
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            max_repair_seconds=max(
                _MIN_REPAIR_SECONDS, _BUILDER_OPERATION_TIMEOUT - _REPAIR_MARGIN_SECONDS
            ),
        ),
        roles=roles,
        registry=registry,
        library_dir=library,
        # the page's Save writes through the session: the server's own reserved ids, and
        # a result that names the file relative to the library
        save_port=(
            RelativeSavePort(
                library,
                registry=registry,
                reserved_ids=mgr.library_reserved_ids,
                roles=roles,
            )
            if library is not None
            else None
        ),
    )


async def _find_saved(req: BuilderStartRequest) -> Any:
    """The saved artifact (``library_name``) or the kept design session (``resume_name``) a start
    names, ``None`` for a plain start; 400 for both names at once. Nothing is held while it reads."""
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
        session = _new_session(req)
    except BaseException as e:
        store.drop_start(token)  # no await in this arm: a cancel is raised
        if isinstance(e, Exception):
            _raise_http(e, "start builder")  # logged, and a JSON detail
        raise

    # a saved artifact opens as version 1 (no model call); otherwise the chat begins
    if isinstance(saved, SavedDesign):
        begin = functools.partial(session.open_design, saved)
    elif saved is not None:
        begin = functools.partial(session.open_saved, saved)
    else:
        # a keyword: the first positional of `start` is the first user message
        begin = functools.partial(
            session.start, artifact_type=req.artifact_type or None
        )
    work = asyncio.ensure_future(asyncio.to_thread(begin))
    try:
        reply = await asyncio.wait_for(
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

    if isinstance(saved, SavedDesign) and reply.kind is ReplyKind.REFUSED:
        store.drop_start(token)  # a version could not be read: no session is made
        raise HTTPException(status_code=400, detail=reply.text)

    session_id = await store.commit(token, session)
    return {
        "session_id": session_id,
        **design_body(session, reply, _get_builder_internal_state(session)),
    }


async def _claim_session(session_id: str) -> DesignSession:
    """Take the one slot of a session (a busy session is not asked anything). The caller
    releases with ``_release_slot`` when its worker ends (``_await_slot`` does that for a
    timeout or a cancel).
    """
    try:
        session: DesignSession = await builder_sessions._builder_store.claim(session_id)
    except builder_sessions.UnknownSession:
        raise HTTPException(status_code=404, detail=_NO_SESSION) from None
    except builder_sessions.SessionBusy:
        raise HTTPException(
            status_code=409, detail="Builder session is processing another message"
        ) from None
    return session


async def _release_slot(session_id: str, session: DesignSession) -> None:
    """Give the slot of a session back and stamp its last use (a deleted session stays deleted)."""
    await builder_sessions._builder_store.release(session_id, session)


async def _await_slot(
    session_id: str,
    session: DesignSession,
    label: str,
    step: Callable[..., Any],
    *args: Any,
) -> Any:
    """Run ``step(*args)`` in a worker thread for a session whose slot was claimed; its result.

    A timeout (``_BUILDER_OPERATION_TIMEOUT``, a 504) or a cancel leaves the worker running
    and the session busy until it really ends (the store then releases it), so a second
    request can never run on the non-re-entrant agent; a failure releases the slot. On
    success the CALLER releases, after it has read the agent for its reply.
    """
    store = builder_sessions._builder_store
    work = asyncio.ensure_future(asyncio.to_thread(step, *args))
    try:
        return await asyncio.wait_for(
            asyncio.shield(work), timeout=_BUILDER_OPERATION_TIMEOUT
        )
    except TimeoutError:
        store.release_when_done(session_id, session, work)
        raise HTTPException(
            status_code=504,
            detail=timeout_detail(_BUILDER_OPERATION_TIMEOUT, "Builder operation"),
        ) from None
    except Exception as e:
        await _release_slot(session_id, session)
        logger.error(f"Builder {label} failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    except BaseException:
        # Cancelled: the worker thread keeps running, so the session is
        # released when it ends (as for a timeout), never left busy for good.
        store.release_when_done(session_id, session, work)
        raise


async def _reply_and_release(
    session_id: str, session: DesignSession, reply: Any, label: str
) -> dict[str, Any]:
    """The body of a finished send or command; the slot is released after the agent was read."""
    try:
        return design_body(session, reply, _get_builder_internal_state(session))
    except Exception as e:
        logger.error(f"Builder {label} failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    finally:
        await _release_slot(session_id, session)


@app.post("/api/builder/send", dependencies=_GATED)
async def api_builder_send(req: BuilderSendRequest) -> dict[str, Any]:
    """Send a message to an existing builder session.

    Concurrent sends to the same session are rejected (409) — the underlying
    MetaBuilderAgent is not re-entrant and a second in-flight send would corrupt
    its state. The
    session is its own router: before the first build a message is a turn of the chat,
    after it one change (an edit through the op lane), and the reply carries the
    ``design`` object.
    """
    session = await _claim_session(req.session_id)

    # The worker thread cannot be stopped on timeout; the session stays busy
    # until it really finishes, so a second send can never run concurrently
    # on the non-re-entrant agent.
    reply = await _await_slot(
        req.session_id, session, "send", session.send, req.message
    )
    return await _reply_and_release(req.session_id, session, reply, "send")


@app.post("/api/builder/command", dependencies=_GATED)
async def api_builder_command(req: BuilderCommandRequest) -> dict[str, Any]:
    """Run one design command of a builder session: ``show``, ``diff``, ``check``, ``undo``,
    ``redo``, ``goto``, ``fix``, ``try``, ``adopt``,
    ``save`` or ``save_session`` (``design_wire.COMMANDS``; ``save`` writes the draft to the library
    through the session and may answer ``refused`` with a ``reason``, ``save_session`` keeps the session in the library, neither calls a model).

    Returns what a send returns (``reply``, ``reply_kind``, ``design`` and the result fields of the
    current version). A command that could not do what it was asked (nothing to undo, no such
    version, a read-only draft) is a 200 whose ``reply_kind`` is ``refused``. 400 for an unknown
    command or a bad argument, 404 for an unknown session, 409 while a send or another command runs. Every command takes the same slot and
    bound as a send: only ``fix`` (and ``try`` of an FSM, which
    chats with the draft) calls a model.
    """
    call = parse_command(req.command, req.args)  # a bad request takes no slot
    session = await _claim_session(req.session_id)
    reply = await _await_slot(req.session_id, session, "command", call, session)
    return await _reply_and_release(req.session_id, session, reply, "command")


@app.get("/api/builder/progress/{session_id}", dependencies=_GATED)
async def api_builder_progress(session_id: str) -> dict[str, Any]:
    """The stage of the call a session runs, for a page that polls while it waits.

    ``progress`` is ``null`` when the session runs no call, else ``{stage, detail, seconds, stage_seconds}``: a word of the fixed
    vocabulary of ``meta.design.progress.STAGES``, a detail of the form ``round 1 of 2`` (or empty) and the seconds the call and the stage have run. Nothing in it
    is model text. 404 for an unknown session, as the other builder routes answer.
    """
    # Reads only the ``Progress`` holder of the session: never claim the busy slot, call the agent or hold the builder lock across an await (the stage is wanted while a call runs).
    found = await builder_sessions._builder_store.lookup(session_id)
    if found is None:
        raise HTTPException(status_code=404, detail=_NO_SESSION)
    return {"session_id": session_id, "progress": found[0].progress.current()}


@app.get("/api/builder/sessions", dependencies=_GATED)
async def api_builder_sessions() -> dict[str, Any]:
    """The design sessions kept in the library, newest first: ``{sessions: [{name, kind, versions,
    saved_at}]}`` (``saved_at`` is ``YYYY-MM-DDTHH:MM:SSZ``). A file the format refuses is not listed.
    404 ``library not configured`` without ``--library``. No model call; read in a worker thread
    under the library bound, one confined read of at most 100 small files."""
    # Design sessions are listed and resumed by name only through the confined readers of ``core.design_library``, off the loop; a resume finds its file before a session slot is taken.
    root = library_root("list design sessions")
    rows = await _bounded(
        asyncio.to_thread(list_saved_sessions, root),
        "list design sessions",
        LIBRARY_TIMEOUT_DETAIL,
    )
    return {"sessions": rows}


@app.get("/api/builder/result/{session_id}", dependencies=_GATED)
async def api_builder_result(session_id: str) -> dict[str, Any]:
    """Get the current state of a builder session; a completed one also carries its
    result (artifact, errors, warnings, repair rounds) until it expires, the fields of its
    current version beside the ``design`` object.

    While a send is in flight the agent is being mutated by a worker thread,
    so only ``{"busy": true}`` is reported.
    """
    found = await builder_sessions._builder_store.lookup(session_id)
    if found is None:
        raise HTTPException(status_code=404, detail=_NO_SESSION)
    session, busy = found
    if busy:
        return {"session_id": session_id, "busy": True}
    return {
        "session_id": session_id,
        "busy": False,
        **design_body(session, None, _get_builder_internal_state(session)),
    }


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
