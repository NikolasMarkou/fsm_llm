"""Routes: meta-agent builder sessions, and the session store they share with the
dashboard push (``websocket.py`` sweeps stale sessions)."""

from __future__ import annotations

import asyncio
import functools
import time
import uuid
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException

from fsm_llm.agents.meta_builder.agent import MetaBuilderAgent as _RealMetaBuilderAgent
from fsm_llm.agents.meta_design import (
    DesignSession,
    ReplyKind,
    SavedDesign,
    find_design,
    find_saved,
    list_saved_sessions,
)
from fsm_llm.core.definitions import ModelNotConfiguredError
from fsm_llm.engine.executables.namespaces import adapter_problems
from fsm_llm.llm import resolve_model
from fsm_llm.logging import logger

from ..constants import MAX_ABANDONED_BUILDERS, MAX_BUILDER_SESSIONS
from ..definitions import (
    BuilderCommandRequest,
    BuilderSendRequest,
    BuilderStartRequest,
)
from ..exceptions import LibraryNotConfiguredError
from .application import app, get_manager
from .design_wire import RelativeSavePort, design_body, parse_command
from .support import (
    _GATED,
    _LLM_OPERATION_TIMEOUT,
    LIBRARY_TIMEOUT_DETAIL,
    LLM_TIMEOUT_DETAIL,
    _bounded,
    _raise_http,
    role_facts,
    timeout_detail,
)

# Builder builds run a multi-step LLM loop — needs more time
_BUILDER_OPERATION_TIMEOUT = 300.0
# The repair rounds of a build stop this long before the send route gives up: the loop's
# seconds check is predictive and leaves out the classification calls of the same send, so a
# bound equal to the route's would let a cold model end in a 504 while the worker finishes.
_REPAIR_MARGIN_SECONDS = 60.0
_MIN_REPAIR_SECONDS = 30.0

# --- Builder (Meta-Agent) ---

# Session store: session_id -> (agent, last_used_timestamp)
_builder_sessions: dict[str, tuple[Any, float]] = {}
_BUILDER_SESSION_TTL = 3600.0  # 1 hour since last use
# Session IDs with an in-flight `send` — guards against concurrent sends to the
# same MetaBuilderAgent corrupting its internal state (the agent is not
# re-entrant). Mutated only under _get_builder_lock().
_builder_busy: set[str] = set()
# Strong references to fire-and-forget tasks (the loop keeps only weak ones).
_background_tasks: set[asyncio.Future[Any]] = set()
# DECISION plan-2026-11-27T102400-1f0925d2/D-004
# Extends the D-054 anchor in api_builder_start to a start in flight. Reserved
# starts (one token each). A start reserves its token in the SAME lock block as the
# cap check, before agent.start, so a burst cannot pass the cap. A token counts
# against the session cap AND MAX_ABANDONED_BUILDERS from the reservation to the end
# of its thread: a start that times out (504) or is cancelled keeps its thread, so
# counting only the ones already given up lets a burst of starts leave every one of
# them running. Do NOT release at the 504 (the thread still runs, D-054), do NOT
# count only the detached ones, do NOT check and reserve in two lock blocks, and do
# NOT await in the arm that detaches (a cancel is raised).
_builder_starting: set[str] = set()


class _LoopLock(asyncio.Lock):
    """An asyncio.Lock that remembers its loop (None: made with no loop running)."""

    def __init__(self, loop: asyncio.AbstractEventLoop | None) -> None:
        super().__init__()
        self.owner = loop


# Lock protecting _builder_sessions. Initialized lazily (not at module import
# time) to avoid creating an asyncio.Lock before an event loop exists (Python
# deprecated that pattern in 3.10; the floor is 3.11). One per running loop: a
# contended Lock binds to one loop and raises on another.
_builder_sessions_lock: _LoopLock | None = None


def _get_builder_lock() -> asyncio.Lock:
    """Return the lock for _builder_sessions, made anew for another running loop."""
    global _builder_sessions_lock
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None
    if _builder_sessions_lock is None or _builder_sessions_lock.owner is not loop:
        _builder_sessions_lock = _LoopLock(loop)
    return _builder_sessions_lock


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
    now = time.time()
    async with _get_builder_lock():
        stale = [
            sid
            for sid, (_, ts) in _builder_sessions.items()
            if now - ts > _BUILDER_SESSION_TTL and sid not in _builder_busy
        ]
        for sid in stale:
            _builder_sessions.pop(sid, None)
            logger.debug(f"Cleaned up stale builder session: {sid}")


# DECISION plan-2026-11-28T175224-276ef57a/D-025
# A completed build is a session like any other: it stays in _builder_sessions with its
# result until its TTL (or a delete), counts against the session cap, and is never in
# _builder_busy, _builder_starting or the abandoned bound (it holds no worker). At the
# cap a start drops the OLDEST idle completed sessions to make room, never a running one
# (a session with a send in flight, a start in flight, an unfinished build). Do NOT pop
# the session at completion (GET /api/builder/result answered 404 right after "build
# it"), do NOT count a completed session as a running slot, do NOT evict a session that
# is busy or not complete. A send to a completed agent is a refine since D-064 (it was a 409).
def _evict_completed(count: int) -> None:
    """Drop up to *count* idle completed sessions, oldest first. The caller holds the
    session lock; an idle agent is not being mutated, so ``is_complete`` is safe."""
    done = sorted(
        (ts, sid)
        for sid, (agent, ts) in _builder_sessions.items()
        if sid not in _builder_busy and agent.is_complete() is True
    )
    for _, sid in done[:count]:
        del _builder_sessions[sid]
        logger.debug(f"Evicted completed builder session at the cap: {sid}")


def _build_start_agent(req: BuilderStartRequest) -> Any:
    """The meta-agent a start runs: HTTP 501 without the extension, 400 with no model."""
    try:
        from fsm_llm.agents.meta_builder import (
            MetaBuilderAgent as MetaAgent,
        )
        from fsm_llm.agents.meta_builder import (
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
# patch of the builder class are untouched) and is the object stored in `_builder_sessions`. Any
# other object (a double, a MagicMock) is stored as it is and keeps the older behaviour, with no
# `design` in its replies. Do NOT build a second agent inside the session (it would not see the
# route's config or a test's patch), do NOT keep a side table of sessions beside
# `_builder_sessions` (two tables could disagree about which sessions exist or are busy), and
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
        adapter=adapter_problems,
        library_dir=library,
        # the page's Save writes through the session (D-048): the server's own reserved ids, and
        # a result that names the file relative to the library
        save_port=(
            RelativeSavePort(
                library,
                registry=registry,
                adapter=adapter_problems,
                reserved_ids=mgr.library_reserved_ids,
                roles=facts,
            )
            if library is not None
            else None
        ),
    )


def _detach_start(token: str, work: asyncio.Future[Any]) -> None:
    """The request gave up on a start whose thread runs on: its slot is held until the
    thread ends. No await: callable from an except arm."""

    def _ended(fut: asyncio.Future[Any]) -> None:
        if not fut.cancelled():
            fut.exception()  # retrieved: a late failure is not logged by the loop
        _builder_starting.discard(token)

    work.add_done_callback(_ended)  # a future already done runs it on the next tick


def _library_root(action: str) -> Any:
    """The attached library, else the 404 ``library not configured``."""
    root = get_manager().library
    if root is None:
        _raise_http(LibraryNotConfiguredError("library not configured"), action)
    return root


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
                find_design, _library_root("resume a design session"), req.resume_name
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
    root = _library_root("open a saved artifact")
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
    and it cannot be combined with ``library_name`` or ``kind``.
    """
    saved = await _find_saved(req)
    await _cleanup_stale_builder_sessions()
    token = uuid.uuid4().hex
    async with _get_builder_lock():
        # DECISION plan-2026-11-19T025425-51fde95b/D-054
        # A force-deleted build whose worker still runs stays COUNTED until the
        # thread ends (an id in _builder_busy with no live session), against the
        # session cap and MAX_ABANDONED_BUILDERS. Do NOT stop counting it on the
        # delete (hidden model loops starve the shared thread pool), and do NOT add
        # an executor or a thread cancel for it (a model call cannot be stopped).
        orphans = len(_builder_busy - _builder_sessions.keys())
        running = orphans + len(_builder_starting)
        held = len(_builder_sessions) + running
        if held >= MAX_BUILDER_SESSIONS:
            _evict_completed(held - MAX_BUILDER_SESSIONS + 1)  # D-025
            if len(_builder_sessions) + running >= MAX_BUILDER_SESSIONS:
                raise HTTPException(
                    status_code=429,
                    detail=f"too many builder sessions (max {MAX_BUILDER_SESSIONS})",
                )
        if running >= MAX_ABANDONED_BUILDERS:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"{running} builds are still running "
                    f"(max {MAX_ABANDONED_BUILDERS}); try again when one ends"
                ),
            )
        _builder_starting.add(token)  # reserved before the model call

    try:
        agent = _design_of(_build_start_agent(req), get_manager())
        if saved is not None and not isinstance(agent, DesignSession):
            raise HTTPException(
                status_code=501, detail="Design sessions are not available here."
            )
    except BaseException as e:
        _builder_starting.discard(token)  # no await in this arm: a cancel is raised
        if isinstance(e, Exception):
            _raise_http(e, "start builder")  # logged, and a JSON detail
        raise

    # a saved artifact opens as version 1 (no model call); otherwise the chat begins
    if isinstance(saved, SavedDesign):
        begin = functools.partial(agent.open_design, saved)
    elif saved is not None:
        begin = functools.partial(agent.open_saved, saved)
    else:
        begin = functools.partial(agent.start, req.artifact_type or "")
    work = asyncio.ensure_future(asyncio.to_thread(begin))
    try:
        response = await asyncio.wait_for(
            asyncio.shield(work), timeout=_LLM_OPERATION_TIMEOUT
        )
    except TimeoutError:
        _detach_start(token, work)
        raise HTTPException(status_code=504, detail=LLM_TIMEOUT_DETAIL) from None
    except Exception as e:
        _builder_starting.discard(token)  # the worker is over
        logger.error(f"Builder start failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    except BaseException:  # cancelled: the thread runs on
        _detach_start(token, work)
        raise

    if isinstance(saved, SavedDesign) and response.kind is ReplyKind.REFUSED:
        _builder_starting.discard(
            token
        )  # a version could not be read: no session is made
        raise HTTPException(status_code=400, detail=response.text)

    session_id = f"builder-{uuid.uuid4().hex[:8]}"
    try:
        async with _get_builder_lock():
            _builder_sessions[session_id] = (agent, time.time())
    finally:
        _builder_starting.discard(token)

    if isinstance(agent, DesignSession):
        return {
            "session_id": session_id,
            **design_body(agent, response, _get_builder_internal_state(agent)),
        }

    result: dict[str, Any] = {
        "session_id": session_id,
        "response": response,
        "is_complete": agent.is_complete(),
    }

    result["internal_state"] = _get_builder_internal_state(agent)

    return result


async def _claim_session(
    session_id: str, *, design_only: bool = False
) -> tuple[Any, bool]:
    """Take the one slot of a session: ``(agent, complete)``.

    404 for an unknown id, 409 when a send or a command already holds the slot (the agent of a busy
    session is not asked anything), and, with ``design_only``, 400 for a session that is not a
    design session. The check and the slot are ONE lock scope; the caller releases with
    ``_release_slot`` when its worker ends (``_await_slot`` does that for a timeout or a cancel).
    """
    async with _get_builder_lock():
        entry = _builder_sessions.get(session_id)
        busy = entry is not None and session_id in _builder_busy
        complete = entry is not None and not busy and entry[0].is_complete() is True
        design = entry is not None and isinstance(entry[0], DesignSession)
        if entry is not None and not busy and (design or not design_only):
            _builder_busy.add(session_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Builder session not found")
    if busy:
        raise HTTPException(
            status_code=409, detail="Builder session is processing another message"
        )
    if design_only and not design:
        raise HTTPException(
            status_code=400, detail="This builder session has no design commands"
        )
    return entry[0], complete


async def _release_slot(session_id: str, agent: Any) -> None:
    """Give the slot of a session back and stamp its last use (a deleted session stays deleted)."""
    async with _get_builder_lock():
        _builder_busy.discard(session_id)
        if session_id in _builder_sessions:
            _builder_sessions[session_id] = (agent, time.time())


async def _await_slot(
    session_id: str, agent: Any, step: Callable[..., Any], *args: Any
) -> Any:
    """Run ``step(*args)`` in a worker thread for a session whose slot was claimed; its result.

    The bound is ``_BUILDER_OPERATION_TIMEOUT`` (504 past it). A timeout or a cancel leaves the
    worker running and the session busy until it really ends (``_release_slot`` is then run by the
    done callback), so a second request can never run on the non-re-entrant agent; a failure
    releases the slot and is a 500 with the generic detail. On success the CALLER releases, after it
    has read the agent for its reply.
    """
    work = asyncio.ensure_future(asyncio.to_thread(step, *args))

    def _release_when_done(fut: asyncio.Future[Any]) -> None:
        if not fut.cancelled():
            fut.exception()  # retrieved: a late failure is not logged by the loop
        task = asyncio.ensure_future(_release_slot(session_id, agent))
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)

    try:
        return await asyncio.wait_for(
            asyncio.shield(work), timeout=_BUILDER_OPERATION_TIMEOUT
        )
    except TimeoutError:
        work.add_done_callback(_release_when_done)
        raise HTTPException(
            status_code=504,
            detail=timeout_detail(_BUILDER_OPERATION_TIMEOUT, "Builder operation"),
        ) from None
    except Exception as e:
        await _release_slot(session_id, agent)
        logger.error(f"Builder send failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    except BaseException:
        # Cancelled: the worker thread keeps running, so the session is
        # released when it ends (as for a timeout), never left busy for good.
        work.add_done_callback(_release_when_done)
        raise


@app.post("/api/builder/send", dependencies=_GATED)
async def api_builder_send(req: BuilderSendRequest) -> dict[str, Any]:
    """Send a message to an existing builder session.

    Concurrent sends to the same session are rejected (409) — the underlying
    MetaBuilderAgent is not re-entrant and a second in-flight send would corrupt
    its state. A message to a completed build is a refine: ``agent.refine`` runs
    in the worker thread under the same slot, bound and release (D-064). The
    session of a design session is its own router: before the first build a message
    is a turn of the chat, after it one change (an edit, or a refine for a workflow or
    an agent), and the reply carries the ``design`` object.
    """
    agent, complete = await _claim_session(req.session_id)

    # The worker thread cannot be stopped on timeout; the session stays busy
    # until it really finishes, so a second send can never run concurrently
    # on the non-re-entrant agent.
    # DECISION plan-2026-11-28T175224-276ef57a/D-064
    # A message to a COMPLETED build is a refine (it was a 409, D-025): the same busy slot is
    # taken before the agent is asked, the same 300 s bound and the same release when the worker
    # ends. Do NOT answer 409 for a completed session again, do NOT refine without the slot, and
    # do NOT ask the agent whether it is complete while another send holds the session (`complete`
    # is read before the slot is taken, never after).
    step = (
        agent.refine
        if complete and not isinstance(agent, DesignSession)
        else agent.send
    )
    response = await _await_slot(req.session_id, agent, step, req.message)

    try:
        if isinstance(agent, DesignSession):
            return design_body(agent, response, _get_builder_internal_state(agent))

        result: dict[str, Any] = {
            "response": response,
            "is_complete": agent.is_complete(),
        }

        result["internal_state"] = _get_builder_internal_state(agent)

        if agent.is_complete():
            result.update(_builder_result_fields(agent))  # the session stays (D-025)

        return result
    except Exception as e:
        logger.error(f"Builder send failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    finally:
        await _release_slot(req.session_id, agent)


@app.post("/api/builder/command", dependencies=_GATED)
async def api_builder_command(req: BuilderCommandRequest) -> dict[str, Any]:
    """Run one design command of a builder session: ``show``, ``diff``, ``check``, ``undo``,
    ``redo``, ``goto``, ``fix``, ``try``, ``adopt``, ``suggest_more``, ``apply_idea``, ``ask``,
    ``save`` or ``save_session`` (``design_wire.COMMANDS``; ``save`` writes the draft to the library
    through the session and may answer ``refused`` with a ``reason``, ``save_session`` keeps the session in the library, neither calls a model).

    Returns what a send returns (``reply``, ``reply_kind``, ``design`` and the result fields of the
    current version). A command that could not do what it was asked (nothing to undo, no such
    version, a read-only draft) is a 200 whose ``reply_kind`` is ``refused``. 400 for an unknown
    command, a bad argument or a session that is not a design session, 404 for an unknown
    session, 409 while a send or another command runs. Every command takes the same slot and
    bound as a send: only ``fix``, ``suggest_more``, ``apply_idea`` and ``ask`` (and ``try`` of an FSM, which
    chats with the draft; ``try`` with ``auto`` writes scripts and plays them within its own 210 s budget, so it ends
    inside the bound) call a model.
    """
    call = parse_command(req.command, req.args)  # a bad request takes no slot
    agent, _ = await _claim_session(req.session_id, design_only=True)
    reply = await _await_slot(req.session_id, agent, call, agent)
    try:
        return design_body(agent, reply, _get_builder_internal_state(agent))
    except Exception as e:
        logger.error(f"Builder command failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error") from e
    finally:
        await _release_slot(req.session_id, agent)


@app.get("/api/builder/progress/{session_id}", dependencies=_GATED)
async def api_builder_progress(session_id: str) -> dict[str, Any]:
    """The stage of the call a session runs, for a page that polls while it waits.

    ``progress`` is ``null`` when the session runs no call (and always for a session that is not
    a design session), else ``{stage, detail, seconds, stage_seconds}``: a word of the fixed
    vocabulary of ``meta_design.progress.STAGES``, a detail of the form ``round 1 of 2`` or
    ``script 2 of 3`` (or empty) and the seconds the call and the stage have run. Nothing in it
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
    async with _get_builder_lock():
        entry = _builder_sessions.get(session_id)
    if entry is None:
        raise HTTPException(status_code=404, detail="Builder session not found")
    agent = entry[0]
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
    root = _library_root("list design sessions")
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


@app.get("/api/builder/result/{session_id}", dependencies=_GATED)
async def api_builder_result(session_id: str) -> dict[str, Any]:
    """Get the current state of a builder session; a completed one also carries its
    result (artifact, errors, warnings, repair rounds) until it expires (D-025). A design
    session also carries its ``design`` object (the result fields are those of its current
    version).

    While a send is in flight the agent is being mutated by a worker thread,
    so only ``{"busy": true}`` is reported.
    """
    async with _get_builder_lock():
        entry = _builder_sessions.get(session_id)
        busy = session_id in _builder_busy
    if entry is None:
        raise HTTPException(status_code=404, detail="Builder session not found")
    if busy:
        return {"session_id": session_id, "busy": True}
    agent = entry[0]

    if isinstance(agent, DesignSession):
        return {
            "session_id": session_id,
            "busy": False,
            **design_body(agent, None, _get_builder_internal_state(agent)),
        }

    result: dict[str, Any] = {
        "session_id": session_id,
        "busy": False,
        "is_complete": agent.is_complete(),
    }

    # Always include internal state for live monitoring
    result["internal_state"] = _get_builder_internal_state(agent)

    if agent.is_complete():
        result.update(_builder_result_fields(agent))

    return result


@app.delete("/api/builder/{session_id}", dependencies=_GATED)
async def api_builder_delete(session_id: str, force: bool = False) -> dict[str, Any]:
    """Delete a builder session (409 while a send is in flight, unless ``force``).

    A forced delete drops the session at once but cannot stop the worker thread:
    the model call runs on and the id stays busy until it ends (``_release``
    never puts the session back). Meanwhile it still counts against the session
    cap and against ``MAX_ABANDONED_BUILDERS`` (``start`` answers 429, D-054).
    """
    async with _get_builder_lock():
        if session_id in _builder_busy and not force:
            raise HTTPException(
                status_code=409, detail="Builder session is processing a message"
            )
        removed = _builder_sessions.pop(session_id, None)
    return {"deleted": removed is not None}
