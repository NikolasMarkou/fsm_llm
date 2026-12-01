"""The ``/ws`` dashboard push."""

from __future__ import annotations

import asyncio
import contextvars
import json
from typing import Any

from fastapi import WebSocket, WebSocketDisconnect

from fsm_llm.context.filtering import redacting_json_default
from fsm_llm.logging import logger

from ..instance_manager import InstanceManager
from .application import _tick_executor, _ws_authorized, app, get_manager
from .routes_builder import _cleanup_stale_builder_sessions

# --- WebSocket for real-time updates ---


def _progress_or_none(mgr: InstanceManager, instance_id: str) -> dict[str, Any] | None:
    """What the tick ships of a running agent (``InstanceManager.agent_progress``: its progress
    fields and the size of its log, so the page can tell when to refetch), or None when it is
    gone or unreadable (a destroyed instance mid-poll is expected; anything else is logged)."""
    try:
        return mgr.agent_progress(instance_id)
    except KeyError:
        return None
    except Exception as e:
        logger.debug(f"Failed to get agent progress for {instance_id}: {e}")
        return None


def _gather_tick(
    mgr: InstanceManager, event_cursor: int, log_cursor: int
) -> tuple[dict[str, Any], int, int]:
    """The payload of one tick and the new cursors. Blocking (it takes the manager's and the
    collectors' locks and scans events), so the endpoint runs it in ONE worker thread of the
    tick pool (:func:`_gather_tick_async`) and never on the event loop."""
    data: dict[str, Any] = {"type": "metrics", "data": mgr.get_metrics().model_dump()}

    # DECISION plan-2026-09-28T090000-3c9e41d2/D-004
    # Oldest-first slices from a cursor taken with the slice; sent
    # newest-first as before. Bursts beyond 50 continue next cycle.
    events, event_cursor = mgr.global_collector.events_after(event_cursor, limit=50)
    if events:
        data["events"] = [e.model_dump() for e in reversed(events)]

    logs, log_cursor = mgr.global_collector.logs_after(log_cursor, limit=50)
    if logs:
        data["logs"] = [r.model_dump() for r in reversed(logs)]

    # Always include instance list so status changes propagate
    instances = mgr.list_instances()
    data["instances"] = [i.model_dump() for i in instances]

    # A change signal per running agent (the page refetches the status
    # of the one it shows) and the ids of running workflows (the page
    # only needs to know one is running); never the logs or the status.
    agent_updates = {
        i.instance_id: progress
        for i in instances
        if i.instance_type == "agent" and i.status == "running"
        if (progress := _progress_or_none(mgr, i.instance_id)) is not None
    }
    if agent_updates:
        data["agent_updates"] = agent_updates
    running_workflows = [
        i.instance_id
        for i in instances
        if i.instance_type == "workflow" and i.status == "running"
    ]
    if running_workflows:
        data["workflow_updates"] = running_workflows
    return data, event_cursor, log_cursor


async def _gather_tick_async(
    mgr: InstanceManager, event_cursor: int, log_cursor: int
) -> tuple[dict[str, Any], int, int]:
    """:func:`_gather_tick` on the tick pool (D-018 of plan bae35b90), never on the loop
    or the loop's default executor, and in a copy of the caller's context as
    ``asyncio.to_thread`` would run it."""
    ctx = contextvars.copy_context()
    return await asyncio.get_running_loop().run_in_executor(
        _tick_executor(), ctx.run, _gather_tick, mgr, event_cursor, log_cursor
    )


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    if not await _ws_authorized(websocket):
        return
    mgr = get_manager()
    event_cursor = mgr.global_collector.get_metrics().total_events
    log_cursor = mgr.global_collector.total_logs
    # Replay a little history to a new client.
    event_cursor = max(0, event_cursor - 50)
    log_cursor = max(0, log_cursor - 50)
    last_dashboard_config_version = mgr.dashboard_config_version

    try:
        _cleanup_counter = 0
        while True:
            await asyncio.sleep(get_manager().config.refresh_interval)
            # Re-read the manager each cycle so a re-configure() takes effect.
            current = get_manager()
            if current is not mgr:
                mgr = current
                event_cursor = mgr.global_collector.get_metrics().total_events
                log_cursor = mgr.global_collector.total_logs
            # Periodic cleanup of stale builder sessions (every ~60 cycles)
            _cleanup_counter += 1
            if _cleanup_counter >= 60:
                _cleanup_counter = 0
                await _cleanup_stale_builder_sessions()
            # DECISION plan-2026-12-01T144430-bae35b90/D-010
            # The whole synchronous gather runs in one worker thread: on the loop it held the
            # manager and collector locks, copied agent logs and scanned every event of every
            # running agent each second, stalling every other route. Do NOT move any part of
            # `_gather_tick` back onto the loop, and do NOT give each read its own thread hop.
            # D-018 of plan bae35b90: the one hop is to the tick pool, never the default executor.
            data, event_cursor, log_cursor = await _gather_tick_async(
                mgr, event_cursor, log_cursor
            )

            # The page refetches /api/dashboard/config when the version moves.
            if mgr.dashboard_config_version != last_dashboard_config_version:
                last_dashboard_config_version = mgr.dashboard_config_version
                data["dashboard_config_version"] = last_dashboard_config_version

            # DECISION plan-2026-09-22T080837-8b258a25/D-008
            # `default=str` pushed an arbitrary object's `__str__` (a secret in
            # a context value) to every dashboard browser. Share the core hook;
            # do NOT re-implement the scalar keep-set here.
            await websocket.send_text(json.dumps(data, default=redacting_json_default))
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.debug(f"WebSocket error: {e}")
        try:
            await websocket.close()
        except Exception as close_err:
            logger.debug(f"WebSocket close failed: {close_err}")
