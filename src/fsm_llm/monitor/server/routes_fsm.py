"""Routes: launch and control of a managed FSM (start, converse, end, list)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from fsm_llm.core.fsm_library import list_fsms, load_fsm, save_fsm
from fsm_llm.core.verify.check import check_fsm

from ..definitions import (
    EndConversationRequest,
    LaunchFSMRequest,
    SaveLibraryRequest,
    SendMessageRequest,
    StartConversationRequest,
    ValidateFSMRequest,
)
from ..exceptions import LibraryNotConfiguredError
from .application import app, get_manager
from .support import _GATED, LLM_TIMEOUT_DETAIL, _bounded, _raise_http

# --- REST API: FSM Launch/Control ---


@app.post("/api/fsm/launch", dependencies=_GATED)
async def api_fsm_launch(req: LaunchFSMRequest) -> dict[str, Any]:
    """Launch a new FSM instance."""
    mgr = get_manager()
    try:
        # launch_fsm reads preset files from disk; keep it off the event loop.
        managed = await asyncio.to_thread(
            mgr.launch_fsm,
            preset_id=req.preset_id,
            fsm_json=req.fsm_json,
            library_name=req.library_name,
            model=req.model,
            temperature=req.temperature,
            label=req.label,
        )
        return managed.to_info().model_dump()
    except Exception as e:
        _raise_http(e, "launch FSM")


@app.post("/api/fsm/{instance_id}/start", dependencies=_GATED)
async def api_fsm_start_conversation(
    instance_id: str, req: StartConversationRequest
) -> dict[str, Any]:
    """Start a new conversation on a managed FSM."""
    mgr = get_manager()
    conv_id, response = await _bounded(
        asyncio.to_thread(mgr.start_conversation, instance_id, req.initial_context),
        f"start conversation on instance {instance_id}",
        LLM_TIMEOUT_DETAIL,
    )
    return {"conversation_id": conv_id, "response": response}


@app.post("/api/fsm/{instance_id}/converse", dependencies=_GATED)
async def api_fsm_converse(instance_id: str, req: SendMessageRequest) -> dict[str, Any]:
    """Send a message to an FSM conversation."""
    mgr = get_manager()
    return await _bounded(
        asyncio.to_thread(
            mgr.send_message, instance_id, req.conversation_id, req.message
        ),
        f"send message to instance {instance_id}",
        LLM_TIMEOUT_DETAIL,
    )


@app.post("/api/fsm/{instance_id}/end", dependencies=_GATED)
async def api_fsm_end_conversation(
    instance_id: str, req: EndConversationRequest
) -> dict[str, str]:
    """End a conversation on a managed FSM."""
    mgr = get_manager()
    await _bounded(
        asyncio.to_thread(mgr.end_conversation, instance_id, req.conversation_id),
        f"end conversation on instance {instance_id}",
        LLM_TIMEOUT_DETAIL,
    )
    return {"status": "ok"}


@app.get("/api/fsm/{instance_id}/conversations", dependencies=_GATED)
async def api_fsm_conversations(instance_id: str) -> list[dict[str, Any]]:
    """List conversations on a managed FSM instance."""
    mgr = get_manager()
    try:
        snapshots = await asyncio.to_thread(mgr.get_fsm_conversations, instance_id)
        return [s.model_dump() for s in snapshots]
    except Exception as e:
        _raise_http(e, f"get conversations for instance {instance_id}")


# --- REST API: FSM library and validation (`fsm-llm-monitor --library DIR`) ---


def _library_root() -> Path:
    """The attached library root, or ``LibraryNotConfiguredError`` (404)."""
    root = get_manager().library
    if root is None:
        raise LibraryNotConfiguredError("library not configured")
    return root


_LIBRARY_TIMEOUT_DETAIL = "library operation timed out"


@app.get("/api/library", dependencies=_GATED)
async def api_library_list() -> dict[str, Any]:
    """The FSMs saved in the library: ``{fsms: [{name, states, valid, mtime, description}]}``."""
    try:
        root = _library_root()
    except LibraryNotConfiguredError as e:
        _raise_http(e, "list the library")
    return {
        "fsms": await _bounded(
            asyncio.to_thread(list_fsms, root),
            "list the library",
            _LIBRARY_TIMEOUT_DETAIL,
        )
    }


def _save(root: Path, req: SaveLibraryRequest) -> dict[str, Any]:
    result = save_fsm(
        root, req.name, req.fsm_json, overwrite=req.overwrite, inputs=req.inputs
    )
    base = Path(os.path.expanduser(os.fspath(root))).resolve()
    return {
        "name": result.name,
        "path": result.path.relative_to(base).as_posix(),
        "warnings": result.warnings,
    }


@app.post("/api/library", dependencies=_GATED)
async def api_library_save(req: SaveLibraryRequest) -> dict[str, Any]:
    """Save an FSM definition under a name: ``{name, path (relative to the library), warnings}``.

    Refused (400) when the loader or the validator finds an error; an existing name is a
    409 unless ``overwrite`` is true. Every other finding of the check is a warning."""
    try:
        root = _library_root()
    except LibraryNotConfiguredError as e:
        _raise_http(e, "save to the library")
    return await _bounded(
        asyncio.to_thread(_save, root, req),
        "save to the library",
        _LIBRARY_TIMEOUT_DETAIL,
    )


def _check(root: Path | None, req: ValidateFSMRequest) -> dict[str, Any]:
    if req.library_name is not None:
        if root is None:
            raise LibraryNotConfiguredError("library not configured")
        data = load_fsm(root, req.library_name)
        return check_fsm(data, inputs=req.inputs).as_verdict()
    return check_fsm(req.fsm_json, inputs=req.inputs).as_verdict()


@app.post("/api/fsm/validate", dependencies=_GATED)
async def api_fsm_validate(req: ValidateFSMRequest) -> dict[str, Any]:
    """The verdict of ``fsm-llm-validate`` (``is_valid`` and ``errors``: the loader and the
    validator, the same as the library list's ``valid``; ``warnings``, ``info``) for the
    definition in ``fsm_json`` or for the library FSM ``library_name`` (exactly one), with the
    build check's flow and rule findings added to ``warnings`` and listed in ``check``
    (``{severity, code, state, message}``); they never change ``is_valid``."""
    if (req.fsm_json is None) == (req.library_name is None):
        raise HTTPException(
            status_code=400, detail="give exactly one of fsm_json or library_name"
        )
    return await _bounded(
        asyncio.to_thread(_check, get_manager().library, req),
        "validate an FSM",
        _LIBRARY_TIMEOUT_DETAIL,
    )
