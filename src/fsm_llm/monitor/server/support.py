"""What every route module shares: the error mapping, the bounded await, the JSON
body reader and the API-key gate dependency."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable
from pathlib import Path
from typing import Any, NoReturn, TypeVar

from fastapi import Depends, HTTPException
from starlette.requests import Request

from fsm_llm.core.definitions import ConversationBusyError, OKFError, SkillError
from fsm_llm.core.fsm_library import LibraryError, LibraryFailure
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.logging import logger

from ..exceptions import (
    ConversationEndingError,
    LibraryNotConfiguredError,
    MonitorCapacityError,
)
from .application import _require_api_key, get_manager

_T = TypeVar("_T")

# Default timeout for synchronous FSM/LLM operations wrapped in asyncio.to_thread
_LLM_OPERATION_TIMEOUT = 120.0


def timeout_detail(seconds: float, what: str = "LLM operation") -> str:
    """The 504 text of a bounded model call: the cause and the remedy (a local model that
    was unloaded can take longer than the cap to answer its first call; the worker thread
    keeps running, so a retry usually finds the model loaded). ``"<what> timed out"`` is
    the prefix clients match."""
    return (
        f"{what} timed out after {seconds:g} s. The model may still be loading (a cold "
        "local model can take longer than that on its first call); wait a moment and retry."
    )


LLM_TIMEOUT_DETAIL = timeout_detail(_LLM_OPERATION_TIMEOUT)
# the 504 text of a library read or write (the library routes and a builder start by name)
LIBRARY_TIMEOUT_DETAIL = "library operation timed out"

_LIBRARY_STATUS = {
    "bad_name": 400,
    "invalid": 400,
    "unsafe_path": 400,
    "exists": 409,
    "not_found": 404,
}

# The status of a refused OKF or Agent Skills file operation by its `details["code"]` (the
# vocabulary `fsm_llm.constants.FILE_EDIT_CODES`; a test holds the keys equal to it). Their
# messages are fixed and name no path; `io` is a 500 with a generic detail.
_KNOWLEDGE_STATUS = {
    "bad_name": 400,
    "invalid": 400,
    "unsafe_path": 400,
    "reserved": 400,
    "too_large": 400,
    "not_text": 400,
    "not_found": 404,
    "exists": 409,
    "conflict": 409,
    "io": 500,
}
# the 400 text of an OKFError or SkillError with no edit code (a loader refusal: its text
# may name a path, so it is logged and never returned)
KNOWLEDGE_REFUSED_DETAIL = "the knowledge request was refused"

# What pydantic appends to a message: a documentation URL line and, at the end of each error
# line, a `[type=..., input_value=..., input_type=...]` block that echoes the input (user
# text); the block is cut to the end of its line, whatever the echo holds.
_PYDANTIC_URL = re.compile(
    r"\s*For further information visit https://errors\.pydantic\.dev/\S*"
)
_PYDANTIC_ECHO = re.compile(r" \[type=\w+(?:\]|, input_value=[^\n]*)")


def _clean_detail(text: str) -> str:
    """*text* without the pydantic documentation URL and the ``input_value`` echo of a
    validation message (a 400 body names the field and the problem, never the input)."""
    return _PYDANTIC_ECHO.sub("", _PYDANTIC_URL.sub("", text)).strip()


def _raise_http(e: Exception, action: str) -> NoReturn:
    """Map a manager exception to an HTTP error (one mapping for all routes).

    KeyError -> 404, TypeError (wrong instance type) / ValueError -> 400 (the pydantic URL
    and input echo are stripped), LibraryError -> by its code (``_LIBRARY_STATUS``; ``io``
    is a 500 with a generic detail), the synthesis library's own LibraryError (a launched host's
    compile store) -> 500 ``synthesis library error``, OKFError / SkillError -> by their
    ``details["code"]`` (``_KNOWLEDGE_STATUS``; ``io`` a 500 ``knowledge I/O error``, no code a
    400 with a fixed detail), LibraryNotConfiguredError -> 404,
    ConversationEndingError / ConversationBusyError -> 409, MonitorCapacityError -> 429,
    NotImplementedError -> 501, anything else -> 500
    with a generic detail (the exception text is logged, never returned).
    """
    if isinstance(e, HTTPException):
        raise e
    if isinstance(e, KeyError):
        raise HTTPException(status_code=404, detail="not found") from e
    if isinstance(e, FileNotFoundError):
        raise HTTPException(status_code=404, detail="not found") from e
    if isinstance(e, LibraryNotConfiguredError):
        raise HTTPException(status_code=404, detail="library not configured") from e
    if isinstance(e, LibraryError):  # before ValueError, its base
        status = _LIBRARY_STATUS.get(e.code, 500)
        if status == 500:
            logger.error(f"Failed to {action}: {e}")
            raise HTTPException(status_code=500, detail="library I/O error") from e
        raise HTTPException(status_code=status, detail=_clean_detail(str(e))) from e
    # The other LibraryFailure is the synthesis library's (a launched host's compile store): an
    # FSMError, never the core library's ValueError; its text names a path: logged, not returned.
    # Tested through the shared root so the monitor never imports `fsm_llm.synthesis` at start.
    if isinstance(e, LibraryFailure):
        logger.error(f"Failed to {action}: {e}")
        raise HTTPException(status_code=500, detail="synthesis library error") from e
    if isinstance(e, OKFError | SkillError):  # FSMErrors, never ValueErrors
        code = e.details.get("code") if isinstance(e.details, dict) else None
        status = _KNOWLEDGE_STATUS.get(code, 0) if isinstance(code, str) else 0
        if status in (0, 500):
            logger.error(f"Failed to {action}: {e}")
            raise HTTPException(
                status_code=status or 400,
                detail="knowledge I/O error" if status else KNOWLEDGE_REFUSED_DETAIL,
            ) from e
        raise HTTPException(status_code=status, detail=_clean_detail(str(e))) from e
    if isinstance(e, ConversationEndingError):  # before its base class below
        raise HTTPException(
            status_code=409, detail="conversation is already being ended"
        ) from e
    if isinstance(e, ConversationBusyError):
        raise HTTPException(
            status_code=409, detail="conversation is busy with another turn"
        ) from e
    if isinstance(e, MonitorCapacityError):
        raise HTTPException(status_code=429, detail=str(e)) from e
    if isinstance(e, NotImplementedError):
        raise HTTPException(status_code=501, detail=str(e) or "not available") from e
    if isinstance(e, TypeError | ValueError):
        raise HTTPException(status_code=400, detail=_clean_detail(str(e))) from e
    logger.error(f"Failed to {action}: {e}")
    raise HTTPException(status_code=500, detail="Internal server error") from e


async def _bounded(
    awaitable: Awaitable[_T],
    action: str,
    timeout_detail: str,
    timeout: float = _LLM_OPERATION_TIMEOUT,
) -> _T:
    """Await *awaitable* for at most *timeout* seconds: a timeout is a 504 with
    *timeout_detail*, any other failure goes through ``_raise_http``.

    A worker thread behind ``asyncio.to_thread`` cannot be stopped on timeout;
    what it started (a conversation) may still show up afterwards.
    """
    try:
        return await asyncio.wait_for(awaitable, timeout=timeout)
    except TimeoutError:
        raise HTTPException(status_code=504, detail=timeout_detail) from None
    except Exception as e:
        _raise_http(e, action)


def library_root(action: str) -> Path:
    """The attached library root, else the 404 ``library not configured``."""
    root = get_manager().library
    if root is None:
        _raise_http(LibraryNotConfiguredError("library not configured"), action)
    return root


async def _json_body(request: Request) -> Any:
    """The request's JSON body, or a 400."""
    try:
        return await request.json()
    except Exception as e:
        raise HTTPException(status_code=400, detail="invalid JSON") from e


_GATED = [Depends(_require_api_key)]


# DECISION plan-2026-12-04T145454-32019baf/D-019
# the facts come ONLY from the catalog the operator attached at start-up
# (`--roles FILE`), as names and flags, never from a request field and never as a live
# connection, tool or approval object. Do NOT add a `roles` or `catalog` parameter here or on a
# route, and do NOT hand the catalog itself to the checker or the builder.
def role_facts() -> RoleFacts | None:
    """The names-only facts of the catalog the monitor serves, or ``None`` when none is attached.

    Contract: what the role rules of ``check_fsm`` and ``save_fsm`` judge a role against (a
    role that names a connection, a tool or an approval the catalog lacks is an error). Names
    and flags only: no connection, tool or approval object reaches the checker. With ``None``
    the checker judges nothing about the host, so an FSM that names a connection is checked and
    saved, not refused. ``ValueError`` (a 400) for a catalog whose facts are malformed (a host
    bug).
    """
    catalog = get_manager().roles
    return None if catalog is None else RoleFacts.from_catalog(catalog)
