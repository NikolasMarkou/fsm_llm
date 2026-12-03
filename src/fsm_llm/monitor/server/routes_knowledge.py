"""Routes: the Knowledge page, OKF bundles and Agent Skills folders under the roots of
``fsm-llm-monitor --okf DIR --skills DIR`` (plan f6945fe6). The replies are built by the
pure module ``monitor.knowledge``; every route is gated by the API key and runs its file
work in a worker thread under ``_bounded``. Without its flag a route answers 404
``okf not configured`` or ``skills not configured``."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated, Any

from fastapi import HTTPException, Query

from .. import knowledge
from ..constants import KNOWLEDGE_TIMEOUT_DETAIL, MAX_KNOWLEDGE_QUERY_CHARS
from .application import app, get_manager
from .support import _GATED, _bounded


# DECISION plan-2026-12-03T061049-f6945fe6/D-005
# The roots come ONLY from the CLI flags (`InstanceManager.okf_root`, `skills_root`). A request
# names a bundle, a concept id, a skill folder or a path relative to that folder, never a
# file-system path: do NOT read a root, a directory or a path from a query, a body or a header,
# and do NOT join a request value onto a root here. The package readers (`okf.bundle_path`,
# `okf.read_concept_file`, `skills.read_skill_file`) check every name before a file is touched.
def _okf_root() -> Path:
    """The ``--okf`` root, or a 404 ``okf not configured``."""
    root = get_manager().okf_root
    if root is None:
        raise HTTPException(status_code=404, detail="okf not configured")
    return root


def _skills_root() -> Path:
    """The ``--skills`` root, or a 404 ``skills not configured``."""
    root = get_manager().skills_root
    if root is None:
        raise HTTPException(status_code=404, detail="skills not configured")
    return root


# --- REST API: OKF bundles (`fsm-llm-monitor --okf DIR`) ---


@app.get("/api/okf", dependencies=_GATED)
async def api_okf_bundles() -> dict[str, Any]:
    """The bundles: ``{bundles: [{name}], skipped}`` (``knowledge.okf_bundles``)."""
    root = _okf_root()
    return await _bounded(
        asyncio.to_thread(knowledge.okf_bundles, root),
        "list the OKF bundles",
        KNOWLEDGE_TIMEOUT_DETAIL,
    )


@app.get("/api/okf/{bundle}", dependencies=_GATED)
async def api_okf_overview(
    bundle: str,
    type: Annotated[str | None, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)] = None,
    q: Annotated[str | None, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)] = None,
) -> dict[str, Any]:
    """One bundle's overview, its concepts filtered by ``type`` and searched by ``q``
    (``knowledge.okf_overview``)."""
    root = _okf_root()
    return await _bounded(
        asyncio.to_thread(knowledge.okf_overview, root, bundle, type=type, query=q),
        "read an OKF bundle",
        KNOWLEDGE_TIMEOUT_DETAIL,
    )


@app.get("/api/okf/{bundle}/concept", dependencies=_GATED)
async def api_okf_concept(
    bundle: str,
    id: Annotated[str, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)],
) -> dict[str, Any]:
    """One concept file (its id may hold ``/``, so it is a query value, D-015):
    ``knowledge.okf_concept``."""
    root = _okf_root()
    return await _bounded(
        asyncio.to_thread(knowledge.okf_concept, root, bundle, id),
        "read an OKF concept",
        KNOWLEDGE_TIMEOUT_DETAIL,
    )


# --- REST API: Agent Skills (`fsm-llm-monitor --skills DIR`) ---


@app.get("/api/skills", dependencies=_GATED)
async def api_skills_list() -> dict[str, Any]:
    """The skills of the root (``knowledge.skills_list``)."""
    root = _skills_root()
    return await _bounded(
        asyncio.to_thread(knowledge.skills_list, root),
        "list the skills",
        KNOWLEDGE_TIMEOUT_DETAIL,
    )


@app.get("/api/skills/{folder}", dependencies=_GATED)
async def api_skill_detail(folder: str) -> dict[str, Any]:
    """One skill: its ``SKILL.md``, frontmatter rows, body and files
    (``knowledge.skill_detail``)."""
    root = _skills_root()
    return await _bounded(
        asyncio.to_thread(knowledge.skill_detail, root, folder),
        "read a skill",
        KNOWLEDGE_TIMEOUT_DETAIL,
    )


@app.get("/api/skills/{folder}/file", dependencies=_GATED)
async def api_skill_file(
    folder: str,
    path: Annotated[str, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)],
) -> dict[str, Any]:
    """One file of a skill, ``SKILL.md`` or a resource path relative to the folder (a
    query value, D-015): ``knowledge.skill_file``."""
    root = _skills_root()
    return await _bounded(
        asyncio.to_thread(knowledge.skill_file, root, folder, path),
        "read a skill file",
        KNOWLEDGE_TIMEOUT_DETAIL,
    )
