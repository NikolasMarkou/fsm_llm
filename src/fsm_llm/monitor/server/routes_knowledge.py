"""Routes: the Knowledge page, OKF bundles and Agent Skills folders under the roots of
``fsm-llm-monitor --okf DIR --skills DIR`` (plan f6945fe6). The replies are built by the
pure module ``monitor.knowledge``; every route is gated by the API key and runs its file
work in a worker thread under ``_bounded``. Without its flag a route answers 404
``okf not configured`` or ``skills not configured``.

The writes (``POST``, ``DELETE``) carry the digest the editor opened (D-004 of plan
f6945fe6: a mismatch is a 409 and changes nothing, ``expected_digest`` null is an
exclusive create). A refusal is ``{detail}`` through ``_raise_http``; a save the format
check refuses (code ``invalid``) is a 400 ``{detail, issues}`` (``_invalid_reply``)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

from fastapi import HTTPException, Query
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from fsm_llm.core.definitions import OKFError, SkillError

from .. import knowledge
from ..constants import (
    KNOWLEDGE_TIMEOUT_DETAIL,
    MAX_KNOWLEDGE_QUERY_CHARS,
    MAX_KNOWLEDGE_ROWS,
)
from ..definitions import (
    CreateOkfBundleRequest,
    CreateSkillRequest,
    OkfTextRequest,
    SaveOkfConceptRequest,
    SaveSkillFileRequest,
    SkillTextRequest,
)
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


# --- Writes: validate, save, create and delete (step 5) ---


# DECISION plan-2026-12-03T061049-f6945fe6/D-021
# A save the format check refuses (`OKFError`/`SkillError` code `invalid`) answers 400 with the
# check's issues beside the fixed detail: `{detail, issues}`, read from the refusal `_raise_http`
# chained (`__cause__`). Do NOT widen `_raise_http` to put `details` in every refusal (a loader
# refusal's details may name a path), do NOT answer issues for another code (every other refusal
# stays `{detail}`), and do NOT copy the status table here: this branch only adds the issues.
def _invalid_reply(refused: HTTPException) -> JSONResponse | None:
    """The 400 ``{detail, issues}`` of a refused save whose cause is a check refusal with
    code ``invalid`` (its ``details["issues"]``, at most ``MAX_KNOWLEDGE_ROWS``), else
    ``None``."""
    cause = refused.__cause__
    if refused.status_code != 400 or not isinstance(cause, OKFError | SkillError):
        return None
    details = cause.details if isinstance(cause.details, dict) else {}
    issues = details.get("issues")
    if details.get("code") != "invalid" or not isinstance(issues, list):
        return None
    content = {"detail": refused.detail, "issues": issues[:MAX_KNOWLEDGE_ROWS]}
    return JSONResponse(status_code=400, content=jsonable_encoder(content))


async def _write(call: Callable[[], dict[str, Any]], action: str) -> Any:
    """Run one validate or write call off the loop under the knowledge bound; its
    refusal is ``_raise_http``'s, except ``_invalid_reply``."""
    try:
        return await _bounded(asyncio.to_thread(call), action, KNOWLEDGE_TIMEOUT_DETAIL)
    except HTTPException as refused:
        reply = _invalid_reply(refused)
        if reply is None:
            raise
        return reply


@app.post("/api/okf", dependencies=_GATED)
async def api_okf_create_bundle(body: CreateOkfBundleRequest) -> Any:
    """Create the empty bundle ``name``: its overview (``knowledge.create_okf_bundle``);
    409 when the name is taken."""
    root = _okf_root()
    return await _write(
        lambda: knowledge.create_okf_bundle(root, body.name), "create an OKF bundle"
    )


@app.post("/api/okf/{bundle}/validate", dependencies=_GATED)
async def api_okf_validate(bundle: str, body: OkfTextRequest) -> Any:
    """The issues and the diff of ``text`` as concept ``id``; writes nothing
    (``knowledge.validate_okf``)."""
    root = _okf_root()
    return await _write(
        lambda: knowledge.validate_okf(root, bundle, body.id, body.text),
        "validate an OKF concept",
    )


@app.post("/api/okf/{bundle}/concept", dependencies=_GATED)
async def api_okf_save_concept(bundle: str, body: SaveOkfConceptRequest) -> Any:
    """Save ``text`` as concept ``id`` with the digest it was opened with (``null``
    creates): the refreshed concept (``knowledge.save_okf_concept``)."""
    root = _okf_root()
    return await _write(
        lambda: knowledge.save_okf_concept(
            root, bundle, body.id, body.text, body.expected_digest
        ),
        "save an OKF concept",
    )


@app.delete("/api/okf/{bundle}/concept", dependencies=_GATED)
async def api_okf_delete_concept(
    bundle: str,
    id: Annotated[str, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)],
    digest: Annotated[str, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)],
) -> Any:
    """Delete concept ``id`` when its stored bytes hash to ``digest``
    (``knowledge.delete_okf_concept``)."""
    root = _okf_root()
    return await _write(
        lambda: knowledge.delete_okf_concept(root, bundle, id, digest),
        "delete an OKF concept",
    )


@app.post("/api/skills", dependencies=_GATED)
async def api_skill_create(body: CreateSkillRequest) -> Any:
    """Create skill ``folder`` with a template ``SKILL.md``: its detail
    (``knowledge.create_skill_folder``); 409 when the name is taken."""
    root = _skills_root()
    return await _write(
        lambda: knowledge.create_skill_folder(root, body.folder), "create a skill"
    )


@app.post("/api/skills/{folder}/validate", dependencies=_GATED)
async def api_skill_validate(folder: str, body: SkillTextRequest) -> Any:
    """The issues and the diff of ``text`` as file ``path`` of the skill; writes nothing
    (``knowledge.validate_skill_file``)."""
    root = _skills_root()
    return await _write(
        lambda: knowledge.validate_skill_file(root, folder, body.path, body.text),
        "validate a skill file",
    )


@app.post("/api/skills/{folder}/file", dependencies=_GATED)
async def api_skill_save_file(folder: str, body: SaveSkillFileRequest) -> Any:
    """Save ``text`` as file ``path`` of the skill with the digest it was opened with
    (``null`` creates): the refreshed document (``knowledge.save_skill_document``)."""
    root = _skills_root()
    return await _write(
        lambda: knowledge.save_skill_document(
            root, folder, body.path, body.text, body.expected_digest
        ),
        "save a skill file",
    )


@app.delete("/api/skills/{folder}/file", dependencies=_GATED)
async def api_skill_delete_file(
    folder: str,
    path: Annotated[str, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)],
    digest: Annotated[str, Query(max_length=MAX_KNOWLEDGE_QUERY_CHARS)],
) -> Any:
    """Delete resource ``path`` of the skill when its stored bytes hash to ``digest``
    (never ``SKILL.md``: 400): ``knowledge.delete_skill_document``."""
    root = _skills_root()
    return await _write(
        lambda: knowledge.delete_skill_document(root, folder, path, digest),
        "delete a skill file",
    )
