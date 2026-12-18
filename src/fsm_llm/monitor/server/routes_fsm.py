"""Routes: launch and control of a managed FSM (start, converse, end, list)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from fastapi import HTTPException

from fsm_llm.core.definitions.executable import adapter_label
from fsm_llm.core.executable_library import load_executable_doc, save_executable
from fsm_llm.core.fsm_library import load_fsm, save_fsm
from fsm_llm.core.verify.check import check_executable, check_fsm
from fsm_llm.core.verify.roles import RoleFacts
from fsm_llm.engine.executables import ExecutableRegistry
from fsm_llm.meta.builders.executables import bases_lookup
from fsm_llm.meta.design import check_draft, find_saved, save_policy
from fsm_llm.meta.design.session_library import (
    editable_fields,
    library_rows,
    read_row,
)

from ..definitions import (
    EndConversationRequest,
    LaunchFSMRequest,
    RunPipelineRequest,
    SaveLibraryRequest,
    SavePipelineRequest,
    SendMessageRequest,
    StartConversationRequest,
    ValidateFSMRequest,
)
from ..exceptions import LibraryNotConfiguredError
from ..pipeline import catalog
from .application import app, get_manager
from .support import (
    _GATED,
    LIBRARY_TIMEOUT_DETAIL,
    LLM_TIMEOUT_DETAIL,
    _bounded,
    _raise_http,
    library_root,
    role_facts,
)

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


_NOT_EDITED = "a design session edits an FSM, a workflow or an agent"


def _with_editable(
    root: Path,
    row: dict[str, Any],
    kind: str | None,
    registry: ExecutableRegistry,
    roles: RoleFacts | None = None,
) -> dict[str, Any]:
    """``row`` plus ``editable`` and ``editable_reason``: whether a design session can edit that
    saved document (the decompile round trip, as ``GET /api/library/{name}`` says, with the same
    ``roles`` facts a design session is given). The row is otherwise as the library listed it (its
    ``valid`` is the loader's; an FSM with a ``roles`` table is judged against the attached catalog
    too, as the open and validate routes do); a file that cannot be read or is no kind a session
    edits is not editable, with the reason."""
    if kind is None:
        return {**row, "editable": False, "editable_reason": _NOT_EDITED}
    try:
        document = read_row(root, kind, row["name"])
    except Exception:  # a file that cannot be read is listed, and is not editable
        return {**row, "editable": False, "editable_reason": "the file cannot be read"}
    # DECISION plan-2026-12-04T145454-32019baf/D-030
    # the role check applies only to a row whose document HAS a `roles` table
    # and only when a catalog is attached (C-01), so the list agrees with the open and validate
    # routes and a monitor with no catalog answers what it always did. Do NOT judge a role-free row
    # against a catalog and do NOT call `decompile` without the same `roles` facts: the list would
    # contradict the routes that open the file.
    if (
        kind == "fsm"
        and roles is not None
        and row.get("valid")
        and document.get("roles")
    ):
        row = {**row, "valid": check_draft(kind, document, roles=roles).is_valid}
    return {**row, **editable_fields(kind, document, registry=registry, roles=roles)}


def _listing(root: Path) -> dict[str, Any]:
    registry = get_manager().executable_registry()
    roles = role_facts()  # one read per request, the facts the Builder session is given
    listed: dict[str, Any] = {"fsms": [], "executables": []}
    for kind, row in library_rows(root, lambda: bases_lookup(registry)):
        folder = "fsms" if kind == "fsm" else "executables"
        listed[folder].append(_with_editable(root, row, kind, registry, roles))
    return listed


@app.get("/api/library", dependencies=_GATED)
async def api_library_list() -> dict[str, Any]:
    """The library: ``{fsms: [{name, states, valid, mtime, description, editable,
    editable_reason}], executables: [{name, kind, valid, mtime, description, editable,
    editable_reason}]}`` (the workflows and agent presets of ``executables/``). ``valid`` is the
    loader's, and for an FSM with a ``roles`` table also the attached role catalog's verdict.
    ``editable`` says
    whether a design session can edit that document (the decompile round trip, so the row costs one
    read and one rebuild; a read-only one is still opened, checked and saved under a new name)."""
    root = library_root("list the library")
    return await _bounded(
        asyncio.to_thread(_listing, root),
        "list the library",
        LIBRARY_TIMEOUT_DETAIL,
    )


def _read_saved(root: Path, name: str, kind: str | None) -> dict[str, Any]:
    """One saved artifact as the page opens it: its document, the checker's verdict and whether a
    design session can edit it. Only a validated name reaches the library readers; no model call."""
    registry = get_manager().executables
    saved = find_saved(root, name, kind)
    roles = role_facts()  # the facts validate and a Builder session use
    verdict = check_draft(
        saved.kind,
        saved.document,
        registry=registry,
        roles=roles,
    )
    return {
        "name": saved.name,
        "kind": saved.kind,
        "document": saved.document,
        "valid": verdict.is_valid,
        **editable_fields(saved.kind, saved.document, registry=registry, roles=roles),
        "warnings": [f.message for f in verdict.warnings],
    }


@app.get("/api/library/{name}", dependencies=_GATED)
async def api_library_get(name: str, kind: str | None = None) -> dict[str, Any]:
    """A saved artifact by name: ``{name, kind, document, valid, editable, editable_reason,
    warnings}``. ``kind`` (``fsm``, ``workflow`` or ``agent``) says which folder when a name exists
    in both; without it a name that is both is a 400. 404 for no library or no such name, 400 for a
    name the library refuses or a file it cannot read. The ``valid`` and ``warnings`` are the
    design checker's (the same a design session shows), ``editable`` says whether the builder can
    write the document again (a read-only one is still shown, checked and saved under a new name).
    Reads the library only: no model call, never a path from the request."""
    if kind is not None and kind not in ("fsm", "workflow", "agent"):
        raise HTTPException(
            status_code=400, detail="kind is one of fsm, workflow, agent"
        )
    root = library_root("read the library")
    return await _bounded(
        asyncio.to_thread(_read_saved, root, name, kind),
        "read the library",
        LIBRARY_TIMEOUT_DETAIL,
    )


# DECISION plan-2026-11-28T175224-276ef57a/D-058
# The allow-list and the bases of a model's document come from the SERVER's registry
# (`save_policy` over it, as `fsm-llm-meta --library` does), never from a request
# field: a document must not choose its own targets (invariant 3). Do NOT read `allow`, `bases` or
# a path from the body, do NOT save at origin `operator`, and do NOT let the request `kind` stand
# for the document's own (`_save_executable` refuses a document of another envelope kind).
def _save_executable(root: Path, req: SaveLibraryRequest) -> Any:
    """``save_executable`` of ``req.document`` (origin ``model``); the registry is re-read after."""
    mgr = get_manager()
    registry = mgr.executable_registry()
    wanted = "fsm" if req.kind == "workflow" else "pattern"
    if not isinstance(req.document, dict) or adapter_label(req.document) != wanted:
        raise ValueError(f"a {req.kind} document has kind {wanted!r}")
    result = save_executable(
        root,
        req.name,
        req.document,
        **save_policy(req.kind, registry),
        reserved=mgr.library_reserved_ids(),
        overwrite=req.overwrite,
    )
    mgr.reload_executables()  # the saved agent is launchable now, no stale list
    return result


def _save(root: Path, req: SaveLibraryRequest) -> dict[str, Any]:
    if req.kind == "fsm":
        result = save_fsm(
            root,
            req.name,
            req.fsm_json,
            overwrite=req.overwrite,
            inputs=req.inputs,
            catalog=role_facts(),
        )
    else:
        result = _save_executable(root, req)
    base = Path(os.path.expanduser(os.fspath(root))).resolve()
    return {
        "name": result.name,
        "path": result.path.relative_to(base).as_posix(),
        "warnings": result.warnings,
    }


@app.post("/api/library", dependencies=_GATED)
async def api_library_save(req: SaveLibraryRequest) -> dict[str, Any]:
    """Save a document under a name: ``{name, path (relative to the library), warnings}``.

    An FSM (``kind`` ``fsm``, in ``fsm_json``) is refused (400) when the loader or the validator
    finds an error, and, with a role catalog attached, when a role names a connection, tool or
    approval it lacks (with none attached the checker cannot judge that and the FSM is saved); a workflow or agent (``kind``, in ``document``) is checked at origin ``model``
    against the server's allow-list (V1 to V7 and the data-flow rule); an existing name is a 409
    unless ``overwrite`` is true. Every other finding of the check is a warning."""
    root = library_root("save to the library")
    return await _bounded(
        asyncio.to_thread(_save, root, req),
        "save to the library",
        LIBRARY_TIMEOUT_DETAIL,
    )


def _check_executable(root: Path | None, req: ValidateFSMRequest) -> dict[str, Any]:
    """The verdict of a saved executable (as an operator file loads) or of a model's ``document``
    (as a save would check it)."""
    registry = get_manager().executable_registry()
    policy = save_policy(req.kind, registry)
    if req.library_name is not None:
        if root is None:
            raise LibraryNotConfiguredError("library not configured")
        doc = load_executable_doc(root, req.library_name)
        policy.pop("allow")  # a saved file loads as operator origin: no allow-list
        return check_executable(doc, **policy, origin="operator").as_verdict()
    return check_executable(req.document, **policy).as_verdict()


def _check(root: Path | None, req: ValidateFSMRequest) -> dict[str, Any]:
    if req.kind == "fsm" and req.document is not None:
        raise ValueError("a document is a workflow or an agent: give its kind")
    if req.kind != "fsm":
        if req.fsm_json is not None:
            raise ValueError("fsm_json is for kind fsm")
        if req.inputs:
            raise ValueError(f"inputs are host keys of an FSM: a {req.kind} takes none")
        return _check_executable(root, req)
    if req.library_name is not None:
        if root is None:
            raise LibraryNotConfiguredError("library not configured")
        data = load_fsm(root, req.library_name)
        return check_fsm(data, inputs=req.inputs, catalog=role_facts()).as_verdict()
    return check_fsm(req.fsm_json, inputs=req.inputs, catalog=role_facts()).as_verdict()


@app.post("/api/fsm/validate", dependencies=_GATED)
async def api_fsm_validate(req: ValidateFSMRequest) -> dict[str, Any]:
    """The verdict of ``fsm-llm-validate`` (``is_valid`` and ``errors``: the loader and the
    validator, the same as the library list's ``valid``; ``warnings``, ``info``) for the
    definition in ``fsm_json`` or for the library FSM ``library_name`` (exactly one), with the
    build check's flow and rule findings added to ``warnings`` and listed in ``check``
    (``{severity, code, state, message}``); they never change ``is_valid``. With ``kind``
    ``workflow`` or ``agent`` the one source is a ``document`` (checked as a save would) or the
    ``library_name`` of a saved executable (checked as the registry loads it). With a role catalog
    attached (``--roles``, ``attach_roles``) an FSM is also judged against its names: a role that
    names a connection, tool or approval the catalog lacks is an error (``role-connection-unknown``
    and the other ``role-*`` codes of ``check``); with none attached the role rules judge nothing
    about the host and a persona-only definition answers as before."""
    if sum(x is not None for x in (req.fsm_json, req.document, req.library_name)) != 1:
        raise HTTPException(
            status_code=400,
            detail="give exactly one of fsm_json, document or library_name",
        )
    return await _bounded(
        asyncio.to_thread(_check, get_manager().library, req),
        "validate an FSM",
        LIBRARY_TIMEOUT_DETAIL,
    )


# --- REST API: Steps pipelines (`fsm-llm-monitor --library DIR [--tools DIR]`, plan 6790f902) ---


# DECISION plan-2026-12-17T131134-6790f902/D-003
# A Steps request names a pipeline, cards, text and bounds, and the operator tools by NAME only.
# The tool source, the targets, the allow-list and the library root are the SERVER's
# (`mgr.tools`, `mgr.executable_registry()`, `library_root`), never a request field. Do NOT add a
# path, `tools`, `targets`, `allow` or `catalog` field to a request model (a source-scan test
# holds this), and do NOT call `attach_tools` from a route.
@app.get("/api/pipeline/catalog", dependencies=_GATED)
async def api_pipeline_catalog() -> dict[str, Any]:
    """What a step may pick: ``{agents: [{id, label, group, takes_tools, description}], tools:
    [{name, description, flagged}], tools_available}``. The operator's tools come from
    ``--tools DIR``; a ``flagged`` tool needs approval and a step cannot use it. 404 with no
    library. No model call."""
    library_root("read the Steps catalog")
    mgr = get_manager()
    return await _bounded(
        asyncio.to_thread(lambda: catalog(mgr.executable_registry(), mgr.tools)),
        "read the Steps catalog",
        LIBRARY_TIMEOUT_DETAIL,
    )


@app.post("/api/pipeline", dependencies=_GATED)
async def api_pipeline_save(req: SavePipelineRequest) -> dict[str, Any]:
    """Compile and save a Steps pipeline: ``{name, presets, warnings}``. No model is needed. 400
    for a step or a check that is refused (the text names the step and the agent or tool), 404
    with no library, 409 when the name or a preset name belongs to something that is not a Steps
    pipeline (a pipeline of the same name is replaced)."""
    library_root("save a Steps pipeline")
    mgr = get_manager()
    cards = [card.model_dump() for card in req.cards]
    return await _bounded(
        asyncio.to_thread(mgr.save_pipeline, req.name, req.description, cards),
        "save a Steps pipeline",
        LIBRARY_TIMEOUT_DETAIL,
    )


@app.post("/api/pipeline/run", dependencies=_GATED)
async def api_pipeline_run(req: RunPipelineRequest) -> dict[str, Any]:
    """Start a saved pipeline in the background: ``{instance_id, name, status}``, at once, before
    any model call; poll ``GET /api/pipeline/run/{instance_id}``. 400 for a file that is no Steps
    pipeline, a target or tool that does not resolve, or no model (``model`` or ``LLM_MODEL``), 404
    with no library or no such pipeline, 429 when the running-agents limit is reached."""
    library_root("run a Steps pipeline")
    mgr = get_manager()
    managed = await _bounded(
        asyncio.to_thread(
            mgr.run_pipeline,
            req.name,
            req.request,
            model=req.model,
            seconds=req.seconds,
            max_tokens=req.max_tokens,
        ),
        "run a Steps pipeline",
        LIBRARY_TIMEOUT_DETAIL,
    )
    return {
        "instance_id": managed.instance_id,
        "name": req.name,
        "status": managed.status,
    }


@app.get("/api/pipeline/run/{instance_id}", dependencies=_GATED)
async def api_pipeline_status(instance_id: str) -> dict[str, Any]:
    """The status of a run: ``{instance_id, name, status, steps: [{id, status, reason, answer}],
    answer, error, budget}``, copied from memory (it never waits on a turn). 404 for an unknown
    instance, 400 for an instance that hosts no pipeline run."""
    mgr = get_manager()
    return await _bounded(
        asyncio.to_thread(mgr.pipeline_status, instance_id),
        f"read the status of pipeline run {instance_id}",
        LIBRARY_TIMEOUT_DETAIL,
    )


@app.post("/api/pipeline/run/{instance_id}/cancel", dependencies=_GATED)
async def api_pipeline_cancel(instance_id: str) -> dict[str, Any]:
    """Ask a running pipeline to stop before its next step: ``{instance_id, cancelled}`` (false
    when the run is over or already asked). A model call or tool call in flight is not
    interrupted."""
    mgr = get_manager()
    cancelled = await _bounded(
        asyncio.to_thread(mgr.cancel_pipeline, instance_id),
        f"cancel pipeline run {instance_id}",
        LIBRARY_TIMEOUT_DETAIL,
    )
    return {"instance_id": instance_id, "cancelled": cancelled}


@app.get("/api/pipeline/{name}", dependencies=_GATED)
async def api_pipeline_open(name: str) -> dict[str, Any]:
    """The cards of a saved Steps pipeline, to edit: ``{name, description, cards: [{id, agent,
    task, tools}]}``. 400 for an FSM the Steps compiler did not write, 404 for no library or no
    such name."""
    library_root("open a Steps pipeline")
    mgr = get_manager()
    return await _bounded(
        asyncio.to_thread(mgr.open_pipeline, name),
        "open a Steps pipeline",
        LIBRARY_TIMEOUT_DETAIL,
    )
