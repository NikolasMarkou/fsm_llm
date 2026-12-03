"""The replies of the Knowledge routes (``fsm-llm-monitor --okf DIR --skills DIR``).

Pure functions over the layer packages ``fsm_llm.okf`` and ``fsm_llm.skills``: no route,
no state (the ``eventlog.py`` and ``design_wire.py`` pattern). Each takes the configured
root (never a path from a request) and a bundle name, a concept id, a skill folder or a
path relative to it, which the package rules check before any file is read
(``okf.bundle_path``, ``okf.read_concept_file``, ``skills.read_skill_file``). A refusal is
the package's ``OKFError`` or ``SkillError`` with ``details["code"]``, mapped to a status
by ``server.support._raise_http``.

The editor ``text`` is the stored file exactly (D-002 of plan f6945fe6); every field
shown as a view is control-stripped here (D-017) and escaped again by the page, a
non-string frontmatter value is one capped line of JSON. Lists are capped at
``MAX_KNOWLEDGE_LISTED`` or ``MAX_KNOWLEDGE_ROWS`` with a ``truncated`` flag. Every call
loads the bundle or the skills root again (no cache, bounded by the package limits).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fsm_llm.constants import SKILL_MAX_FRONTMATTER_BYTES, SKILL_MAX_YAML_DEPTH
from fsm_llm.core.definitions import OKFError
from fsm_llm.frontmatter import load_yaml, split_frontmatter
from fsm_llm.okf import (
    OKFBundle,
    OKFConcept,
    bundle_path,
    check_bundle,
    check_concept_text,
    incomplete_note,
    list_bundles,
    load_bundle,
    parse_concept_text,
    read_concept_file,
)
from fsm_llm.skills import (
    SkillError,
    SkillLimits,
    check_skill_file,
    load_skills,
    parse_skill_text,
    read_skill_file,
    skipped_note,
)
from fsm_llm.skills import incomplete_note as skills_incomplete_note
from fsm_llm.skills.catalog import _SKILL_MD, _candidates
from fsm_llm.text import capped_line, strip_unsafe_text

from .constants import (
    MAX_KNOWLEDGE_LISTED,
    MAX_KNOWLEDGE_ROWS,
    MAX_KNOWLEDGE_VALUE_CHARS,
)

__all__ = [
    "okf_bundles",
    "okf_concept",
    "okf_overview",
    "skill_detail",
    "skill_file",
    "skills_list",
]


# --- Shared view helpers ---


def _value(value: Any) -> str | None:
    """A value as one display line: a string control-stripped, anything else as JSON,
    both cut at ``MAX_KNOWLEDGE_VALUE_CHARS``; ``None`` stays ``None``."""
    if value is None:
        return None
    if not isinstance(value, str):
        try:
            value = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):  # a key JSON cannot hold
            value = str(value)
    return capped_line(value, MAX_KNOWLEDGE_VALUE_CHARS)


def _rows(items: list[Any]) -> tuple[list[Any], bool]:
    """``(the first MAX_KNOWLEDGE_ROWS items, whether more were cut)``."""
    return items[:MAX_KNOWLEDGE_ROWS], len(items) > MAX_KNOWLEDGE_ROWS


def _issue_rows(issues: list[Any]) -> tuple[list[dict[str, Any]], bool]:
    """The issues as dicts (their fields are stripped and capped by their models)."""
    shown, cut = _rows(issues)
    return [issue.model_dump(mode="json") for issue in shown], cut


def _frontmatter_rows(raw: str | None) -> list[dict[str, Any]]:
    """``[{key, value}]`` of a frontmatter block through the one YAML seam (its
    problems are the parser's issues, not repeated here)."""
    if raw is None:
        return []
    data = load_yaml(
        raw,
        lambda *_: None,
        max_bytes=SKILL_MAX_FRONTMATTER_BYTES,
        max_depth=SKILL_MAX_YAML_DEPTH,
    )
    rows = [
        {"key": _value(str(key)), "value": _value(item)} for key, item in data.items()
    ]
    return _rows(rows)[0]


# --- OKF ---


def _not_found_bundle() -> OKFError:
    return OKFError("no such bundle or concept", details={"code": "not_found"})


def _bundle_dir(root: Path, name: str) -> Path:
    """The existing bundle folder *name* (``bundle_path`` checks the name and that no
    link is on the way)."""
    path = bundle_path(root, name)
    if not path.is_dir():
        raise _not_found_bundle()
    return path


def _load(path: Path) -> OKFBundle:
    bundle = load_bundle(path)
    if bundle.root != path:  # the folder became a link between the check and the load
        raise OKFError(
            "the target is a link, a special file or not where it should be",
            details={"code": "unsafe_path"},
        )
    return bundle


def okf_bundles(root: Path) -> dict[str, Any]:
    """``{bundles: [{name}], skipped}``: the bundle folders of *root*
    (``okf.list_bundles``); a missing root lists nothing."""
    if not root.is_dir():
        return {"bundles": [], "skipped": 0}
    names, skipped = list_bundles(root, limit=MAX_KNOWLEDGE_LISTED)
    return {"bundles": [{"name": name} for name in names], "skipped": skipped}


def _concept_row(concept: OKFConcept) -> dict[str, Any]:
    return {
        "id": concept.id,
        "type": strip_unsafe_text(concept.type),
        "title": concept.display_title,
        "flags": concept.flags(),
        "trust": concept.trust.value,
    }


def okf_overview(
    root: Path, name: str, *, type: str | None = None, query: str | None = None
) -> dict[str, Any]:
    """The overview of bundle *name*: one ``load_bundle`` and ``check_bundle``.

    Interface contract: ``{name, okf_version, index_text, incomplete, count, types,
    reserved, concepts: [{id, type, title, flags, trust}], truncated, issues,
    issues_truncated}``. ``concepts`` are in id order, or best first for a *query*
    (``OKFBundle.search``), deprecated ones included, filtered by *type*
    (case-insensitive) and cut at ``MAX_KNOWLEDGE_ROWS``; ``types`` are the types
    present; ``reserved`` names the ``index`` and ``log`` files at the bundle root
    (opened view-only); ``incomplete`` is the fixed note or ``None``."""
    path = _bundle_dir(root, name)
    bundle = _load(path)
    issues = check_bundle(bundle)
    if query:
        hits = bundle.search(query, limit=max(len(bundle), 1), include_deprecated=True)
        wanted = type.strip().casefold() if type else None
        concepts = [
            concept
            for concept, _ in hits
            if wanted is None or concept.type.casefold() == wanted
        ]
    else:
        concepts = bundle.list(type=type or None, include_deprecated=True)
    shown, cut = _rows(concepts)
    issue_rows, issues_cut = _issue_rows(issues)
    types = sorted({strip_unsafe_text(c.type) for c in bundle if c.type.strip()})
    return {
        "name": name,
        "okf_version": _value(bundle.okf_version),
        "index_text": bundle.index_text,
        "incomplete": incomplete_note(bundle) or None,
        "count": len(bundle),
        "types": _rows(types)[0],
        "reserved": [s for s in ("index", "log") if os.path.lexists(path / f"{s}.md")],
        "concepts": [_concept_row(concept) for concept in shown],
        "truncated": cut,
        "issues": issue_rows,
        "issues_truncated": issues_cut,
    }


def _concept_view(concept: OKFConcept) -> dict[str, Any]:
    """The rendered fields of a parsed concept, each control-stripped (D-017)."""
    extra = [
        {"key": _value(key), "value": _value(item)}
        for key, item in concept.extra.items()
    ]
    return {
        "title": concept.display_title,
        "type": strip_unsafe_text(concept.type),
        "description": _value(concept.description),
        "status": _value(concept.status),
        "resource": _value(concept.resource),
        "stale_after": _value(concept.stale_after),
        "trust": concept.trust.value,
        "flags": concept.flags(),
        "tags": _rows([_value(tag) for tag in concept.tags])[0],
        "sources": _rows([_value(source) for source in concept.sources])[0],
        "verified": _rows([_value(entry) for entry in concept.verified])[0],
        "generated": _value(concept.generated),
        "extra": _rows(extra)[0],
        "body": strip_unsafe_text(concept.body, multiline=True),
    }


def _link_rows(bundle: OKFBundle, ids: list[str]) -> list[dict[str, Any]]:
    rows = []
    for cid in _rows(ids)[0]:
        concept = bundle.get(cid)
        rows.append({"id": cid, "title": concept.display_title if concept else cid})
    return rows


def okf_concept(root: Path, name: str, concept_id: str) -> dict[str, Any]:
    """One concept file of bundle *name*, for the viewer and the editor.

    Interface contract: ``{bundle, id, text, digest, editable, reason, view, issues,
    issues_truncated, outgoing: [{id, title}], backlinks: [{id, title}]}``. ``text``,
    ``digest``, ``editable`` and ``reason`` are ``okf.read_concept_file`` (the stored
    bytes; ``index`` and ``log`` are read with reason ``reserved``); ``view`` is
    ``parse_concept_text`` of that SAME text, stripped; ``issues`` are
    ``check_concept_text`` of it (none for a reserved file); the links come from the
    loaded bundle (none for a reserved file). Refusals: those of the reader."""
    path = _bundle_dir(root, name)
    stored = read_concept_file(path, concept_id)
    reserved = stored["reason"] == "reserved"
    concept, _ = parse_concept_text(concept_id, stored["text"])
    issues = [] if reserved else check_concept_text(concept_id, stored["text"])
    issue_rows, issues_cut = _issue_rows(issues)
    outgoing: list[dict[str, Any]] = []
    backlinks: list[dict[str, Any]] = []
    if not reserved:
        bundle = _load(path)
        outgoing = _link_rows(bundle, bundle.outgoing(concept_id))
        backlinks = _link_rows(bundle, bundle.backlinks(concept_id))
    return {
        "bundle": name,
        "id": concept_id,
        **stored,
        "view": _concept_view(concept),
        "issues": issue_rows,
        "issues_truncated": issues_cut,
        "outgoing": outgoing,
        "backlinks": backlinks,
    }


# --- Agent Skills ---


def _skill_folders(root: Path) -> tuple[list[tuple[str, Path]], int]:
    """``([(folder, directory)], hidden)``: the folders the skill loader reads (its own
    ``_candidates`` rule, so a folder whose ``SKILL.md`` does not load is still listed to
    be opened and fixed); a name with control or format characters is counted in
    ``hidden`` (no reader takes it)."""
    found = _candidates(root, SkillLimits(), [])
    shown = [
        (folder, path) for folder, path in found if strip_unsafe_text(folder) == folder
    ]
    return shown, len(found) - len(shown)


def _belongs(issue: Any, folder: str) -> bool:
    path = issue.path or ""
    return path == folder or path.startswith(f"{folder}/")


def _editable(root: Path, folder: str) -> tuple[bool, str | None]:
    """Whether the ``SKILL.md`` of *folder* opens editable, as the reader says."""
    try:
        stored = read_skill_file(root, folder, _SKILL_MD)
    except SkillError as refused:
        return False, str(refused)
    return stored["editable"], stored["reason"]


def skills_list(root: Path) -> dict[str, Any]:
    """The skills of *root*: one ``load_skills`` (a missing root lists nothing).

    Interface contract: ``{skills: [{folder, name, description, errors, warnings,
    editable, reason}], truncated, hidden, incomplete, skipped, issues,
    issues_truncated}``. One row per folder the loader reads, in its order, cut at
    ``MAX_KNOWLEDGE_LISTED``; ``name`` and ``description`` are ``None`` for a folder
    whose ``SKILL.md`` did not load (its errors say why); ``errors`` and ``warnings``
    count the loader's issues of that folder; ``editable`` and ``reason`` are those of
    opening its ``SKILL.md``. ``incomplete`` and ``skipped`` are the fixed notes or
    ``None``; ``issues`` are the loader's issues of no listed folder."""
    if not root.is_dir():
        return {
            "skills": [],
            "truncated": False,
            "hidden": 0,
            "incomplete": None,
            "skipped": None,
            "issues": [],
            "issues_truncated": False,
        }
    catalog = load_skills(root)
    by_dir = {skill.directory: skill for skill in catalog}
    folders, hidden = _skill_folders(root)
    listed = folders[:MAX_KNOWLEDGE_LISTED]
    rows = []
    for folder, directory in listed:
        skill = by_dir.get(directory)
        mine = [issue for issue in catalog.issues if _belongs(issue, folder)]
        editable, reason = _editable(root, folder)
        rows.append(
            {
                "folder": folder,
                "name": skill.name if skill else None,
                "description": _value(skill.description) if skill else None,
                "errors": sum(issue.severity == "error" for issue in mine),
                "warnings": sum(issue.severity == "warning" for issue in mine),
                "editable": editable,
                "reason": reason,
            }
        )
    rest = [
        issue
        for issue in catalog.issues
        if not any(_belongs(issue, folder) for folder, _ in listed)
    ]
    issue_rows, issues_cut = _issue_rows(rest)
    return {
        "skills": rows,
        "truncated": len(folders) > MAX_KNOWLEDGE_LISTED,
        "hidden": hidden,
        "incomplete": skills_incomplete_note(catalog) or None,
        "skipped": skipped_note(catalog) or None,
        "issues": issue_rows,
        "issues_truncated": issues_cut,
    }


def skill_detail(root: Path, folder: str) -> dict[str, Any]:
    """One skill, for the viewer and the ``SKILL.md`` editor.

    Interface contract: ``{folder, name, description, text, digest, editable, reason,
    frontmatter: [{key, value}], body, files, files_truncated, issues,
    issues_truncated}``. ``text``, ``digest``, ``editable`` and ``reason`` are
    ``skills.read_skill_file`` of ``SKILL.md`` (the stored bytes); ``frontmatter``,
    ``body``, ``name`` and ``description`` are read from that SAME text (stripped;
    ``allowed-tools`` is a claim, reported and never enforced); ``files`` are the
    resource paths the loader lists (``SkillCatalog.files_under``); ``issues`` are
    ``check_skill_file`` of the text (a save would be refused on an error) and the
    loader's other issues of the folder. Refusals: those of the reader."""
    stored = read_skill_file(root, folder, _SKILL_MD)
    text = stored["text"]
    raw, body, _ = split_frontmatter(text)
    parsed, _ = parse_skill_text(text, folder)
    catalog = load_skills(root)
    directory = root if os.path.lexists(root / _SKILL_MD) else (root / folder).resolve()
    loaded = next((s for s in catalog if s.directory == directory), None)
    files = list(catalog.files_under(loaded.name, "")) if loaded else []
    issues = check_skill_file(folder, _SKILL_MD, text)
    codes = {issue.code for issue in issues}
    issues += [
        issue
        for issue in catalog.issues
        if _belongs(issue, folder) and issue.code not in codes
    ]
    shown_files, files_cut = _rows(files)
    issue_rows, issues_cut = _issue_rows(issues)
    return {
        "folder": folder,
        "name": parsed.name if parsed else None,
        "description": _value(parsed.description) if parsed else None,
        **stored,
        "frontmatter": _frontmatter_rows(raw),
        "body": strip_unsafe_text(body, multiline=True),
        "files": shown_files,
        "files_truncated": files_cut,
        "issues": issue_rows,
        "issues_truncated": issues_cut,
    }


def skill_file(root: Path, folder: str, path: str) -> dict[str, Any]:
    """One file of a skill (``SKILL.md`` or a resource): ``{folder, path, text, digest,
    editable, reason}`` from ``skills.read_skill_file`` (the stored bytes). Refusals:
    those of the reader."""
    return {"folder": folder, "path": path, **read_skill_file(root, folder, path)}
