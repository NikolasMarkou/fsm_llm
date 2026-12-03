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

The writes (step 5) are the package writers (``okf.save_concept_file``,
``skills.save_skill_file`` and their create and delete) with the digest rule of D-004;
a save answers the refreshed document in the shape of its GET. A validate answers the
package check's issues and a bounded line diff against the stored file (D-018).
"""

from __future__ import annotations

import difflib
import json
import os
import re
from collections.abc import Callable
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
    create_bundle,
    delete_concept_file,
    incomplete_note,
    list_bundles,
    load_bundle,
    parse_concept_text,
    read_concept_file,
    save_concept_file,
)
from fsm_llm.skills import (
    SkillError,
    SkillLimits,
    check_skill_file,
    create_skill,
    delete_skill_file,
    load_skills,
    parse_skill_text,
    read_skill_file,
    save_skill_file,
    skill_path,
    skipped_note,
)
from fsm_llm.skills import incomplete_note as skills_incomplete_note
from fsm_llm.skills.catalog import _SKILL_MD, _candidates
from fsm_llm.text import capped_line, strip_unsafe_text

from .constants import (
    MAX_KNOWLEDGE_DIFF_INPUT_LINES,
    MAX_KNOWLEDGE_DIFF_LINES,
    MAX_KNOWLEDGE_DIFF_WORK,
    MAX_KNOWLEDGE_LISTED,
    MAX_KNOWLEDGE_ROWS,
    MAX_KNOWLEDGE_VALUE_CHARS,
)

__all__ = [
    "create_okf_bundle",
    "create_skill_folder",
    "delete_okf_concept",
    "delete_skill_document",
    "okf_bundles",
    "okf_concept",
    "okf_overview",
    "save_okf_concept",
    "save_skill_document",
    "skill_detail",
    "skill_file",
    "skills_list",
    "validate_okf",
    "validate_skill_file",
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
        found = [concept for concept, _ in hits]
    else:
        found = bundle.list(include_deprecated=True)
    # the filter reads the type as the row shows it (control-stripped), never the raw one
    wanted = strip_unsafe_text(type).strip().casefold() if type else None
    concepts = [
        concept
        for concept in found
        if wanted is None or strip_unsafe_text(concept.type).casefold() == wanted
    ]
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
    issues = check_skill_file(folder, _SKILL_MD, text, root=root)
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


# --- Validate, save, create and delete (the write routes) ---

# A stored file the validate diffs as empty: none yet, or a name the check reports itself.
_NOT_STORED = frozenset({"not_found", "bad_name", "reserved"})
_DIFF_KINDS = {"@": "hunk", "+": "add", "-": "del", " ": "ctx"}
_HUNK = re.compile(r"@@ -(\d+)(,\d+)? \+(\d+)(,\d+)? @@")
_DIFF_CONTEXT = 3  # the context lines of `difflib.unified_diff`, kept around the cut


def _code(refused: Exception) -> object:
    details = getattr(refused, "details", None)
    return details.get("code") if isinstance(details, dict) else None


def _stored(read: Callable[[], dict[str, Any]]) -> dict[str, Any] | None:
    """The stored file *read* returns, or ``None`` when there is none to compare with."""
    try:
        return read()
    except (OKFError, SkillError) as refused:
        if _code(refused) in _NOT_STORED:
            return None
        raise


def _lines(text: str) -> list[str]:
    """*text* split after each ``\\n`` (a ``\\r`` stays on its line, so a change of line
    end is a changed line; no other separator splits, unlike ``str.splitlines``)."""
    parts = text.split("\n")
    lines = [f"{part}\n" for part in parts[:-1]]
    return [*lines, parts[-1]] if parts[-1] else lines


def _trimmed(old: list[str], new: list[str]) -> tuple[int, int]:
    """``(head, tail)``: the common leading and trailing lines to leave out of the
    comparison, ``_DIFF_CONTEXT`` lines of each kept as the diff's context."""
    limit = min(len(old), len(new))
    head = 0
    while head < limit and old[head] == new[head]:
        head += 1
    tail = 0
    while tail < limit - head and old[-1 - tail] == new[-1 - tail]:
        tail += 1
    return max(head - _DIFF_CONTEXT, 0), max(tail - _DIFF_CONTEXT, 0)


def _diff(stored: str, edited: str) -> tuple[list[dict[str, str]] | None, bool]:
    """``(rows, omitted)``: the unified diff of *stored* to *edited* as ``{kind, text}``
    rows (``kind`` in ``hunk``, ``add``, ``del``, ``ctx``, then one ``more`` row past
    ``MAX_KNOWLEDGE_DIFF_LINES``), each text one display line, control-stripped (D-017).
    The common head and tail are cut first (hunk line numbers stay those of the whole
    files). ``(None, True)`` over ``MAX_KNOWLEDGE_DIFF_INPUT_LINES`` lines on either side
    or when the lines left on each side multiply past ``MAX_KNOWLEDGE_DIFF_WORK``
    (``difflib`` is quadratic in the worst case, D-018)."""
    old, new = _lines(stored), _lines(edited)
    if max(len(old), len(new)) > MAX_KNOWLEDGE_DIFF_INPUT_LINES:
        return None, True
    head, tail = _trimmed(old, new)
    old, new = old[head : len(old) - tail], new[head : len(new) - tail]
    if len(old) * len(new) > MAX_KNOWLEDGE_DIFF_WORK:
        return None, True
    rows: list[dict[str, str]] = []
    total = 0
    for index, line in enumerate(difflib.unified_diff(old, new, lineterm="")):
        if index < 2:  # the `---` and `+++` file headers
            continue
        total += 1
        if len(rows) < MAX_KNOWLEDGE_DIFF_LINES:
            kind = _DIFF_KINDS[line[0]]
            if kind == "hunk" and head:
                line = _HUNK.sub(
                    lambda m: (
                        f"@@ -{int(m[1]) + head}{m[2] or ''} "
                        f"+{int(m[3]) + head}{m[4] or ''} @@"
                    ),
                    line,
                    count=1,
                )
            shown = line if kind == "hunk" else line[1:]
            shown = shown.removesuffix("\n").removesuffix("\r")
            rows.append(
                {"kind": kind, "text": strip_unsafe_text(shown, multiline=True)}
            )
    if total > len(rows):
        rows.append({"kind": "more", "text": f"and {total - len(rows)} more lines"})
    return rows, False


def _verdict(
    stored: dict[str, Any] | None, text: str, issues: list[Any]
) -> dict[str, Any]:
    """The shared part of a validate reply (``validate_okf``, ``validate_skill_file``)."""
    before = stored["text"] if stored is not None else ""
    diff, omitted = _diff(before, text)
    issue_rows, issues_cut = _issue_rows(issues)
    return {
        "valid": not any(issue.severity == "error" for issue in issues),
        "issues": issue_rows,
        "issues_truncated": issues_cut,
        "exists": stored is not None,
        "stored_digest": stored["digest"] if stored is not None else None,
        "changed": stored is None or before != text,
        "diff": diff,
        "diff_omitted": omitted,
    }


def validate_okf(root: Path, name: str, concept_id: str, text: str) -> dict[str, Any]:
    """The issues and the diff of *text* saved as *concept_id* of bundle *name*; writes
    nothing.

    Interface contract: ``{bundle, id, valid, issues, issues_truncated, exists,
    stored_digest, changed, diff: [{kind, text}] | None, diff_omitted}``. ``issues`` are
    ``okf.check_concept_text`` (``valid`` is no ``error`` among them: the check of a save
    passes, which can still meet ``exists`` or ``conflict``); the diff is against the
    stored file, or against an empty text when there is none (``exists`` false) or the id
    is refused (its issue says why). Refusals: the bundle's (``bad_name``, ``not_found``),
    a stored file that is a link or special file (``unsafe_path``), ``too_large``, ``io``."""
    path = _bundle_dir(root, name)
    stored = _stored(lambda: read_concept_file(path, concept_id))
    issues = check_concept_text(concept_id, text)
    return {"bundle": name, "id": concept_id, **_verdict(stored, text, issues)}


def _make_root(
    root: Path, error: type[OKFError] | type[SkillError], check: Callable[[], Any]
) -> None:
    """Make the configured root on the first create (the ``--library`` rule: a missing
    directory starts and the first write makes it); the root is the flag's, never a
    request's (D-005). *check* is the package's path rule of the new name: it refuses a
    bad name before the root is touched (its ``not_found`` is the missing root itself)."""
    try:
        check()
    except (OKFError, SkillError) as refused:
        if _code(refused) != "not_found":
            raise
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise error(
            "the file system refused the operation", details={"code": "io"}
        ) from exc


def create_okf_bundle(root: Path, name: str) -> dict[str, Any]:
    """Create the empty bundle folder *name* (``okf.create_bundle``, the root made first
    when missing) and answer its overview (the ``okf_overview`` shape). Refusals:
    ``bad_name``, ``unsafe_path``, ``exists``, ``io``."""
    _make_root(root, OKFError, lambda: bundle_path(root, name))
    create_bundle(root, name)
    return okf_overview(root, name)


def save_okf_concept(
    root: Path, name: str, concept_id: str, text: str, expected_digest: str | None
) -> dict[str, Any]:
    """Save *text* as *concept_id* of bundle *name* (``okf.save_concept_file``: a digest
    replaces, ``None`` creates exclusively) and answer the refreshed concept.

    Interface contract: the ``okf_concept`` shape read after the save, plus
    ``saved_digest`` (the digest of what this save wrote; ``digest`` is that of the
    ``text`` answered, equal unless another writer came between). Refusals: those of the
    writer (``invalid`` carries ``details["issues"]``, ``conflict`` and ``exists`` leave
    the disk unchanged)."""
    path = _bundle_dir(root, name)
    saved = save_concept_file(path, concept_id, text, expected_digest=expected_digest)
    return {**okf_concept(root, name, concept_id), "saved_digest": saved}


def delete_okf_concept(
    root: Path, name: str, concept_id: str, expected_digest: str
) -> dict[str, Any]:
    """Delete the file of *concept_id* of bundle *name* when its bytes hash to
    *expected_digest* (``okf.delete_concept_file``): ``{bundle, id, deleted: true}``.
    Refusals: ``conflict``, ``reserved``, ``unsafe_path``, ``not_found``, ``io``."""
    path = _bundle_dir(root, name)
    delete_concept_file(path, concept_id, expected_digest=expected_digest)
    return {"bundle": name, "id": concept_id, "deleted": True}


def _skill_dir(root: Path, folder: str, path: str) -> None:
    """The existing editable skill folder *folder* (``skills.skill_path`` checks the name,
    a root that is one skill and a link), else ``not_found``; for a resource the folder
    must be a skill (its ``SKILL.md`` read by the package rules)."""
    if not skill_path(root, folder).is_dir():
        raise SkillError("no such skill or file", details={"code": "not_found"})
    if path != _SKILL_MD:
        read_skill_file(root, folder, _SKILL_MD)


def validate_skill_file(
    root: Path, folder: str, path: str, text: str
) -> dict[str, Any]:
    """The issues and the diff of *text* saved as *path* of skill *folder*; writes
    nothing.

    Interface contract: ``{folder, path, valid, issues, issues_truncated, exists,
    stored_digest, changed, diff, diff_omitted}`` as for ``validate_okf``, the issues of
    ``skills.check_skill_file``. The folder must be an existing editable skill folder
    (``bad_name``, ``unsafe_path``, ``not_found``)."""
    _skill_dir(root, folder, path)
    stored = _stored(lambda: read_skill_file(root, folder, path))
    issues = check_skill_file(folder, path, text, root=root)
    return {"folder": folder, "path": path, **_verdict(stored, text, issues)}


def create_skill_folder(root: Path, folder: str) -> dict[str, Any]:
    """Create skill *folder* with its template ``SKILL.md`` (``skills.create_skill``, the
    root made first when missing) and answer it in the ``skill_detail`` shape. Refusals:
    ``bad_name``, ``unsafe_path``, ``exists``, ``io``."""
    _make_root(root, SkillError, lambda: skill_path(root, folder))
    create_skill(root, folder)
    return skill_detail(root, folder)


def save_skill_document(
    root: Path, folder: str, path: str, text: str, expected_digest: str | None
) -> dict[str, Any]:
    """Save *text* as *path* of skill *folder* (``skills.save_skill_file``) and answer the
    refreshed document.

    Interface contract: for ``SKILL.md`` the ``skill_detail`` shape plus ``path``, for a
    resource the ``skill_file`` shape; both plus ``saved_digest`` as in
    ``save_okf_concept``. Refusals: those of the writer."""
    saved = save_skill_file(root, folder, path, text, expected_digest=expected_digest)
    if path == _SKILL_MD:
        reply = {**skill_detail(root, folder), "path": path}
    else:
        reply = skill_file(root, folder, path)
    return {**reply, "saved_digest": saved}


def delete_skill_document(
    root: Path, folder: str, path: str, expected_digest: str
) -> dict[str, Any]:
    """Delete resource *path* of skill *folder* (``skills.delete_skill_file``; never
    ``SKILL.md``, never a folder): ``{folder, path, deleted: true}``. Refusals:
    ``reserved``, ``conflict``, ``unsafe_path``, ``not_found``, ``bad_name``, ``io``."""
    delete_skill_file(root, folder, path, expected_digest=expected_digest)
    return {"folder": folder, "path": path, "deleted": True}
