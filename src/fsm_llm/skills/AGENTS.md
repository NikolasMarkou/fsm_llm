# skills

Path: `src/fsm_llm/skills`
Purpose: The Agent Skills format layer of FSM-LLM (`fsm_llm.skills`): tolerant parser, bounded loader and catalog, confined reads, the one writer of skill files, and the `fsm-llm-skills` CLI.

## Scope

- In: reading folders that hold a `SKILL.md` (YAML frontmatter plus markdown body, the agentskills.io format, unversioned and mutable), editing one file of such a folder, the CLI.
- Out: the model-facing tools `skill_list`, `skill_load`, `skill_read` (`src/fsm_llm/agents/agent_skills.py`), the monitor's Knowledge page (`src/fsm_llm/monitor/knowledge.py`), YAML parsing itself (`src/fsm_llm/frontmatter.py`), `SkillError` (defined in `src/fsm_llm/core/definitions/errors.py`, re-exported here), `SKILL_DEFANG` and `FILE_EDIT_CODES` (in `src/fsm_llm/constants.py`).
- A layer package: ships with the core, needs no extra. `import fsm_llm` does not load it; import it by name.

## Architecture

```mermaid
flowchart TD
    roots[paths] --> open[_open_roots: resolve, must be dirs]
    open --> cand[_candidates: root with SKILL.md, else child dirs with one]
    cand --> read[_read_file: confined, regular, bounded]
    read --> parse[parse_skill_text: AgentSkill or None + issues]
    parse --> list[_list_resources: non-dot regular files, bounded walk]
    list --> cat[SkillCatalog: metadata only]
    cat --> body[read_body / read_resource: re-read, stripped, paged]
    cat --> render[render_catalog: labelled, escaped block]

    subgraph edit[editing.py]
        sp[skill_path / _editable_dir] --> parts[_parts: loader-listed path]
        parts --> chk[check_skill_file]
        chk --> lock[_LOCK: target check, name claim, digest]
        lock --> write[fileio._save_stored -> fileio.atomic_write]
    end
```

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | The one import surface, static `__all__` | Private names are imported from the defining module |
| `catalog.py` | Parser, `load_skills`, `SkillCatalog`, confinement helpers | Anchors D-022, D-023, D-024, D-025 (plan 4c2042f3), D-003 (plan 93d78536). `editing.py` and `monitor/knowledge.py` import some of its private names (`_candidates`, `_SKILL_MD`, ...) |
| `editing.py` | The one writer of skill files | Anchors D-001, D-002, D-004 (plan f6945fe6). Delegates shared editor rules to private helpers in `fsm_llm.fileio` |
| `cli.py` | `fsm-llm-skills` (`fsm_llm.skills.cli:main_cli` in `pyproject.toml`) | Uses `fsm_llm.cli_support`; imports only `catalog` from this package besides `constants` |
| `constants.py` | `SKILL_*` limits and fixed texts | Read by this package, `agents/agent_skills.py` and the monitor |

## Public interface

Exported from `fsm_llm.skills`:

- `load_skills(path_or_paths: str | PathLike | Iterable[str | PathLike], *, limits: SkillLimits | None = None) -> SkillCatalog`. Raises `SkillError` only for caller misuse (no path, missing or non-directory root).
- `parse_skill_text(text: str, folder_name: str, *, directory: Path | None = None, skill_md: str = "SKILL.md", resources: tuple[str, ...] = ()) -> tuple[AgentSkill | None, list[SkillIssue]]`. Pure, never raises on content.
- `SkillCatalog(skills, *, issues=(), max_file_bytes=SKILL_MAX_FILE_BYTES)`:
  - `len`, iteration, `in`, `names`, `issues`, `incomplete` (tuple of stop codes), `get(name) -> AgentSkill | None`, `closest(name, n=5) -> list[str]`.
  - `files_under(name, path) -> tuple[str, ...]` (`""` is all files; the one prefix rule for listing a directory).
  - `render_catalog(*, max_items=50, description_chars=250) -> str`.
  - `read_body(name, offset=0, *, size=1500) -> tuple[str, int | None, int]` (page, next offset or `None`, length).
  - `read_resource(name, path, offset=0, *, size=1500)`: same tuple; normalizes `\r\n` and `\r` to `\n`; refuses NUL and non-UTF-8.
- `incomplete_note(catalog) -> str`, `skipped_note(catalog) -> str`: fixed notes, `""` when nothing to say.
- `skill_path(root, folder: str) -> Path`: path of an editable skill folder (need not exist).
- `create_skill(root, folder: str) -> Path`: exclusive `os.mkdir` plus a template `SKILL.md`.
- `read_skill_file(root, folder: str, path: str) -> dict`: keys `text`, `digest` (sha256 hex of stored bytes), `editable`, `reason`.
- `check_skill_file(folder: str, path: str, text: str, *, root=None) -> list[SkillIssue]`: never raises; file system is touched only when `root` is given.
- `save_skill_file(root, folder: str, path: str, text: str, *, expected_digest: str | None) -> str`: returns the new digest. `None` creates exclusively; a digest replaces.
- `delete_skill_file(root, folder: str, path: str, *, expected_digest: str) -> None`: resources only.
- `SkillError`, `AgentSkill`, `SkillIssue`, `SkillLimits`.

CLI (`cli.main(argv: Sequence[str] | None = None) -> int`):

```bash
fsm-llm-skills validate PATH [PATH ...] [--strict] [--max-seconds S]
fsm-llm-skills list PATH [PATH ...] [--max-seconds S]
fsm-llm-skills show NAME PATH [PATH ...] [--file RELPATH] [--offset N] [--max-seconds S]
```

Exit codes: 0 ok, 1 failure (for `validate`: any error issue, or any warning with `--strict`), 2 usage, 130 Ctrl-C. `show --file` on a directory prints the file list under it.

## Data shapes

- `AgentSkill` (frozen pydantic, strings control-stripped): `name`, `description`, `directory`, `skill_md`, `license`, `compatibility`, `metadata: dict[str, str]`, `allowed_tools: tuple[str, ...]`, `extra_keys`, `line_count`, `resources` (sorted relative paths, without the top-level `SKILL.md`). There is no body field.
- `SkillIssue` (frozen): `severity` (`error`, `warning`, `info`), `code`, `message`, `path`. Message and path are stripped and cut at 300 characters.
- `SkillLimits` (frozen): `max_skills=500`, `max_file_bytes=262_144`, `max_resources_per_skill=1_000`, `max_seconds=60.0`.
- Stop codes (`catalog.INCOMPLETE_CODES`): `max-skills`, `load-deadline`, `dir-truncated`, `resources-truncated`.
- Recognized frontmatter keys: `name`, `description`, `license`, `compatibility`, `metadata`, `allowed-tools`. Others give a `key-unknown` warning.
- Parse errors that skip a skill: missing or bad frontmatter, missing or non-string `description`, a name not matching `[a-z0-9]+(?:-[a-z0-9]+)*` or over 64 characters.
- Frontmatter bounds: 16,384 bytes, YAML depth 64. Resource walk depth: `SKILL_MAX_DEPTH = 8`.
- Edit refusal codes, in `SkillError.details["code"]`: `bad_name`, `invalid`, `unsafe_path`, `reserved`, `too_large`, `not_text`, `exists`, `not_found`, `conflict`, `io` (`fsm_llm.constants.FILE_EDIT_CODES`).
- Read refusal codes, in `details["code"]`: `path-refused`, `path-indirect`, `not-regular`, `file-unreadable`, `file-too-large`, `not-text`. An unknown skill name raises `SkillError("unknown skill")` with no code.

## Invariants and constraints

- Nothing in a skill folder is executed, imported or shelled out (D-025). `catalog.py` and `editing.py` must not import `subprocess`, `runpy`, `importlib`, `shlex`, `ctypes`, `multiprocessing` or `pty`, or call `exec`, `eval`, `compile`, `os.system`, `os.popen`, `os.exec*`, `os.spawn*`. An AST test in `tests/test_fsm_llm_agents/test_agent_skills.py` scans for this. `allowed-tools` is never enforced or granted.
- The catalog keeps no body text and no body cache (D-022). `read_body` re-reads the file.
- `_path_parts` is the one path predicate for listing and reading: 1 to 300 characters, unchanged by `strip_unsafe_text`, no backslash, no empty, `.`, `..` or dot-prefixed segment (D-024). Do not widen it.
- No symlink inside a skill is followed. `_confined` requires `resolve_within(...)` to equal the lexical path, and reads go through `fileio.read_bytes` (D-023). Only a skill directory directly under a root may be a symlink, and it is view-only for `editing`.
- The listing also skips `node_modules` and `__pycache__`.
- Duplicate skill names: the earlier root wins, then sorted folder order. `editing._claimed_earlier` mirrors this, so a create or a `SKILL.md` save that the loader would skip as a duplicate is refused. Change the two together.
- `editing.py` is the only writer of skill files (D-001). No second writer, no YAML dumper, no form editor.
- Saves are byte-faithful: the file holds exactly `text.encode("utf-8")`; no line-end normalization, BOM removal or frontmatter re-dump; a replace keeps permission bits (D-002).
- One module lock (`editing._LOCK`) covers the digest check and the write or unlink of every create, save and delete (D-004). No overwrite flag. Another process writing between check and replace is a known residual.
- A saved `SKILL.md` must parse with no error and declare `name` equal to its folder (`name-missing` and `name-dir-mismatch` are errors in `check_skill_file`).
- `SKILL.md` is never deleted, a case variant of it is `reserved`, and no function deletes a folder.
- A resource of a folder with no regular `SKILL.md` is `not_found` for read, save and delete.
- Edit refusal messages are fixed and never name a path; a refusal leaves the disk as it was.
- Skill text is untrusted. `render_catalog` puts `SKILL_UNTRUSTED_LABEL` first, defangs with `SKILL_DEFANG` and HTML-escapes names and descriptions, and ends the block with `SKILL_CATALOG_END`. `read_body` and `read_resource` strip control characters but add no label. Skill text must never become a tool description, `instructions`, persona or state instruction.
- Fixed notes carry issue codes or a count only, never issue messages, paths or skill text.

## Dependencies

- Internal: `fsm_llm.constants` (`SKILL_DEFANG`, `FILE_EDIT_CODES`, CLI exit codes), `fsm_llm.core.definitions` (`SkillError`), `fsm_llm.frontmatter` (`split_frontmatter`, `load_yaml`, `Note`, `SURROGATE_RE`), `fsm_llm.fileio` (`read_bytes`, `atomic_write`, private editor helpers), `fsm_llm.security` (`resolve_within`), `fsm_llm.text` (stripping, capping, paging, issue caps, `_lookalike_taken`), `fsm_llm.cli_support` (CLI skeleton, `report_issues`).
- External: pydantic. PyYAML is used only through `fsm_llm.frontmatter`.
- Forbidden by `.importlinter`: no import of `fsm_llm.okf`, `fsm_llm.llm`, the engine or any subpackage.
- Consumers: `fsm_llm.agents.agent_skills`, `fsm_llm.monitor` (`knowledge.py`, and `definitions.py` for `fsm_llm.skills.constants`).

## Failure modes

- Malformed or hostile content: a `SkillIssue`, never an exception. An error issue skips that skill; `skipped_note` counts them.
- A spent load or listing bound (skill count, deadline, directory scan, resource count or depth): the load stops or the listing is cut, `SkillCatalog.incomplete` is non-empty. `max_file_bytes` is not one of them: an oversize `SKILL.md` is a `skill-md-too-large` error that skips the skill (not in `INCOMPLETE_CODES`), and an oversize resource read raises with `file-too-large`.
- Non-UTF-8 `SKILL.md`: loaded with replacement characters and a `not-utf8` warning. `read_skill_file` returns it view-only.
- Refused read: `SkillError` with a fixed message and the code in `details`.
- Refused edit: `SkillError` with a `FILE_EDIT_CODES` code; `invalid` carries `details["issues"]`. A stale digest is `conflict`.
- CLI: `SkillError` or `OSError` is one stderr line and exit 1, no traceback.
- Residuals named in the code: TOCTOU on reads (`O_NOFOLLOW` guards the last path part only), hardlinks are not detected, and a skill at the loader's caps may not list a newly saved file.

## Working here

- Read the `# DECISION` anchors next to the code you change; they state what not to do. Keep the anchor lines when moving code.
- A new public name goes in the defining module's `__all__` and in `__init__.py`'s import and `__all__`; then run `make api-snapshot` from the repo root and review the diff.
- New limits and fixed texts go in `constants.py` with the `SKILL_` prefix.
- A new loader issue with a fixed message goes in `catalog._MESSAGES`, and in `catalog._ERROR_CODES` if it is an error. A new edit refusal code must first exist in `fsm_llm.constants.FILE_EDIT_CODES`, which is shared.
- Tests, run from the repo root with the project venv:

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_agent_skills.py tests/test_fsm_llm/test_agent_skills_cli.py tests/test_fsm_llm/test_skills_editing.py tests/test_fsm_llm/test_editing_shared_rules.py
.venv/bin/python -m pytest tests/test_fsm_llm_agents/test_agent_skills.py tests/test_fsm_llm_monitor/test_knowledge_routes.py
make lint-imports
```

- One test against the real home skills directory is opt-in with `FSM_LLM_REAL_SKILLS=1`.
- No emoji and no em dash in text written here.
