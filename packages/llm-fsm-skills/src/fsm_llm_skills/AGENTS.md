# fsm_llm_skills

Path: `packages/llm-fsm-skills/src/fsm_llm_skills` (distribution `llm-fsm-skills`, released with `llm-fsm` at the same version)
Purpose: The format layer for Agent Skills folders (the agentskills.io format, unversioned and mutable): a tolerant parser, a bounded loader and catalog, confined reads, the one writer of skill files and the `fsm-llm-skills` CLI.

## Scope

- In: reading folders that hold a `SKILL.md` (YAML frontmatter plus a markdown body), editing one file of such a folder, the CLI.
- Out: the monitor's Knowledge page, YAML parsing (`fsm_llm/frontmatter.py`).
- `fsm_llm` never imports this package. The file-format modules import no `fsm_llm_okf`, `llm`, engine or agents module (`.importlinter`); only `agent_tools.py` sits on `fsm_llm.agents`. Skill text reaches a model only as tool output under `SKILL_UNTRUSTED_LABEL`, never as a tool description, `instructions`, a persona or a state instruction, and nothing in a skill folder is executed.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`) |
| `errors.py` | `SkillError` |
| `agent_tools.py` | The tools an agent gets: `create_skill_tools` (`skill_list`, `skill_load`, `skill_read`, all read-only) |
| `catalog.py` | `parse_skill_text`, `load_skills`, `SkillCatalog` (`get`, `closest`, `files_under`, `render_catalog`, `read_body`, `read_resource`, `incomplete`), `AgentSkill`, `SkillIssue`, `SkillLimits`, `incomplete_note`, `skipped_note`, the confinement helpers |
| `editing.py` | The one writer: `skill_path`, `create_skill`, `read_skill_file`, `check_skill_file`, `save_skill_file`, `delete_skill_file` |
| `cli.py` | `fsm-llm-skills`: `validate`, `list`, `show` |
| `constants.py` | The `SKILL_*` limits and fixed texts (`SKILL_UNTRUSTED_LABEL`, the notes) |

## Rules

- Skill text is untrusted. It reaches a model only as capped, control-stripped tool output under `SKILL_UNTRUSTED_LABEL`, or in `render_catalog()` output a caller puts in a task string; never as a tool description, `instructions`, a persona or a state instruction.
- `render_catalog` puts the label first, defangs and escapes names and descriptions and closes the block. `read_body` and `read_resource` strip control characters and add no label: the caller labels.
- Nothing in a skill folder is executed, imported or shelled out. `catalog.py` and `editing.py` must not import `subprocess`, `runpy`, `importlib` and the like, or call `exec`, `eval` or `os.system` (an AST test in `tests/test_fsm_llm_agents/test_agent_skills.py` scans for it).
- `allowed-tools` is reported, never enforced and never a grant.
- A path inside a skill passes the one predicate `_path_parts` (no backslash, no empty, `.`, `..` or dot-prefixed segment), then `security.resolve_within` plus a lexical-equality test. Do not widen the predicate to dot entries (`.env`, `.git`) and do not relax equality to containment.
- No symlink inside a skill is followed, and reads go through `fileio.read_bytes` (`O_NOFOLLOW`, regular files only). Only a skill folder directly under a root may be a symlink, and it is then view-only for the editor.
- Discovery is the explicit paths given, one level deep: a root that holds a `SKILL.md`, else its child folders that hold one.
- The catalog holds metadata only: do not add a body field or cache a body. `read_body` re-reads the file, bounded and paged.
- `SkillCatalog.files_under` is the one rule for "files under a directory". Do not re-inline it in a consumer.
- Duplicate names: the earlier root wins, then sorted folder order. The editor mirrors that rule, so a create or a save the loader would skip as a duplicate is refused. Change the two together.
- `editing.py` is the one writer of skill files: no second writer, no YAML dumper, no form editor.
- A save is byte-faithful: the file holds exactly the bytes of the text, with no line-end change and no frontmatter re-dump.
- One module lock holds the digest check and the write or unlink. A create is exclusive, a replace or delete carries the digest of what was read, and there is no overwrite flag.
- A saved `SKILL.md` must parse with no error and declare `name` equal to its folder. `SKILL.md` is never deleted and no function deletes a folder.
- A refusal is a fixed message that never names a path, with a code in `details["code"]`, and leaves the disk unchanged. A fixed note carries codes or a count only, never skill text.
- One YAML loader, `fsm_llm/frontmatter.py`. Do not add a second.

## Failure modes

- Content that is malformed or hostile is a `SkillIssue`, never an exception. An error issue skips that skill (`skipped_note` counts them).
- `SkillError` (an `FSMError`): `load_skills` with no path or a root that is missing or no directory; an unknown skill name; a refused read (`path-refused`, `path-indirect`, `not-regular`, `file-unreadable`, `file-too-large`, `not-text`); a refused edit with a code of `constants.FILE_EDIT_CODES` (`conflict` for a stale digest, `invalid` with `details["issues"]`).
- A spent bound (skill count, deadline, directory scan, resource count) stops the load or cuts the listing and makes `SkillCatalog.incomplete` non-empty.
- CLI: exit 0 ok, 1 failure (`validate`: an error issue, or a warning with `--strict`), 2 usage error, 130 Ctrl-C.
- Named residuals: a file swapped between check and open, hardlinks (not detected), another process writing between the digest check and the replace.

## Testing

- `pytest tests/test_fsm_llm/test_agent_skills.py tests/test_fsm_llm/test_agent_skills_cli.py tests/test_fsm_llm/test_skills_editing.py tests/test_fsm_llm/test_editing_shared_rules.py`
- The agent and monitor sides: `tests/test_fsm_llm_agents/test_agent_skills.py`, `tests/test_fsm_llm_monitor/test_knowledge_routes.py`.
- The fixture folders are under `tests/fixtures/knowledge/skills` (test data). One test against the real home skills directory is opt-in with `FSM_LLM_REAL_SKILLS=1`.
