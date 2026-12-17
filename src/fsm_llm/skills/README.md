# skills

This is `fsm_llm.skills`, the part of the FSM-LLM Python package that reads and edits Agent Skills. An Agent Skill is a folder that holds a `SKILL.md` file (a YAML header called frontmatter, then markdown instructions) and optionally more files, such as scripts or reference notes.

## What it is for

An LLM agent can be given a set of skills and read only the ones it needs. This module loads the short description of each skill up front and reads the long text from disk only when asked (this is called progressive disclosure). Skill folders are written by other people, so their content is treated as untrusted: sizes are bounded, unsafe paths are refused, and nothing in a folder is ever run. The module also lets an editor, such as the FSM-LLM web dashboard, create a skill and save or delete one file of it safely. A command-line tool, `fsm-llm-skills`, validates and browses skill folders.

## How it works

Reading:

```text
        paths (a skills folder, or one skill folder)
                          │
                          ▼
              ┌───────────────────────┐
              │ load_skills           │
              │ find SKILL.md folders │
              └───────────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ parse_skill_text      │   a bad skill becomes a SkillIssue
              │ check the frontmatter │   and is skipped
              └───────────────────────┘
                          │
                          ▼
              ┌───────────────────────┐
              │ SkillCatalog          │
              │ metadata + file names │
              └───────────────────────┘
                          │
                          ▼
         read_body / read_resource, on demand,
         re-read from disk and returned in pages
```

Editing:

```text
         read_skill_file (returns text and a digest)
                          │
                          ▼
                 caller edits the text
                          │
                          ▼
              ┌───────────────────────┐
              │ save_skill_file       │   file changed on disk since
              │ check, compare digest │   the read: refused (conflict)
              └───────────────────────┘
                          │
                          ▼
              atomic write of the exact bytes
```

## Files

- `__init__.py` - the public names of the package.
- `catalog.py` - the parser, the bounded loader, `SkillCatalog` and the confined file reads.
- `editing.py` - the only writer: create a skill, read, check, save and delete one file of it.
- `cli.py` - the `fsm-llm-skills` command with `validate`, `list` and `show`.
- `constants.py` - size and time limits, page sizes, and the fixed texts shown to a model or a CLI user.

## How to use it

From Python:

```python
import tempfile

from fsm_llm.skills import create_skill, load_skills, read_skill_file, save_skill_file

root = tempfile.mkdtemp()
create_skill(root, "pdf-notes")

catalog = load_skills(root)
print(catalog.names)                  # ('pdf-notes',)
page, next_offset, length = catalog.read_body("pdf-notes")
print(catalog.render_catalog())       # block to put into a task string

stored = read_skill_file(root, "pdf-notes", "SKILL.md")
save_skill_file(
    root,
    "pdf-notes",
    "SKILL.md",
    stored["text"] + "\nMore instructions.\n",
    expected_digest=stored["digest"],
)
```

From the shell:

```bash
fsm-llm-skills validate ./skills --strict
fsm-llm-skills list ./skills
fsm-llm-skills show pdf-notes ./skills
fsm-llm-skills show pdf-notes ./skills --file scripts/extract.py --offset 1500
```

## Things to know

- Skills are found one level deep. If the given path holds a `SKILL.md`, it is one skill. Otherwise each child folder that holds one is a skill.
- A skill name is lowercase ASCII letters and digits joined by single hyphens, at most 64 characters. A skill with another name is skipped.
- `description` is required in the frontmatter. `name` defaults to the folder name when loading, but the editor requires `name` to be present and equal to the folder.
- Default limits: 500 skills, 256 KiB per file, 1,000 listed files per skill, 60 seconds per load. A load that hits the skill, file-count or time limit, or cuts a directory or file listing at a scan or depth bound, is marked incomplete (`catalog.incomplete`).
- The 256 KiB limit does not mark a load incomplete. A skill whose `SKILL.md` is over it is skipped with a `skill-md-too-large` error issue, and reading a bundled file over it is refused with `file-too-large`.
- Dot files and dot folders are never listed or read. Symlinks inside a skill are skipped. A symlinked skill folder directly under the root is loaded, but the editor will not write to it.
- Nothing in a skill folder is executed or imported. `allowed-tools` is reported and never enforced.
- `SKILL.md` cannot be deleted through this module, and there is no function that deletes a skill folder.
- Text returned by `read_body` and `read_resource` is cleaned of control characters. `read_skill_file` returns the stored text unchanged, for editing.
- `read_body` and `read_resource` do not add the "untrusted" label. The caller decides how to present the text to a model. `render_catalog()` does add it.
