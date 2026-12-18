# okf

`fsm_llm.okf` (the directory `src/fsm_llm/okf/`) reads, checks, searches, writes and edits Open Knowledge Format (OKF) bundles. A bundle is a folder of markdown files, each starting with a YAML frontmatter block (a small header of keys and values between `---` lines).

## What it is for

It lets fsm-llm use a folder of notes as a knowledge base. Each markdown file is one "concept", and its id is its path without `.md` (so `guides/returns.md` is `guides/returns`). Bundles often come from someone else, so the code treats all their text as untrusted: a malformed file becomes an issue in a list instead of an exception, loading a bundle is bounded in size and time, and nothing a file names is executed. The package has no LLM code. Agent tools, the plain-FSM handler and the monitor's Knowledge page are built on top of it from other packages.

The implemented format is OKF v0.2, which is pre-1.0 and can still change.

## How it works

```text
          bundle folder (*.md files)        memory entries (dicts)
                     │                               │
                     ▼                               ▼
           ┌───────────────────┐           ┌───────────────────┐
           │ loader.py         │           │ memory_export.py  │
           │ bounded walk,     │           │ entries to        │
           │ parser.py per file│           │ concepts          │
           └───────────────────┘           └───────────────────┘
                     │                               │
                     └───────────────┬───────────────┘
                                     ▼
                           ┌───────────────────┐
                           │ OKFBundle         │
                           │ concepts, issues, │
                           │ links, search     │
                           └───────────────────┘
                                     │
                   ┌─────────────────┴─────────────────┐
                   ▼                                   ▼
           ┌───────────────┐                   ┌───────────────┐
           │ checker.py    │                   │ writer.py     │
           │ list of       │                   │ bundle back   │
           │ issues        │                   │ to a folder   │
           └───────────────┘                   └───────────────┘
```

`editing.py` is a separate path for editors. It reads and saves the exact bytes of one file, and refuses a save if the file changed since it was read.

## Files

- `__init__.py` - the public import surface (static `__all__`).
- `models.py` - `OKFConcept`, `OKFIssue`, `OKFLimits`, `TrustTier`, the timestamp parser.
- `parser.py` - turns the text of one file into a concept plus a list of issues.
- `links.py` - the rule for a safe concept id, and markdown link reading and resolution.
- `bundle.py` - `OKFBundle`: concepts by id, the link graph, backlinks, lexical search.
- `loader.py` - `load_bundle`: walks a folder within file, byte, depth and time limits.
- `checker.py` - `check_bundle`: conformance checks, returned as issues.
- `writer.py` - `write_bundle`: renders concepts to files and writes each one atomically.
- `editing.py` - create a bundle folder; read, check, save and delete one concept file.
- `memory_export.py` - `bundle_from_memory_entries`: builds a bundle from memory entries.
- `reading.py` - body paging and "did you mean" ids, shared by the CLI and agent tools.
- `cli.py` - the `fsm-llm-okf` command.
- `constants.py` - size, count, depth and time limits, and fixed texts.

## How to use it

From Python:

```python
from fsm_llm.okf import (
    OKFBundle, OKFConcept, check_bundle, load_bundle,
    read_concept_file, save_concept_file, write_bundle,
)
from pathlib import Path

root = Path("kb").resolve()
concept = OKFConcept(
    id="guides/returns",
    type="Guide",
    title="Returns policy",
    body="Items can be returned within 30 days.",
)
write_bundle(OKFBundle([concept]), root)  # also writes kb/index.md; a rerun needs overwrite=True

bundle = load_bundle(root)
for found, score in bundle.search("returns policy"):
    print(found.id, round(score, 2))
print(check_bundle(bundle))  # [] when nothing is wrong

stored = read_concept_file(root, "guides/returns")
save_concept_file(
    root,
    "guides/returns",
    stored["text"].replace("30", "60"),
    expected_digest=stored["digest"],
)
```

From the shell:

```bash
fsm-llm-okf validate kb --strict
fsm-llm-okf list kb --type Guide
fsm-llm-okf show kb guides/returns
fsm-llm-okf search kb "returns policy" --limit 3
fsm-llm-okf export memory.json out_dir --overwrite
```

`export` expects a JSON object with an `entries` list of objects, each with `text` and optionally `id` and `metadata`.

## Things to know

- `type` is the one required frontmatter key. A file without it still loads, with an error issue.
- `index.md` and `log.md` (any case, any folder) are reserved by the format and are never concepts.
- Symlinks are skipped. Hardlinks are not detected.
- Default limits: 5,000 files, 256 KiB per file, 32 MiB per bundle, depth 16, 120 seconds per load, 16 KiB per frontmatter block. A load that hits a stopping limit keeps what it read and reports it in `bundle.incomplete`.
- Search is lexical (word matching on title, tags, description, id and body), not semantic. Links are read only from markdown `[text](path.md)` forms.
- The trust tier (`unverified`, `machine-confirmed`, `human-reviewed`) is only what the bundle says about itself. Never use it to authorize anything.
- `write_bundle` refuses to replace files unless `overwrite=True`, and writes nothing if any concept fails validation. An I/O failure midway can leave some files written.
- `write_bundle` re-renders frontmatter. To edit a file without changing its other bytes, use `read_concept_file` and `save_concept_file`.
- `fsm-llm-okf` exits 0 on success, 1 on failure, 2 on a usage error and 130 on Ctrl-C.
