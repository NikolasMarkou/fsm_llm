# okf

Path: `src/fsm_llm/okf`
Purpose: Format layer for Open Knowledge Format (OKF v0.2 at upstream commit ad30107, pre-1.0 and mutable): a directory of markdown files with YAML frontmatter, loaded, checked, searched, written and edited.

## Scope

- In: models, tolerant parser, bounded loader, in-memory bundle, conformance checker, writer, single-file byte-faithful editor, memory-entry export, the `fsm-llm-okf` CLI.
- Out: agent tools (`src/fsm_llm/agents/okf.py`), the plain-FSM handler (`src/fsm_llm/engine/okf_bridge.py`, the engine's one module that imports this package), the monitor's HTTP routes and pages (`src/fsm_llm/monitor/`), text hygiene helpers (kernel `src/fsm_llm/text.py`), YAML frontmatter splitting and loading (kernel `src/fsm_llm/frontmatter.py`), `OKFError` (defined in `src/fsm_llm/core/definitions/errors.py`).
- A layer package of the `fsm_llm` distribution, sibling of `context`, `skills`, `tools`. It ships with the core; `import fsm_llm` does not load it.
- No LLM calls, no `litellm`, no engine imports.

## Architecture

```mermaid
flowchart TD
    dir[bundle directory] --> loader[loader.load_bundle]
    loader --> parser[parser.parse_concept_text]
    parser --> fm[fsm_llm.frontmatter]
    loader --> bundle[bundle.OKFBundle]
    mem[memory entries] --> export[memory_export.bundle_from_memory_entries]
    export --> bundle
    bundle --> check[checker.check_bundle]
    bundle --> write[writer.write_bundle]
    write --> fileio[fsm_llm.fileio.atomic_write]
    bundle --> cli[cli: validate, list, show, search]
    export --> cli
    editor[editing: one concept file] --> parser
    editor --> fileio
```

Two write paths exist and must stay separate:

- `write_bundle` renders `OKFConcept` objects (re-dumps frontmatter in a fixed key order).
- `editing.save_concept_file` writes exactly `text.encode("utf-8")` and never re-renders.

## Key files

| File | Role | Notes |
| --- | --- | --- |
| `__init__.py` | Public surface, static `__all__` | Re-exports text helpers from `fsm_llm.text` and `OKFError` from core. Does not re-export `bundle_from_memory_entries` |
| `constants.py` | `OKF_*` limits and `OKF_INCOMPLETE_NOTE` | `OKF_SUMMARY_MAX_ITEMS`, `OKF_SUMMARY_FIELD_CHARS` and `FILE_EDIT_CODES` live in `fsm_llm.constants` |
| `models.py` | `TrustTier`, `OKFIssue`, `OKFLimits`, `OKFConcept`, `parse_okf_datetime`, `INCOMPLETE_CODES` | `OKFIssue` control-strips and cuts `message`, `path`, `id` to 300 chars |
| `parser.py` | Text to `(OKFConcept, [OKFIssue])` | Total on content. `_split_frontmatter` and `_load_yaml` are module globals that the loader imports and tests patch. At most 25 warning notes per concept (`_MAX_FILE_WARNINGS`, through `text.capped_note`), then one info `issues-truncated`; errors and infos are not counted or capped |
| `links.py` | `_id_problem`, `_is_reserved`, `_body_links`, `_link_candidates` | `_id_problem` is the one id rule of loader, writer and editor. `_link_candidates` is lexical only; do not memoize it (anchor D-019) |
| `bundle.py` | `OKFBundle`, `incomplete_note` | No file system access. `put` invalidates all caches |
| `loader.py` | `load_bundle` | Sorted walk, symlinks skipped, `resolve_within` per file. `_LOAD_PROBLEMS` maps loader issue codes to severity and message |
| `checker.py` | `check_bundle` | Starts from `bundle.issues`, adds checks that also cover concepts added with `put` |
| `writer.py` | `write_bundle`, `writes_within_caps`, `has_lone_surrogate`, `_render_concept`, `_target_problem`, `_atomic_write` | `editing` reuses `_target_problem` and `_atomic_write`; `memory_export` uses `writes_within_caps` |
| `editing.py` | Single-file editor for a UI | One module `threading.Lock`; digest-checked save and delete; refusals carry `details["code"]` |
| `memory_export.py` | `bundle_from_memory_entries` | Imported by module name; also re-exported by `fsm_llm.engine.okf_bridge` |
| `reading.py` | `body_page`, `close_ids` | Shared by the CLI and the agent tools |
| `cli.py` | `main(argv) -> int`, `main_cli()` | Console script `fsm-llm-okf` (`pyproject.toml`) |

## Public interface

From `fsm_llm.okf`:

- `load_bundle(path, *, limits: OKFLimits | None = None) -> OKFBundle`. Raises `OKFError` only when the root cannot be opened or is not a directory.
- `check_bundle(bundle: OKFBundle) -> list[OKFIssue]`. Never raises.
- `parse_concept_text(concept_id: str, text: str) -> tuple[OKFConcept, list[OKFIssue]]`. Never raises on content.
- `parse_okf_datetime(value: object) -> tuple[datetime | None, str | None]`. Second item: `None`, `"date-only"`, `"naive"` or `"invalid"`.
- `write_bundle(bundle, path, *, overwrite=False, write_index=True) -> list[Path]`. Raises `OKFError`; all validation and rendering happen before the first write.
- `writes_within_caps(concept) -> bool`. False only for a frontmatter-size refusal.
- `has_lone_surrogate(value) -> bool`. Raises `OKFError` past the depth bound.
- `body_page(concept, offset, size) -> tuple[str, int | None, int]`, `close_ids(bundle, wanted, *, include_deprecated=False, n=5) -> list[str]`.
- `incomplete_note(bundle) -> str`. Empty string when the bundle is complete.
- `OKFBundle(concepts=(), *, root=None, issues=(), okf_version=None, index_text="", max_seconds=None)`: `get`, `list(type=, prefix=, include_deprecated=False)`, `search(query, limit=5, include_deprecated=False)`, `resolve_link(target, from_id)`, `outgoing(id)`, `backlinks(id)`, `put(concept)`, property `incomplete`, plus `len`, `in`, iteration in id order.
- `OKFConcept`: properties `trust`, `is_deprecated`, `is_draft`, `display_title`; methods `is_stale(now=None)`, `flags(now=None)`.
- `bundle_path(root, name) -> Path`, `list_bundles(root, *, limit=500) -> tuple[list[str], int]`, `create_bundle(root, name) -> Path`.
- `read_concept_file(bundle, concept_id) -> dict` with keys `text`, `digest`, `editable`, `reason`.
- `check_concept_text(concept_id, text) -> list[OKFIssue]`. Pure, never raises.
- `save_concept_file(bundle, concept_id, text, *, expected_digest: str | None) -> str`. `None` creates exclusively; a digest replaces. Returns the new digest.
- `delete_concept_file(bundle, concept_id, *, expected_digest: str) -> None`.
- Re-exported from `fsm_llm.text`: `capped_issues`, `capped_line`, `capped_note`, `iso_utc`, `strip_unsafe_text`, `text_page`.

From `fsm_llm.okf.memory_export`: `bundle_from_memory_entries(entries, *, generated_by=None, now=None) -> OKFBundle`. Reads only `id`, `text`, `metadata`; never embeddings; concept ids are `memory/<slug>`.

CLI:

```bash
fsm-llm-okf validate BUNDLE [--strict] [--max-seconds S]
fsm-llm-okf list BUNDLE [--type T] [--include-deprecated] [--max-seconds S]
fsm-llm-okf show BUNDLE ID [--offset N] [--max-seconds S]
fsm-llm-okf search BUNDLE QUERY [--limit N] [--max-seconds S]
fsm-llm-okf export MEMORY_JSON OUT_DIR [--overwrite]
```

Exit 0 ok, 1 failure, 2 usage error, 130 Ctrl-C. A stopped load prints `OKF_INCOMPLETE_NOTE` on stderr for `list`, `show`, `search` and still exits 0; `validate` exits 1.

## Data shapes

- Known frontmatter keys (`parser._KNOWN_KEYS`): `type`, `title`, `description`, `resource`, `tags`, `sources`, `generated`, `verified`, `status`, `stale_after`. All other keys go to `OKFConcept.extra`.
- `status` values without a warning: `draft`, `stable`, `deprecated`.
- `TrustTier`: any `verified[].by` starting with `human:` gives `human-reviewed`; any other non-blank `by` gives `machine-confirmed`; else `unverified`.
- `OKFIssue`: frozen, `severity` in `error | warning | info`, `code`, `message`, `path`, `id`.
- `INCOMPLETE_CODES`: `max-total-bytes`, `max-files`, `load-deadline`, `check-deadline`.
- `OKFLimits` defaults: `max_files` 5000, `max_file_bytes` 262144, `max_total_bytes` 33554432, `max_depth` 16, `max_seconds` 120.0.
- Other caps: frontmatter 16384 bytes, YAML flow depth 64, 5000 issues per bundle, root index text 4000 chars, CLI page 1500 chars, CLI list 25 items, export body 50000 chars.
- Search (`OKFBundle.search`): lexical, tokens of 3 or more word characters from the first 1000 characters of the query, at most 20 distinct tokens. Weights: title and tags 3, description and id 2, body 1. Score is in (0, 1], ties break by id.
- Links (`links._body_links`, `_link_candidates`): only `[text](target.md)` links in prose (fenced and inline code ignored, at most 1000 per body). Targets are `/`-rooted, else file-relative then root-relative; fragment and query are dropped; external, non-`.md`, reserved and above-root targets resolve to nothing. `outgoing` also follows `resource` and `sources[].resource`.
- `check_bundle` adds: `okf-version-unknown` (info, any version but `0.1` or `0.2`), `reserved-id`, `type-empty`, timestamp warnings, `link-broken` (info, at most 20 per concept), `issues-truncated`, `check-deadline`.
- Edit refusal codes (`fsm_llm.constants.FILE_EDIT_CODES`): `bad_name`, `invalid`, `unsafe_path`, `reserved`, `too_large`, `not_text`, `exists`, `not_found`, `conflict`, `io`.

## Invariants and constraints

- Bundle content never raises. A content problem is an `OKFIssue`. `OKFError` is for roots, refused writes and refused edits.
- OKF text is untrusted third-party prose. Control-strip and cap it before it reaches a terminal or a model. Nothing a document names is executed. The trust tier is a claim of the bundle, never authorization.
- A bundle file that the loader reads, and every target of the writer and the editor, passes `fsm_llm.security.resolve_within`. Writes and edits additionally require the resolved path to equal the lexical path (`writer._target_problem`); do not relax this to plain containment. The one other file read, the `MEMORY_JSON` argument of `fsm-llm-okf export`, is an operator-given path that `cli._read_memory_entries` opens with a plain `open(path, "rb")`: no `resolve_within`, only a 64 MiB size cap (`cli._MAX_STORE_BYTES`).
- The loader never follows symlinks. Hardlinked files are loaded on purpose; do not add an `st_nlink` skip. TOCTOU on parent directories is a known residual.
- `index.md` and `log.md` in any case are reserved at every level: never concepts, never saved or deleted by the editor (readable with `editable` False).
- What `write_bundle` writes must load back: the writer enforces the loader's frontmatter and file byte caps. Change the loader caps and writer checks together.
- `write_bundle` is atomic per file only, not per bundle. Its files are created by `mkstemp` (0600).
- A second `write_bundle` of a loaded bundle is byte-identical. Keep the key order in `_render_concept` stable.
- The editor's text is the stored bytes: no stripping, no line-end normalisation, no BOM removal, no re-render. An open then save with no edit leaves the file byte-identical.
- The editor does the digest check and the write or unlink under one hold of `editing._LOCK`. There is no overwrite flag: a create is exclusive (`os.link`), a replace or delete needs the digest of what was read. A replace keeps the file's permission bits. Another process can still write between check and replace.
- Editor refusal messages are fixed texts that never name a path, and a refusal leaves the disk unchanged.
- Editor bundle paths must contain no symlink; pass the result of `bundle_path` or an already resolved directory. Bundle names must equal their own `fsm_llm.core.fsm_library.safe_name`.
- `OKFLimits.max_seconds` of a loaded bundle also bounds `check_bundle` and the first `backlinks` build, each on its own clock.
- Ids that collide after `fsm_llm.text._id_key` (NFC, case folding, soft hyphen and joiners removed) all load with an `id-collision` warning; `write_bundle` refuses them.
- `OKF_INCOMPLETE_NOTE` is formatted with issue codes only, never messages or paths.

## Dependencies

- `fsm_llm.frontmatter`: splitting, bounded YAML loading, surrogate checks. Do not add a second YAML loader. `writer.py` imports `yaml` directly for dumping only.
- `fsm_llm.fileio`: `atomic_write`, `read_bytes` and the private editor helpers (`_read_for_editor`, `_save_stored`, `_delete_stored`, `_check_text`, `_checked_bytes`, and others). `fileio` helpers are shared with `fsm_llm.skills.editing`.
- `fsm_llm.text`: text stripping, capping, paging, `iso_utc`, `_id_key`, `_lookalike_taken`.
- `fsm_llm.security`: `resolve_within`; `has_internal_prefix` and `is_forbidden_context_entry` (export drops internal and secret-looking metadata keys).
- `fsm_llm.core.definitions`: `OKFError` (an `FSMError`). `fsm_llm.core.fsm_library`: `safe_name`, `LibraryError` (editor only).
- `fsm_llm.constants`, `fsm_llm.logging`, `fsm_llm.cli_support` (CLI only), `fsm_llm.__version__` (export `generated.by`).
- External: pydantic v2, PyYAML.
- Import contracts in `.importlinter`: this package imports no `llm` module and no subpackage; `core` and the engine do not import it, except `fsm_llm.engine.okf_bridge`.

## Failure modes

- Missing or non-directory root: `OKFError` from `load_bundle`; one stderr line and exit 1 in the CLI.
- Oversized, unreadable, non-UTF-8, unsafe-named or symlinked file: skipped with a loader issue; the rest loads.
- `max-files`, `max-total-bytes`, `load-deadline`: the load stops, keeps what it read and sets `bundle.incomplete`.
- `check-deadline`: `check_bundle` stops early, or `backlinks` answers from a partial build.
- Invalid id, lookalike id, existing file without `overwrite`, over-cap concept, symlinked target: `OKFError` listing up to 5 problems, nothing written.
- I/O failure midway through `write_bundle`: `OKFError` naming how many files were already written.
- Edit of a stale file: `OKFError` with `details["code"] == "conflict"`. Edit that fails the parser: `invalid` with `details["issues"]`.

## Working here

- A new public name goes in `__init__.py` `__all__`; the public API snapshot `tests/fixtures/api_snapshot.txt` must then be regenerated with `make api-snapshot`.
- A new loader problem needs an entry in `loader._LOAD_PROBLEMS`. A new load-stopping code also belongs in `models.INCOMPLETE_CODES`.
- A new known frontmatter key goes in `parser._KNOWN_KEYS`, `OKFConcept` and `writer._render_concept` together.
- Read the comments beside the code in `editing.py`, `writer.py`, `loader.py`, `links.py`, `models.py` and `memory_export.py` before editing nearby code.
- Tests patch the module that performs the lookup (for example `parser._load_yaml`); do not aim a patch at the package `__init__`.
- Tests: `tests/test_fsm_llm/test_okf.py`, `tests/test_fsm_llm/test_okf_cli.py`, `tests/test_fsm_llm/test_okf_editing.py`, and for the agent side `tests/test_fsm_llm_agents/test_okf.py`. Fixtures under `tests/fixtures/knowledge/okf`.

```bash
.venv/bin/python -m pytest tests/test_fsm_llm/test_okf.py tests/test_fsm_llm/test_okf_cli.py tests/test_fsm_llm/test_okf_editing.py
make lint
make lint-imports
```
