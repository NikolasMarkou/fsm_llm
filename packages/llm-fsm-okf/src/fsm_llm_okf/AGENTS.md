# fsm_llm_okf

Path: `packages/llm-fsm-okf/src/fsm_llm_okf` (distribution `llm-fsm-okf`, released with `llm-fsm` at the same version)
Purpose: The format layer for Open Knowledge Format bundles (OKF v0.2, pre-1.0 and mutable): a directory of markdown files with YAML frontmatter, loaded, checked, searched, written and edited one file at a time.

## Scope

- In: the models, a tolerant parser, a bounded loader, the in-memory bundle, the conformance checker, the bundle writer, the one-file editor, the export of memory entries, the `fsm-llm-okf` CLI.
- Out: the monitor's Knowledge page, text hygiene (`fsm_llm/text.py`), YAML frontmatter (`fsm_llm/frontmatter.py`).
- `fsm_llm` never imports this package. The file-format modules make no model call and import no `llm`, engine or agents module (`.importlinter`); only `agent_tools.py` sits on `fsm_llm.agents`, and `summaries.py` on `fsm_llm.tools`.

## Layout

| Path | Holds |
| --- | --- |
| `__init__.py` | The import surface (static `__all__`); re-exports text helpers of `fsm_llm.text` and `OKFError` |
| `errors.py` | `OKFError` |
| `agent_tools.py` | The tools an agent gets: `create_okf_tools` (read-only), `OKFMemoryBackend`, `export_agent_result`, `export_semantic_memory` |
| `summaries.py` | `create_okf_tool`: the read-only tool a `call` state applies to put concept summaries in the context of a plain FSM |
| `constants.py` | The `OKF_*` limits and `OKF_INCOMPLETE_NOTE` |
| `models.py` | `TrustTier`, `OKFIssue`, `OKFLimits`, `OKFConcept`, `parse_okf_datetime`, `INCOMPLETE_CODES` |
| `parser.py` | `parse_concept_text`: text to a concept and its issues, total on content |
| `links.py` | The one id rule (`_id_problem`), the reserved names, body links and link candidates |
| `bundle.py` | `OKFBundle` (`get`, `list`, `search`, `resolve_link`, `outgoing`, `backlinks`, `put`, `incomplete`), `incomplete_note`; no file access |
| `loader.py` | `load_bundle`: a sorted, bounded walk |
| `checker.py` | `check_bundle` |
| `writer.py` | `write_bundle`, `writes_within_caps`, `has_lone_surrogate`, the target check the editor reuses |
| `editing.py` | The one-file editor: `bundle_path`, `list_bundles`, `create_bundle`, `read_concept_file`, `check_concept_text`, `save_concept_file`, `delete_concept_file` |
| `memory_export.py` | `bundle_from_memory_entries` (imported by module name) |
| `reading.py` | `body_page`, `close_ids`, shared by the CLI and the agent tools |
| `cli.py` | `fsm-llm-okf`: `validate`, `list`, `show`, `search`, `export` |

## Rules

- OKF text is untrusted third-party prose. It reaches a model only as capped, control-stripped tool output or as a labelled summary; never as a tool description, `instructions`, a persona or a state instruction.
- Nothing a bundle names is executed, imported or fetched: an `executor` or `attester` resource is data. The trust tier is a claim of the bundle, never authorization.
- Bundle content never raises: a content problem is an `OKFIssue`. `OKFError` is for a root that cannot be read, a refused write and a refused edit.
- OKF text reaches a model only as tool output under `OKF_UNTRUSTED_LABEL` or as an `OKFMemoryBackend` summary under `OKF_SUMMARY_LABEL`. It is never a tool description, `instructions`, a persona or a state instruction, and nothing in a bundle is executed. The tool of `summaries.py` returns capped, control-stripped summaries, never a concept body.
- Every file the loader reads and every target of the writer and the editor passes `security.resolve_within`. A write or an edit also requires the resolved path to equal the lexical path: do not relax that to plain containment, or a symlinked directory inside the root is written through.
- The loader never follows a symlink. Hardlinked files are loaded on purpose: do not add an `st_nlink` skip.
- `index.md` and `log.md` (any case, any level) are reserved: never a concept, never saved or deleted by the editor.
- A spent load or check bound makes the bundle incomplete (`OKFBundle.incomplete`): say so to the reader. `OKF_INCOMPLETE_NOTE` takes issue codes only, never a message or a path.
- Two write paths, kept apart: `write_bundle` renders concepts (frontmatter re-dumped in a fixed key order, byte-identical on a second write); `editing.save_concept_file` writes exactly the bytes of the text and never re-renders, strips or normalises.
- `write_bundle` must not write what `load_bundle` rejects: change the loader caps and the writer checks together. It validates and renders everything before the first write and is atomic per file, not per bundle.
- The editor is the one writer of a single concept file. It checks the digest and writes or unlinks under one hold of its module lock; a create is exclusive, a replace or delete carries the digest of what was read, and there is no overwrite flag.
- An editor refusal is a fixed message that never names a path, with `details["code"]` from `constants.FILE_EDIT_CODES`, and leaves the disk unchanged.
- An atomic write goes through `fileio.atomic_write`. Do not write a second temp-file body here.
- One YAML loader, `fsm_llm/frontmatter.py`. Do not add a second; `writer.py` uses `yaml` for dumping only.
- `bundle_from_memory_entries` reads only `id`, `text` and `metadata` of an entry, never an embedding, and drops internal-prefixed and secret-looking metadata keys.
- `links._link_candidates` is lexical only. Do not memoize it at module level (it held memory after the bundle was dropped).
- The `MEMORY_JSON` argument of `fsm-llm-okf export` is an operator path, read with a size cap and no confinement.

## Failure modes

- `OKFError` (an `FSMError`): `load_bundle` of a missing or non-directory root; `write_bundle` for an invalid, lookalike or colliding id, an existing file without `overwrite`, a concept over the caps, a symlinked target or an I/O failure (the message says how many files were already written); every editor refusal (`conflict` for a stale digest, `invalid` with `details["issues"]`).
- A file that is oversized, unreadable, not UTF-8, unsafe-named or a symlink is skipped with an issue and the rest loads.
- The codes `max-files`, `max-total-bytes`, `load-deadline` and `check-deadline` stop early and keep what was read.
- CLI: exit 0 ok, 1 failure, 2 usage error, 130 Ctrl-C; `validate` exits 1 for an incomplete bundle.

## Testing

- `pytest tests/test_fsm_llm/test_okf.py tests/test_fsm_llm/test_okf_cli.py tests/test_fsm_llm/test_okf_editing.py`; the agent side is `tests/test_fsm_llm_agents/test_okf.py`.
- The fixture bundles are under `tests/fixtures/knowledge/okf` (test data: do not reformat them).
- A patch aims at the module that performs the lookup (for example `parser._load_yaml`), never at the package `__init__`.
