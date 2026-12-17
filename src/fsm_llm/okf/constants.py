"""Limits and fixed texts of Open Knowledge Format bundles, read by ``fsm_llm.okf`` and by
the consumers of the layer. The names ``text`` and ``engine.okf_bridge`` read stay in
``fsm_llm.constants``."""

from __future__ import annotations

# Resource bounds for reading an untrusted bundle (`OKFLimits` defaults).
OKF_MAX_FILES = 5_000
OKF_MAX_FILE_BYTES = 262_144
OKF_MAX_TOTAL_BYTES = 33_554_432
OKF_MAX_DEPTH = 16
# Wall-clock bound for one `load_bundle`, checked between files. Measured
# (D-017): hostile frontmatter costs about 27 ms/KB in the pure-Python YAML
# parser, 14 minutes for a full-size hostile bundle without this bound; a
# legitimate 5,000-file bundle with 1.7 KB of frontmatter per file took 18.9 s,
# and with 4.5 KB 12.7 ms/file, so 30 s cut real bundles. Callers can lower it
# with `OKFLimits(max_seconds=...)`.
OKF_MAX_LOAD_SECONDS = 120.0
# Flow nesting (`[`/`{`) allowed in one frontmatter block.
OKF_MAX_YAML_DEPTH = 64
# A frontmatter block above this is not YAML-parsed (pure-Python PyYAML costs
# about 0.7 s for 262 KB, so 128 such files would cost minutes).
OKF_MAX_FRONTMATTER_BYTES = 16_384
# Issues kept per bundle (errors first, then warnings, then info) and the
# characters kept of the root `index.md` body.
OKF_MAX_ISSUES = 5_000
OKF_INDEX_MAX_CHARS = 4_000

# Caps for text that reaches a model. A summary is a list of capped one-line
# records (never a body); a read page plus its header stays under the
# 2,000-character tool-observation cap.
OKF_READ_PAGE_CHARS = 1_500
OKF_LIST_MAX_ITEMS = 25
# The one line shown to a model or CLI reader when a load was stopped (a spent
# limit or deadline). `{codes}` takes issue CODES only, never messages or paths.
OKF_INCOMPLETE_NOTE = (
    "Note: this bundle was loaded incompletely ({codes}); results may be missing."
)
# Characters of one memory entry exported as a concept body: at most 200 KB of
# UTF-8, so the written file still loads under `OKF_MAX_FILE_BYTES`.
OKF_EXPORT_TEXT_MAX_CHARS = 50_000
# Bundle folders `okf.editing.list_bundles` returns from one root (the rest are counted).
OKF_MAX_BUNDLES_LISTED = 500
