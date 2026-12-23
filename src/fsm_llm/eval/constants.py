"""
Constants for the fsm_llm.eval package.

Frozen data only: run-directory naming, timestamp formats and fallback values
shared by the record writers, the exit code below ``--fail-under``, runner
defaults and the names of the files a run writes.
"""

from __future__ import annotations

#: Default root directory under which each run gets its own directory.
DEFAULT_OUTPUT_ROOT = "evaluation"

#: Minute-resolution run-directory timestamp (local time); the directory name
#: is ``<stamp>_<git-short-hash>_<model-slug>``.
RUN_DIR_TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M"

#: Highest ``_N`` suffix tried when run directories with the same name exist.
MAX_RUN_DIR_SUFFIX = 1000

#: UTC timestamp format written into rows and results files.
UTC_TIMESTAMP_FORMAT = "%Y-%m-%dT%H:%M:%SZ"

#: Recorded commit when ``git`` is missing or the directory is not a repo.
GIT_UNKNOWN = "unknown"

#: The model label of a conversation run whose LLM comes from an injected
#: ``llm_interface_factory`` that names no model of its own (the run needs no
#: ``LLM_MODEL``; the label only names the run directory and the report).
INJECTED_MODEL_LABEL = "injected"

# ---------------------------------------------------------------------------
# CLI exit codes (0, 1 and 130 are core's ``CLI_EXIT_*``; a usage error exits 1)
# ---------------------------------------------------------------------------

#: The run finished but scored below the ``--fail-under`` threshold.
EXIT_BELOW_THRESHOLD = 2

# ---------------------------------------------------------------------------
# Runner defaults (overridable by a config file or CLI flags)
# ---------------------------------------------------------------------------

#: Parallel worker threads.
DEFAULT_WORKERS = 4
#: Trials per conversation case (the repository's N=3 practice).
DEFAULT_TRIALS = 3

# ---------------------------------------------------------------------------
# Conversation cases (``fsm-llm-eval run``)
# ---------------------------------------------------------------------------

#: Recorded in a conversation run's ``results.json`` and ``summary.md``.
CASES_EVALUATOR_NAME = "fsm-llm-eval run (conversation cases)"
#: Dataset files with this suffix hold one case per line; others hold JSON.
JSONL_SUFFIX = ".jsonl"
#: Per-trial rows, appended and flushed as each trial finishes.
ROWS_FILENAME = "rows.jsonl"
#: A case's ``executable`` with this suffix is an envelope file, else a registry id.
JSON_SUFFIX = ".json"
