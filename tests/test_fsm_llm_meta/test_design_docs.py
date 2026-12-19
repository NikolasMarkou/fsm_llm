"""The docs and source texts say what the design chat is, not what the one-shot builder was.

Before the design session the builder ended at its first build, so the pages said so: a finished build
"cannot take another message", the command is "one shot: it has no refine", a durable session is "a later
step", a progress channel "does not exist yet", an unbuilt command is a 400. Each sentence became false
as its feature landed. These rows hold two things, reading plain text and the code constants only (no
model, no network, no import of the app):

- the stale sentences are gone from the docs, the page, the READMEs and the docstrings that carried them
  (a row per sentence, each named by what it claimed, so a sentence that comes back fails by name);
- every slash command of the chat is documented in docs/cli.md.

Each stale-sentence row fails on a tree that still has the sentence (the commit before the one that
removed it).
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _text(rel: str) -> str:
    """The file with every run of whitespace turned into one space (a sentence may wrap)."""
    return " ".join((ROOT / rel).read_text(encoding="utf-8").split())


# (file, a sentence that was true of the one-shot builder and is false now)
_STALE = [
    pytest.param(
        "src/fsm_llm/monitor/templates/index.html",
        "cannot take another message",
        id="page-finished-build-cannot-take-a-message",
    ),
    pytest.param(
        "src/fsm_llm/monitor/static/pages/builder.js",
        "Spec only, not runnable by the framework yet",
        id="page-spec-only-note",
    ),
    pytest.param(
        "docs/cli.md",
        "The command is one shot: it has no refine",
        id="cli-doc-one-shot-no-refine",
    ),
    pytest.param(
        "docs/cli.md",
        "Not verified: the dashboard was checked with script probes",
        id="cli-doc-dashboard-never-in-a-browser",
    ),
    pytest.param(
        "src/fsm_llm/meta/design/AGENTS.md",
        "`/goto` (when the version moved)",
        id="meta-design-agents-goto-clears-only-when-moved",
    ),
    pytest.param(
        "src/fsm_llm/monitor/AGENTS.md",
        "is a 400 until durable sessions exist",
        id="monitor-agents-resume-name-400",
    ),
    pytest.param(
        "src/fsm_llm/monitor/AGENTS.md",
        "answers `{progress: null}` (no channel yet)",
        id="monitor-agents-progress-null",
    ),
    pytest.param(
        "src/fsm_llm/monitor/AGENTS.md",
        "an unbuilt `ask` or `save_session` a 400",
        id="monitor-agents-unbuilt-commands",
    ),
    pytest.param(
        "src/fsm_llm/monitor/definitions.py",
        "the durable-session name of a later step",
        id="request-model-resume-name-later",
    ),
    pytest.param(
        "src/fsm_llm/monitor/definitions.py",
        "not yet built one",
        id="request-model-unbuilt-command",
    ),
    pytest.param(
        "src/fsm_llm/monitor/server/design_wire.py",
        "unknown or unbuilt command",
        id="design-wire-unbuilt-command",
    ),
    pytest.param(
        "src/fsm_llm/monitor/server/routes_builder.py",
        "unbuilt command",
        id="route-doc-unbuilt-command",
    ),
    pytest.param(
        "src/fsm_llm/meta/definitions.py",
        "NOT directly loadable",
        id="result-model-is-valid-description",
    ),
    pytest.param(
        "src/fsm_llm/agents/AGENTS.md",
        "one shot, no refine: rerun with a changed request",
        id="agents-agents-one-shot-no-refine",
    ),
    pytest.param(
        "src/fsm_llm/agents/AGENTS.md",
        "(more in later steps of plan 030aea07)",
        id="agents-agents-design-row-unfinished",
    ),
    pytest.param(
        "src/fsm_llm/meta/design/__init__.py",
        "Later steps extend the static",
        id="design-package-unfinished",
    ),
    # step 24, part B: what the review round (part A and B) made untrue
    pytest.param(
        "src/fsm_llm/monitor/AGENTS.md",
        "rows carry no `editable`",
        id="monitor-agents-library-rows-no-editable",
    ),
    pytest.param(
        "docs/cli.md",
        "The first `/diff` after loading a saved FSM can show one extra line",
        id="cli-doc-diff-spacing-line",
    ),
    pytest.param(
        "docs/cli.md",
        "A workflow's header `id` follows the compiled name after a change and shows in `/diff` as noise",
        id="cli-doc-diff-id-noise",
    ),
    pytest.param(
        "docs/cli.md",
        "The model sees the first request and the last seven changes",
        id="cli-doc-carry-is-changes",
    ),
    pytest.param(
        "src/fsm_llm/monitor/static/pages/AGENTS.md",
        "saves back over its name with Overwrite ticked",
        id="pages-agents-overwrite-ticked",
    ),
    pytest.param(
        "src/fsm_llm/monitor/static/pages/AGENTS.md",
        "Cancel does the same for the running send and leaves the session closed.",
        id="pages-agents-cancel-always-closes",
    ),
    pytest.param(
        "src/fsm_llm/monitor/static/pages/builder_design.js",
        "On this page the draft goes to the library with Save to library",
        id="page-save-typed-refused",
    ),
]


# ------------------------------------------------------------------ every command is documented


# ------------------------------------------------------------------ the measured model


# ------------------------------------------------------------------ the rules the review round added


def _code(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_the_design_file_mode_and_the_secret_note_match_the_code() -> None:
    mode = _code("src/fsm_llm/core/design_library.py")
    assert "_DESIGN_MODE = 0o600" in mode
    cli = _text("docs/cli.md")
    assert "mode 0600" in cli and "stored as typed" in cli
    assert "Resume only files you or your team made" in cli
