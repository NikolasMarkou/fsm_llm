"""The docs and source texts say what the design chat is, not what the one-shot builder was.

Before the design session the builder ended at its first build, so the pages said so: a finished build
"cannot take another message", the command is "one shot: it has no refine", a durable session is "a later
step", a progress channel "does not exist yet", an unbuilt command is a 400. Each sentence became false
as its feature landed. These rows hold three things, reading plain text and the code constants only (no
model, no network, no import of the app):

- the stale sentences are gone from the docs, the page, the READMEs and the docstrings that carried them
  (a row per sentence, each named by what it claimed, so a sentence that comes back fails by name);
- every slash command of the chat and every command of the monitor route is documented;
- the measured rate of the model's own ideas is quoted as the code constants state it, with the note that
  it is the 27b only.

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
        "docs/api_reference.md",
        "`resume_name` is accepted and answered 400",
        id="api-doc-resume-name-answers-400",
    ),
    pytest.param(
        "docs/api_reference.md",
        "(durable sessions are a later step)",
        id="api-doc-durable-sessions-later",
    ),
    pytest.param(
        "docs/api_reference.md",
        "`progress` is `null` until a progress channel exists",
        id="api-doc-progress-always-null",
    ),
    pytest.param(
        "docs/api_reference.md",
        "`save_session` is a later step",
        id="api-doc-save-session-later",
    ),
    pytest.param(
        "docs/api_reference.md",
        "screenshots in the plan record",
        id="api-doc-plan-record",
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
        "src/fsm_llm/agents/definitions.py",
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
        "src/fsm_llm/agents/meta_design/__init__.py",
        "Later steps extend the static",
        id="design-package-unfinished",
    ),
]


@pytest.mark.parametrize(("rel", "sentence"), _STALE)
def test_the_stale_sentence_is_gone(rel: str, sentence: str) -> None:
    assert sentence not in _text(rel), f"{rel} still says: {sentence}"


@pytest.mark.parametrize("rel", ["docs/cli.md", "docs/api_reference.md"])
def test_a_docs_page_names_no_plan(rel: str) -> None:
    text = _text(rel)
    assert "plan 030aea07" not in text


# ------------------------------------------------------------------ every command is documented


def test_every_slash_command_of_the_chat_is_in_the_cli_page() -> None:
    from fsm_llm.agents.meta_design.chat import COMMANDS

    page = _text("docs/cli.md")
    missing = [
        usage.split(" ")[0]
        for _, usage, _ in COMMANDS
        if f"`{usage.split(' ')[0]}" not in page
    ]
    assert not missing, f"docs/cli.md does not document {missing}"


def test_every_flag_of_the_design_chat_is_in_the_cli_page() -> None:
    page = _text("docs/cli.md")
    for flag in ("--chat", "--edit NAME", "--resume NAME"):
        assert f"`{flag}" in page or flag in page, flag


def test_every_command_of_the_monitor_route_is_in_the_api_page() -> None:
    pytest.importorskip("fastapi")
    from fsm_llm.monitor.server.design_wire import COMMANDS

    page = _text("docs/api_reference.md")
    missing = [name for name in COMMANDS if f"`{name}`" not in page]
    assert not missing, f"docs/api_reference.md does not document {missing}"


@pytest.mark.parametrize(
    "route",
    [
        "POST /api/builder/start",
        "POST /api/builder/command",
        "GET /api/builder/progress/{session_id}",
        "GET /api/builder/sessions",
        "GET /api/library/{name}",
    ],
)
def test_every_design_route_is_in_the_api_page(route: str) -> None:
    assert f"`{route}`" in _text("docs/api_reference.md") or route in _text(
        "docs/api_reference.md"
    )


# ------------------------------------------------------------------ the measured rate


def test_the_rate_of_the_models_ideas_is_quoted_as_the_code_states_it() -> None:
    from fsm_llm.agents.meta_design import ideas

    quoted = f"{ideas.MEASURED_USEFUL} of {ideas.MEASURED_TOTAL}"
    assert (
        quoted == "7 of 15"
    )  # the probe's count; a new reading is a new decision, not an edit
    for rel in ("docs/cli.md", "docs/api_reference.md"):
        text = _text(rel)
        assert quoted in text, rel
        assert "27b" in text, rel
    cli = _text("docs/cli.md")
    assert f"{ideas.MEASURED_NEUTRAL} neutral" in cli
    assert f"{ideas.MEASURED_WRONG} wrong" in cli


def test_the_cli_page_says_the_chat_was_measured_on_one_model_only() -> None:
    cli = _text("docs/cli.md")
    assert "The 9b was not measured for the chat" in cli
    assert "ollama_chat/bonsai-2:27b" in cli
