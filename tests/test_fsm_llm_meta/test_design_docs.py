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
        "src/fsm_llm/agents/meta_design/AGENTS.md",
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


def test_the_stale_sentence_is_gone(subtests) -> None:
    for param_set in _STALE:
        rel, sentence = param_set.values
        with subtests.test(msg=param_set.id, rel=rel, sentence=sentence):
            assert sentence not in _text(rel), f"{rel} still says: {sentence}"


def test_a_docs_page_names_no_plan() -> None:
    text = _text("docs/cli.md")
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


# ------------------------------------------------------------------ the measured model


def test_the_cli_page_says_the_chat_was_measured_on_one_model_only() -> None:
    cli = _text("docs/cli.md")
    assert "The 9b was not measured for the chat" in cli
    assert "ollama_chat/bonsai-2:27b" in cli


# ------------------------------------------------------------------ the rules the review round added


def _code(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


def test_every_reason_a_reply_can_carry_is_documented() -> None:
    """The `reason` values of a refused reply are read from the code that sets them."""
    import re

    reasons: set[str] = set()
    for path in (ROOT / "src/fsm_llm/agents/meta_design").glob("*.py"):
        reasons |= set(re.findall(r'reason="([a-z_]+)"', path.read_text("utf-8")))
    reasons.discard("")
    assert reasons == {"invalid", "exists", "changed", "bound"}
    text = _text("src/fsm_llm/monitor/AGENTS.md")
    missing = [r for r in sorted(reasons) if f"`{r}`" not in text]
    assert not missing, f"monitor/AGENTS.md does not document the reason {missing}"


def test_the_save_command_is_documented_with_its_arguments_and_no_overwrite() -> None:
    agents = _text("src/fsm_llm/monitor/AGENTS.md")
    assert "`save` (`name`, `allow_invalid`, no `overwrite`)" in agents
    cli = _text("docs/cli.md")
    assert "does not even load" in cli and "whatever the flag says" in cli


def test_the_listing_rows_say_they_carry_editable() -> None:
    text = _text("src/fsm_llm/monitor/AGENTS.md")
    assert "editable_reason" in text and "editable" in text


def test_the_design_file_mode_and_the_secret_note_match_the_code() -> None:
    mode = _code("src/fsm_llm/core/design_library.py")
    assert "_DESIGN_MODE = 0o600" in mode
    cli = _text("docs/cli.md")
    assert "mode 0600" in cli and "stored as typed" in cli
    assert "Resume only files you or your team made" in cli


def test_the_carry_and_the_list_cap_are_the_numbers_of_the_code() -> None:
    from fsm_llm.agents.meta_design.session_edit import KEPT_CHANGES
    from fsm_llm.core.design_library import MAX_DESIGNS_LISTED

    assert KEPT_CHANGES == 7 and MAX_DESIGNS_LISTED == 100
    cli = _text("docs/cli.md")
    assert "the last seven messages of the chat" in cli
    assert (
        'the words that only ask for the build, such as "build it", are not carried'
        in cli
    )
    assert "show the newest 100 files, by modified time" in cli


def test_the_cli_page_names_the_part_a_behaviours() -> None:
    cli = _text("docs/cli.md")
    for sentence in (
        "is refused with no model call, because a bound says nothing about a defect",
        "ignores a spacing-only difference of a condition text",
        "takes a change that adds none",
        "one that does not match is dropped",
        "the reply names them",
    ):
        assert sentence in cli, sentence


def test_the_page_texts_say_what_the_page_does() -> None:
    cli = _text("docs/cli.md")
    assert "no Overwrite" in cli and "keeps the session and its versions" in cli
    page = _code("src/fsm_llm/monitor/static/pages/builder.js")
    assert "versions are kept" in page and "cannot stop the model call" in page
    html = _code("src/fsm_llm/monitor/templates/index.html")
    assert "after that it is kept" in html


def test_the_session_contract_names_the_no_op_list_exception() -> None:
    """Plan fbd481b2 step 8.1 (pass 3, concern 7): the module contract said the next attempt
    "spends them (accepted, or no change)" with no word of the exception that AGENTS.md and docs/cli.md
    carry."""
    text = _text("src/fsm_llm/agents/meta_design/session.py")
    assert "NON-EMPTY list that changes nothing" in text
    assert "the held words stay" in text


def test_the_meta_design_agents_page_states_no_line_count() -> None:
    """The repo forbids stating a count of lines (the module size guard is a limit, not a figure):
    the page named two modules and their sizes, and the sizes went stale in one plan."""
    text = _text("src/fsm_llm/agents/meta_design/AGENTS.md")
    assert "is 574 lines" not in text and "555, the largest" not in text
    assert "no count is kept here" in text
