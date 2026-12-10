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
        "src/fsm_llm/agents/meta_design/AGENTS.md",
        "`/goto` (when the version moved)",
        id="meta-design-agents-goto-clears-only-when-moved",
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
    # step 24, part B: what the review round (part A and B) made untrue
    pytest.param(
        "docs/api_reference.md",
        "The rows of `GET /api/library` do not carry `editable`",
        id="api-doc-library-rows-no-editable",
    ),
    pytest.param(
        "src/fsm_llm/monitor/AGENTS.md",
        "rows carry no `editable`",
        id="monitor-agents-library-rows-no-editable",
    ),
    pytest.param(
        "docs/api_reference.md",
        "The Cancel button aborts the request and force-deletes the session",
        id="api-doc-cancel-always-deletes",
    ),
    pytest.param(
        "docs/api_reference.md",
        "The page polls it at once",
        id="api-doc-first-poll-at-once",
    ),
    pytest.param(
        "docs/api_reference.md",
        "light and dark token sets",
        id="api-doc-light-and-dark-tokens",
    ),
    pytest.param(
        "docs/api_reference.md",
        "a name of the wrong type or length is a 400",
        id="api-doc-session-name-length-400",
    ),
    pytest.param(
        "docs/api_reference.md",
        "and is not refused for errors",
        id="api-doc-adopt-never-refused",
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


def test_every_design_route_is_in_the_api_page(subtests) -> None:
    for route in [
        "POST /api/builder/start",
        "POST /api/builder/command",
        "GET /api/builder/progress/{session_id}",
        "GET /api/builder/sessions",
        "GET /api/library/{name}",
    ]:
        with subtests.test(route=route):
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
    for rel in ("docs/api_reference.md", "src/fsm_llm/monitor/AGENTS.md"):
        text = _text(rel)
        missing = [r for r in sorted(reasons) if f"`{r}`" not in text]
        assert not missing, f"{rel} does not document the reason {missing}"


def test_the_save_command_is_documented_with_its_arguments_and_no_overwrite() -> None:
    api = _text("docs/api_reference.md")
    assert "| `save` | `name`: optional" in api and "`allow_invalid`" in api
    assert "There is no `overwrite` argument" in api
    agents = _text("src/fsm_llm/monitor/AGENTS.md")
    assert "`save` (`name`, `allow_invalid`, no `overwrite`)" in agents
    cli = _text("docs/cli.md")
    assert "does not even load" in cli and "whatever the flag says" in cli


def test_the_listing_rows_say_they_carry_editable() -> None:
    for rel in ("docs/api_reference.md", "src/fsm_llm/monitor/AGENTS.md"):
        text = _text(rel)
        assert "editable_reason" in text and "editable" in text, rel
    assert "`editable`, `editable_reason`" in _text("docs/api_reference.md")


def test_the_design_file_mode_and_the_secret_note_match_the_code() -> None:
    mode = _code("src/fsm_llm/core/design_library.py")
    assert "_DESIGN_MODE = 0o600" in mode
    cli = _text("docs/cli.md")
    assert "mode 0600" in cli and "stored as typed" in cli
    assert "Resume only files you or your team made" in cli
    assert "mode 0600" in _text("docs/api_reference.md")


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
    assert "the newest `MAX_DESIGNS_LISTED` (100) files" in _text(
        "docs/api_reference.md"
    )


def test_the_cli_page_names_the_part_a_behaviours() -> None:
    cli = _text("docs/cli.md")
    for sentence in (
        "that do not fit are skipped and counted",
        "`/try auto` followed by anything but one number is a usage line",
        "is refused with no model call, because a bound says nothing about a defect",
        "ignores a spacing-only difference of a condition text",
        "takes a change that adds none",
        "one that does not match is dropped",
        "the reply names them",
    ):
        assert sentence in cli, sentence


def test_the_adopt_row_says_what_is_refused_and_what_is_kept_invalid() -> None:
    api = _text("docs/api_reference.md")
    assert "flagged invalid when the checker finds errors" in api
    assert (
        "only when it is not an object, not plain JSON, over the size cap or of another kind"
        in api
    )


def test_the_session_name_bound_and_the_library_rule_are_the_code_s() -> None:
    from fsm_llm.monitor.constants import MAX_LIBRARY_NAME_LENGTH

    assert MAX_LIBRARY_NAME_LENGTH == 200
    api = _text("docs/api_reference.md")
    assert "over 200 characters is a 400" in api
    assert "a name of 65 to 200 characters is a 200 `refused`" in api


def test_the_progress_timing_the_docs_state_is_the_pages() -> None:
    page = _code("src/fsm_llm/monitor/static/pages/builder_design.js")
    assert (
        "const FIRST_POLL_MS = 250;" in page
        and "const PROGRESS_POLL_MS = 1200;" in page
    )
    api = _text("docs/api_reference.md")
    assert "a quarter second after a request starts and then every 1.2 seconds" in api


def test_the_stylesheet_has_one_token_set_as_the_docs_say() -> None:
    css = _code("src/fsm_llm/monitor/static/style.css")
    assert "prefers-color-scheme" not in css and "data-theme" not in css
    assert "the stylesheet has one token set" in _text("docs/api_reference.md")


def test_the_rate_sentence_states_the_strict_reading_too() -> None:
    cli = _text("docs/cli.md")
    assert "4 of 15 useful (27 percent)" in cli
    assert "4 of 15 useful" in _text("docs/api_reference.md")
    assert "4 of 15 useful" in _text("src/fsm_llm/agents/meta_design/README.md")


def test_the_page_texts_say_what_the_page_does() -> None:
    cli = _text("docs/cli.md")
    assert "no Overwrite" in cli and "keeps the session and its versions" in cli
    page = _code("src/fsm_llm/monitor/static/pages/builder.js")
    assert "versions are kept" in page and "cannot stop the model call" in page
    html = _code("src/fsm_llm/monitor/templates/index.html")
    assert "after that it is kept" in html


def test_the_session_contract_names_the_no_op_list_exception() -> None:
    """Plan fbd481b2 step 8.1 (pass 3, concern 7): the module contract said the next attempt
    "spends them (accepted, or no change)" with no word of the exception that AGENTS.md, docs/cli.md
    and docs/api_reference.md carry."""
    text = _text("src/fsm_llm/agents/meta_design/session.py")
    assert "NON-EMPTY list that changes nothing" in text
    assert "the held words stay" in text


def test_the_meta_design_agents_page_states_no_line_count() -> None:
    """The repo forbids stating a count of lines (the module size guard is a limit, not a figure):
    the page named two modules and their sizes, and the sizes went stale in one plan."""
    text = _text("src/fsm_llm/agents/meta_design/AGENTS.md")
    assert "is 574 lines" not in text and "555, the largest" not in text
    assert "no count is kept here" in text
