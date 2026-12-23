"""Node probes of the monitor's plain ES modules (plan 52ce5464 D-009).

`static_probes/*.mjs` import the real modules from a copy of the package's `static/` that carries
a `package.json` of `"type": "module"`, run on a DOM stand-in, and print one JSON line each.
No bundler, no npm, no network. Without `node` 18 or newer the probes skip; on a Linux GitHub Actions
leg that fails instead, so a CI skip cannot hide a regression.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_fsm_llm_regression.support import package_dirs

_STATIC = package_dirs()["fsm_llm_monitor"] / "static"
_PROBES = Path(__file__).parent / "static_probes"
_DESIGN_JS = (_STATIC / "pages" / "builder_design.js").read_text(encoding="utf-8")


def _usable_node() -> str | None:
    """The `node` on PATH when it is 18 or newer (the modules use ?. and top-level await)."""
    path = shutil.which("node")
    if path is None:
        return None
    try:
        out = subprocess.run(
            [path, "--version"], capture_output=True, encoding="utf-8", timeout=20
        ).stdout
        return path if int(out.strip().lstrip("v").split(".")[0]) >= 18 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


_NODE = _usable_node()


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    if _NODE is None:
        pytest.skip("node 18 or newer is not installed")
    root = tmp_path_factory.mktemp("monitor_js")
    (root / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    shutil.copytree(
        _STATIC,
        root / "static",
        ignore=shutil.ignore_patterns("*.json", "*.md", "*.css"),
    )
    shutil.copytree(_PROBES, root / "probes")

    seen: dict[str, dict] = {}

    def run(name: str) -> dict:
        if name in seen:
            return seen[name]
        done = subprocess.run(
            [_NODE, "--no-warnings", str(root / "probes" / f"{name}.mjs")],
            capture_output=True,
            encoding="utf-8",
            timeout=60,
            cwd=root,
        )
        assert done.returncode == 0, done.stderr
        seen[name] = json.loads(done.stdout.strip().splitlines()[-1])
        return seen[name]

    return run


class TestBuilderAgentLaunchFields:
    """Plan 51fde95b step 13.1: the model of a launched built agent is the
    Builder field, then the launch form value, never ``artifact.config.model``
    (a template value of every built agent); the label and the two limits are
    editable fields pre-filled from the artifact."""


class TestBuilderAgentLaunchGate:
    """Plan 51fde95b step 13.2: Launch is disabled, with a note, for an agent
    type ``/api/capabilities`` does not list; unknown capabilities leave it on."""


class TestBuilderRefusalNamesEditJson:
    """Plan 9283c1fd step 8 (G3b): the refusal of a tool-less artifact names the control that adds a tool."""


class TestKeyPromptLateClose:
    """Plan 9283c1fd step 8 (G7): a 4401 close after the user dismissed the prompt does not open it again."""


class TestDialogFocusTrap:
    """Plan 9283c1fd step 9 (O4, D-007): Tab and Shift+Tab stay inside the open dialog or drawer.

    Proven over the stub DOM only (a keydown handed to the registered listeners): no real browser
    ran here, so a browser's own Tab order is not claimed.
    """

    @pytest.fixture
    def trap(self, probe):
        return probe("dialog_focus")["trap"]


_HOSTILE = "<img src=x onerror=alert(1)>"


class TestAgentSelectsAreFilledFromTheTypesRoute:
    """Plan 659c07c3 step 6: both agent selects are built from GET /api/agent/types
    with createElement and textContent, never from a list in the page or markup."""


class TestBuilderFsmLaunchOpensTheConversation:
    """Plan 51fde95b step 13.3: the conversation the launch starts opens in the drawer."""


class TestBuilderStartSendsMaxTokens:
    """Plan 51fde95b step 13.4: the Max Tokens field reaches the start request."""


class TestBuilderCancel:
    """Plan 51fde95b step 13.5: Cancel aborts the send and drops the session with
    ``?force=true``; the elapsed timer runs only while a send is in flight."""


class TestBuilderEditJson:
    """Plan 51fde95b step 13.6: Edit JSON, Apply, then Launch sends the edited artifact."""


class TestBuilderEditAdopts:
    """Plan 030aea07 step 16: in a design session Apply tells the server, so a hand edit is a version."""


_TABS = ["draft", "diagram", "diff", "checks", "try", "versions"]


class TestBuilderDesignWorkspace:
    """Plan 030aea07 steps 15 and 16 (D-016): the two-pane Builder, on the stub DOM."""


class TestChatInputAndMarkdownBlocks:
    """Plan 51fde95b step 12.1: the two quirks plan 52ce5464 carried."""


class TestUsageTiles:
    """Plan 51fde95b step 12.2: the LLM usage row of the dashboard."""


class TestConversationSignals:
    """Plan 51fde95b step 12.3a: the drawer shows the cut-off flag and the classifier records."""


class TestEventLogView:
    """Plan 51fde95b step 12.3b: the Event log panel of the Logs page."""


class TestLaunchFlows:
    """A created instance is never a failed launch; no stale timer."""


class TestConversationDetailRaces:
    """A superseded failure paints nothing, a failure says why, focus follows the view."""


class TestEventLogLoadMore:
    """Load more by `since_seq`, a request token, errors keep the earlier pages."""


class TestBuilderStartInputAndStatusTiming:
    """The input waits for the start reply, an edit with no states hides the graph."""


class TestSmallUiFixes:
    """Graph rows, empty graph, CRLF markdown, six metric columns."""


class TestVisualizerEmptyOption:
    """The empty option clears the view and a late reply cannot undo it."""

    def test_the_empty_agent_option_clears_the_svg_info_and_table(self, probe):
        out = probe("stale_state")["viz_empty_agent"]
        assert out["drawn"] is True and out["drew"] is True and out["cleared"] is None
        assert out["svg"] == "" and out["rows"] == ""
        # The tab has the layout of the FSM tab: an empty view shows the hint over the graph and hides the
        # details panel.
        assert out["info"] == "" and out["source_after_clear"] == ""
        assert out["hint"] == "Select an agent type to visualize"
        assert out["hint_display"] == ""
        assert out["details_after_draw"] == "" and out["details_after_clear"] == "none"


class TestLogsClearCursor:
    """Clear survives every rebuild of the stream; a later record shows."""


class TestLogsClearAcrossLevels:
    """Clear holds across a pill that lowers the minimum level (the server filters by level)."""


class TestLogsClearWaitsAndSearchMatchesWhatIsShown:
    """Plan 9283c1fd step 7 (B5a, B5b): Clear waits for its cursor before a rebuild filters, and the
    search reads the one text the entry shows (module:line, [conversation id], message)."""


class TestMarkdownFencesAndItalicRuns:
    """Plan 9283c1fd step 7 (B6a, B6b); `markdown.mjs` and `markdown_blocks.mjs` stay as they were."""

    CODE = '<pre class="md-code-block"><code>*a* **b** _c_ __d__</code></pre>'


class TestMarkdownStarEmphasisAndRule:
    """Plan c9d908d4 step 2 (C1): a star opens emphasis before a non-space and closes after one; the rule
    pass runs before the list passes. `markdown.mjs` and `markdown_blocks.mjs` stay as they were."""


class TestMarkdownBlocks:
    """Plan f6945fe6 step 6: GFM tables and `>` blockquotes, after the escape (probe
    `markdown_tables.mjs`; `markdown.mjs`, `markdown_blocks.mjs` and `markdown_fences.mjs`
    stay as they were)."""

    TABLE = '<table class="md-table">'
    QUOTE = '<blockquote class="md-quote">'

    @staticmethod
    def _table(head, rows=None):
        body = "".join(rows or [])
        return (
            f'<table class="md-table"><thead>{head}</thead>'
            + (f"<tbody>{body}</tbody>" if rows else "")
            + "</table>"
        )


class TestDrawerDirectOpen:
    """A conversation opened straight in the drawer fetches no hidden detail."""


class TestInstanceList:
    """Plan 9283c1fd step 5 (B3, O1, the dead trace path): `refreshInstances`, `hashInstances`
    and the drawer of a finished agent, over the stub DOM (no browser)."""


class TestJsonColouring:
    """Plan 51fde95b step 14 (D-040): `utils/json_highlight.js` and every page that shows JSON."""


class TestCosmeticSourceRows:
    """Plan c9d908d4 step 2 (C2, C3): rows over the source text, no browser."""


class TestBuilderSaveToLibrary:
    """Plan 276ef57a step 8: Save to library beside Download, on the real module and a DOM stand-in.

    Rendering is not verified in a browser (none exists here): these rows run the page code
    and read the elements the stand-in holds.
    """


# The note of a workflow or agent draft the server did not mark `runnable` (it is exactly an invalid one, plan 030aea07 D-016).
_NOT_VALID_NOTE = (
    "This draft is not valid yet, so it cannot be saved or run as it is. "
    "Describe a change below to fix it."
)


class TestBuilderSpecOnlyLabels:
    """Plan 276ef57a step 8: a workflow or agent artifact is a spec, and Launch says so (from the server's flag)."""


class TestLaunchLibraryList:
    """Plan 276ef57a step 8: the Library list of the FSM launch tab, on the real module."""


class TestBuilderSavesAWorkflowOrAnAgent:
    """Plan 276ef57a step 16.4: a RUNNABLE workflow or agent document saves with its kind and is
    launched from the library; a spec stays a spec (no save, the old label)."""


class TestLaunchLibraryExecutables:
    """Plan 276ef57a step 16.4: the saved workflows and agents under the FSM rows of the Library list."""


class TestDurableSessionsOnThePage:
    """Plan 030aea07 step 22: the session name field, Save session with a name, the Kept as chip, the
    typed forms and Resume; every name is text, a refusal is a line, nothing is sent unasked."""


class TestReviewRoundPartB:
    """Plan 030aea07 step 24, part B: the page rows of the web review (W-1 to W-5, N-1, N-3, N-6).

    `builder_review_b.mjs` answers like the real server: a refused command is a 200 with
    `reply_kind: "refused"`, never an HTTP error (the old probe of the refused edit used an error the
    server never sends, so it passed for the wrong reason)."""


class TestPagesRoundA:
    """Plan bae35b90 step 11: the page fixes of the second monitor audit (Control, launch, drawer, graph, event log).

    The checks run on the stub DOM, not in a browser."""


class TestPagesRoundB:
    """Plan bae35b90 step 12: the Builder page fixes of the second monitor audit (shape guards, Save after Apply, discard).

    The checks run on the stub DOM, not in a browser."""

    @staticmethod
    def _cells(html: str) -> dict[str, str]:
        return dict(
            re.findall(r'class="key">([^<]*)</span><span class="val">([^<]*)', html)
        )


class TestBuilderDiagramFollows:
    """Plan bae35b90 step 14 (D-013): in build mode the diagram follows the draft.

    `builder_diagram_follows.mjs` draws through the real `renderGraph` and answers like the server: undo,
    redo, goto and adopt are model-free and taken on a draft the builder cannot write again. Two causes of
    a diagram that stopped following were found in a browser: that lock, and a slow graph reply of an
    older draft painting over a newer one.
    """


class TestKnowledgePage:
    """Plan f6945fe6 step 7: the Knowledge page, viewer half (`knowledge_page.mjs`).

    The lists, the bundle overview, the concept and skill views and the file tree run on the stub DOM through
    the real modules: hostile names stay text everywhere, only the exact `<what> not configured` 404 is the
    one-line empty state, every pane drops a reply that is not its latest, and ids and paths are encoded.
    """

    _TEMPLATE = (_STATIC.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )
    _APP = (_STATIC / "app.js").read_text(encoding="utf-8")


class TestKnowledgeEditor:
    """Plan f6945fe6 step 8: the Knowledge page, editor half (`knowledge_editor.mjs`), and D-023.

    The probe's text boxes normalise CR LF and a lone CR to LF on every `.value` write, as a browser
    `<textarea>` does, so the posted bodies are what a browser would send: a CR LF file saves as CR LF
    exactly, an LF file as LF, and a mixed file opens view only. The rest: the debounced validate, one
    save at a time, the 409 that keeps the text, the leave guard, create and delete.
    """

    _APP = (_STATIC / "app.js").read_text(encoding="utf-8")
    _TEMPLATE = (_STATIC.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )


class TestRolesOnThePage:
    """Plan 32019baf step 27: roles on the pages. Each role surface draws only when the server
    sent a role (the DOM and the SVG of a role-free run keep their bytes) and escapes every text."""

    _TEMPLATE = (_STATIC.parent / "templates" / "index.html").read_text(
        encoding="utf-8"
    )
    _CSS = (_STATIC / "style.css").read_text(encoding="utf-8")


class TestRolesOnTheBuilderPage:
    """Plan 32019baf step 32: the Builder page shows the roles of a document. Each surface draws
    only when the document has a role, a roleless document keeps its bytes (the hashes were taken
    on the parent commit), and every role text is escaped."""


class TestSharedMarkup:
    """What a page draws through a helper the pages share (plan f5f132be step 4b): the three pagers,
    the chat bubbles and panels, the agent cards and Reset, as each drew them before the helpers."""

    @staticmethod
    def _pager(page, last):
        return (
            f'<button class="btn btn-sm" data-action="{page}-page-prev">&laquo; Prev</button>'
            f'<span class="pagination-info">Page {last} of {last}</span>'
            f'<button class="btn btn-sm" data-action="{page}-page-next" disabled>Next &raquo;</button>'
        )


class TestBuilderTryInputsAndAgentBase:
    """Audit B19: `/try` parses KEY=VALUE for a workflow or agent draft, like the CLI, and a
    built agent document names its pattern in `body.extends`."""


class TestBuilderSteps:
    """Plan 6790f902 step 6: the Steps editor of the Builder (`pages/builder_steps.js`)."""


class TestBuilderRun:
    """Plan 6790f902 step 7: the Run panel of the Steps editor (`pages/builder_steps_run.js`)."""
