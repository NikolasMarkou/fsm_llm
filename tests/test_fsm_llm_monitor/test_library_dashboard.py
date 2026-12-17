"""The dashboard side of the FSM library (plan 276ef57a step 8): what the shipped page calls.

No browser exists in this environment, so rendering is NOT verified here. What is: the node
probes of ``test_static_js.py`` run the real page modules on a DOM stand-in; this file pins the
other side, that every route the page calls exists in the FastAPI app, that the keys the page
reads are the keys the routes send, that the markup and the click table agree, and that the
text that told a user to build a spec with the Python DSL is gone.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import ClassVar

import pytest
from fastapi.testclient import TestClient

import fsm_llm.meta.builder as meta_builder
from fsm_llm.meta import ArtifactType, MetaBuilderResult
from fsm_llm.monitor.server import app, configure
from tests.test_fsm_llm_monitor.support import _manager
from tests.test_fsm_llm_monitor.test_builder_completion import _Agent, _reset
from tests.test_fsm_llm_monitor.test_library_routes import _good

pytestmark = pytest.mark.usefixtures("reset_app")

_MONITOR = Path(__file__).parent.parent.parent / "src" / "fsm_llm" / "monitor"
_STATIC = _MONITOR / "static"


def _read(*parts: str) -> str:
    return _MONITOR.joinpath(*parts).read_text(encoding="utf-8")


_BUILDER = _read("static", "pages", "builder.js")
_LAUNCH = _read("static", "pages", "launch.js")
_API_JS = _read("static", "services", "api.js")
_APP_JS = _read("static", "app.js")
_HTML = _read("templates", "index.html")
_JS_FILES = sorted(_STATIC.rglob("*.js"))


class TestEveryRouteThePageCallsExists:
    """Each ``/api/...`` string of the shipped JS matches a route of the app (the old page
    could name a route that did not exist and nothing noticed until a click)."""

    @staticmethod
    def _paths() -> set[str]:
        found: set[str] = set()
        for path in _JS_FILES:
            text = path.read_text(encoding="utf-8")
            for lit in re.findall(r"""['"`](/api/[^'"`]*)['"`]""", text):
                lit = re.sub(r"\$\{[^}]*\}", "x", lit.split("?")[0])
                # a literal that ends in "/" is a prefix, the id is appended: `/api/x/` + id
                found.add(lit + "x" if lit.endswith("/") else lit)
        return found

    def test_the_scan_sees_the_library_routes(self):
        paths = self._paths()
        assert {"/api/library", "/api/fsm/validate", "/api/fsm/launch"} <= paths

    # Routes a page calls that no server route answers yet: none (the progress route exists since
    # plan 030aea07 step 14 and carries the stage since step 21).
    _PENDING_SERVER_ROUTES: frozenset[str] = frozenset()

    def test_every_literal_matches_a_route(self):
        routes = [r for r in app.routes if hasattr(r, "path_regex")]
        missing = [
            p
            for p in sorted(self._paths())
            if p not in self._PENDING_SERVER_ROUTES
            and not any(r.path_regex.match(p) for r in routes)
        ]
        assert missing == []

    def test_the_library_calls_use_the_method_of_their_route(self, subtests):
        for method, path in [
            ("GET", "/api/library"),
            ("POST", "/api/library"),
            ("POST", "/api/fsm/validate"),
            ("POST", "/api/fsm/launch"),
            ("GET", "/api/builder/result/{session_id}"),
        ]:
            with subtests.test(method=method, path=path):
                assert any(
                    r.path == path and method in getattr(r, "methods", ())
                    for r in app.routes
                    if hasattr(r, "path")
                )


class TestTheKeysThePageReadsAreTheKeysTheRoutesSend:
    @pytest.fixture
    def client(self, tmp_path):
        mgr = _manager()
        mgr.attach_library(tmp_path / "lib")
        configure(manager=mgr)
        return TestClient(app)

    def test_the_library_rows(self, client):
        saved = client.post(
            "/api/library", json={"name": "Greeter", "fsm_json": _good()}
        )
        assert saved.status_code == 200
        assert set(saved.json()) >= {"name", "path", "warnings"}
        assert saved.json()["name"] == "greeter"
        (row,) = client.get("/api/library").json()["fsms"]
        assert set(row) >= {"name", "states", "valid", "description"}
        assert (row["name"], row["states"], row["valid"]) == ("greeter", 2, True)
        for key in ("name", "states", "valid", "description"):
            assert f"r.{key}" in _LAUNCH, key
        for key in ("name", "path", "warnings"):
            assert f"saved.{key}" in _BUILDER, key

    def test_a_second_save_is_409_unless_overwrite_is_sent(self, client):
        body = {"name": "greeter", "fsm_json": _good()}
        assert client.post("/api/library", json=body).status_code == 200
        again = client.post("/api/library", json={**body, "overwrite": False})
        assert again.status_code == 409 and "exists" in again.json()["detail"]
        assert (
            client.post("/api/library", json={**body, "overwrite": True}).status_code
            == 200
        )
        # the page reads the status of the error, and always sends the flag
        assert "e.status === 409" in _BUILDER
        assert "overwrite: overwrite === true" in _API_JS

    def test_the_verdict(self, client):
        client.post("/api/library", json={"name": "greeter", "fsm_json": _good()})
        verdict = client.post(
            "/api/fsm/validate", json={"library_name": "greeter"}
        ).json()
        assert set(verdict) >= {"is_valid", "errors", "warnings"}
        for key in ("is_valid", "errors", "warnings"):
            assert f"verdict.{key}" in _LAUNCH, key

    def test_no_library_is_a_404_the_page_reads_as_not_configured(self):
        configure(manager=_manager())
        client = TestClient(app)
        assert client.get("/api/library").status_code == 404
        assert client.get("/api/library").json()["detail"] == "library not configured"
        assert "e.status === 404" in _API_JS

    def test_the_result_of_a_completed_build(self, monkeypatch):
        result = MetaBuilderResult(
            artifact_type=ArtifactType.WORKFLOW,
            artifact={"name": "W"},
            artifact_json='{"name": "W"}',
            is_valid=True,
            validation_errors=[],
            validation_warnings=["w"],
            repair_rounds_used=1,
        )
        monkeypatch.setattr(meta_builder, "MetaBuilderAgent", _Agent)
        monkeypatch.setattr(_Agent, "get_result", lambda self: result)
        configure(manager=_manager())
        _reset()
        client = TestClient(app)
        sid = client.post("/api/builder/start", json={"model": "m"}).json()[
            "session_id"
        ]
        sent = client.post(
            "/api/builder/send", json={"session_id": sid, "message": "build it"}
        ).json()
        read = client.get(f"/api/builder/result/{sid}").json()
        for body in (sent, read):
            # a valid workflow passed the executable check: the flag is the server's word
            assert body["is_valid"] is True and body["runnable"] is True
            assert body["validation_warnings"] == ["w"]
            assert body["repair_rounds_used"] == 1
        for key in (
            "runnable",
            "validation_warnings",
            "repair_rounds_used",
            "is_valid",
        ):
            assert f"data.{key}" in _BUILDER, key
        _reset()


class TestMarkupAndClickTableAgree:
    # action name -> (function it calls, the source that emits its markup, export keyword)
    _ACTIONS: ClassVar[dict[str, tuple[str, str, str]]] = {
        "save-builder-library": ("saveBuilderToLibrary", _HTML, _BUILDER),
        "launch-library-fsm": ("doLaunchLibraryFSM", _LAUNCH, _LAUNCH),
        "validate-library-fsm": ("validateLibraryFSM", _LAUNCH, _LAUNCH),
        "launch-library-executable": ("doLaunchLibraryExecutable", _LAUNCH, _LAUNCH),
    }

    @pytest.mark.parametrize("action", sorted(_ACTIONS))
    def test_each_new_action_is_emitted_wired_and_exported(self, action):
        func, markup, page = self._ACTIONS[action]
        assert f'data-action="{action}"' in markup
        assert re.search(rf"'{action}':\s*\(\w*\) => \w+\.{func}\(", _APP_JS)
        assert f"export async function {func}(" in page

    _IDS: ClassVar[tuple[str, ...]] = (
        "builder-save-panel",
        "builder-save-form",
        "builder-save-name",
        "builder-save-overwrite",
        "builder-save-btn",
        "builder-save-note",
        "builder-save-status",
        "builder-spec-note",
        "builder-result-notes",
        "launch-library-list",
        "launch-library-result",
    )

    @pytest.mark.parametrize("ident", _IDS)
    def test_every_element_id_the_new_code_reads_is_in_the_template(self, ident):
        assert f'id="{ident}"' in _HTML
        assert f"'{ident}'" in _BUILDER + _LAUNCH

    def test_a_finished_build_offers_a_new_one(self):
        # the completed session takes no message (409), so the page points at the way out
        assert re.search(r'id="builder-new-btn"[^>]*data-action="start-builder"', _HTML)

    def test_the_library_sits_in_the_fsm_tab(self):
        tab = _HTML[
            _HTML.index('id="launch-tab-fsm"') : _HTML.index('id="launch-tab-agent"')
        ]
        assert 'id="launch-library-list"' in tab and 'id="launch-library-result"' in tab


class TestNoPythonDslAdvice:
    """The page told a user who does not write Python to build a spec with a Python DSL."""

    def test_no_script_names_the_python_dsl_or_api_as_the_way_out(self, subtests):
        for path in _JS_FILES:
            with subtests.test(msg=str((lambda p: p.name)(path)), path=path):
                text = path.read_text(encoding="utf-8")
                assert "Python DSL" not in text
                assert "Python API" not in text
                assert "fsm_llm.workflows" not in text and "fsm_llm.agents" not in text

    def test_the_launch_control_of_a_spec_says_so(self):
        assert "This draft is not valid yet" in _BUILDER
        assert "Spec only, not runnable" not in _BUILDER
        # the label comes from the server's flag, not from a guess on the type
        assert "data.runnable" in _BUILDER

    def test_the_old_workflow_note_is_gone(self):
        assert "WORKFLOW_LAUNCH_NOTE" not in _BUILDER
        assert (
            "cannot be launched from the monitor: the server only launches"
            not in _BUILDER
        )


class TestTheLibraryListIsEscaped:
    def test_every_server_text_goes_through_esc(self):
        shared = _LAUNCH[
            _LAUNCH.index("function _rowHtml") : _LAUNCH.index(
                "function _libraryRowHtml"
            )
        ]
        interpolated = re.findall(r"\$\{([^}]*)\}", shared)
        assert interpolated
        # what the callers pass (`meta`, `kindAttr`, `launch`) is pinned below
        fixed = {"name", "badge", "off", "button", "meta", "kindAttr"}
        fixed |= {"launch[0]", "launch?.[1]"}
        for expr in interpolated:
            assert expr in fixed or "esc(" in expr, expr
        assert "const name = esc(r.name);" in shared
        row = _LAUNCH[
            _LAUNCH.index("function _libraryRowHtml") : _LAUNCH.index(
                "function _executableRowHtml"
            )
        ]
        assert re.findall(r"\$\{([^}]*)\}", row) == ["states"]
        assert "states = Number.isFinite" in row

    def test_a_saved_workflow_or_agent_row_escapes_its_name_kind_and_text(self):
        row = _LAUNCH[
            _LAUNCH.index("function _executableRowHtml") : _LAUNCH.index(
                "const _EXECUTABLE_INPUT"
            )
        ]
        assert re.findall(r"\$\{([^}]*)\}", row) == ["kind"]
        # the kind shown is one of two fixed words, never the server's text
        assert (
            "agent = r.kind === 'pattern', kind = agent ? 'agent' : 'workflow';" in row
        )

    def test_a_status_text_is_not_set_with_the_raw_message(self):
        # the save and validate results end in esc() or findingsHtml (which escapes)
        assert "esc(`Saved as ${saved.name} (${saved.path})${how}`)" in _BUILDER
        assert "findingsHtml('Warnings', saved.warnings)" in _BUILDER
        assert "findingsHtml('Errors', verdict.errors)" in _LAUNCH
        dom = _read("static", "utils", "dom.js")
        helper = dom[
            dom.index("export function findingsHtml") : dom.index(
                "export function showStatus"
            )
        ]
        assert "esc(m)" in helper
