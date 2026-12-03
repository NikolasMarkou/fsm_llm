"""Plan f6945fe6: the Knowledge page of the monitor (``fsm-llm-monitor --okf DIR --skills DIR``).

Step 3, the configuration: the two flags follow the ``--library`` rule (a path that exists and is
not a directory is one stderr line and exit 1 before the server is configured, a missing
directory starts and nothing is created), the manager keeps only the resolved root path, and the
lifespan's replacement of a closed manager keeps both roots.

Step 4, the read routes: without its flag every route is a 404 with a fixed detail, every route
is gated by the API key, a hostile bundle name, concept id, skill folder or resource path is a 400
or a 404 and never reads outside the root (a symlinked bundle included), hostile text comes back
as data (the editor text faithful, the view fields control-stripped), and no error body names the
root. The fixture tree ``tests/fixtures/knowledge/`` is copied to a temp directory first. No
network, no model.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path
from unittest import mock
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from fsm_llm.constants import (
    CLI_EXIT_FAILURE,
    CLI_EXIT_INTERRUPTED,
    FILE_EDIT_CODES,
)
from fsm_llm.core.definitions import OKFError, SkillError
from fsm_llm.monitor import __main__ as monitor_main
from fsm_llm.monitor import knowledge
from fsm_llm.monitor import server as server_pkg
from fsm_llm.monitor.server import app, configure, get_manager
from fsm_llm.monitor.server.support import (
    _KNOWLEDGE_STATUS,
    KNOWLEDGE_REFUSED_DETAIL,
)
from tests.conftest import symlink_or_skip
from tests.test_fsm_llm_monitor.support import _manager

pytestmark = pytest.mark.usefixtures("reset_app")

_FLAGS = (("--okf", "okf_root"), ("--skills", "skills_root"))


def _run(monkeypatch, *args) -> tuple[int, mock.Mock]:
    """Run the CLI with ``args``; the server never listens (its run raises Ctrl-C). Returns the
    exit code and the uvicorn ``run`` double."""
    import uvicorn

    monkeypatch.setattr(sys, "argv", ["fsm-llm-monitor", "--no-browser", *args])
    run = mock.Mock(side_effect=KeyboardInterrupt)
    monkeypatch.setattr(uvicorn.Server, "run", run)
    with pytest.raises(SystemExit) as stop:
        monitor_main.main_cli()
    return stop.value.code, run


class TestKnowledgeFlags:
    @pytest.mark.parametrize(("flag", "attr"), _FLAGS)
    def test_a_file_is_one_stderr_line_and_exit_1_before_the_server_step(
        self, flag, attr, tmp_path, monkeypatch, capsys
    ):
        target = tmp_path / "file.txt"
        target.write_text("x", encoding="utf-8")
        before = _manager()
        configure(manager=before)
        spy = mock.Mock(wraps=configure)
        monkeypatch.setattr(server_pkg, "configure", spy)
        code, run = _run(monkeypatch, flag, str(target))
        assert code == CLI_EXIT_FAILURE
        err = capsys.readouterr().err
        assert len(err.strip().splitlines()) == 1
        assert flag in err and "not a directory" in err
        # the refusal comes before `from .server import app, configure`: nothing configured,
        # nothing served, nothing attached
        spy.assert_not_called()
        run.assert_not_called()
        assert get_manager() is before and getattr(before, attr) is None
        assert target.read_text(encoding="utf-8") == "x"

    @pytest.mark.parametrize(("flag", "attr"), _FLAGS)
    def test_a_missing_directory_starts_attached_and_is_not_created(
        self, flag, attr, tmp_path, monkeypatch
    ):
        missing = tmp_path / "later" / "kb"
        code, run = _run(monkeypatch, flag, str(missing))
        assert code == CLI_EXIT_INTERRUPTED and run.call_count == 1
        assert getattr(get_manager(), attr) == missing.resolve()
        assert not (tmp_path / "later").exists()

    @pytest.mark.parametrize(("flag", "attr"), _FLAGS)
    def test_a_directory_is_attached_as_its_resolved_path(
        self, flag, attr, tmp_path, monkeypatch
    ):
        (tmp_path / "kb").mkdir()
        monkeypatch.chdir(tmp_path)
        code, _ = _run(monkeypatch, flag, "kb")
        assert code == CLI_EXIT_INTERRUPTED
        root = getattr(get_manager(), attr)
        assert root == (tmp_path / "kb").resolve() and root.is_absolute()

    def test_both_flags_attach_both_roots_beside_the_library(
        self, tmp_path, monkeypatch
    ):
        okf, skills, lib = tmp_path / "okf", tmp_path / "skills", tmp_path / "lib"
        okf.mkdir()
        skills.mkdir()
        code, _ = _run(
            monkeypatch,
            "--library",
            str(lib),
            "--okf",
            str(okf),
            "--skills",
            str(skills),
        )
        assert code == CLI_EXIT_INTERRUPTED
        mgr = get_manager()
        assert mgr.okf_root == okf.resolve() and mgr.skills_root == skills.resolve()
        assert mgr.library == lib

    def test_no_flag_means_no_roots(self, monkeypatch):
        _run(monkeypatch)
        assert get_manager().okf_root is None and get_manager().skills_root is None

    def test_the_help_names_both_flags_with_dir(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["fsm-llm-monitor", "--help"])
        with pytest.raises(SystemExit) as stop:
            monitor_main.main_cli()
        assert stop.value.code == 0
        out = capsys.readouterr().out
        assert "--okf DIR" in out and "--skills DIR" in out


class TestManagerRoots:
    def test_a_new_manager_has_no_roots(self):
        mgr = _manager()
        assert mgr.okf_root is None and mgr.skills_root is None

    def test_attach_keeps_the_resolved_path_and_creates_nothing(self, tmp_path):
        mgr = _manager()
        mgr.attach_okf(tmp_path / "a" / ".." / "okf")
        mgr.attach_skills(str(tmp_path / "skills"))
        assert mgr.okf_root == (tmp_path / "okf").resolve()
        assert mgr.skills_root == (tmp_path / "skills").resolve()
        assert list(tmp_path.iterdir()) == []

    def test_a_restarted_app_keeps_both_roots(self, tmp_path):
        mgr = _manager()
        mgr.attach_okf(tmp_path / "okf")
        mgr.attach_skills(tmp_path / "skills")
        configure(manager=mgr)
        mgr.close()
        with TestClient(app):  # the lifespan replaces the closed manager
            fresh = get_manager()
            assert fresh is not mgr and not fresh.closed
            assert fresh.okf_root == (tmp_path / "okf").resolve()
            assert fresh.skills_root == (tmp_path / "skills").resolve()

    def test_a_restarted_app_without_roots_stays_without(self):
        mgr = _manager()
        configure(manager=mgr)
        mgr.close()
        with TestClient(app):
            fresh = get_manager()
            assert fresh is not mgr
            assert fresh.okf_root is None and fresh.skills_root is None


# --------------------------------------------------------------------------
# Step 4: the read routes
# --------------------------------------------------------------------------

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "knowledge"
_SECRET = "SECRET-MARKER-outside-the-root"
_HOSTILE = "<img src=x onerror=alert(1)>"
_RLO = "‮"  # a bidi override: kept in the editor text, stripped from a view

_OKF_ROUTES = (
    "/api/okf",
    "/api/okf/demo",
    "/api/okf/demo/concept?id=concepts/alpha",
)
_SKILL_ROUTES = (
    "/api/skills",
    "/api/skills/pdf-tools",
    "/api/skills/pdf-tools/file?path=SKILL.md",
)


def _serve(okf=None, skills=None, *, api_key: str | None = None) -> TestClient:
    mgr = _manager()
    if okf is not None:
        mgr.attach_okf(okf)
    if skills is not None:
        mgr.attach_skills(skills)
    configure(manager=mgr, api_key=api_key)
    return TestClient(app)


@pytest.fixture
def kb(tmp_path) -> Path:
    """A temp copy of the fixture tree (never edit the committed one), with a secret file
    beside both roots that no route may ever show."""
    root = tmp_path / "kb"
    shutil.copytree(_FIXTURE, root)
    (tmp_path / "outside.md").write_text(
        f"---\ntype: Concept\n---\n{_SECRET}\n", encoding="utf-8"
    )
    outside = tmp_path / "outside-skill"
    outside.mkdir()
    (outside / "SKILL.md").write_text(
        f"---\nname: outside-skill\ndescription: {_SECRET}\n---\n{_SECRET}\n",
        encoding="utf-8",
    )
    (outside / "secret.txt").write_text(_SECRET, encoding="utf-8")
    return root


@pytest.fixture
def client(kb) -> TestClient:
    return _serve(kb / "okf", kb / "skills")


def _clean(resp, tmp_path: Path) -> None:
    """The reply names neither the temp root nor the secret beside it."""
    assert str(tmp_path) not in resp.text
    assert _SECRET not in resp.text


class TestNotConfigured:
    @pytest.mark.parametrize("url", _OKF_ROUTES)
    def test_every_okf_route_is_404_okf_not_configured(self, url, kb):
        client = _serve(skills=kb / "skills")
        resp = client.get(url)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "okf not configured"}

    @pytest.mark.parametrize("url", _SKILL_ROUTES)
    def test_every_skills_route_is_404_skills_not_configured(self, url, kb):
        client = _serve(okf=kb / "okf")
        resp = client.get(url)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "skills not configured"}

    def test_a_missing_root_lists_nothing(self, tmp_path):
        client = _serve(tmp_path / "no-okf", tmp_path / "no-skills")
        assert client.get("/api/okf").json() == {"bundles": [], "skipped": 0}
        listed = client.get("/api/skills").json()
        assert listed["skills"] == [] and listed["hidden"] == 0
        assert not (tmp_path / "no-okf").exists()
        assert not (tmp_path / "no-skills").exists()
        resp = client.get("/api/okf/demo")
        assert resp.status_code == 404
        _clean(resp, tmp_path)


class TestApiKeyGate:
    @pytest.mark.parametrize("url", _OKF_ROUTES + _SKILL_ROUTES)
    def test_every_route_is_gated_by_either_header(self, url, kb):
        client = _serve(kb / "okf", kb / "skills", api_key="k")
        assert client.get(url).status_code == 401
        assert client.get(url, headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get(url, headers={"X-API-Key": "k"}).status_code == 200
        bearer = {"Authorization": "Bearer k"}
        assert client.get(url, headers=bearer).status_code == 200

    def test_the_gate_comes_before_the_not_configured_answer(self):
        client = _serve(api_key="k")
        assert client.get("/api/okf").status_code == 401
        assert client.get("/api/skills").status_code == 401


class TestErrorMapping:
    def test_the_status_table_covers_the_edit_vocabulary_exactly(self):
        assert set(_KNOWLEDGE_STATUS) == set(FILE_EDIT_CODES)

    @pytest.mark.parametrize("kind", [OKFError, SkillError])
    @pytest.mark.parametrize(
        ("code", "status"),
        [
            ("bad_name", 400),
            ("invalid", 400),
            ("unsafe_path", 400),
            ("reserved", 400),
            ("too_large", 400),
            ("not_text", 400),
            ("not_found", 404),
            ("exists", 409),
            ("conflict", 409),
        ],
    )
    def test_a_coded_refusal_has_its_status_and_its_fixed_message(
        self, kind, code, status, kb, monkeypatch
    ):
        def refuse(*_a, **_k):
            raise kind("a fixed message", details={"code": code})

        monkeypatch.setattr(knowledge, "okf_bundles", refuse)
        resp = _serve(kb / "okf").get("/api/okf")
        assert resp.status_code == status
        assert resp.json() == {"detail": "a fixed message"}

    @pytest.mark.parametrize("kind", [OKFError, SkillError])
    def test_io_is_a_500_with_a_generic_detail(self, kind, kb, monkeypatch):
        def refuse(*_a, **_k):
            raise kind(f"disk full at {kb}", details={"code": "io"})

        monkeypatch.setattr(knowledge, "skills_list", refuse)
        resp = _serve(skills=kb / "skills").get("/api/skills")
        assert resp.status_code == 500
        assert resp.json() == {"detail": "knowledge I/O error"}
        assert str(kb) not in resp.text

    @pytest.mark.parametrize("details", [None, {"code": "path-refused"}, {"code": 7}])
    def test_no_edit_code_is_a_400_with_a_fixed_detail(self, details, kb, monkeypatch):
        def refuse(*_a, **_k):
            raise OKFError(f"bundle root is not a directory: {kb}", details=details)

        monkeypatch.setattr(knowledge, "okf_overview", refuse)
        resp = _serve(kb / "okf").get("/api/okf/demo")
        assert resp.status_code == 400
        assert resp.json() == {"detail": KNOWLEDGE_REFUSED_DETAIL}
        assert str(kb) not in resp.text

    def test_a_query_value_over_the_cap_is_a_422(self, client):
        resp = client.get("/api/okf/demo/concept", params={"id": "a" * 5000})
        assert resp.status_code == 422

    def test_a_missing_query_value_is_a_422(self, client):
        assert client.get("/api/okf/demo/concept").status_code == 422
        assert client.get("/api/skills/pdf-tools/file").status_code == 422


class TestOkfReads:
    def test_the_bundle_list(self, client, kb):
        (kb / "okf" / ".hidden").mkdir()
        (kb / "okf" / "notes.txt").write_text("x", encoding="utf-8")
        (kb / "okf" / "Bad Name").mkdir()
        assert client.get("/api/okf").json() == {
            "bundles": [{"name": "demo"}],
            "skipped": 1,
        }

    def test_a_symlinked_bundle_is_not_listed_and_never_read(
        self, client, kb, tmp_path
    ):
        outside = tmp_path / "outside-bundle"
        (outside / "concepts").mkdir(parents=True)
        shutil.copy(tmp_path / "outside.md", outside / "concepts" / "secret.md")
        symlink_or_skip(kb / "okf" / "alias", outside, target_is_directory=True)
        listed = client.get("/api/okf").json()
        assert listed["bundles"] == [{"name": "demo"}] and listed["skipped"] == 1
        for url in (
            "/api/okf/alias",
            "/api/okf/alias/concept?id=concepts/secret",
        ):
            resp = client.get(url)
            assert resp.status_code == 400, url
            _clean(resp, tmp_path)

    def test_the_overview_shape(self, client):
        body = client.get("/api/okf/demo").json()
        assert set(body) == {
            "name",
            "okf_version",
            "index_text",
            "incomplete",
            "count",
            "types",
            "reserved",
            "concepts",
            "truncated",
            "issues",
            "issues_truncated",
        }
        assert body["name"] == "demo" and body["okf_version"] == "0.2"
        assert body["count"] == 3 and body["types"] == ["Concept", "Guide"]
        assert body["reserved"] == ["index", "log"]
        assert body["incomplete"] is None and body["truncated"] is False
        assert body["index_text"].startswith("# Concept")
        rows = {row["id"]: row for row in body["concepts"]}
        assert list(rows) == ["concepts/alpha", "concepts/beta", "guides/reviewed"]
        assert rows["concepts/beta"] == {
            "id": "concepts/beta",
            "type": "Concept",
            "title": "Beta",
            "flags": ["stale"],
            "trust": "unverified",
        }
        assert rows["guides/reviewed"]["trust"] == "human-reviewed"

    def test_the_type_filter_and_the_search(self, client):
        def ids(**params):
            resp = client.get("/api/okf/demo", params=params)
            assert resp.status_code == 200
            return [row["id"] for row in resp.json()["concepts"]]

        assert ids(type="guide") == ["guides/reviewed"]
        assert ids(type="nothing") == []
        assert ids(q="stale") == ["concepts/beta"]
        assert ids(q="stale", type="guide") == []
        assert ids(q="") == ["concepts/alpha", "concepts/beta", "guides/reviewed"]

    def test_the_concept_shape_and_its_faithful_text(self, client, kb):
        stored = (kb / "okf" / "demo" / "concepts" / "alpha.md").read_bytes()
        body = client.get(
            "/api/okf/demo/concept", params={"id": "concepts/alpha"}
        ).json()
        assert set(body) == {
            "bundle",
            "id",
            "text",
            "digest",
            "editable",
            "reason",
            "view",
            "issues",
            "issues_truncated",
            "outgoing",
            "backlinks",
        }
        assert body["text"].encode("utf-8") == stored
        assert "# a comment the editor must keep" in body["text"]
        assert body["digest"] == hashlib.sha256(stored).hexdigest()
        assert body["editable"] is True and body["reason"] is None
        view = body["view"]
        assert view["title"] == "Alpha" and view["type"] == "Concept"
        assert view["tags"] == ["demo", "alpha"] and view["status"] == "stable"
        assert view["trust"] == "unverified" and view["flags"] == []
        assert view["body"].startswith("# Alpha")
        assert body["outgoing"] == [
            {"id": "concepts/beta", "title": "Beta"},
            {"id": "guides/reviewed", "title": "Reviewed guide"},
        ]
        assert body["backlinks"] == [] and body["issues"] == []

    def test_backlinks_and_a_non_string_value_as_one_json_line(self, client):
        beta = client.get("/api/okf/demo/concept?id=concepts/beta").json()
        assert beta["backlinks"] == [{"id": "concepts/alpha", "title": "Alpha"}]
        assert beta["view"]["flags"] == ["stale"]
        guide = client.get("/api/okf/demo/concept?id=guides/reviewed").json()
        assert guide["view"]["sources"] == ['{"url": "https://example.com/okf-guide"}']
        assert guide["view"]["trust"] == "human-reviewed"
        assert all("\n" not in value for value in guide["view"]["verified"])

    def test_a_crlf_and_bom_file_comes_back_byte_for_byte(self, client, kb):
        data = "﻿---\r\ntype: Note\r\ntitle: Windows\r\n---\r\nbody\r\n".encode()
        (kb / "okf" / "demo" / "crlf.md").write_bytes(data)
        body = client.get("/api/okf/demo/concept?id=crlf").json()
        assert body["text"].encode("utf-8") == data
        assert body["view"]["title"] == "Windows"

    @pytest.mark.parametrize("stem", ["index", "log"])
    def test_index_and_log_open_view_only(self, client, kb, stem):
        body = client.get(f"/api/okf/demo/concept?id={stem}").json()
        stored = (kb / "okf" / "demo" / f"{stem}.md").read_bytes()
        assert body["text"].encode("utf-8") == stored
        assert body["editable"] is False and body["reason"] == "reserved"
        assert body["issues"] == [] and body["outgoing"] == []

    def test_a_file_that_is_not_utf8_opens_view_only(self, client, kb):
        (kb / "okf" / "demo" / "latin.md").write_bytes(b"---\ntype: X\n---\ncaf\xe9\n")
        body = client.get("/api/okf/demo/concept?id=latin").json()
        assert body["editable"] is False and body["reason"] == "not UTF-8 text"

    def test_hostile_text_comes_back_as_data(self, client, kb):
        text = (
            f"---\ntype: Concept\ntitle: '{_HOSTILE}{_RLO}x'\n"
            f"tags: ['{_HOSTILE}']\nweird: {{a: [1, '{_RLO}']}}\n---\n"
            f"<script>alert(1)</script>{_RLO}\n"
        )
        (kb / "okf" / "demo" / "evil.md").write_text(text, encoding="utf-8")
        resp = client.get("/api/okf/demo/concept?id=evil")
        assert resp.headers["content-type"].startswith("application/json")
        body = resp.json()
        assert body["text"] == text  # the editor holds the stored text, bidi and all
        view = body["view"]
        assert view["title"] == f"{_HOSTILE}x"
        assert view["tags"] == [_HOSTILE]
        assert view["body"] == "<script>alert(1)</script>\n"
        assert view["extra"] == [{"key": "weird", "value": '{"a": [1, ""]}'}]
        assert any(issue["code"] == "control-chars" for issue in body["issues"])
        overview = client.get("/api/okf/demo").json()
        row = next(r for r in overview["concepts"] if r["id"] == "evil")
        assert row["title"] == f"{_HOSTILE}x"

    @pytest.mark.parametrize(
        "name",
        ["..", "Demo", "a b", "demo\x00", "%2e%2e", _HOSTILE, "-x", "a" * 65],
    )
    def test_a_hostile_bundle_name_is_refused(self, client, tmp_path, name):
        for url in (
            f"/api/okf/{quote(name, safe='')}",
            f"/api/okf/{quote(name, safe='')}/concept?id=concepts/alpha",
        ):
            resp = client.get(url)
            assert resp.status_code in (400, 404), (url, resp.status_code)
            _clean(resp, tmp_path)

    @pytest.mark.parametrize(
        "concept_id",
        [
            "../outside",
            "../../outside",
            "/etc/passwd",
            "concepts\\alpha",
            "concepts/alpha\x00",
            ".hidden",
            "concepts/../../outside",
            "",
            "missing",
            "concepts",
            f"{_RLO}x",
        ],
    )
    def test_a_hostile_concept_id_never_reads_outside(
        self, client, tmp_path, concept_id
    ):
        resp = client.get("/api/okf/demo/concept", params={"id": concept_id})
        assert resp.status_code in (400, 404), (concept_id, resp.status_code)
        _clean(resp, tmp_path)

    def test_a_percent_encoded_dot_dot_id_is_refused(self, client, tmp_path):
        resp = client.get("/api/okf/demo/concept?id=%2e%2e%2F%2e%2e%2Foutside")
        assert resp.status_code == 400
        _clean(resp, tmp_path)

    def test_a_symlinked_concept_and_folder_are_refused(self, client, kb, tmp_path):
        demo = kb / "okf" / "demo"
        symlink_or_skip(demo / "link.md", tmp_path / "outside.md")
        symlink_or_skip(demo / "away", tmp_path, target_is_directory=True)
        for concept_id in ("link", "away/outside"):
            resp = client.get("/api/okf/demo/concept", params={"id": concept_id})
            assert resp.status_code == 400, concept_id
            _clean(resp, tmp_path)


class TestSkillsReads:
    def test_the_skill_list(self, client):
        body = client.get("/api/skills").json()
        assert set(body) == {
            "skills",
            "truncated",
            "hidden",
            "incomplete",
            "skipped",
            "issues",
            "issues_truncated",
        }
        assert [row["folder"] for row in body["skills"]] == ["notes", "pdf-tools"]
        assert body["skills"][1] == {
            "folder": "pdf-tools",
            "name": "pdf-tools",
            "description": (
                "Extract text and tables from PDF files. Use when the user names a "
                "PDF or asks to read one."
            ),
            "errors": 0,
            "warnings": 0,
            "editable": True,
            "reason": None,
        }
        assert body["truncated"] is False and body["hidden"] == 0
        assert body["incomplete"] is None and body["skipped"] is None

    def test_a_broken_skill_is_listed_with_its_errors_and_opens(self, client, kb):
        broken = kb / "skills" / "broken"
        broken.mkdir()
        (broken / "SKILL.md").write_text("no frontmatter here\n", encoding="utf-8")
        body = client.get("/api/skills").json()
        row = next(r for r in body["skills"] if r["folder"] == "broken")
        assert row["name"] is None and row["description"] is None
        assert row["errors"] >= 1 and row["editable"] is True
        assert body["skipped"] is not None
        detail = client.get("/api/skills/broken").json()
        assert detail["text"] == "no frontmatter here\n" and detail["name"] is None
        assert any(issue["severity"] == "error" for issue in detail["issues"])

    def test_a_symlinked_skill_folder_is_listed_view_only(self, client, kb):
        symlink_or_skip(
            kb / "skills" / "alias", kb / "skills" / "notes", target_is_directory=True
        )
        rows = {r["folder"]: r for r in client.get("/api/skills").json()["skills"]}
        assert rows["alias"]["editable"] is False
        assert rows["alias"]["reason"] == "the skill folder is a symbolic link"
        assert rows["notes"]["editable"] is True

    def test_a_root_that_is_one_skill_is_view_only(self, kb):
        client = _serve(skills=kb / "skills" / "notes")
        rows = client.get("/api/skills").json()["skills"]
        assert [(r["folder"], r["editable"]) for r in rows] == [("notes", False)]
        assert rows[0]["reason"] == "the root folder is itself one skill"
        detail = client.get("/api/skills/notes").json()
        assert detail["editable"] is False and detail["name"] == "notes"

    def test_a_folder_with_a_control_character_is_hidden(self, client, kb):
        odd = kb / "skills" / f"odd{_RLO}name"
        odd.mkdir()
        (odd / "SKILL.md").write_text(
            "---\nname: oddname\ndescription: d\n---\n", encoding="utf-8"
        )
        body = client.get("/api/skills").json()
        assert body["hidden"] == 1
        assert all(_RLO not in row["folder"] for row in body["skills"])

    def test_the_skill_detail_shape(self, client, kb):
        stored = (kb / "skills" / "pdf-tools" / "SKILL.md").read_bytes()
        body = client.get("/api/skills/pdf-tools").json()
        assert set(body) == {
            "folder",
            "name",
            "description",
            "text",
            "digest",
            "editable",
            "reason",
            "frontmatter",
            "body",
            "files",
            "files_truncated",
            "issues",
            "issues_truncated",
        }
        assert body["text"].encode("utf-8") == stored
        assert body["digest"] == hashlib.sha256(stored).hexdigest()
        assert body["name"] == "pdf-tools" and body["editable"] is True
        assert body["frontmatter"] == [
            {"key": "name", "value": "pdf-tools"},
            {
                "key": "description",
                "value": (
                    "Extract text and tables from PDF files. Use when the user names "
                    "a PDF or asks to read one."
                ),
            },
            {"key": "license", "value": "Apache-2.0"},
            {"key": "allowed-tools", "value": "Read Bash(python scripts/extract.py:*)"},
            {"key": "metadata", "value": '{"author": "fsm-llm tests"}'},
        ]
        assert body["body"].lstrip().startswith("# PDF tools")
        assert body["files"] == ["reference.md", "scripts/extract.py"]
        assert body["issues"] == [] and body["files_truncated"] is False

    def test_a_name_that_differs_from_its_folder_is_an_error_in_the_detail(
        self, client, kb
    ):
        (kb / "skills" / "notes" / "SKILL.md").write_text(
            "---\nname: other\ndescription: d\n---\n", encoding="utf-8"
        )
        issues = client.get("/api/skills/notes").json()["issues"]
        mismatch = [i for i in issues if i["code"] == "name-dir-mismatch"]
        assert [i["severity"] for i in mismatch] == ["error"]

    def test_a_resource_comes_back_byte_for_byte(self, client, kb):
        stored = (kb / "skills" / "pdf-tools" / "scripts" / "extract.py").read_bytes()
        body = client.get(
            "/api/skills/pdf-tools/file", params={"path": "scripts/extract.py"}
        ).json()
        assert body == {
            "folder": "pdf-tools",
            "path": "scripts/extract.py",
            "text": stored.decode("utf-8"),
            "digest": hashlib.sha256(stored).hexdigest(),
            "editable": True,
            "reason": None,
        }

    def test_hostile_skill_text_comes_back_as_data(self, client, kb):
        evil = kb / "skills" / "evil"
        evil.mkdir()
        text = (
            f"---\nname: evil\ndescription: '{_HOSTILE}{_RLO}'\n---\n{_HOSTILE}{_RLO}\n"
        )
        (evil / "SKILL.md").write_text(text, encoding="utf-8")
        rows = {r["folder"]: r for r in client.get("/api/skills").json()["skills"]}
        assert rows["evil"]["description"] == _HOSTILE
        detail = client.get("/api/skills/evil").json()
        assert detail["text"] == text
        assert detail["body"] == f"{_HOSTILE}\n"
        assert {"key": "description", "value": _HOSTILE} in detail["frontmatter"]

    @pytest.mark.parametrize(
        "folder", ["..", "Pdf-Tools", "a\\b", "x\x00", _HOSTILE, ".git", "%2e%2e"]
    )
    def test_a_hostile_folder_is_refused(self, client, tmp_path, folder):
        for url in (
            f"/api/skills/{quote(folder, safe='')}",
            f"/api/skills/{quote(folder, safe='')}/file?path=SKILL.md",
        ):
            resp = client.get(url)
            assert resp.status_code in (400, 404), (url, resp.status_code)
            _clean(resp, tmp_path)

    @pytest.mark.parametrize(
        "path",
        [
            "../notes/SKILL.md",
            "../../outside-skill/secret.txt",
            "/etc/passwd",
            "scripts\\extract.py",
            "scripts/../SKILL.md",
            ".hidden",
            "scripts/x\x00y",
            "skill.md",
            "missing.md",
            "scripts",
            "",
        ],
    )
    def test_a_hostile_resource_path_never_reads_outside(self, client, tmp_path, path):
        resp = client.get("/api/skills/pdf-tools/file", params={"path": path})
        assert resp.status_code in (400, 404), (path, resp.status_code)
        _clean(resp, tmp_path)

    def test_a_symlinked_resource_is_refused(self, client, kb, tmp_path):
        target = tmp_path / "outside-skill" / "secret.txt"
        symlink_or_skip(kb / "skills" / "pdf-tools" / "leak.txt", target)
        resp = client.get("/api/skills/pdf-tools/file?path=leak.txt")
        assert resp.status_code == 400
        _clean(resp, tmp_path)
        detail = client.get("/api/skills/pdf-tools").json()
        assert "leak.txt" not in detail["files"]
        _clean(client.get("/api/skills"), tmp_path)
