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

Step 5, the write routes: every write is gated, refused from a foreign origin, capped at 1 MiB
and closed to stray fields; a save carries the digest it opened (a stale one is a 409, a create
of an existing name a 409, the disk unchanged), an unchanged save is byte-identical (CRLF, BOM,
mode), a text the check refuses is a 400 with its issues and every other refusal is
``{detail}``; a validate answers the issues and a bounded line diff and writes nothing; two
saves racing on one digest give one 200 and one 409 (D-004: the row fails with the lock
removed).
"""

from __future__ import annotations

import difflib
import hashlib
import os
import shutil
import sys
import time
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
        target.write_text("x", encoding="utf-8", newline="")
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
        f"---\ntype: Concept\n---\n{_SECRET}\n", encoding="utf-8", newline=""
    )
    outside = tmp_path / "outside-skill"
    outside.mkdir()
    (outside / "SKILL.md").write_text(
        f"---\nname: outside-skill\ndescription: {_SECRET}\n---\n{_SECRET}\n",
        encoding="utf-8",
        newline="",
    )
    (outside / "secret.txt").write_text(_SECRET, encoding="utf-8", newline="")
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
        (kb / "okf" / "notes.txt").write_text("x", encoding="utf-8", newline="")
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

    @pytest.mark.parametrize("stem", ["index", "log"])
    def test_index_and_log_that_are_not_utf8_stay_reserved(self, client, kb, stem):
        (kb / "okf" / "demo" / f"{stem}.md").write_bytes(b"# caf\xe9\n")
        body = client.get(f"/api/okf/demo/concept?id={stem}").json()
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
        (kb / "okf" / "demo" / "evil.md").write_text(text, encoding="utf-8", newline="")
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
        (broken / "SKILL.md").write_text(
            "no frontmatter here\n", encoding="utf-8", newline=""
        )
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
            "---\nname: oddname\ndescription: d\n---\n", encoding="utf-8", newline=""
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
            "---\nname: other\ndescription: d\n---\n", encoding="utf-8", newline=""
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
        (evil / "SKILL.md").write_text(text, encoding="utf-8", newline="")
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


# --------------------------------------------------------------------------
# Step 5: the write routes
# --------------------------------------------------------------------------

_DIGEST = "0" * 64
# (method, url, json body, query params) of each write route on the fixture
_OKF_WRITES = (
    ("POST", "/api/okf", {"name": "fresh"}, None),
    ("POST", "/api/okf/demo/validate", {"id": "concepts/alpha", "text": "x"}, None),
    (
        "POST",
        "/api/okf/demo/concept",
        {
            "id": "concepts/new",
            "text": "---\ntype: Note\n---\n",
            "expected_digest": None,
        },
        None,
    ),
    (
        "DELETE",
        "/api/okf/demo/concept",
        None,
        {"id": "concepts/beta", "digest": _DIGEST},
    ),
)
_SKILL_WRITES = (
    ("POST", "/api/skills", {"folder": "fresh"}, None),
    ("POST", "/api/skills/pdf-tools/validate", {"path": "SKILL.md", "text": "x"}, None),
    (
        "POST",
        "/api/skills/pdf-tools/file",
        {"path": "notes.md", "text": "n\n", "expected_digest": None},
        None,
    ),
    (
        "DELETE",
        "/api/skills/pdf-tools/file",
        None,
        {"path": "reference.md", "digest": _DIGEST},
    ),
)


def _send(client: TestClient, method, url, body=None, params=None, **kw):
    if method == "DELETE":
        return client.delete(url, params=params, **kw)
    return client.post(url, json=body, params=params, **kw)


def _tree(root: Path) -> dict[str, tuple[str, bytes | None, int]]:
    """Every entry under *root*: its kind, bytes (files) and permission bits."""
    found = {}
    for path in sorted(root.rglob("*")):
        info = path.lstat()
        kind = "link" if path.is_symlink() else "dir" if path.is_dir() else "file"
        data = path.read_bytes() if kind == "file" else None
        found[path.relative_to(root).as_posix()] = (kind, data, info.st_mode & 0o7777)
    return found


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _open_concept(client, cid: str) -> dict:
    resp = client.get("/api/okf/demo/concept", params={"id": cid})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _save_concept(client, cid: str, text: str, digest: str | None):
    return client.post(
        "/api/okf/demo/concept",
        json={"id": cid, "text": text, "expected_digest": digest},
    )


class TestWriteRoutesGate:
    @pytest.mark.parametrize(("method", "url", "body", "params"), _OKF_WRITES)
    def test_every_okf_write_is_404_okf_not_configured(
        self, method, url, body, params, kb
    ):
        before = _tree(kb)
        resp = _send(_serve(skills=kb / "skills"), method, url, body, params)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "okf not configured"}
        assert _tree(kb) == before

    @pytest.mark.parametrize(("method", "url", "body", "params"), _SKILL_WRITES)
    def test_every_skills_write_is_404_skills_not_configured(
        self, method, url, body, params, kb
    ):
        before = _tree(kb)
        resp = _send(_serve(okf=kb / "okf"), method, url, body, params)
        assert resp.status_code == 404
        assert resp.json() == {"detail": "skills not configured"}
        assert _tree(kb) == before

    @pytest.mark.parametrize(
        ("method", "url", "body", "params"), _OKF_WRITES + _SKILL_WRITES
    )
    def test_every_write_needs_the_api_key(self, method, url, body, params, kb):
        client = _serve(kb / "okf", kb / "skills", api_key="k")
        before = _tree(kb)
        assert _send(client, method, url, body, params).status_code == 401
        wrong = {"X-API-Key": "wrong"}
        assert (
            _send(client, method, url, body, params, headers=wrong).status_code == 401
        )
        assert _tree(kb) == before
        resp = _send(client, method, url, body, params, headers={"X-API-Key": "k"})
        assert resp.status_code != 401

    @pytest.mark.parametrize("origin", ["http://evil.example", "null"])
    @pytest.mark.parametrize(
        ("method", "url", "body", "params"), _OKF_WRITES + _SKILL_WRITES
    )
    def test_a_foreign_origin_is_403_and_writes_nothing(
        self, method, url, body, params, origin, client, kb
    ):
        before = _tree(kb)
        resp = _send(client, method, url, body, params, headers={"Origin": origin})
        assert resp.status_code == 403
        assert _tree(kb) == before

    @pytest.mark.parametrize(
        "url",
        [
            "/api/okf",
            "/api/okf/demo/validate",
            "/api/okf/demo/concept",
            "/api/skills",
            "/api/skills/pdf-tools/validate",
            "/api/skills/pdf-tools/file",
        ],
    )
    def test_a_body_over_one_mib_is_413(self, url, client, kb):
        before = _tree(kb)
        resp = client.post(
            url,
            content=b'{"text": "' + b"a" * 1_100_000 + b'"}',
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 413
        assert _tree(kb) == before

    @pytest.mark.parametrize(
        ("method", "url", "body", "params"),
        [row for row in _OKF_WRITES + _SKILL_WRITES if row[0] == "POST"],
    )
    def test_a_stray_body_field_is_422(self, method, url, body, params, client, kb):
        before = _tree(kb)
        resp = _send(client, method, url, {**body, "path_on_disk": "/etc"}, params)
        assert resp.status_code == 422
        assert _tree(kb) == before

    @pytest.mark.parametrize(
        ("url", "body"),
        [
            ("/api/okf/demo/concept", {"id": "concepts/new", "text": "x"}),
            ("/api/skills/pdf-tools/file", {"path": "n.md", "text": "x"}),
        ],
    )
    def test_a_save_without_expected_digest_is_422(self, url, body, client, kb):
        before = _tree(kb)
        assert client.post(url, json=body).status_code == 422
        assert _tree(kb) == before

    @pytest.mark.parametrize(
        "url", ["/api/okf/demo/concept", "/api/skills/pdf-tools/file"]
    )
    def test_a_delete_without_a_digest_is_422(self, url, client):
        params = {"id": "concepts/beta"} if "okf" in url else {"path": "reference.md"}
        assert client.delete(url, params=params).status_code == 422

    def test_a_text_over_the_character_cap_is_422(self, client, kb):
        before = _tree(kb)
        resp = client.post(
            "/api/okf/demo/validate", json={"id": "a", "text": "a" * 262_145}
        )
        assert resp.status_code == 422
        assert _tree(kb) == before


class TestOkfWrites:
    def test_create_a_bundle_then_open_it(self, client, kb):
        resp = client.post("/api/okf", json={"name": "fresh"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["name"] == "fresh" and body["count"] == 0
        assert body["concepts"] == [] and (kb / "okf" / "fresh").is_dir()
        assert client.get("/api/okf/fresh").json() == body
        names = [row["name"] for row in client.get("/api/okf").json()["bundles"]]
        assert "fresh" in names

    def test_create_an_existing_bundle_is_409_and_changes_nothing(self, client, kb):
        before = _tree(kb)
        resp = client.post("/api/okf", json={"name": "demo"})
        assert resp.status_code == 409
        assert set(resp.json()) == {"detail"}
        assert _tree(kb) == before

    @pytest.mark.parametrize("name", ["../x", "Demo", "a/b", ".hidden", ""])
    def test_a_bad_bundle_name_is_400_and_creates_nothing(
        self, name, client, kb, tmp_path
    ):
        before = _tree(tmp_path)
        resp = client.post("/api/okf", json={"name": name})
        assert resp.status_code == 400
        _clean(resp, tmp_path)
        assert _tree(tmp_path) == before

    def test_the_first_create_makes_a_missing_root(self, tmp_path):
        root = tmp_path / "later" / "okf"
        client = _serve(okf=root)
        assert client.post("/api/okf", json={"name": "first"}).status_code == 200
        assert (root / "first").is_dir()

    def test_create_a_concept_then_open_it(self, client, kb):
        text = "---\ntype: Note\ntitle: Fresh\n---\nA new note.\n"
        resp = _save_concept(client, "notes/fresh", text, None)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        stored = (kb / "okf" / "demo" / "notes" / "fresh.md").read_bytes()
        assert stored == text.encode("utf-8")
        assert body["saved_digest"] == body["digest"] == _sha(stored)
        assert body["text"] == text and body["view"]["title"] == "Fresh"
        opened = _open_concept(client, "notes/fresh")
        assert {k: v for k, v in body.items() if k != "saved_digest"} == opened

    def test_the_save_reply_has_the_concept_shape_plus_saved_digest(self, client):
        opened = _open_concept(client, "concepts/alpha")
        body = _save_concept(
            client, "concepts/alpha", opened["text"], opened["digest"]
        ).json()
        assert set(body) == set(opened) | {"saved_digest"}

    def test_an_unchanged_save_of_a_crlf_bom_file_is_byte_identical(self, client, kb):
        data = "﻿---\r\ntype: Note\r\ntitle: Windows\r\n# kept\r\n---\r\nbody".encode()
        target = kb / "okf" / "demo" / "crlf.md"
        target.write_bytes(data)
        target.chmod(0o640)
        opened = _open_concept(client, "crlf")
        resp = _save_concept(client, "crlf", opened["text"], opened["digest"])
        assert resp.status_code == 200, resp.text
        assert target.read_bytes() == data
        if sys.platform != "win32":  # Windows keeps no POSIX permission bits
            assert target.stat().st_mode & 0o777 == 0o640
        assert resp.json()["digest"] == opened["digest"] == _sha(data)

    def test_an_edited_save_writes_exactly_the_text_sent(self, client, kb):
        opened = _open_concept(client, "concepts/alpha")
        text = opened["text"].replace("status: stable", "status: draft") + "\r\nend"
        resp = _save_concept(client, "concepts/alpha", text, opened["digest"])
        assert resp.status_code == 200, resp.text
        stored = (kb / "okf" / "demo" / "concepts" / "alpha.md").read_bytes()
        assert stored == text.encode("utf-8")
        assert resp.json()["digest"] == _sha(stored) != opened["digest"]

    def test_a_stale_digest_is_409_and_the_disk_is_unchanged(self, client, kb):
        opened = _open_concept(client, "concepts/alpha")
        target = kb / "okf" / "demo" / "concepts" / "alpha.md"
        target.write_bytes(target.read_bytes() + b"\nedited elsewhere\n")
        before = _tree(kb)
        resp = _save_concept(
            client, "concepts/alpha", "---\ntype: X\n---\n", opened["digest"]
        )
        assert resp.status_code == 409
        assert resp.json() == {"detail": "the file changed since it was read"}
        assert _tree(kb) == before

    def test_a_create_of_an_existing_id_is_409_and_the_disk_is_unchanged(
        self, client, kb
    ):
        before = _tree(kb)
        resp = _save_concept(client, "concepts/alpha", "---\ntype: X\n---\n", None)
        assert resp.status_code == 409
        assert set(resp.json()) == {"detail"}
        assert _tree(kb) == before

    def test_a_text_the_check_refuses_is_400_with_its_issues(
        self, client, kb, tmp_path
    ):
        before = _tree(kb)
        resp = _save_concept(
            client, "concepts/new", "---\ntype: [unclosed\n---\n", None
        )
        assert resp.status_code == 400
        body = resp.json()
        assert set(body) == {"detail", "issues"}
        assert body["detail"] == "the text does not load as an OKF concept"
        assert body["issues"] and all(i["severity"] == "error" for i in body["issues"])
        assert {"severity", "code", "message"} <= set(body["issues"][0])
        _clean(resp, tmp_path)
        assert _tree(kb) == before

    @pytest.mark.parametrize("cid", ["index", "a/LOG", "../escape", "a\\b"])
    def test_another_refusal_stays_detail_only(self, cid, client, kb, tmp_path):
        before = _tree(tmp_path)
        resp = _save_concept(client, cid, "---\ntype: X\n---\n", None)
        assert resp.status_code == 400
        assert set(resp.json()) == {"detail"}
        _clean(resp, tmp_path)
        assert _tree(tmp_path) == before

    def test_a_save_into_a_missing_bundle_is_404(self, client, tmp_path):
        resp = client.post(
            "/api/okf/nope/concept",
            json={"id": "a", "text": "---\ntype: X\n---\n", "expected_digest": None},
        )
        assert resp.status_code == 404
        _clean(resp, tmp_path)
        assert not (tmp_path / "kb" / "okf" / "nope").exists()

    def test_delete_with_a_wrong_digest_is_409_and_keeps_the_file(self, client, kb):
        before = _tree(kb)
        resp = client.delete(
            "/api/okf/demo/concept", params={"id": "concepts/beta", "digest": _DIGEST}
        )
        assert resp.status_code == 409
        assert _tree(kb) == before

    def test_delete_with_its_digest_removes_only_that_file(self, client, kb):
        opened = _open_concept(client, "concepts/beta")
        resp = client.delete(
            "/api/okf/demo/concept",
            params={"id": "concepts/beta", "digest": opened["digest"]},
        )
        assert resp.status_code == 200
        assert resp.json() == {"bundle": "demo", "id": "concepts/beta", "deleted": True}
        assert not (kb / "okf" / "demo" / "concepts" / "beta.md").exists()
        assert (kb / "okf" / "demo" / "concepts" / "alpha.md").exists()
        again = client.delete(
            "/api/okf/demo/concept",
            params={"id": "concepts/beta", "digest": opened["digest"]},
        )
        assert again.status_code == 404

    def test_delete_of_index_is_400(self, client, kb):
        digest = _sha((kb / "okf" / "demo" / "index.md").read_bytes())
        resp = client.delete(
            "/api/okf/demo/concept", params={"id": "index", "digest": digest}
        )
        assert resp.status_code == 400
        assert (kb / "okf" / "demo" / "index.md").exists()


def _validate_okf(client, cid: str, text: str) -> dict:
    resp = client.post("/api/okf/demo/validate", json={"id": cid, "text": text})
    assert resp.status_code == 200, resp.text
    return resp.json()


class TestValidate:
    def test_a_one_line_change_is_one_del_and_one_add_row(self, client, kb):
        before = _tree(kb)
        opened = _open_concept(client, "concepts/alpha")
        text = opened["text"].replace("status: stable", "status: draft")
        body = _validate_okf(client, "concepts/alpha", text)
        assert set(body) == {
            "bundle",
            "id",
            "valid",
            "issues",
            "issues_truncated",
            "exists",
            "stored_digest",
            "changed",
            "diff",
            "diff_omitted",
        }
        assert body["valid"] is True and body["exists"] is True
        assert body["stored_digest"] == opened["digest"] and body["changed"] is True
        assert body["diff_omitted"] is False
        rows = body["diff"]
        assert rows[0] == {"kind": "hunk", "text": "@@ -4,7 +4,7 @@"}
        changed = [r for r in rows if r["kind"] in ("add", "del")]
        assert changed == [
            {"kind": "del", "text": "status: stable"},
            {"kind": "add", "text": "status: draft"},
        ]
        assert {r["kind"] for r in rows} == {"hunk", "ctx", "add", "del"}
        assert {"kind": "ctx", "text": "# a comment the editor must keep"} in rows
        assert _tree(kb) == before  # a validate writes nothing

    def test_an_unchanged_text_has_no_rows(self, client):
        opened = _open_concept(client, "concepts/alpha")
        body = _validate_okf(client, "concepts/alpha", opened["text"])
        assert body["diff"] == [] and body["changed"] is False

    def test_a_line_end_change_is_a_changed_line(self, client):
        opened = _open_concept(client, "concepts/alpha")
        body = _validate_okf(
            client, "concepts/alpha", opened["text"].replace("\n", "\r\n", 1)
        )
        kinds = [r["kind"] for r in body["diff"]]
        assert kinds.count("del") == 1 and kinds.count("add") == 1
        assert {"kind": "del", "text": "---"} in body["diff"]
        assert {"kind": "add", "text": "---"} in body["diff"]

    def test_a_new_id_diffs_against_an_empty_text(self, client):
        body = _validate_okf(client, "concepts/new", "---\ntype: Note\n---\nbody\n")
        assert body["exists"] is False and body["stored_digest"] is None
        assert body["changed"] is True and body["valid"] is True
        assert [r["kind"] for r in body["diff"]] == ["hunk", "add", "add", "add", "add"]

    def test_issues_of_the_check_come_back(self, client):
        body = _validate_okf(client, "index", "---\ntype: [x\n---\n")
        codes = {i["code"] for i in body["issues"]}
        assert body["valid"] is False and "id-reserved" in codes
        bad = _validate_okf(client, "../x", "x")
        assert bad["valid"] is False and bad["exists"] is False
        assert "id-unsafe" in {i["code"] for i in bad["issues"]}

    def test_the_rows_are_cut_with_a_more_row(self, client):
        from fsm_llm.monitor.constants import MAX_KNOWLEDGE_DIFF_LINES

        text = "---\ntype: Note\n---\n" + "".join(f"line {i}\n" for i in range(600))
        body = _validate_okf(client, "concepts/new", text)
        rows = body["diff"]
        assert len(rows) == MAX_KNOWLEDGE_DIFF_LINES + 1
        total = 1 + 603  # one hunk header, then every line added
        assert rows[-1] == {
            "kind": "more",
            "text": f"and {total - MAX_KNOWLEDGE_DIFF_LINES} more lines",
        }

    def test_the_diff_is_omitted_over_the_input_cap(self, client):
        from fsm_llm.monitor.constants import MAX_KNOWLEDGE_DIFF_INPUT_LINES

        text = "\n" * (MAX_KNOWLEDGE_DIFF_INPUT_LINES + 1)
        body = _validate_okf(client, "concepts/alpha", text)
        assert body["diff"] is None and body["diff_omitted"] is True
        assert body["changed"] is True

    def test_a_hostile_line_is_stripped_in_its_row_and_flagged(self, client):
        opened = _open_concept(client, "concepts/alpha")
        text = opened["text"].replace("status: stable", f"status: {_RLO}{_HOSTILE}")
        body = _validate_okf(client, "concepts/alpha", text)
        added = [r["text"] for r in body["diff"] if r["kind"] == "add"]
        assert added == [f"status: {_HOSTILE}"]  # data, the bidi override removed
        assert "control-chars" in {i["code"] for i in body["issues"]}

    def test_a_validate_into_a_missing_bundle_is_404(self, client):
        resp = client.post("/api/okf/nope/validate", json={"id": "a", "text": "x"})
        assert resp.status_code == 404

    def test_a_skill_file_validate(self, client, kb):
        stored = (kb / "skills" / "pdf-tools" / "SKILL.md").read_text(encoding="utf-8")
        text = stored.replace("license: Apache-2.0", "license: MIT")
        resp = client.post(
            "/api/skills/pdf-tools/validate", json={"path": "SKILL.md", "text": text}
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["folder"] == "pdf-tools" and body["path"] == "SKILL.md"
        assert body["valid"] is True and body["exists"] is True
        assert [r for r in body["diff"] if r["kind"] in ("add", "del")] == [
            {"kind": "del", "text": "license: Apache-2.0"},
            {"kind": "add", "text": "license: MIT"},
        ]
        renamed = stored.replace("name: pdf-tools", "name: other")
        resp = client.post(
            "/api/skills/pdf-tools/validate", json={"path": "SKILL.md", "text": renamed}
        )
        assert resp.json()["valid"] is False
        new = client.post(
            "/api/skills/pdf-tools/validate",
            json={"path": "docs/new.md", "text": "a\n"},
        ).json()
        assert new["exists"] is False and new["valid"] is True
        assert (
            client.post(
                "/api/skills/nope/validate", json={"path": "SKILL.md", "text": "x"}
            ).status_code
            == 404
        )


def _open_skill_file(client, path: str) -> dict:
    resp = client.get("/api/skills/pdf-tools/file", params={"path": path})
    assert resp.status_code == 200, resp.text
    return resp.json()


def _save_skill(client, path: str, text: str, digest: str | None, folder="pdf-tools"):
    return client.post(
        f"/api/skills/{folder}/file",
        json={"path": path, "text": text, "expected_digest": digest},
    )


class TestSkillWrites:
    def test_create_a_skill_then_open_it(self, client, kb):
        resp = client.post("/api/skills", json={"folder": "fresh-skill"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["folder"] == "fresh-skill" and body["name"] == "fresh-skill"
        assert body["editable"] is True and body["issues"] == []
        assert client.get("/api/skills/fresh-skill").json() == body
        folders = [row["folder"] for row in client.get("/api/skills").json()["skills"]]
        assert "fresh-skill" in folders

    def test_create_an_existing_skill_is_409_and_changes_nothing(self, client, kb):
        before = _tree(kb)
        assert client.post("/api/skills", json={"folder": "notes"}).status_code == 409
        assert _tree(kb) == before

    def test_the_first_create_makes_a_missing_root(self, tmp_path):
        root = tmp_path / "later" / "skills"
        client = _serve(skills=root)
        assert client.post("/api/skills", json={"folder": "first"}).status_code == 200
        assert (root / "first" / "SKILL.md").is_file()

    def test_an_unchanged_skill_md_save_is_byte_identical_and_answers_the_detail(
        self, client, kb
    ):
        target = kb / "skills" / "pdf-tools" / "SKILL.md"
        data = target.read_bytes()
        opened = client.get("/api/skills/pdf-tools").json()
        resp = _save_skill(client, "SKILL.md", opened["text"], opened["digest"])
        assert resp.status_code == 200, resp.text
        assert target.read_bytes() == data
        body = resp.json()
        assert set(body) == set(opened) | {"path", "saved_digest"}
        assert body["path"] == "SKILL.md" and body["saved_digest"] == _sha(data)
        assert body["frontmatter"] == opened["frontmatter"]

    def test_a_resource_save_keeps_its_execute_bit_and_answers_the_file(
        self, client, kb
    ):
        target = kb / "skills" / "pdf-tools" / "scripts" / "extract.py"
        target.chmod(0o755)
        opened = _open_skill_file(client, "scripts/extract.py")
        text = opened["text"] + "# edited\r\n"
        resp = _save_skill(client, "scripts/extract.py", text, opened["digest"])
        assert resp.status_code == 200, resp.text
        assert target.read_bytes() == text.encode("utf-8")
        if sys.platform != "win32":  # Windows keeps no POSIX permission bits
            assert target.stat().st_mode & 0o777 == 0o755
        body = resp.json()
        assert body == {
            **_open_skill_file(client, "scripts/extract.py"),
            "saved_digest": _sha(text.encode("utf-8")),
        }

    def test_create_a_resource_then_open_it(self, client, kb):
        resp = _save_skill(client, "docs/usage.md", "Use it.\n", None)
        assert resp.status_code == 200, resp.text
        assert (kb / "skills" / "pdf-tools" / "docs" / "usage.md").read_bytes() == (
            b"Use it.\n"
        )
        opened = _open_skill_file(client, "docs/usage.md")
        assert opened["text"] == "Use it.\n"
        assert resp.json() == {**opened, "saved_digest": opened["digest"]}

    def test_a_stale_digest_is_409_and_the_disk_is_unchanged(self, client, kb):
        opened = _open_skill_file(client, "reference.md")
        (kb / "skills" / "pdf-tools" / "reference.md").write_text(
            "changed\n", encoding="utf-8", newline=""
        )
        before = _tree(kb)
        resp = _save_skill(client, "reference.md", "mine\n", opened["digest"])
        assert resp.status_code == 409
        assert _tree(kb) == before

    def test_a_create_of_an_existing_file_is_409(self, client, kb):
        before = _tree(kb)
        assert _save_skill(client, "reference.md", "x\n", None).status_code == 409
        assert _tree(kb) == before

    def test_a_skill_md_with_another_name_is_400_with_its_issues(
        self, client, kb, tmp_path
    ):
        opened = client.get("/api/skills/notes").json()
        before = _tree(kb)
        text = opened["text"].replace("name: notes", "name: other")
        resp = _save_skill(client, "SKILL.md", text, opened["digest"], folder="notes")
        assert resp.status_code == 400
        body = resp.json()
        assert set(body) == {"detail", "issues"}
        assert "name-dir-mismatch" in {i["code"] for i in body["issues"]}
        _clean(resp, tmp_path)
        assert _tree(kb) == before

    def test_delete_of_skill_md_is_400_and_keeps_it(self, client, kb):
        target = kb / "skills" / "pdf-tools" / "SKILL.md"
        before = _tree(kb)
        resp = client.delete(
            "/api/skills/pdf-tools/file",
            params={"path": "SKILL.md", "digest": _sha(target.read_bytes())},
        )
        assert resp.status_code == 400
        assert set(resp.json()) == {"detail"}
        assert _tree(kb) == before

    def test_delete_with_a_wrong_digest_is_409_then_with_its_digest_is_200(
        self, client, kb
    ):
        before = _tree(kb)
        params = {"path": "reference.md", "digest": _DIGEST}
        assert (
            client.delete("/api/skills/pdf-tools/file", params=params).status_code
            == 409
        )
        assert _tree(kb) == before
        opened = _open_skill_file(client, "reference.md")
        params["digest"] = opened["digest"]
        resp = client.delete("/api/skills/pdf-tools/file", params=params)
        assert resp.status_code == 200
        assert resp.json() == {
            "folder": "pdf-tools",
            "path": "reference.md",
            "deleted": True,
        }
        assert not (kb / "skills" / "pdf-tools" / "reference.md").exists()

    def test_delete_of_a_folder_is_refused(self, client, kb):
        before = _tree(kb)
        resp = client.delete(
            "/api/skills/pdf-tools/file", params={"path": "scripts", "digest": _DIGEST}
        )
        assert resp.status_code == 400
        assert _tree(kb) == before


def _race(post, wrap_target: str, monkeypatch) -> list[int]:
    """Run *post* in two threads at once, with the read of the stored file inside the
    writer's lock slowed down, so two saves that both passed the digest check would both
    write: the statuses, sorted."""
    import importlib
    import threading
    import time

    module_name, _, name = wrap_target.rpartition(".")
    module = importlib.import_module(module_name)
    real = getattr(module, name)

    def slow(*args, **kwargs):
        found = real(*args, **kwargs)
        time.sleep(0.3)
        return found

    monkeypatch.setattr(module, name, slow)
    start = threading.Barrier(2)
    statuses: list[int] = []

    def run(index: int) -> None:
        start.wait()
        statuses.append(post(index).status_code)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    return sorted(statuses)


class TestConcurrentSaves:
    """Two saves with the same opened digest: the digest check and the write share one lock
    hold (D-004), so exactly one wins and the other is a 409. With the lock removed both
    pass the check and both write (a mutant run fails this row)."""

    def test_two_okf_saves_with_one_digest(self, client, kb, monkeypatch):
        opened = _open_concept(client, "concepts/alpha")
        texts = [opened["text"] + f"\nwriter {i}\n" for i in range(2)]
        statuses = _race(
            lambda i: _save_concept(
                client, "concepts/alpha", texts[i], opened["digest"]
            ),
            "fsm_llm.okf.editing._read_stored_for_change",
            monkeypatch,
        )
        assert statuses == [200, 409]
        stored = (kb / "okf" / "demo" / "concepts" / "alpha.md").read_text(
            encoding="utf-8"
        )
        assert stored in texts

    def test_two_skill_saves_with_one_digest(self, client, kb, monkeypatch):
        opened = _open_skill_file(client, "reference.md")
        texts = [opened["text"] + f"\nwriter {i}\n" for i in range(2)]
        statuses = _race(
            lambda i: _save_skill(client, "reference.md", texts[i], opened["digest"]),
            "fsm_llm.skills.editing._read_stored_for_change",
            monkeypatch,
        )
        assert statuses == [200, 409]
        stored = (kb / "skills" / "pdf-tools" / "reference.md").read_text(
            encoding="utf-8"
        )
        assert stored in texts


def _stride_text(stride: int) -> str:
    """A file at the diff's line cap: 100 values, each line about 50 times (under
    difflib's autojunk share), the worst case the routes review found (plan f6945fe6
    step 10, R3)."""
    lines = "".join(f"p{(i * stride) % 100}\n" for i in range(4997))
    return f"---\ntype: Concept\n---\n{lines}"


class TestReviewFixes:
    """Step 10 of plan f6945fe6, fix round A, through the real HTTP path: each row failed
    on the parent commit."""

    def test_a_linked_folder_with_no_skill_md_reads_nothing(self, client, kb, tmp_path):
        # A2: a link under the skills root to a directory that is no skill is not followed
        symlink_or_skip(kb / "skills" / "slash", tmp_path, target_is_directory=True)
        for path in ("outside.md", "outside-skill/secret.txt"):
            resp = client.get("/api/skills/slash/file", params={"path": path})
            assert resp.status_code == 404, resp.text
            _clean(resp, tmp_path)
        assert client.get("/api/skills/slash").status_code == 404

    def test_a_real_folder_with_no_skill_md_has_no_resource(self, client, kb, tmp_path):
        orphan = kb / "skills" / "orphan"
        orphan.mkdir()
        (orphan / "note.md").write_text("x\n", encoding="utf-8", newline="")
        before = _tree(kb)
        resp = client.get("/api/skills/orphan/file", params={"path": "note.md"})
        assert resp.status_code == 404
        resp = _save_skill(client, "new.md", "x\n", None, folder="orphan")
        assert resp.status_code == 404
        resp = client.post(
            "/api/skills/orphan/validate", json={"path": "new.md", "text": "x\n"}
        )
        assert resp.status_code == 404
        resp = client.delete(
            "/api/skills/orphan/file",
            params={"path": "note.md", "digest": _sha(b"x\n")},
        )
        assert resp.status_code == 404
        assert _tree(kb) == before

    def test_a_name_claimed_earlier_is_a_check_issue_never_a_409(self, client, kb):
        # A4: validate shows the claim and a save answers it as a 400 with its issues
        (kb / "skills" / "aaa").mkdir()
        (kb / "skills" / "aaa" / "SKILL.md").write_text(
            "---\nname: notes\ndescription: Claims it.\n---\n",
            encoding="utf-8",
            newline="",
        )
        detail = client.get("/api/skills/notes").json()
        assert ("name-claimed", "error") in [
            (i["code"], i["severity"]) for i in detail["issues"]
        ]
        verdict = client.post(
            "/api/skills/notes/validate",
            json={"path": "SKILL.md", "text": detail["text"]},
        ).json()
        assert verdict["valid"] is False
        assert [i["code"] for i in verdict["issues"]] == ["name-claimed"]
        before = _tree(kb)
        resp = _save_skill(
            client, "SKILL.md", detail["text"], detail["digest"], folder="notes"
        )
        assert resp.status_code == 400, resp.text
        assert [i["code"] for i in resp.json()["issues"]] == ["name-claimed"]
        assert _tree(kb) == before

    @pytest.mark.parametrize("stride", [7, 51, 3])
    def test_a_validate_of_a_repeated_line_text_is_fast(self, client, kb, stride):
        # A5: the diff cuts the common head and tail and omits a middle over the cap
        stored = _stride_text(1)
        (kb / "okf" / "demo" / "concepts" / "big.md").write_text(
            stored, encoding="utf-8", newline=""
        )
        start = time.perf_counter()
        body = _validate_okf(client, "concepts/big", _stride_text(stride))
        elapsed = time.perf_counter() - start
        assert body["diff_omitted"] is True and body["diff"] is None
        assert elapsed < 2.0, elapsed

    def test_a_bad_name_create_makes_no_root(self, tmp_path):
        # A8: the name is checked before the configured root is made
        okf, skills = tmp_path / "later" / "okf", tmp_path / "later2" / "skills"
        client = _serve(okf, skills)
        assert client.post("/api/okf", json={"name": "../x"}).status_code == 400
        assert (
            client.post("/api/skills", json={"folder": "BAD NAME"}).status_code == 400
        )
        assert not (tmp_path / "later").exists()
        assert not (tmp_path / "later2").exists()

    def test_the_type_filter_matches_the_type_it_shows(self, client, kb):
        # A9: a format character inside a type is stripped for the row AND the filter
        (kb / "okf" / "demo" / "concepts" / "zw.md").write_text(
            f"---\ntype: Con{chr(0x200B)}cept\ntitle: Hidden\n---\nZero width.\n",
            encoding="utf-8",
            newline="",
        )
        for params in ({"type": "Concept"}, {"type": "Concept", "q": "zero width"}):
            body = client.get("/api/okf/demo", params=params).json()
            assert "concepts/zw" in [row["id"] for row in body["concepts"]], params

    def test_a_read_of_a_skill_md_variant_has_read_wording(self, client):
        # A10: the reserved detail of a read does not speak of deleting
        resp = client.get("/api/skills/notes/file", params={"path": "SKILL.MD"})
        assert resp.status_code == 400
        assert "deleted" not in resp.json()["detail"]

    @pytest.mark.parametrize(
        "edit",
        [
            lambda ls: ["changed first\n", *ls[1:]],
            lambda ls: [*ls[:1500], "inserted\n", *ls[1500:]],
            lambda ls: [*ls[:700], *ls[701:1500], "x\n", *ls[1500:]],
            lambda ls: [*ls[:-1], "changed last\n"],
            lambda ls: [*ls[:4], *ls[5:]],
            lambda ls: ls[:-3],
        ],
    )
    def test_the_cut_diff_equals_the_whole_files_diff(self, client, kb, edit):
        # A5: the cut of the common head and tail keeps the rows and the hunk numbers
        lines = ["---\n", "type: Concept\n", "---\n"] + [
            f"line {i}\n" for i in range(3000)
        ]
        stored, edited = "".join(lines), "".join(edit(lines))
        (kb / "okf" / "demo" / "concepts" / "long.md").write_text(
            stored, encoding="utf-8", newline=""
        )
        body = _validate_okf(client, "concepts/long", edited)
        whole = list(
            difflib.unified_diff(
                stored.splitlines(keepends=True),
                edited.splitlines(keepends=True),
                lineterm="",
            )
        )[2:]
        expected = [
            {"kind": "hunk", "text": row}
            if row.startswith("@")
            else {
                "kind": {"+": "add", "-": "del", " ": "ctx"}[row[0]],
                "text": row[1:].removesuffix("\n"),
            }
            for row in whole
        ]
        assert body["diff_omitted"] is False and body["diff"] == expected

    def test_two_edits_far_apart_in_a_long_file_omit_the_diff(self, client, kb):
        # the named cost of A5: the cap counts the lines between the first and the last
        # change, so two edits 2000 lines apart omit the diff (the issues still come)
        lines = [f"line {i}\n" for i in range(3000)]
        stored = "---\ntype: Concept\n---\n" + "".join(lines)
        edited = stored.replace("line 10\n", "x\n").replace("line 2990\n", "y\n")
        (kb / "okf" / "demo" / "concepts" / "long.md").write_text(
            stored, encoding="utf-8", newline=""
        )
        body = _validate_okf(client, "concepts/long", edited)
        assert body["diff_omitted"] is True and body["changed"] is True


@pytest.fixture
def case_insensitive(kb, monkeypatch):
    """Make the tree under *kb* behave like a case-insensitive file system (Windows,
    macOS): ``lstat``, ``stat`` and ``open`` of another spelling find the stored entry,
    and a listing gives the stored names, so the Linux run sees what the Windows legs
    saw (``GET /api/skills/Pdf-Tools`` answered 200 there)."""
    root = str(kb.resolve())
    real_lstat, real_stat, real_open = os.lstat, os.stat, os.open

    def fold(path):
        text = os.fspath(path)
        if isinstance(text, bytes) or not text.startswith(root + os.sep):
            return path
        here = root
        for part in text[len(root) + 1 :].split(os.sep):
            try:
                names = os.listdir(here)
            except OSError:
                names = []
            if part not in names:
                part = next((n for n in names if n.casefold() == part.casefold()), part)
            here = os.path.join(here, part)
        return here

    monkeypatch.setattr(os, "lstat", lambda p, *a, **k: real_lstat(fold(p), *a, **k))
    monkeypatch.setattr(os, "stat", lambda p, *a, **k: real_stat(fold(p), *a, **k))
    monkeypatch.setattr(os, "open", lambda p, *a, **k: real_open(fold(p), *a, **k))


class TestWindowsNames:
    """The Windows legs of CI run 47095258798: a name differing only by case found the
    stored entry, and a name with a character Windows refuses was a 500. Each row failed
    on the parent commit."""

    def test_a_skill_folder_of_another_case_is_not_found(
        self, client, case_insensitive
    ):
        for url in (
            "/api/skills/Pdf-Tools",
            "/api/skills/PDF-TOOLS/file?path=SKILL.md",
        ):
            assert client.get(url).status_code == 404, url
        assert client.get("/api/skills/pdf-tools").status_code == 200

    def test_a_resource_of_another_case_is_not_found(self, client, case_insensitive):
        for path in ("Reference.md", "SCRIPTS/extract.py", "scripts/Extract.py"):
            resp = client.get("/api/skills/pdf-tools/file", params={"path": path})
            assert resp.status_code == 404, path

    def test_a_save_under_another_case_never_writes_the_stored_file(
        self, client, kb, case_insensitive
    ):
        target = kb / "skills" / "pdf-tools" / "reference.md"
        before = target.read_bytes()
        digest = _sha(before)
        resp = _save_skill(client, "Reference.md", "changed\n", digest)
        assert resp.status_code == 404, resp.text
        resp = _save_skill(client, "Reference.md", "changed\n", None)
        assert resp.status_code == 409, resp.text
        assert target.read_bytes() == before
        assert sorted(p.name for p in target.parent.iterdir()) == sorted(
            ["SKILL.md", "reference.md", "scripts"]
        )

    def test_a_concept_of_another_case_is_not_found(self, client, kb, case_insensitive):
        resp = client.get("/api/okf/demo/concept", params={"id": "concepts/Alpha"})
        assert resp.status_code == 404, resp.text
        target = kb / "okf" / "demo" / "concepts" / "alpha.md"
        before = target.read_bytes()
        text = "---\ntype: Concept\ntitle: Changed\n---\nchanged\n"
        resp = _save_concept(client, "Concepts/alpha", text, _sha(before))
        assert resp.status_code == 404, resp.text
        assert target.read_bytes() == before
        assert _open_concept(client, "concepts/alpha")["digest"] == _sha(before)

    def test_a_folder_name_windows_cannot_hold_is_not_found(self, client, monkeypatch):
        real_lstat = os.lstat

        def lstat(path, *args, **kwargs):
            if "<" in os.fspath(path):
                exc = OSError(22, "The filename, directory name, or volume label")
                exc.winerror = 123  # what Windows raises for < > : " | ? *
                raise exc
            return real_lstat(path, *args, **kwargs)

        monkeypatch.setattr(os, "lstat", lstat)
        for url in (
            f"/api/skills/{quote(_HOSTILE, safe='')}",
            f"/api/skills/{quote(_HOSTILE, safe='')}/file?path=SKILL.md",
        ):
            assert client.get(url).status_code == 404, url
