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

import hashlib
import os
import shutil
import sys
import time
from pathlib import Path
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm.monitor import __main__ as monitor_main
from fsm_llm.monitor.server import app, configure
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


class TestErrorMapping:
    def test_a_missing_query_value_is_a_422(self, client):
        assert client.get("/api/okf/demo/concept").status_code == 422
        assert client.get("/api/skills/pdf-tools/file").status_code == 422


class TestOkfReads:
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

    def test_a_name_that_differs_from_its_folder_is_an_error_in_the_detail(
        self, client, kb
    ):
        (kb / "skills" / "notes" / "SKILL.md").write_text(
            "---\nname: other\ndescription: d\n---\n", encoding="utf-8", newline=""
        )
        issues = client.get("/api/skills/notes").json()["issues"]
        mismatch = [i for i in issues if i["code"] == "name-dir-mismatch"]
        assert [i["severity"] for i in mismatch] == ["error"]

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


class TestOkfWrites:
    def test_the_first_create_makes_a_missing_root(self, tmp_path):
        root = tmp_path / "later" / "okf"
        client = _serve(okf=root)
        assert client.post("/api/okf", json={"name": "first"}).status_code == 200
        assert (root / "first").is_dir()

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

    def test_a_save_into_a_missing_bundle_is_404(self, client, tmp_path):
        resp = client.post(
            "/api/okf/nope/concept",
            json={"id": "a", "text": "---\ntype: X\n---\n", "expected_digest": None},
        )
        assert resp.status_code == 404
        _clean(resp, tmp_path)
        assert not (tmp_path / "kb" / "okf" / "nope").exists()


def _validate_okf(client, cid: str, text: str) -> dict:
    resp = client.post("/api/okf/demo/validate", json={"id": cid, "text": text})
    assert resp.status_code == 200, resp.text
    return resp.json()


class TestValidate:
    def test_a_new_id_diffs_against_an_empty_text(self, client):
        body = _validate_okf(client, "concepts/new", "---\ntype: Note\n---\nbody\n")
        assert body["exists"] is False and body["stored_digest"] is None
        assert body["changed"] is True and body["valid"] is True
        assert [r["kind"] for r in body["diff"]] == ["hunk", "add", "add", "add", "add"]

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
    def test_the_first_create_makes_a_missing_root(self, tmp_path):
        root = tmp_path / "later" / "skills"
        client = _serve(skills=root)
        assert client.post("/api/skills", json={"folder": "first"}).status_code == 200
        assert (root / "first" / "SKILL.md").is_file()

    def test_a_stale_digest_is_409_and_the_disk_is_unchanged(self, client, kb):
        opened = _open_skill_file(client, "reference.md")
        (kb / "skills" / "pdf-tools" / "reference.md").write_text(
            "changed\n", encoding="utf-8", newline=""
        )
        before = _tree(kb)
        resp = _save_skill(client, "reference.md", "mine\n", opened["digest"])
        assert resp.status_code == 409
        assert _tree(kb) == before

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


def _stride_text(stride: int) -> str:
    """A file at the diff's line cap: 100 values, each line about 50 times (under
    difflib's autojunk share), the worst case the routes review found (plan f6945fe6
    step 10, R3)."""
    lines = "".join(f"p{(i * stride) % 100}\n" for i in range(4997))
    return f"---\ntype: Concept\n---\n{lines}"


class TestReviewFixes:
    """Step 10 of plan f6945fe6, fix round A, through the real HTTP path: each row failed
    on the parent commit."""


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
