"""Plan f6945fe6: the Knowledge page of the monitor (``fsm-llm-monitor --okf DIR --skills DIR``).

Step 3, the configuration: the two flags follow the ``--library`` rule (a path that exists and is
not a directory is one stderr line and exit 1 before the server is configured, a missing
directory starts and nothing is created), the manager keeps only the resolved root path, and the
lifespan's replacement of a closed manager keeps both roots. No network, no model.
"""

from __future__ import annotations

import sys
from unittest import mock

import pytest
from fastapi.testclient import TestClient

from fsm_llm.constants import CLI_EXIT_FAILURE, CLI_EXIT_INTERRUPTED
from fsm_llm.monitor import __main__ as monitor_main
from fsm_llm.monitor import server as server_pkg
from fsm_llm.monitor.server import app, configure, get_manager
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
