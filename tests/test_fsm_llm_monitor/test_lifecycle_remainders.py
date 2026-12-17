"""Plan 51fde95b step 12.1: the confirmed remainders of the plan 52ce5464 monitor audit
(a closed manager is not served again)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from fsm_llm.monitor.instance_manager import InstanceManager
from fsm_llm.monitor.server import app, application, configure
from tests.test_fsm_llm_monitor.support import _manager


class TestClosedManagerIsNotServedAgain:
    def test_the_flag_follows_close(self):
        mgr = _manager()
        assert mgr.closed is False
        mgr.close()
        assert mgr.closed is True

    def test_a_second_run_of_the_app_serves_a_fresh_manager(self):
        mgr = _manager()
        configure(manager=mgr)
        with TestClient(app):
            assert application.get_manager() is mgr
        assert mgr.closed

        with TestClient(app) as client:
            fresh = application.get_manager()
            try:
                assert fresh is not mgr and not fresh.closed
                assert client.get("/api/capabilities").status_code == 200
            finally:
                fresh.close()

    def test_the_fresh_manager_keeps_the_config_the_event_log_and_the_dashboard(
        self, tmp_path
    ):
        """D-055: the setup of a closed manager is data the caller supplied."""
        from fsm_llm.monitor.definitions import DashboardConfig, MonitorConfig
        from fsm_llm.runtime import EventLog

        mgr = InstanceManager(MonitorConfig(max_instances=7))
        log = EventLog(tmp_path)
        mgr.attach_event_log(log)
        mgr.dashboard_config = DashboardConfig(name="kept")
        configure(manager=mgr)
        with TestClient(app):
            pass
        assert mgr.closed

        with TestClient(app) as client:
            fresh = application.get_manager()
            try:
                assert fresh is not mgr and not fresh.closed
                assert client.get("/api/config").json()["max_instances"] == 7
                assert fresh.event_log is log
                assert fresh.dashboard_config.name == "kept"
            finally:
                fresh.close()

    def test_a_live_manager_stays_installed(self):
        mgr = _manager()
        configure(manager=mgr)
        with TestClient(app):
            assert application.get_manager() is mgr
            assert not mgr.closed


class TestTheSelfBuiltRegistryIsNotCarried:
    """Only a registry the operator attached lets an FSM with a ``call`` state launch;
    the default the manager builds for its agent list must stay self-built."""

    def _launch(self, client):
        from tests.test_fsm_llm_monitor.test_library_routes import _kind_fsm

        return client.post(
            "/api/fsm/launch", json={"fsm_json": _kind_fsm("call"), "model": "m"}
        )

    def test_a_call_state_stays_refused_after_a_restart(self):
        mgr = _manager()
        configure(manager=mgr)
        with TestClient(app) as client:
            assert client.get("/api/agent/types").status_code == 200
            assert mgr.executables is not None  # the lazily self-built default
            assert self._launch(client).status_code == 400
        assert mgr.closed

        with TestClient(app) as client:
            fresh = application.get_manager()
            try:
                assert fresh is not mgr
                resp = self._launch(client)
                assert resp.status_code == 400, resp.text
                assert "cannot run" in resp.json()["detail"]
                assert fresh.list_instances(None) == []
            finally:
                fresh.close()

    def test_a_registry_built_with_the_library_is_built_again_not_attached(
        self, tmp_path
    ):
        mgr = _manager()
        mgr.attach_library(tmp_path)
        built = mgr.executable_registry()
        configure(manager=mgr)
        mgr.close()
        with TestClient(app):
            fresh = application.get_manager()
            try:
                assert fresh.library == tmp_path
                assert fresh.executables is None
                assert fresh.executable_registry() is not built
            finally:
                fresh.close()
