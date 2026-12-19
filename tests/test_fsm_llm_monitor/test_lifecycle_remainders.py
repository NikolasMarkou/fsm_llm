"""Plan 51fde95b step 12.1: the confirmed remainders of the plan 52ce5464 monitor audit
(a closed manager is not served again)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from fsm_llm.monitor.server import app, application, configure
from tests.test_fsm_llm_monitor.support import _manager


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
