"""Plan 51fde95b step 12.1: the confirmed remainders of the plan 52ce5464 monitor audit
(a closed manager is not served again).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from fsm_llm_monitor.server import app, application, configure
from tests.test_fsm_llm_monitor.support import _manager


class TestTheSelfBuiltRegistryIsNotCarried:
    def test_a_restart_serves_a_manager_that_builds_its_own_again(self):
        mgr = _manager()
        configure(manager=mgr)
        with TestClient(app) as client:
            assert client.get("/api/agent/types").status_code == 200
            assert mgr.executables is not None  # the lazily self-built default
        assert mgr.closed

        with TestClient(app) as client:
            fresh = application.get_manager()
            try:
                assert fresh is not mgr
                assert fresh.executables is None
            finally:
                fresh.close()
