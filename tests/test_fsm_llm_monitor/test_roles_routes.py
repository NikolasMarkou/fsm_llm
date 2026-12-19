"""Plan 32019baf step 26: the monitor routes carry roles (D-022: no new route).

``POST /api/fsm/visualize`` draws a ``role`` on a node that wears one and the table of roles inside
``fsm`` (never at the top of the body); a definition with no role has the body it always had.
``POST /api/fsm/validate`` and the library save judge a role against the catalog the monitor serves
(its names only), and judge nothing about the host when no catalog is attached. No model, no network.
"""

from __future__ import annotations

import copy

import pytest
from fastapi.testclient import TestClient

from fsm_llm import RoleCatalog
from fsm_llm.core.fsm_library import save_fsm
from fsm_llm.monitor.server import app, configure
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_monitor.support import _manager
from tests.test_fsm_llm_monitor.test_roles_wiring import _PIPELINE

pytestmark = pytest.mark.usefixtures("reset_app")

_LEGACY_NODE_KEYS = {
    "id",
    "label",
    "description",
    "purpose",
    "is_initial",
    "is_terminal",
}


def _serve(catalog=None, library=None) -> TestClient:
    manager = _manager()
    if catalog is not None:
        manager.attach_roles(catalog)
    if library is not None:
        manager.attach_library(library)
    configure(manager=manager)
    return TestClient(app)


def _catalog(*names: str) -> RoleCatalog:
    return RoleCatalog({name: ScriptedLLM() for name in names})


def _codes(verdict) -> list[str]:
    return [f["code"] for f in verdict["check"]]


class TestValidate:
    def _post(self, client, data=None, **extra):
        return client.post(
            "/api/fsm/validate", json={"fsm_json": data or _PIPELINE, **extra}
        )

    def test_a_catalog_that_lacks_the_connection_is_an_error_in_plain_words(self):
        verdict = self._post(_serve(_catalog("other"))).json()
        assert verdict["is_valid"] is False
        assert _codes(verdict) == ["role-connection-unknown"]
        assert verdict["errors"] == [
            "role 'writer' names connection 'writer', which the host catalog does not have"
        ]


class TestLibrarySave:
    def _save(self, client, data=None, name="pipeline", **extra):
        return client.post(
            "/api/library",
            json={"name": name, "fsm_json": data or _PIPELINE, **extra},
        )

    def test_a_catalog_that_lacks_the_connection_refuses_the_save(self, tmp_path):
        client = _serve(_catalog("other"), tmp_path / "lib")
        resp = self._save(client)
        assert resp.status_code == 400
        assert "role 'writer' names connection 'writer'" in resp.json()["detail"]
        assert not (tmp_path / "lib" / "fsms" / "pipeline.json").exists()


class TestLibraryOpen:
    """Step 39.8 (C-01): the library list and open routes judge a role with the facts of the
    attached catalog, as the validate route and a Builder session do."""

    @staticmethod
    def _built():
        """_PIPELINE as the builder writes it (its default edge priority), so it opens editable."""
        doc = copy.deepcopy(_PIPELINE)
        for state in doc["states"].values():
            for edge in state.get("transitions", []):
                edge["priority"] = 900
        return doc

    def _library(self, tmp_path, doc=None, name="pipeline"):
        library = tmp_path / "lib"
        save_fsm(library, name, doc or self._built())  # no catalog: as a CLI save would
        return library

    def _bad(self):
        bad = self._built()
        bad["roles"]["writer"]["model"] = "missing"
        return bad

    def test_a_catalog_that_lacks_the_connection_opens_invalid_as_validate_says(
        self, tmp_path
    ):
        library = self._library(tmp_path, self._bad(), "bad")
        client = _serve(_catalog("writer"), library)
        opened = client.get("/api/library/bad", params={"kind": "fsm"}).json()
        assert opened["valid"] is False
        verdict = client.post("/api/fsm/validate", json={"library_name": "bad"}).json()
        assert verdict["is_valid"] is False
        assert _codes(verdict) == ["role-connection-unknown"]
