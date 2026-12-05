"""Plan 32019baf step 26: the monitor routes carry roles (D-022: no new route).

``POST /api/fsm/visualize`` draws a ``role`` on a node that wears one and the table of roles inside
``fsm`` (never at the top of the body); a definition with no role has the body it always had.
``POST /api/fsm/validate`` and the library save judge a role against the catalog the monitor serves
(its names only), and judge nothing about the host when no catalog is attached. No model, no network.
"""

from __future__ import annotations

import copy
import json

import pytest
from fastapi.testclient import TestClient

from fsm_llm import RoleCatalog
from fsm_llm.core.fsm_library import save_fsm
from fsm_llm.monitor.server import app, configure
from fsm_llm.testing import ScriptedLLM
from tests.test_fsm_llm_monitor.support import _manager
from tests.test_fsm_llm_monitor.test_library_routes import _good
from tests.test_fsm_llm_monitor.test_roles_wiring import _CALM, _PIPELINE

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


class TestTheVisualizeBody:
    def test_a_node_that_wears_a_role_names_it_and_the_others_have_no_key(self):
        body = _serve().post("/api/fsm/visualize", json=_PIPELINE).json()
        nodes = {n["id"]: n for n in body["nodes"]}
        assert nodes["draft"]["role"] == "writer"
        assert "role" not in nodes["start"]

    def test_the_roles_ride_inside_fsm_and_the_body_keeps_its_three_keys(self):
        body = _serve().post("/api/fsm/visualize", json=_PIPELINE).json()
        assert set(body) == {"fsm", "nodes", "edges"}
        assert [r["name"] for r in body["fsm"]["roles"]] == ["writer"]
        assert {s["state_id"]: s.get("role") for s in body["fsm"]["states"]} == {
            "start": None,
            "draft": "writer",
        }

    def test_a_posted_definition_is_drawn_with_no_catalog_and_no_instance(self):
        client = (
            _serve()
        )  # nothing attached, nothing launched: the roles come from the body
        body = client.post("/api/fsm/visualize", json=_CALM).json()
        assert {n["id"]: n.get("role") for n in body["nodes"]} == {
            "start": None,
            "draft": "calm",
        }
        assert body["fsm"]["roles"][0]["name"] == "calm"

    def test_a_definition_with_no_role_has_the_body_it_always_had(self):
        body = _serve().post("/api/fsm/visualize", json=_good()).json()
        assert all(set(n) == _LEGACY_NODE_KEYS for n in body["nodes"])
        assert "roles" not in body["fsm"]
        assert all("role" not in s for s in body["fsm"]["states"])
        assert "role" not in json.dumps(body["nodes"])

    def test_the_load_route_answers_the_same_roles(self):
        loaded = _serve().post("/api/fsm/load", json=_PIPELINE).json()
        drawn = _serve().post("/api/fsm/visualize", json=_PIPELINE).json()
        assert loaded == drawn["fsm"]


class TestValidate:
    def _post(self, client, data=None, **extra):
        return client.post(
            "/api/fsm/validate", json={"fsm_json": data or _PIPELINE, **extra}
        )

    def test_with_no_catalog_it_judges_nothing_about_the_host(self):
        verdict = self._post(_serve()).json()
        assert verdict["is_valid"] is True
        assert _codes(verdict) == []

    def test_with_no_catalog_a_role_no_state_wears_is_still_a_warning(self):
        data = copy.deepcopy(_PIPELINE)
        data["roles"]["spare"] = {"persona": "Never used"}
        verdict = self._post(_serve(), data).json()
        assert _codes(verdict) == ["unused-role"]
        assert verdict["is_valid"] is True

    def test_a_catalog_that_lacks_the_connection_is_an_error_in_plain_words(self):
        verdict = self._post(_serve(_catalog("other"))).json()
        assert verdict["is_valid"] is False
        assert _codes(verdict) == ["role-connection-unknown"]
        assert verdict["errors"] == [
            "role 'writer' names connection 'writer', which the host catalog does not have"
        ]

    def test_a_catalog_that_has_it_leaves_the_verdict_clean(self):
        verdict = self._post(_serve(_catalog("writer"))).json()
        assert verdict["is_valid"] is True
        assert verdict["check"] == []

    def test_a_persona_only_role_needs_no_catalog_entry(self):
        verdict = self._post(_serve(_catalog("other")), _CALM).json()
        assert verdict["is_valid"] is True and verdict["check"] == []

    def test_the_library_name_form_is_judged_against_the_catalog_too(self, tmp_path):
        library = tmp_path / "lib"
        client = _serve(library=library)
        assert (
            client.post(
                "/api/library", json={"name": "pipeline", "fsm_json": _PIPELINE}
            ).status_code
            == 200
        )  # no catalog yet: the facts-less save stands
        ask = {"library_name": "pipeline"}
        assert client.post("/api/fsm/validate", json=ask).json()["is_valid"] is True
        manager = _manager()
        manager.attach_library(library)
        manager.attach_roles(_catalog("other"))
        configure(manager=manager)
        verdict = TestClient(app).post("/api/fsm/validate", json=ask).json()
        assert verdict["is_valid"] is False
        assert _codes(verdict) == ["role-connection-unknown"]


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

    def test_a_catalog_that_has_it_saves(self, tmp_path):
        client = _serve(_catalog("writer"), tmp_path / "lib")
        resp = self._save(client)
        assert resp.status_code == 200, resp.text
        assert (tmp_path / "lib" / "fsms" / "pipeline.json").is_file()

    def test_with_no_catalog_the_facts_less_save_stands(self, tmp_path):
        client = _serve(library=tmp_path / "lib")
        resp = self._save(client)
        assert resp.status_code == 200, resp.text
        assert resp.json()["warnings"] == []

    def test_a_persona_only_role_saves_under_any_catalog(self, tmp_path):
        client = _serve(_catalog("other"), tmp_path / "lib")
        assert self._save(client, _CALM).status_code == 200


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

    def test_with_a_catalog_that_has_the_connection_the_document_opens_editable(
        self, tmp_path
    ):
        client = _serve(_catalog("writer"), self._library(tmp_path))
        opened = client.get("/api/library/pipeline", params={"kind": "fsm"}).json()
        assert opened["valid"] is True
        assert opened["editable"] is True, opened["editable_reason"]
        row = client.get("/api/library").json()["fsms"][0]
        assert row["editable"] is True, row["editable_reason"]

    def test_with_no_catalog_a_role_document_is_read_only_and_valid(self, tmp_path):
        client = _serve(library=self._library(tmp_path))
        opened = client.get("/api/library/pipeline", params={"kind": "fsm"}).json()
        assert opened["valid"] is True and opened["editable"] is False
        row = client.get("/api/library").json()["fsms"][0]
        assert row["editable"] is False and "roles" in row["editable_reason"]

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

    def test_the_list_row_agrees_with_open_and_validate(self, tmp_path):
        # R2-03: the row said valid while open and validate said invalid
        library = self._library(tmp_path, self._bad(), "bad")
        save_fsm(library, "fine", self._built())
        client = _serve(_catalog("writer"), library)
        rows = {r["name"]: r for r in client.get("/api/library").json()["fsms"]}
        assert rows["bad"]["valid"] is False
        assert rows["fine"]["valid"] is True

    def test_with_no_catalog_the_list_row_stays_the_loaders(self, tmp_path):
        library = self._library(tmp_path, self._bad(), "bad")
        row = _serve(library=library).get("/api/library").json()["fsms"][0]
        assert row["valid"] is True
