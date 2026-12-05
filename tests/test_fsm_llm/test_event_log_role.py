"""The role label of the event log, end to end (plan 32019baf, step 19).

``role_cell`` (``event_log_parity_cells.py``) runs a conversation whose ``talk`` state wears a role
served by a catalog connection, on real ``LiteLLMInterface`` objects with a scripted provider, so
the provider seam writes the requests. It is NOT one of ``CELLS``: that table is held equal to a
golden written on the parent of the event producers, which has no roles. This cell is only ever
compared log on to log off, in both modes and at both privacy levels.

Rows: the log changes no observable byte (parity); the label is on the role's requests and on no
other event; both privacy levels keep it; the sync and the async run write the same labels (the
async write runs on a lane thread, the label is read on the loop); and the usage fold of the real
log attributes the role's calls to the role and the base calls to the unattributed bucket.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fsm_llm.runtime import EventLog
from fsm_llm.runtime.constants import USAGE_UNATTRIBUTED_ROLE
from fsm_llm.runtime.usage import usage_by_role, usage_from_events
from tests.test_fsm_llm import event_log_parity_cells as cells

LEVELS = ("values", "shape")


def _run(tmp_path: Path, use_async: bool, level: str | None):
    work = tmp_path / "store"
    work.mkdir(parents=True)
    if level is None:
        return cells.role_cell(None, use_async, work), None
    with EventLog(tmp_path / "log", privacy=level) as log:
        run = cells.role_cell(log, use_async, work)
        assert run.cid is not None
        return run, list(log.read(run.cid))


@pytest.fixture(params=sorted(cells.MODES), ids=str)
def mode(request: pytest.FixtureRequest) -> str:
    return request.param


class TestLogOnEqualsLogOff:
    @pytest.mark.parametrize("level", LEVELS)
    def test_replies_data_snapshot_usage_and_provider_bytes_are_equal(
        self, tmp_path: Path, mode: str, level: str
    ) -> None:
        off, _ = _run(tmp_path / "off", cells.MODES[mode], None)
        on, events = _run(tmp_path / "on", cells.MODES[mode], level)
        assert events
        assert on.outcome == off.outcome
        assert [cells.scrub(k) for k in on.received] == [
            cells.scrub(k) for k in off.received
        ]
        # the role's calls reached the role's connection, the base's calls the base's
        models = [k["model"] for k in on.received]
        assert models[0] == "gpt-4o" and set(models[1:]) == {"gpt-4o-mini"}


def _requests(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in events if e["type"] == "llm/request"]


class TestTheLabelOnTheLog:
    @pytest.mark.parametrize("level", LEVELS)
    def test_the_roles_requests_carry_it_and_the_base_requests_do_not(
        self, tmp_path: Path, mode: str, level: str
    ) -> None:
        _, events = _run(tmp_path, cells.MODES[mode], level)
        requests = _requests(events or [])
        assert requests[0]["model"] == "gpt-4o" and "role" not in requests[0]
        rest = requests[1:]
        assert rest and {r["model"] for r in rest} == {"gpt-4o-mini"}
        assert {r["role"] for r in rest} == {"writer"}
        # the label is on the request only: a reply or an error never carries it
        assert not [
            e for e in events or [] if e["type"] != "llm/request" and "role" in e
        ]

    def test_sync_and_async_write_the_same_labels_in_the_same_order(
        self, tmp_path: Path
    ) -> None:
        labels = {}
        for name, use_async in cells.MODES.items():
            _, events = _run(tmp_path / name, use_async, "values")
            labels[name] = [e.get("role") for e in _requests(events or [])]
        assert labels["sync"] == labels["async"]
        assert labels["sync"][0] is None and "writer" in labels["sync"]

    def test_values_and_shape_hold_the_same_labels(
        self, tmp_path: Path, mode: str
    ) -> None:
        got = {}
        for level in LEVELS:
            _, events = _run(tmp_path / level, cells.MODES[mode], level)
            got[level] = [e.get("role") for e in _requests(events or [])]
        assert got["values"] == got["shape"] and "writer" in got["shape"]


class TestTheUsageFoldOfARealLog:
    def test_the_role_calls_are_the_writer_bucket_and_the_base_calls_the_other(
        self, tmp_path: Path, mode: str
    ) -> None:
        run, events = _run(tmp_path, cells.MODES[mode], "values")
        by_role = usage_by_role(events or [])
        assert set(by_role) == {"writer", USAGE_UNATTRIBUTED_ROLE}
        # one count per call, against the two meters: the catalog's and the API's own
        assert by_role["writer"].calls == run.outcome["role_usage"]["calls"]
        assert by_role[USAGE_UNATTRIBUTED_ROLE].calls == run.outcome["usage"]["calls"]
        whole = usage_from_events(events or [])
        assert sum(b.calls for b in by_role.values()) == whole.calls
        assert (
            whole.calls
            == run.outcome["role_usage"]["calls"] + run.outcome["usage"]["calls"]
        )
