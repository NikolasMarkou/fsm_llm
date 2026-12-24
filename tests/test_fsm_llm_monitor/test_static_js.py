"""Node probes of the monitor's plain ES modules (plan 52ce5464 D-009).

`static_probes/*.mjs` import the real modules from a copy of the package's `static/` that carries
a `package.json` of `"type": "module"`, run on a DOM stand-in, and print one JSON line each.
No bundler, no npm, no network. Without `node` 18 or newer the probes skip; on a Linux GitHub Actions
leg that fails instead, so a CI skip cannot hide a regression.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.test_fsm_llm_regression.support import package_dirs

_STATIC = package_dirs()["fsm_llm_monitor"] / "static"
_PROBES = Path(__file__).parent / "static_probes"


def _usable_node() -> str | None:
    """The `node` on PATH when it is 18 or newer (the modules use ?. and top-level await)."""
    path = shutil.which("node")
    if path is None:
        return None
    try:
        out = subprocess.run(
            [path, "--version"], capture_output=True, encoding="utf-8", timeout=20
        ).stdout
        return path if int(out.strip().lstrip("v").split(".")[0]) >= 18 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


_NODE = _usable_node()


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    if _NODE is None:
        pytest.skip("node 18 or newer is not installed")
    root = tmp_path_factory.mktemp("monitor_js")
    (root / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    shutil.copytree(
        _STATIC,
        root / "static",
        ignore=shutil.ignore_patterns("*.json", "*.md", "*.css"),
    )
    shutil.copytree(_PROBES, root / "probes")

    seen: dict[str, dict] = {}

    def run(name: str) -> dict:
        if name in seen:
            return seen[name]
        done = subprocess.run(
            [_NODE, "--no-warnings", str(root / "probes" / f"{name}.mjs")],
            capture_output=True,
            encoding="utf-8",
            timeout=60,
            cwd=root,
        )
        assert done.returncode == 0, done.stderr
        seen[name] = json.loads(done.stdout.strip().splitlines()[-1])
        return seen[name]

    return run


_HOSTILE = "<img src=x onerror=alert(1)>"


class TestVisualizerEmptyOption:
    """The empty option clears the view and a late reply cannot undo it."""

    def test_the_empty_agent_option_clears_the_svg_info_and_table(self, probe):
        out = probe("stale_state")["viz_empty_agent"]
        assert out["drawn"] is True and out["drew"] is True and out["cleared"] is None
        assert out["svg"] == "" and out["rows"] == ""
        # The tab has the layout of the FSM tab: an empty view shows the hint over the graph and hides the
        # details panel.
        assert out["info"] == "" and out["source_after_clear"] == ""
        assert out["hint"] == "Select an agent type to visualize"
        assert out["hint_display"] == ""
        assert out["details_after_draw"] == "" and out["details_after_clear"] == "none"
