"""The dashboard page, run by node on a DOM stand-in, and the source rules no probe can see.

Each `static_probes/*.mjs` imports the real modules of `static/`, drives them over the stub DOM of
`stub.mjs` and prints one JSON line; the line must equal its entry in `static_probes/expected.json`.
After a page change that is meant, read the diff of
`python -m tests.test_fsm_llm_monitor.test_static_js`, which writes the file again.

No bundler, no npm, no network. Without `node` 18 or newer the probes skip; on a Linux GitHub Actions
leg that is a failure, so a skip there cannot hide a regression.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from tests.test_fsm_llm_regression.support import package_dirs

_MONITOR = package_dirs()["fsm_llm_monitor"]
_STATIC = _MONITOR / "static"
_PROBES = Path(__file__).parent / "static_probes"
_EXPECTED = _PROBES / "expected.json"
_NAMES = sorted(p.stem for p in _PROBES.glob("*.mjs") if p.stem != "stub")
_WORKERS = 4  # most of a probe is waiting for the page's own timers

_HTML = (_MONITOR / "templates" / "index.html").read_text(encoding="utf-8")
_CSS = (_STATIC / "style.css").read_text(encoding="utf-8")
_JS = {p.name: p.read_text(encoding="utf-8") for p in _STATIC.rglob("*.js")}
_APP = _JS["app.js"]


def _node() -> str | None:
    """The `node` on PATH when it is 18 or newer (the modules use `?.` and top-level await)."""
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


def _answers(node: str, root: Path) -> dict[str, Any]:
    """What every probe prints, by name; a probe that fails answers with its error text."""
    (root / "package.json").write_text('{"type": "module"}', encoding="utf-8")
    shutil.copytree(_STATIC, root / "static")
    shutil.copytree(_PROBES, root / "probes")

    def run(name: str) -> Any:
        done = subprocess.run(
            [node, "--no-warnings", str(root / "probes" / f"{name}.mjs")],
            capture_output=True,
            encoding="utf-8",
            timeout=120,
            cwd=root,
            env={**os.environ, "TZ": "UTC"},
        )
        if done.returncode or not done.stdout.strip():
            return f"exit {done.returncode}: {done.stderr[-2000:]}"
        return json.loads(done.stdout.strip().splitlines()[-1])

    with ThreadPoolExecutor(_WORKERS) as pool:
        return dict(zip(_NAMES, pool.map(run, _NAMES), strict=True))


@pytest.fixture(scope="module")
def answers(tmp_path_factory):
    node = _node()
    if node is None:
        if os.environ.get("GITHUB_ACTIONS") and sys.platform == "linux":
            pytest.fail("node 18 or newer is not installed on this CI leg")
        pytest.skip("node 18 or newer is not installed")
    return _answers(node, tmp_path_factory.mktemp("monitor_js"))


@pytest.fixture(scope="module")
def expected():
    return json.loads(_EXPECTED.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", _NAMES)
def test_the_page_answers_a_probe_as_recorded(name, answers, expected):
    assert answers[name] == expected[name]


def test_every_recorded_answer_has_its_probe(expected):
    assert sorted(expected) == _NAMES


class TestTheSourceRules:
    def test_every_id_a_page_looks_up_exists(self):
        """A one-sided rename fails silently in the browser."""
        known = set(re.findall(r'\bid="([\w-]+)"', _HTML + "".join(_JS.values())))
        known |= set(re.findall(r"\.id = '([\w-]+)'", "".join(_JS.values())))
        for name, text in _JS.items():
            looked_up = set(re.findall(r"\$\('([\w-]+)'\)", text))
            assert sorted(looked_up - known) == [], name

    def test_every_action_in_the_markup_has_its_entry(self):
        table = _APP[_APP.index("const ACTIONS = {") :]
        table = table[: table.index("\n};")]
        handled = set(re.findall(r"(?m)^\s*'([\w-]+)':", table))
        markup = _HTML + "".join(_JS.values())
        assert (
            sorted(set(re.findall(r'data-action="([\w-]+)"', markup)) - handled) == []
        )

    def test_no_markup_runs_code_and_none_is_appended_to_live_html(self):
        assert not re.search(r"\bon(click|change|input|scroll)=", _HTML)
        for name, text in _JS.items():
            assert not re.search(r"\bon(click|change|input|scroll)=\"", text), name
            for banned in (
                "outerHTML",
                "document.write",
                "innerHTML +=",
                "localStorage.",
            ):
                assert banned not in text, (name, banned)

    def test_every_dialog_is_a_modal_dialog(self):
        for dialog in (
            "ctrl-drawer",
            "shortcuts-overlay",
            "launch-modal",
            "apikey-modal",
        ):
            tag = re.search(rf'<div id="{dialog}"[^>]*>', _HTML)[0]
            assert 'role="dialog"' in tag and 'aria-modal="true"' in tag, dialog

    def test_unsaved_knowledge_text_is_guarded_on_every_way_out(self):
        """`app.js` runs in no probe."""
        keydown = _APP[_APP.index("document.addEventListener('keydown'") :]
        guard = "if (isApiKeyModalOpen() || knowledge.confirmOpen()) return;"
        assert keydown.index(guard) < keydown.index("if (pageKeys[e.key])")
        assert "if (pageKeys[e.key]) { navigate(pageKeys[e.key]); return; }" in keydown
        assert "'show-page':        (_el, e) => navigate(" in _APP
        assert "hash !== state.currentPage) navigate(hash);" in _APP
        nav = _APP[_APP.index("function navigate(page) {") :]
        nav = nav[: nav.index("\n}\n")]
        assert nav.index("knowledge.answerConfirm(false);") < nav.index(
            "showPage(page)"
        )
        assert "if (knowledge.isDirty())" in _APP[_APP.index("'beforeunload'") :]

    def test_the_metrics_row_has_a_column_for_every_card(self):
        row = _HTML.split('<div class="metrics-row">')[1].split(
            '<div class="metrics-row"'
        )[0]
        rule = re.search(r"\n\.metrics-row \{([^}]*)\}", _CSS)[1]
        template = re.search(r"grid-template-columns:\s*([^;]+);", rule)[1]
        tracks = [
            int(repeat or 1)
            for repeat, _ in re.findall(r"repeat\((\d+),\s*[^)]+\)|(\S+)", template)
        ]
        assert row.count('<div class="metric-card') == sum(tracks)

    def test_the_json_colours_have_4_5_to_1_contrast_on_every_surface(self):
        # one (dark) theme: a second one must restate the colours and be covered here
        assert "prefers-color-scheme" not in _CSS and "data-theme" not in _CSS

        def luminance(name: str) -> float:
            hex_ = re.search(rf"--{name}:\s*#([0-9a-fA-F]{{6}})", _CSS)[1]
            rgb = [int(hex_[i : i + 2], 16) / 255 for i in (0, 2, 4)]
            lin = [
                c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb
            ]
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        for kind in ("key", "string", "number", "bool", "null", "punct"):
            for surface in (
                "bg",
                "bg-secondary",
                "surface",
                "surface-alt",
                "surface-hover",
            ):
                hi, lo = sorted(
                    (luminance(f"json-{kind}"), luminance(surface)), reverse=True
                )
                assert (hi + 0.05) / (lo + 0.05) >= 4.5, (kind, surface)

    def test_the_knowledge_editor_draws_no_ligatures(self):
        # measured in Chromium: with them a 64 KB table line took 22 s to lay out
        block = _CSS[_CSS.index(".knowledge-editor {") :]
        assert "font-variant-ligatures: none;" in block[: block.index("}")]


if __name__ == "__main__":
    found = _node()
    if found is None:
        sys.exit("node 18 or newer is needed")
    with tempfile.TemporaryDirectory() as folder:
        text = json.dumps(_answers(found, Path(folder)), indent=1, ensure_ascii=False)
    _EXPECTED.write_text(text + "\n", encoding="utf-8")
