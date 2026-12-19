"""The README is the PyPI long description: it must stand alone, with no relative URL.

`pyproject.toml` sets `readme = "README.md"`, so PyPI renders this one file with no repository
around it: a relative image or link breaks there (plan d454fd62 D-020), and a mkdocs-only
construct (`{% include %}`, an admonition, a tab) shows as raw text. Step 105 of plan d454fd62
trimmed the README to a short page; step 9.2 of plan d7719b03 restored the showcase README (key
features, why, installation, six Quick Starts, how it works, documentation, examples and
commands, status, references) and refined it for 0.13.0, keeping only what CONTRIBUTING.md now
holds (the contributor commands, the full tree, the open items) out of it. The README has no
length rule on purpose (the maintainer deleted it).

`_readme_problems(text, root)` is a pure function of the README text and a project root (the
root is only read to check that a GitHub URL names a path that exists). The real README is one
test; the permanent mutants below run the same function over edited copies of it, so each rule
is proved to fire on a defect it names.

Contract: `_readme_problems(text, root=ROOT) -> list[str]`, one message per problem, `[]` when the
text is clean. It never raises on a text that merely breaks a rule.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import pytest

from fsm_llm import FSMDefinition

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
SITE_URL = "https://nikolasmarkou.github.io/fsm_llm/"
REPO_URL = "https://github.com/NikolasMarkou/fsm_llm"

#: A fenced block, indented or not (the Installation steps nest theirs in a list).
_FENCE = re.compile(
    r"^[ \t]*```([^\n]*)\n(.*?)^[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE
)
_INLINE_LINK = re.compile(r"!?\[[^\]\n]*\]\(\s*<?([^)\s>]*)")
_REF_DEFINITION = re.compile(r"^\s{0,3}\[[^\]\n]+\]:\s*<?(\S+)", re.MULTILINE)
_HTML_URL = re.compile(r"""\b(?:src|href|srcset|poster)\s*=\s*["']([^"']*)["']""")
_REPO_PATH = re.compile(re.escape(REPO_URL) + r"/(?:blob|tree)/main/([^\s)#>\"']*)")
_RAW_IMAGE = re.compile(
    r"https://raw\.githubusercontent\.com/NikolasMarkou/fsm_llm/main/images/([^\s)\"']+)"
)
_MKDOCS_ONLY = (
    (re.compile(r"\{%|%\}"), "a Jinja directive"),
    (re.compile(r"^!!! ?\w", re.MULTILINE), "an admonition"),
    (re.compile(r'^=== "', re.MULTILINE), "a content tab"),
    (re.compile(r"^:::", re.MULTILINE), "a mkdocstrings block"),
    (re.compile(r"--8<--"), "a snippet include"),
    (re.compile(r"\{\s*[#.][\w-]+[^}]*\}\s*$", re.MULTILINE), "an attribute list"),
)
_PLAIN_LANG = re.compile(r"[A-Za-z0-9_+-]*")


def _outside_fences(text: str) -> str:
    """The text with every fenced block blanked (a `](` in code is not a link)."""
    return _FENCE.sub("", text)


def _is_absolute_or_anchor(target: str) -> bool:
    return target.startswith(("https://", "#"))


def _readme_problems(text: str, root: Path = ROOT) -> list[str]:
    problems: list[str] = []
    prose = _outside_fences(text)

    targets = [m.group(1) for m in _INLINE_LINK.finditer(prose)]
    targets += [m.group(1) for m in _REF_DEFINITION.finditer(prose)]
    targets += [m.group(1) for m in _HTML_URL.finditer(prose)]
    for target in targets:
        if not _is_absolute_or_anchor(target):
            problems.append(f"relative or non-https URL {target!r}")

    for pattern, what in _MKDOCS_ONLY:
        if pattern.search(prose):
            problems.append(f"mkdocs-only syntax: {what}")

    blocks: list[tuple[str, str]] = []
    for m in _FENCE.finditer(text):
        info, body = m.group(1).strip(), m.group(2)
        if not _PLAIN_LANG.fullmatch(info):
            problems.append(f"fence info string {info!r} is not a plain language")
        blocks.append((info, body))

    full_fsms = [b for info, b in blocks if info == "json" and '"initial_state"' in b]
    if not full_fsms:
        problems.append("0 full FSM blocks, expected at least 1")
    for body in full_fsms:
        try:
            FSMDefinition(**json.loads(body))
        except Exception as err:
            problems.append(f"a full FSM block does not load: {err!r:.120}")

    if SITE_URL not in text:
        problems.append(f"no link to the docs site {SITE_URL}")

    for rel in _REPO_PATH.findall(text):
        if rel and not (root / rel).exists():
            problems.append(f"links to a repository path that does not exist: {rel}")
    for name in _RAW_IMAGE.findall(text):
        if not (root / "images" / name).is_file():
            problems.append(f"image {name!r} is not in images/")
    if not _RAW_IMAGE.search(text):
        problems.append("the logo is not an absolute raw.githubusercontent.com image")
    return problems


def _blocks(text: str) -> list[tuple[str, str]]:
    return [(m.group(1).strip(), m.group(2)) for m in _FENCE.finditer(text)]


@pytest.fixture(scope="module")
def readme() -> str:
    return README.read_text(encoding="utf-8")


def _unknown_strategies(text: str) -> set[str]:
    """Backticked snake_case names after "reasoning strategies" that `ReasoningType` lacks.

    The README may name none (it names none today); a name it gives must be a member value.
    """
    from fsm_llm.reasoning import ReasoningType

    values = {member.value for member in ReasoningType}
    named: set[str] = set()
    for line in _outside_fences(text).splitlines():
        if "reasoning strateg" in line:
            tail = line.split("reasoning strateg", 1)[1]
            named |= set(re.findall(r"`([a-z_]+)`", tail))
    return named - values


class TestTheReadmeNamesAreTrue:
    """Every name the showcase README gives is checked against the code; no number is asserted."""


class TestDefectsAreCaught:
    """Each rule fires on a copy of the real README that breaks it (and only on that)."""

    @staticmethod
    def _mutate(readme: str, old: str, new: str) -> str:
        assert readme.count(old) >= 1, f"the mutant anchor {old!r} is gone"
        return readme.replace(old, new)

    def test_the_full_fsm_block_removed(self, readme):
        mutated = readme.replace('"initial_state"', '"start_state"')
        assert any("0 full FSM blocks" in p for p in _readme_problems(mutated))

    def test_a_second_valid_full_fsm_block_is_fine(self, readme):
        bodies = [
            m.group(2)
            for m in _FENCE.finditer(readme)
            if '"initial_state"' in m.group(2)
        ]
        assert len(bodies) >= 1
        mutated = readme + "\n```json\n" + bodies[0] + "```\n"
        assert _readme_problems(mutated) == []

    def test_a_broken_full_fsm_block(self, readme):
        mutated = readme.replace(
            '"initial_state": "ask_name"', '"initial_state": "nowhere"'
        )
        assert any("does not load" in p for p in _readme_problems(mutated))

    def test_a_broken_second_full_fsm_block_is_caught(self, readme):
        broken = '{"name": "B", "initial_state": "nowhere", "states": {}}'
        mutated = readme + "\n```json\n" + broken + "\n```\n"
        assert any("does not load" in p for p in _readme_problems(mutated))

    def test_a_missing_image_file(self, readme):
        mutated = readme.replace("fsm-llm-logo-1.png", "no-such-logo.png")
        assert any("not in images/" in p for p in _readme_problems(mutated))


def _links(text: str) -> list[str]:
    return [m.group(1) for m in _INLINE_LINK.finditer(_outside_fences(text))]


class TestWhatTheReadmePointsToIsThere:
    """The README links guides and leaves the contributor text to CONTRIBUTING.md.

    Step 105 of plan d454fd62 moved four Quick Start sections to `docs/quickstart.md` and the
    contributor sections to CONTRIBUTING.md; step 9.2 of plan d7719b03 restored the README
    sections that are for readers, and these checks keep the long forms where they are.
    """

    def test_every_python_block_of_quickstart_parses(self):
        import ast

        text = (ROOT / "docs" / "quickstart.md").read_text(encoding="utf-8")
        blocks = [m.group(2) for m in _FENCE.finditer(text) if m.group(1) == "python"]
        assert len(blocks) >= 9
        for body in blocks:
            ast.parse(body)


# ---------------------------------------------------------------------------
# Install from PyPI (step 114 of plan d454fd62, roadmap row 0.1, D-020)
# ---------------------------------------------------------------------------
#
# The distribution is `llm-fsm`; the import package is `fsm_llm`; `fsm-llm` on PyPI is another
# project. A reader installs with `pip install llm-fsm`, never from a clone (a clone is for
# contributors and is described in CONTRIBUTING.md only). The rules are pure functions of a text,
# so a permanent mutant (an edited copy of the real README) proves each rule fires.

#: Files a reader meets before they have the package: the README and every `docs/` guide and
#: package README, except the dated roadmap (history, quotes the clone install on purpose).
_INSTALL_DOC_SKIP = ("docs/2026_roadmap.md",)

#: Emoji ranges: pictographs, symbols and dingbats, the few misc-technical and star emoji, and
#: the variation selector and joiner. Arrows (U+2190..21FF) and box drawing are NOT emoji.
_EMOJI = re.compile("[\U0001f000-\U0001faff☀-➿⭐⭕⌚⌛⏩-⏳⏸-⏺️‍]")
_CLONE_INSTALL = re.compile(
    r"pip\s+install\s+(?:-\S+\s+)*-e\b|install\s+from\s+a\s+clone|from\s+a\s+clone\s*:",
    re.IGNORECASE,
)
#: A relative link of the root files that render on GitHub and PyPI (`docs/` is relative inside
#: the site, so it is judged elsewhere).
_RELATIVE_ROOT_LINK = re.compile(r"\]\((?:docs/|\./|\.\./)")


def _project_extras() -> dict[str, list[str]]:
    """`extra -> [third-party distribution names]` from `[project.optional-dependencies]`."""
    data = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    own = data["name"]
    out: dict[str, list[str]] = {}
    for extra, reqs in data["optional-dependencies"].items():
        names = [re.split(r"[\[<>=!~ ;]", r, maxsplit=1)[0] for r in reqs]
        out[extra] = [n for n in names if n != own]
    return out


def _install_problems(text: str, extras: dict[str, list[str]]) -> list[str]:
    """What the README Installation must say. `[]` when it says all of it.

    Contract: `text` is the README, `extras` maps each real extra to its third-party
    distribution names (`dev` is named but its tools are not listed). Never raises.
    """
    problems: list[str] = []
    blocks = [
        body
        for _info, body in ((m.group(1), m.group(2)) for m in _FENCE.finditer(text))
    ]
    code = "\n".join(blocks)
    if "pip install llm-fsm" not in code:
        problems.append("no `pip install llm-fsm` line in a code block")
    if not re.search(r'pip install "llm-fsm\[[a-z0-9_,-]+\]"', code):
        problems.append('no `pip install "llm-fsm[extra]"` line in a code block')
    if "pip uninstall fsm-llm" not in text:
        problems.append(
            "no `pip uninstall fsm-llm` note for a reader of the other project"
        )
    if not re.search(r"fsm-llm`? on PyPI is a different", text):
        problems.append("does not say `fsm-llm` on PyPI is a different project")
    if "Python 3.11" not in text:
        problems.append("does not state the Python floor 3.11")
    for extra, deps in extras.items():
        if f"`{extra}`" not in text:
            problems.append(f"extra {extra!r} is not named in backticks")
        if extra != "dev":
            for dep in deps:
                if dep not in text:
                    problems.append(f"extra {extra!r} dependency {dep!r} is not named")
    for line in text.splitlines():
        if _CLONE_INSTALL.search(line) or re.search(r"git\s+clone\b", line):
            problems.append(f"a clone-install instruction: {line.strip()[:80]!r}")
    return problems


def _emoji_in(text: str) -> list[str]:
    return sorted(set(_EMOJI.findall(text)))


def _install_doc_files() -> list[Path]:
    docs = [
        p
        for p in sorted((ROOT / "docs").rglob("*.md"))
        if p.relative_to(ROOT).as_posix() not in _INSTALL_DOC_SKIP
    ]
    pkg = sorted((ROOT / "src" / "fsm_llm").rglob("README.md"))
    return [README, *docs, *pkg]


class TestInstallDefectsAreCaught:
    """Each install rule fires on an edited copy of the real README."""
