"""The import contract of the package (Section 5.2 of the roadmap) runs with the tests.

Plan d454fd62, step 95. ``.importlinter`` holds the layered contract (a layer package imports
only the layers below it), the kernel contract and the contracts that say what the layers
contract cannot. ``make lint-imports`` runs it by hand; this module runs the same command as one
test, so pytest gates it: a layer violation fails the default non-slow selection.

Five things are held here:

* the command itself: it exits 0, and the number of kept contracts it prints equals the number of
  ``[importlinter:contract:*]`` sections of the file (read from the file, never a literal);
* every ``ignore_imports`` line is a named debt: it carries a ``# retired by: <row>`` or a
  ``# permanent: <reason>`` comment, and the set of debts equals ``NAMED_DEBTS`` below, so adding
  one is a visible diff of this file (import-linter itself fails on an ignore that matches no
  import, so a stale line is caught by the run);
* the shape of the layers contract (the roadmap rows, the amendment of D-037: ``policy`` above
  ``tools``) and that no package on disk is left out of the layers or the kernel contract;
* the kernel wheel imports no distribution of ``packages/``: every import package found
  under ``packages/*/src`` is a root package and is forbidden to ``fsm_llm``, and that
  contract carries no ``ignore_imports`` line at all;
* the mechanism is not vacuous: a forbidden import planted in a copy of the tree makes the same
  command fail, naming the contract.

The test skips, with its reason, only when import-linter (the ``dev`` extra) is not installed.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / ".importlinter"
SRC = ROOT / "src" / "fsm_llm"
PACKAGES = ROOT / "packages"

NO_LINTER = importlib.util.find_spec("importlinter") is None
needs_linter = pytest.mark.skipif(
    NO_LINTER,
    reason="import-linter is not installed (the `dev` extra: pip install -e '.[dev]')",
)

# `a.** -> a.**` lines: the modules of one package importing each other. They are tagged
# `permanent` like every other ignore (the tag check has no special case for them). A
# wildcard is allowed for this edge only: never across a package boundary.
PACKAGE_OWN_IGNORES = {
    "fsm_llm.security.** -> fsm_llm.security.**",
}

# The contract that keeps the kernel wheel off the distributions of `packages/`. It takes
# no ignore line: an import of an application package from `fsm_llm` is fixed, not listed.
KERNEL_WHEEL = "kernel-wheel-imports-no-application"

# The named debts: every ignore line of `.importlinter`, the own-package line included.
# Edge -> how it ends. A new line is a new debt: it needs a row that retires it or a written
# reason, and an entry here, in the same commit.
NAMED_DEBTS = {
    # the one LLM layer, and the one entry that hands over to the runner
    "fsm_llm.llm.providers.litellm -> litellm": "permanent",
    "fsm_llm.__main__ -> fsm_llm.runner": "permanent",
    # a package's own modules import each other
    **dict.fromkeys(sorted(PACKAGE_OWN_IGNORES), "permanent"),
}

# Kernel modules (D-014, D-016), entry modules and the test doubles: the top-level names that are
# not layer packages. Every other top-level module or package must be in the layers contract.
KERNEL = {
    "aio",
    "cli_support",
    "constants",
    "env",
    "fileio",
    "frontmatter",
    "logging",
    "memory",
    "security",
    "text",
}
ENTRY = {"__main__", "run_cli", "runner"}
OUTSIDE_THE_LAYERS = {"testing"}
IGNORED_NAMES = {"__init__", "__version__", "__pycache__"}
# the roadmap's Section 5.2 packages that do not exist yet: optional in the layers contract
ROADMAP_ABSENT = {"serve", "oo", "retrieval"}

_TAG = re.compile(r"^(retired by: [^(]+?|permanent)(?: \([^)]*\))?(?::| \()")


def _sections() -> dict[str, dict]:
    """The sections of `.importlinter`: ``{name: {"type", "fields": {key: [items]},
    "ignores": [(edge, comment_group)]}}``; the global section is ``"importlinter"``."""
    sections: dict[str, dict] = {}
    section: dict | None = None
    key: str | None = None
    group: list[str] = []
    previous_was_comment = False
    for raw in CONFIG.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            previous_was_comment = False
            continue
        if stripped.startswith("#"):
            text = stripped.lstrip("#").strip()
            if key == "ignore_imports":
                group = [*group, text] if previous_was_comment else [text]
            previous_was_comment = True
            continue
        previous_was_comment = False
        if line.startswith("[") and line.endswith("]"):
            name = line[1:-1].removeprefix("importlinter:contract:")
            section = sections.setdefault(
                name, {"type": None, "fields": {}, "ignores": []}
            )
            key, group = None, []
            continue
        assert section is not None, line
        if not line[0].isspace():
            key, _, rest = line.partition("=")
            key = key.strip()
            section["fields"][key] = [rest.strip()] if rest.strip() else []
            group = []
            if key == "type":
                section["type"] = rest.strip()
            continue
        assert key is not None, line
        section["fields"][key].append(stripped)
        if key == "ignore_imports":
            section["ignores"].append((" ".join(stripped.split()), " ".join(group)))
    return sections


def _on_disk() -> set[str]:
    """The top-level modules and packages of ``src/fsm_llm`` (``__main__`` included)."""
    names = set()
    for path in SRC.iterdir():
        if path.is_dir() and (path / "__init__.py").exists():
            names.add(path.name)
        elif path.is_file() and path.suffix == ".py":
            names.add(path.stem)
    return names - IGNORED_NAMES


def _application_packages() -> dict[str, Path]:
    """The import packages of the distributions under ``packages/``, by name."""
    return {
        path.parent.name: path.parent
        for path in sorted(PACKAGES.glob("*/src/*/__init__.py"))
    }


def _contracts() -> dict[str, dict]:
    return {n: s for n, s in _sections().items() if n != "importlinter"}


def _run(cwd: Path, extra_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    """``lint-imports --no-cache`` run as a Python call (the console script is not portable)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(extra_path or cwd),
            *([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []),
        ]
    )
    code = (
        "import sys; from importlinter.cli import lint_imports_command; "
        "sys.argv = ['lint-imports', '--no-cache']; sys.exit(lint_imports_command())"
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def _is_reported_broken(contract: str, stdout: str) -> bool:
    """Whether the status after the contract's name in the listing is BROKEN.

    The listing wraps a long name over two lines, so the output is read as one line;
    a name followed by KEPT does not count, whatever is broken after it."""
    flat = " ".join(stdout.split())
    status = re.escape(contract) + r"(?:(?! KEPT| BROKEN).)* BROKEN"
    return re.search(status, flat) is not None


@needs_linter
class TestTheContractRuns:
    def test_lint_imports_exits_zero_and_every_contract_is_kept(self) -> None:
        result = _run(ROOT, ROOT / "src")

        assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-2000:]
        match = re.search(r"Contracts: (\d+) kept, (\d+) broken", result.stdout)
        assert match, result.stdout[-2000:]
        assert int(match.group(2)) == 0
        # the count comes from the file, so adding a contract needs no edit here
        assert int(match.group(1)) == len(_contracts())

    def test_a_planted_forbidden_import_makes_the_command_fail_and_names_the_contract(
        self, tmp_path: Path
    ) -> None:
        """The mechanism is not vacuous (RED): the same command on a copy of the tree with
        one forbidden import per contract family fails, and names that contract."""
        tree = tmp_path / "tree"
        tree.mkdir()
        # every root package of the contract file, so the copy needs no installed one
        for name, source in {"fsm_llm": SRC, **_application_packages()}.items():
            shutil.copytree(
                source,
                tree / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
        shutil.copy(CONFIG, tree / ".importlinter")
        plants = [
            # (file, line, the contract that must be named)
            (
                "fsm_llm/core/coerce.py",
                "import fsm_llm.agents  # planted",
                "Section 5.2 layers",
            ),
            (
                "fsm_llm/tools/limits.py",
                "import fsm_llm.context  # planted",
                "Section 5.2 layers",
            ),
            (
                "fsm_llm/constants.py",
                "import fsm_llm.core  # planted",
                "kernel modules import no layer package",
            ),
            (
                "fsm_llm/runtime/events.py",
                "import fsm_llm.engine  # planted",
                "Section 5.2 layers",
            ),
            (
                "fsm_llm/runtime/constants.py",
                "import fsm_llm.tools  # planted",
                "Section 5.2 layers",
            ),
            (
                "fsm_llm/tools/limits.py",
                "import fsm_llm.llm  # planted",
                "fsm_llm.tools and policy import no llm module",
            ),
            (
                "fsm_llm/policy/approval.py",
                "import fsm_llm.context  # planted",
                "fsm_llm.policy imports no context module",
            ),
            (
                "fsm_llm/policy/approval.py",
                "import fsm_llm_skills  # planted",
                "fsm_llm imports no distribution of packages/",
            ),
            (
                "fsm_llm/agents/remote.py",
                "import fsm_llm_monitor  # planted",
                "fsm_llm imports no distribution of packages/",
            ),
            (
                "fsm_llm_monitor/instance_manager/registry.py",
                "import fsm_llm_monitor.server  # planted",
                "the modules of fsm_llm_monitor.instance_manager import no dashboard "
                "server module",
            ),
            (
                "fsm_llm_okf/models.py",
                "import fsm_llm.engine  # planted",
                "the file-format modules of fsm_llm_okf and fsm_llm_skills import no "
                "llm, engine or agents module",
            ),
            (
                "fsm_llm/engine/api/helpers.py",
                "import fsm_llm.engine.executables  # planted",
                "engine peers import no executables or run context",
            ),
            (
                "fsm_llm/engine/turn/driver.py",
                "import fsm_llm.engine.context  # planted",
                "engine peers import no executables or run context",
            ),
            (
                "fsm_llm/engine/executables/adapters.py",
                "import fsm_llm.agents  # planted",
                "Section 5.2 layers",
            ),
            (
                "fsm_llm/simulation/stats.py",
                "import fsm_llm.eval  # planted",
                "Section 5.2 layers",
            ),
            (
                "fsm_llm/agents/definitions.py",
                "import fsm_llm.reasoning  # planted",
                "Section 5.2 layers",
            ),
            (
                "fsm_llm/core/coerce.py",
                "import fsm_llm.testing  # planted",
                "no library module imports fsm_llm.testing",
            ),
        ]
        for rel, line, contract in plants:
            path = tree / rel
            original = path.read_text(encoding="utf-8")
            marker = "from __future__ import annotations\n"
            at = original.index(marker) + len(marker) if marker in original else 0
            path.write_text(
                original[:at] + line + "\n" + original[at:], encoding="utf-8"
            )
            try:
                result = _run(tree)
            finally:
                path.write_text(original, encoding="utf-8")
            assert result.returncode == 1, (rel, result.stdout[-1500:])
            assert _is_reported_broken(contract, result.stdout), (
                rel,
                contract,
                [ln for ln in result.stdout.splitlines() if "BROKEN" in ln],
            )
            assert re.search(r"Contracts: \d+ kept, [1-9]\d* broken", result.stdout), (
                rel
            )


def _blanket_ignores() -> list[tuple[str, str]]:
    """Every ignore line with a wildcard that is not a package importing itself."""
    return [
        (name, edge)
        for name, section in _contracts().items()
        for edge, _ in section["ignores"]
        if "*" in edge and edge not in PACKAGE_OWN_IGNORES
    ]


def _with_a_kernel_wheel_ignore(edge: str) -> str:
    """The text of `.importlinter` with one tagged ignore line planted in the kernel
    wheel contract, for the mutants below."""
    text = CONFIG.read_text(encoding="utf-8")
    start = text.index(f"[importlinter:contract:{KERNEL_WHEEL}]")
    end = text.find("\n\n", start)
    end = len(text.rstrip("\n")) if end == -1 else end
    planted = f"\nignore_imports =\n    # permanent: planted\n    {edge}"
    return text[:end] + planted + text[end:]


def _untagged_ignores() -> list[tuple[str, str, str]]:
    """Every ignore line whose comment group is not `retired by: <row>` or `permanent`."""
    untagged = []
    for name, section in _contracts().items():
        for edge, group in section["ignores"]:
            if not _TAG.match(group):
                untagged.append((name, edge, group[:60]))
    return untagged


class TestTheDebts:
    def test_every_ignore_line_is_a_tagged_named_debt(self) -> None:
        # no exemption: the `a.** -> a.**` line carries `# permanent: ...` like the rest
        assert _untagged_ignores() == []

    @pytest.mark.parametrize("edge", sorted(PACKAGE_OWN_IGNORES))
    def test_an_untagged_own_package_ignore_is_refused(
        self, edge: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutant of the tag check: the old plain comment on one own-package line."""
        text = CONFIG.read_text(encoding="utf-8")
        tag = "    # permanent: the package's own modules import each other\n    "
        assert text.count(tag + edge) == 1, edge
        mutated = tmp_path / ".importlinter"
        mutated.write_text(
            text.replace(
                tag + edge,
                "    # the package's own modules import each other\n    " + edge,
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys.modules[__name__], "CONFIG", mutated)
        assert [e for _, e, _ in _untagged_ignores()] == [edge]

    def test_the_set_of_debts_is_the_pinned_one(self) -> None:
        found: dict[str, str] = {}
        for name, section in _contracts().items():
            for edge, group in section["ignores"]:
                match = _TAG.match(group)
                assert match, (name, edge)
                kind = match.group(1).strip()
                # the same edge listed by two contracts carries the same tag
                assert found.setdefault(edge, kind) == kind, (name, edge)
        assert found == NAMED_DEBTS

    def test_the_package_own_ignores_are_exactly_the_pinned_ones(self) -> None:
        found = {
            edge
            for section in _contracts().values()
            for edge, _ in section["ignores"]
            if re.fullmatch(r"(\S+)\.\*\* -> \1\.\*\*", edge)
        }
        assert found == PACKAGE_OWN_IGNORES

    def test_no_ignore_line_is_a_blanket(self) -> None:
        """A debt names its two modules. A wildcard is only a package importing its
        own modules."""
        assert _blanket_ignores() == []

    @pytest.mark.parametrize(
        "edge",
        [
            "fsm_llm.agents.** -> fsm_llm_okf",
            "fsm_llm.agents.remote -> fsm_llm_monitor.**",
            # the shape of an own-package line, but not a pinned one
            "fsm_llm.agents.** -> fsm_llm.agents.**",
        ],
    )
    def test_a_wildcard_that_is_not_a_pinned_own_package_line_is_a_blanket(
        self, edge: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutant of the blanket check: a tagged wildcard line is still refused."""
        mutated = tmp_path / ".importlinter"
        mutated.write_text(_with_a_kernel_wheel_ignore(edge), encoding="utf-8")
        monkeypatch.setattr(sys.modules[__name__], "CONFIG", mutated)
        assert _untagged_ignores() == []
        assert _blanket_ignores() == [(KERNEL_WHEEL, edge)]

    def test_no_forbidden_contract_allows_indirect_imports(self) -> None:
        # a chain through another module counts, so a re-export cannot launder an import
        assert [
            name
            for name, section in _contracts().items()
            if "allow_indirect_imports" in section["fields"]
        ] == []


class TestTheLayersContract:
    def _layers(self) -> list[list[str]]:
        section = _contracts()["layers-section-5-2"]
        assert section["type"] == "layers"
        rows = []
        for item in section["fields"]["layers"]:
            rows.append(
                [name.strip().strip("()") for name in item.replace(":", "|").split("|")]
            )
        return rows

    def test_the_global_settings(self) -> None:
        fields = _sections()["importlinter"]["fields"]
        assert fields["root_packages"] == [
            "fsm_llm",
            "fsm_llm_design",
            "fsm_llm_monitor",
            "fsm_llm_okf",
            "fsm_llm_skills",
        ]
        assert "root_package" not in fields
        assert fields["include_external_packages"] == ["True"]
        assert fields["exclude_type_checking_imports"] == ["True"]
        assert _contracts()["layers-section-5-2"]["fields"]["containers"] == ["fsm_llm"]

    def test_the_rows_are_the_roadmap_rows_with_the_decided_deviations(self) -> None:
        assert self._layers() == [
            ["serve", "eval"],
            ["meta"],
            ["agents", "synthesis", "workflows", "reasoning"],
            ["simulation", "oo"],
            ["engine"],
            ["policy"],
            ["context", "retrieval", "tools"],
            ["runtime"],
            ["llm"],
            ["core"],
        ]

    def test_policy_sits_above_tools(self) -> None:
        flat = [n for row in self._layers() for n in row]
        assert flat.index("policy") < flat.index("tools")  # D-037: policy imports tools

    def test_the_absent_roadmap_packages_are_optional_and_the_others_exist(
        self,
    ) -> None:
        items = [
            n.strip()
            for item in _contracts()["layers-section-5-2"]["fields"]["layers"]
            for n in re.split(r"[|:]", item)
        ]
        optional = {n.strip("()") for n in items if n.startswith("(")}
        required = {n for n in items if not n.startswith("(")}
        # a roadmap package that gets created loses its parentheses in the same commit
        assert optional == ROADMAP_ABSENT
        assert required <= _on_disk(), sorted(required - _on_disk())
        assert not optional & _on_disk(), (
            "created: drop the parentheses and ROADMAP_ABSENT"
        )

    def test_every_package_on_disk_is_placed(self) -> None:
        in_layers = {n for row in self._layers() for n in row}
        layer_packages = _on_disk() - KERNEL - ENTRY - OUTSIDE_THE_LAYERS
        assert layer_packages <= in_layers, (
            f"not placed in the layers contract: {sorted(layer_packages - in_layers)}"
        )
        assert not in_layers & (KERNEL | ENTRY | OUTSIDE_THE_LAYERS)
        assert KERNEL | ENTRY | OUTSIDE_THE_LAYERS <= _on_disk() | {"__main__"}

    def test_the_kernel_contract_forbids_every_layer_entry_and_testing_module(
        self,
    ) -> None:
        section = _contracts()["kernel-imports-no-layer"]
        sources = {
            m.removeprefix("fsm_llm.") for m in section["fields"]["source_modules"]
        }
        forbidden = {
            m.removeprefix("fsm_llm.") for m in section["fields"]["forbidden_modules"]
        }
        assert sources == KERNEL
        assert forbidden == (_on_disk() - KERNEL) | ENTRY
        assert not sources & forbidden


#: The engine modules a whole-engine contract must name: every module and subpackage of
#: `src/fsm_llm/engine` except the package `__init__`, the run context `context` and
#: `executables/` (which sit above the engine peers in the running story). A new engine
#: module or subpackage must join the list.
_ENGINE_MODULES_SKIP = {
    "__init__.py",
    "context.py",
    "executables",
}


def _engine_modules_on_disk() -> set[str]:
    names = set()
    for path in (SRC / "engine").iterdir():
        if path.is_dir() and (path / "__init__.py").exists():
            if path.name not in _ENGINE_MODULES_SKIP:
                names.add(f"fsm_llm.engine.{path.name}")
        elif (
            path.is_file()
            and path.suffix == ".py"
            and path.name not in _ENGINE_MODULES_SKIP
        ):
            names.add(f"fsm_llm.engine.{path.stem}")
    return names


class TestEngineModuleListsAreComplete:
    """The contract that keeps the engine peers off `executables` and the run context
    names its sources by hand: a new engine module could import either unseen."""

    def test_every_engine_module_is_in_the_no_executables_contract(self) -> None:
        name = "engine-below-executables-imports-no-executables-or-context"
        sources = set(_contracts()[name]["fields"]["source_modules"])
        on_disk = _engine_modules_on_disk()
        assert on_disk, "no engine modules found"
        assert on_disk <= sources, sorted(on_disk - sources)
        assert sources <= on_disk, sorted(sources - on_disk)


def _unforbidden_applications() -> dict[str, set[str]]:
    """The import packages under ``packages/*/src`` that `.importlinter` leaves out: of
    the root packages, and of what the kernel wheel contract forbids to ``fsm_llm``."""
    on_disk = set(_application_packages())
    section = _contracts()[KERNEL_WHEEL]
    roots = set(_sections()["importlinter"]["fields"]["root_packages"])
    return {
        "root_packages": on_disk - roots,
        "forbidden_modules": on_disk - set(section["fields"]["forbidden_modules"]),
    }


def _kernel_wheel_ignores() -> list[str]:
    """The ignore lines of the kernel wheel contract; the real file has none."""
    return [edge for edge, _ in _contracts()[KERNEL_WHEEL]["ignores"]]


class TestTheKernelWheel:
    """`fsm_llm` imports no distribution of ``packages/``, and a new one cannot be
    forgotten: the contract is checked against the directories on disk. It lists no
    exception: an ignore line added to it fails here."""

    def test_the_contract_forbids_every_application_package_on_disk(self) -> None:
        on_disk = set(_application_packages())
        # spelled out once, so an empty glob cannot pass on nothing
        assert {
            "fsm_llm_design",
            "fsm_llm_monitor",
            "fsm_llm_okf",
            "fsm_llm_skills",
        } <= on_disk
        section = _contracts()[KERNEL_WHEEL]
        assert section["type"] == "forbidden"
        assert section["fields"]["source_modules"] == ["fsm_llm"]
        assert set(section["fields"]["forbidden_modules"]) == on_disk
        assert _unforbidden_applications() == {
            "root_packages": set(),
            "forbidden_modules": set(),
        }

    def test_the_contract_has_no_ignore_line(self) -> None:
        assert _kernel_wheel_ignores() == []
        # an `ignore_imports =` key with nothing under it is refused too
        assert "ignore_imports" not in _contracts()[KERNEL_WHEEL]["fields"]

    def test_an_ignore_line_added_to_the_contract_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutant of the check above: one tagged line that names its two modules,
        which the tag check and the blanket check both let through."""
        edge = "fsm_llm.agents.remote -> fsm_llm_monitor"
        mutated = tmp_path / ".importlinter"
        mutated.write_text(_with_a_kernel_wheel_ignore(edge), encoding="utf-8")
        monkeypatch.setattr(sys.modules[__name__], "CONFIG", mutated)
        assert _untagged_ignores() == [] and _blanket_ignores() == []
        assert _kernel_wheel_ignores() == [edge]
        assert "ignore_imports" in _contracts()[KERNEL_WHEEL]["fields"]

    @pytest.mark.parametrize("field", ["root_packages", "forbidden_modules"])
    def test_a_package_left_out_of_the_contract_file_is_reported(
        self, field: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutant of the check above: one name dropped from one list."""
        text = CONFIG.read_text(encoding="utf-8")
        start = text.index(
            "[importlinter]"
            if field == "root_packages"
            else f"[importlinter:contract:{KERNEL_WHEEL}]"
        )
        at = text.index("    fsm_llm_skills\n", text.index(field + " =", start))
        mutated = tmp_path / ".importlinter"
        mutated.write_text(
            text[:at] + text[at + len("    fsm_llm_skills\n") :], encoding="utf-8"
        )
        monkeypatch.setattr(sys.modules[__name__], "CONFIG", mutated)
        missing = _unforbidden_applications()
        assert missing[field] == {"fsm_llm_skills"}
        assert all(not names for key, names in missing.items() if key != field)
