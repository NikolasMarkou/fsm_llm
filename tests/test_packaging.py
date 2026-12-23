"""Repo-wide packaging invariants: one package in `src/fsm_llm/`, wired into every slot.

Five hand-maintained files name the package: `pyproject.toml`, `Makefile`,
`tox.ini`, `.github/workflows/python-package.yml` and `MANIFEST.in`. A miss is
SILENT -- the package just quietly stops being type-checked, stops being counted
in coverage, or stops shipping in the sdist. Nothing errors.

This file is that missing check. The package list is derived from the
filesystem and `pyproject.toml`, never hardcoded, so it cannot go stale. The
layout is ONE top-level package, `fsm_llm`, the directory `src/fsm_llm/` (found by
`[tool.setuptools.packages.find]`), with its extras-backed subpackages and the
layer packages that ship with the core (`LAYER_PACKAGES`, `security` first;
`src/fsm_llm/*/__init__.py`); the sets are derived and pinned exactly, so a
stray second top-level package or an unlisted directory package fails here.

The distributions under `packages/` are wheels of their own, released with the
kernel at its version. Their metadata, their pins on each other, their third-party
ranges and, for the web dashboard (`llm-fsm-monitor`), the data files of its wheel
are checked here too; the kernel wheel holds none of their files.
"""

from __future__ import annotations

import ast
import configparser
import fnmatch
import importlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import zipfile

import pytest
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.version import Version

_REPO_ROOT = pathlib.Path(__file__).parents[1]
_SCRIPTS = str(_REPO_ROOT / "scripts")
if _SCRIPTS not in sys.path:  # scripts/ is not a package
    sys.path.insert(0, _SCRIPTS)

import audit_pth

from tests.test_fsm_llm_regression.support import package_dir


def _read(rel: str) -> str:
    return (_REPO_ROOT / rel).read_text(encoding="utf-8")


def _section(rel: str, header: str) -> str:
    """Return the body of an INI/TOML section, header line excluded."""
    body: list[str] = []
    inside = False
    for line in _read(rel).splitlines():
        if line.strip() == header:
            inside = True
            continue
        if inside and line.startswith("["):
            break
        if inside:
            body.append(line)
    assert inside, f"section {header!r} not found in {rel}"
    return "\n".join(body)


def _packages_under(root: pathlib.Path) -> frozenset[str]:
    """Names of the directories under `root` that have an `__init__.py`."""
    return frozenset(
        p.name
        for p in sorted(root.iterdir())
        if p.is_dir() and (p / "__init__.py").is_file()
    )


def _package_dirs() -> dict[str, pathlib.Path]:
    """Import name -> source directory, from `packages.find` in pyproject.toml.

    The top-level packages `setuptools` finds: a directory under a `where` entry
    that has an `__init__.py` and matches an `include` pattern.
    """
    find = tomllib.loads(_read("pyproject.toml"))["tool"]["setuptools"]["packages"][
        "find"
    ]
    found: dict[str, pathlib.Path] = {}
    for where in find["where"]:
        for child in sorted((_REPO_ROOT / where).iterdir()):
            if (
                child.is_dir()
                and (child / "__init__.py").is_file()
                and any(fnmatch.fnmatchcase(child.name, p) for p in find["include"])
            ):
                found[child.name] = child
    assert found, "packages.find finds no package"
    return found


#: Import name -> directory of every top-level package, from pyproject.toml.
#: A directory without an `__init__.py` is not a package; the `*.egg-info/` that
#: an editable install leaves in `src/` and any stray directory are excluded by
#: construction.
PACKAGE_DIRS: dict[str, pathlib.Path] = _package_dirs()

#: Every importable top-level package name of the kernel wheel.
SRC_PACKAGES: frozenset[str] = frozenset(PACKAGE_DIRS)


def _distribution_dirs() -> dict[str, pathlib.Path]:
    """Distribution name -> its directory, for every `packages/<name>/pyproject.toml`."""
    return {
        p.parent.name: p.parent
        for p in sorted((_REPO_ROOT / "packages").glob("*/pyproject.toml"))
    }


#: The distributions that sit on the kernel wheel, by directory name.
DISTRIBUTIONS: dict[str, pathlib.Path] = _distribution_dirs()

#: Import name -> source directory of the one package of each distribution.
APP_PACKAGE_DIRS: dict[str, pathlib.Path] = {
    child.name: child
    for directory in DISTRIBUTIONS.values()
    for child in sorted((directory / "src").iterdir())
    if (child / "__init__.py").is_file()
}

#: Every package the repository's tools (ruff, mypy, coverage) must be told about.
ALL_PACKAGES: frozenset[str] = SRC_PACKAGES | frozenset(APP_PACKAGE_DIRS)

#: Every package directly under `src/fsm_llm/`, derived from disk.
_ON_DISK_PACKAGES: frozenset[str] = _packages_under(PACKAGE_DIRS["fsm_llm"])

#: The layer packages of the 0.4 layout (plan d454fd62, D-014): they ship with the core,
#: need no extra and have no per-suite test folder. The set is the layer packages that
#: exist NOW; each split step adds the name of the package it creates (security at step
#: 67, core at step 69, llm and context at step 72, handlers at step 77, engine at
#: step 78, okf at step 83, runtime at plan 21e6f00d), up to the target `security, core, llm, context, engine, tools, policy,
#: okf, skills, handlers`. `test_layer_packages_are_exactly_the_non_extra_packages_on_disk`
#: pins it to the disk, so a layer package with no entry here, or an entry with no
#: package, fails.
LAYER_PACKAGES: frozenset[str] = frozenset(
    {
        "context",
        "core",
        "engine",
        "handlers",
        "llm",
        "policy",
        "runtime",
        "security",
        "simulation",
        "tools",
    }
)

#: Every extras-backed subpackage of `fsm_llm` (they sit directly in `src/fsm_llm/`):
#: the on-disk packages that are not layer packages.
SUBPACKAGES: frozenset[str] = _ON_DISK_PACKAGES - LAYER_PACKAGES

#: The extras-backed subpackages of `fsm_llm`, written out by hand: a directory that
#: appears under `src/fsm_llm/`, or leaves it, fails here until this set says so. The
#: web dashboard is not one of them: it is the distribution `llm-fsm-monitor`.
_EXPECTED_SUBPACKAGES = frozenset(
    {
        "agents",
        "reasoning",
        "workflows",
        "meta",
        "eval",
        "synthesis",
        "testing",
    }
)

#: Matches a package name wherever one is spelled out in a build file.
_PKG = r"(fsm_llm[a-z_]*)"


def _one_line(rel: str, needle: str) -> str:
    """Return the single line of `rel` containing `needle` (asserts uniqueness)."""
    hits = [ln for ln in _read(rel).splitlines() if needle in ln]
    assert len(hits) == 1, (
        f"expected exactly 1 line containing {needle!r} in {rel}, found {len(hits)}"
    )
    return hits[0]


# ══════════════════════════════════════════════════════════════
# The slots: each extracts the package names that slot actually names
# ══════════════════════════════════════════════════════════════


def _slot_pyproject_package_data() -> set[str]:
    body = _section("pyproject.toml", "[tool.setuptools.package-data]")
    return set(re.findall(rf"^{_PKG} = \[", body, re.MULTILINE))


def _slot_pyproject_isort() -> set[str]:
    line = _one_line("pyproject.toml", "known-first-party")
    return set(re.findall(rf'"{_PKG}"', line))


def _slot_type_check(rel: str, needle: str) -> set[str]:
    """Packages type-checked by a build file: the `-p` names of its mypy line."""
    line = _one_line(rel, needle)
    return set(re.findall(rf"-p {_PKG}\b", line[line.index("mypy") :]))


def _slot_makefile_type_check() -> set[str]:
    return _slot_type_check("Makefile", "-m mypy")


def _slot_makefile_coverage() -> set[str]:
    return set(re.findall(rf"--cov={_PKG}\b", _one_line("Makefile", "--cov-report")))


def _slot_tox_coverage() -> set[str]:
    return set(re.findall(rf"--cov={_PKG}\b", _one_line("tox.ini", "pytest {posargs")))


def _slot_tox_type() -> set[str]:
    return _slot_type_check("tox.ini", "-m mypy")


def _slot_ci_mypy() -> set[str]:
    return _slot_type_check(".github/workflows/python-package.yml", "-m mypy")


def _slot_manifest() -> set[str]:
    # `src` is the directory holding the one package; the line names it, not the package.
    if re.search(r"^recursive-include src \*\.py$", _read("MANIFEST.in"), re.M):
        return set(SRC_PACKAGES)
    return set()


#: slot id -> extractor
_SLOTS = {
    "pyproject:package-data": _slot_pyproject_package_data,
    "pyproject:ruff-isort-known-first-party": _slot_pyproject_isort,
    "makefile:type-check": _slot_makefile_type_check,
    "makefile:coverage": _slot_makefile_coverage,
    "tox:testenv-coverage": _slot_tox_coverage,
    "tox:testenv-type": _slot_tox_type,
    "ci:mypy": _slot_ci_mypy,
    "manifest.in:recursive-include": _slot_manifest,
}

#: The slots that describe the kernel wheel only (its package data, its sdist).
_KERNEL_WHEEL_SLOTS = frozenset(
    {"pyproject:package-data", "manifest.in:recursive-include"}
)


class TestEveryPackageIsWired:
    """The one package under `src/` appears in every slot that names packages."""

    def test_package_list_is_exactly_fsm_llm(self):
        # Guards the derivation itself: an empty set would make every other
        # assertion below vacuously true, and a second top-level package would
        # undo the single-package layout.
        assert SRC_PACKAGES == {"fsm_llm"}, SRC_PACKAGES

    def test_the_subpackage_list_is_the_pinned_one(self):
        assert SUBPACKAGES == _EXPECTED_SUBPACKAGES, SUBPACKAGES

    def test_layer_packages_are_exactly_the_non_extra_packages_on_disk(self):
        # A directory package that is neither an extras-backed subpackage nor a
        # layer package is a miss in this file; a layer package that is listed
        # but absent is a stale entry.
        on_disk_layers = _ON_DISK_PACKAGES - _EXPECTED_SUBPACKAGES
        assert on_disk_layers == LAYER_PACKAGES, (
            f"on disk, not listed: {sorted(on_disk_layers - LAYER_PACKAGES)}; "
            f"listed, not on disk: {sorted(LAYER_PACKAGES - on_disk_layers)}"
        )
        assert not LAYER_PACKAGES & _EXPECTED_SUBPACKAGES

    @pytest.mark.parametrize("layer", sorted(LAYER_PACKAGES))
    def test_a_layer_package_needs_no_extra(self, layer: str):
        # It ships with the core: no extra of its name, so `pip install llm-fsm` has it.
        body = _section("pyproject.toml", "[project.optional-dependencies]")
        declared = set(re.findall(r"^([a-z0-9_]+) = ", body, re.MULTILINE))
        assert layer not in declared
        assert (PACKAGE_DIRS["fsm_llm"] / layer / "__init__.py").is_file()

    @pytest.mark.parametrize("slot_id", sorted(_SLOTS))
    def test_slot_enumerates_every_package(self, slot_id: str):
        # The two slots of the kernel wheel name its one package; a tool line names them all.
        wanted = SRC_PACKAGES if slot_id in _KERNEL_WHEEL_SLOTS else ALL_PACKAGES
        actual = _SLOTS[slot_id]()
        assert actual == wanted, (
            f"slot {slot_id} is out of sync: "
            f"missing {sorted(wanted - actual)}, "
            f"stale {sorted(actual - wanted)}"
        )

    def test_every_package_ships_a_py_typed_marker(self):
        # Makes the package-data slot meaningful: listing `py.typed` in
        # package-data does nothing if the marker file is absent from the tree.
        # PEP 561: the top-level marker covers every subpackage (D-010).
        missing = [
            pkg
            for pkg in sorted(SRC_PACKAGES)
            if not (PACKAGE_DIRS[pkg] / "py.typed").is_file()
        ]
        assert not missing, f"packages without a py.typed marker: {missing}"

    def test_packages_find_matches_disk(self):
        # `[tool.setuptools.packages.find]` replaces an explicit package list: a
        # new subpackage ships without a pyproject edit. Pin that wiring (no
        # `package-dir`, no `packages` list, `include` narrowed to `fsm_llm*`,
        # `src` as the one search root) and let setuptools itself name what it
        # finds, so a subpackage missing an `__init__.py` fails here.
        from setuptools import find_packages

        setuptools_table = _pyproject()["tool"]["setuptools"]
        assert "package-dir" not in setuptools_table
        assert "packages" not in setuptools_table or isinstance(
            setuptools_table["packages"], dict
        )
        find = setuptools_table["packages"]["find"]
        assert find["where"] == ["src"]
        assert find["include"] == ["fsm_llm*"]
        assert find["namespaces"] is False
        found = set(
            find_packages(where=str(_REPO_ROOT / "src"), include=find["include"])
        )
        root = PACKAGE_DIRS["fsm_llm"]
        expected = {"fsm_llm"} | {
            "fsm_llm." + init.parent.relative_to(root).as_posix().replace("/", ".")
            for init in root.rglob("__init__.py")
            if init.parent != root and "__pycache__" not in init.parts
        }
        assert found == expected, (
            f"missing {sorted(expected - found)}, stale {sorted(found - expected)}"
        )


class TestSubpackagesImport:
    """`from fsm_llm import <sub>` works."""

    @pytest.mark.parametrize("sub", sorted(_EXPECTED_SUBPACKAGES))
    def test_subpackages_importable_from_fsm_llm(self, sub: str):
        module = importlib.import_module("fsm_llm")
        importlib.import_module(f"fsm_llm.{sub}")
        assert getattr(module, sub).__name__ == f"fsm_llm.{sub}"


#: The distribution of the web dashboard and its one import package.
_MONITOR_DISTRIBUTION = "llm-fsm-monitor"
_MONITOR_PACKAGE = "fsm_llm_monitor"


def _monitor_package_data_globs() -> list[str]:
    """The package-data globs the dashboard distribution declares for its package."""
    data = tomllib.loads(_read(f"packages/{_MONITOR_DISTRIBUTION}/pyproject.toml"))
    return data["tool"]["setuptools"]["package-data"][_MONITOR_PACKAGE]


class TestMonitorPackageData:
    """Every dashboard frontend file is shipped: a flat `static/*` glob misses the
    `pages/`, `services/` and `utils/` subdirectories."""

    def test_the_kernel_declares_no_dashboard_package_data(self):
        # the frontend ships in the dashboard wheel: a glob for it here matches nothing
        data = _pyproject()["tool"]["setuptools"]["package-data"]
        assert [key for key in data if "monitor" in key] == []
        assert "monitor" not in _ON_DISK_PACKAGES

    def test_monitor_package_data_covers_every_static_file(self):
        monitor = APP_PACKAGE_DIRS[_MONITOR_PACKAGE]
        covered = {
            path
            for pattern in _monitor_package_data_globs()
            for path in monitor.glob(pattern)
            if path.is_file()
        }
        wanted = {
            path
            for sub in ("static", "templates")
            for path in (monitor / sub).rglob("*")
            if path.is_file()
        }
        # Non-vacuity: nested frontend files exist, which a flat `static/*`
        # glob would not cover.
        static = monitor / "static"
        assert any(p.parent != static for p in static.rglob("*") if p.is_file())
        assert any(p.is_file() for p in (monitor / "templates").iterdir())
        missing = sorted(str(p.relative_to(monitor)) for p in wanted - covered)
        assert not missing, f"monitor files not covered by package-data: {missing}"


def _projects() -> dict[str, dict]:
    """`{distribution name: its [project] table}`: the kernel, then `packages/*`."""
    tables = [
        _pyproject(),
        *(_distribution_pyproject(n) for n in sorted(DISTRIBUTIONS)),
    ]
    return {table["project"]["name"]: table["project"] for table in tables}


def _family_requirement_problems(projects: dict[str, dict]) -> list[str]:
    """Why a requirement one distribution of the repository places on another is wrong.

    `projects` is what `_projects()` returns. Such a requirement pins the kernel's
    version exactly (they are released together), and an extra it asks of the other
    distribution is one that distribution declares: pip only warns about an unknown
    extra and installs nothing for it. A project naming itself (the `all` extra of the
    kernel) is not read.
    """
    version = projects[_DISTRIBUTION]["version"]
    family = {_normalized(name): project for name, project in projects.items()}
    problems: list[str] = []
    for name, project in projects.items():
        entries = [("dependencies", r) for r in project.get("dependencies", [])]
        for extra, reqs in project.get("optional-dependencies", {}).items():
            entries += [(f"extra:{extra}", r) for r in reqs]
        for where, text in entries:
            requirement = Requirement(text)
            target = _normalized(requirement.name)
            if target not in family or target == _normalized(name):
                continue
            if str(requirement.specifier) != f"=={version}":
                problems.append(f"{name} {where}: {text} is not pinned to =={version}")
            declared = set(family[target].get("optional-dependencies", {}))
            problems += [
                f"{name} {where}: {text} asks for the undeclared extra {extra!r}"
                for extra in sorted(requirement.extras - declared)
            ]
    return problems


class TestTheDistributionsOfPackages:
    """Each distribution under `packages/` is released with the kernel, at its version."""

    def test_there_is_at_least_one(self):
        assert DISTRIBUTIONS and len(APP_PACKAGE_DIRS) == len(DISTRIBUTIONS)

    @pytest.mark.parametrize("name", sorted(DISTRIBUTIONS))
    def test_its_metadata_follows_the_kernel(self, name: str):
        kernel = _pyproject()["project"]
        data = tomllib.loads(
            (DISTRIBUTIONS[name] / "pyproject.toml").read_text(encoding="utf-8")
        )
        project = data["project"]
        assert project["name"] == name
        assert project["version"] == kernel["version"]
        assert project["requires-python"] == kernel["requires-python"]
        assert project["license"] == kernel["license"]
        assert f"{kernel['name']}=={kernel['version']}" in project["dependencies"]
        assert data["build-system"] == _pyproject()["build-system"]
        assert (DISTRIBUTIONS[name] / project["readme"]).is_file()

    @pytest.mark.parametrize("name", sorted(DISTRIBUTIONS))
    def test_it_ships_one_typed_package(self, name: str):
        data = tomllib.loads(
            (DISTRIBUTIONS[name] / "pyproject.toml").read_text(encoding="utf-8")
        )
        packages = [
            child.name
            for child in sorted((DISTRIBUTIONS[name] / "src").iterdir())
            if (child / "__init__.py").is_file()
        ]
        assert len(packages) == 1, packages
        (package,) = packages
        assert package == name.replace("llm-fsm", "fsm_llm").replace("-", "_")
        find = data["tool"]["setuptools"]["packages"]["find"]
        assert find == {
            "where": ["src"],
            "include": [f"{package}*"],
            "namespaces": False,
        }
        assert (DISTRIBUTIONS[name] / "src" / package / "py.typed").is_file()
        assert "py.typed" in data["tool"]["setuptools"]["package-data"][package]

    @pytest.mark.parametrize("name", sorted(DISTRIBUTIONS))
    def test_its_console_scripts_import(self, name: str):
        data = tomllib.loads(
            (DISTRIBUTIONS[name] / "pyproject.toml").read_text(encoding="utf-8")
        )
        for target in data["project"].get("scripts", {}).values():
            module, attr = target.split(":")
            assert callable(getattr(importlib.import_module(module), attr))

    @pytest.mark.parametrize("name", sorted(DISTRIBUTIONS))
    def test_the_kernel_has_an_extra_that_pins_it(self, name: str):
        kernel = _pyproject()["project"]
        extra = name.removeprefix("llm-fsm-")
        assert kernel["optional-dependencies"][extra] == [
            f"{name}=={kernel['version']}"
        ]
        assert extra in _self_referenced_extras()

    def test_every_sibling_requirement_is_an_exact_pin_of_the_one_version(self):
        # every pyproject: the kernel's extras, and what a distribution of
        # `packages/` requires of the kernel and of the others
        projects = _projects()
        assert set(projects) == {_DISTRIBUTION, *DISTRIBUTIONS}
        assert _family_requirement_problems(projects) == []

    def test_the_otel_extra_is_the_one_of_the_dashboard(self):
        kernel = _pyproject()["project"]
        assert kernel["optional-dependencies"]["otel"] == [
            f"{_MONITOR_DISTRIBUTION}[otel]=={kernel['version']}"
        ]
        assert _projects()[_MONITOR_DISTRIBUTION]["optional-dependencies"]["otel"]

    @pytest.mark.parametrize(
        "mutation,fragment",
        [
            ("loose sibling pin", "llm-fsm-okf>=0.1 is not pinned"),
            ("loose kernel pin", "llm-fsm>=0.1 is not pinned"),
            ("loose extra pin", "llm-fsm-monitor[otel] is not pinned"),
            ("extra the sibling lacks", "undeclared extra 'otel'"),
        ],
    )
    def test_a_wrong_requirement_on_a_sibling_is_reported(
        self, mutation: str, fragment: str
    ):
        """The mutants of the check above, each on a copy of the real tables."""
        projects = _projects()
        monitor = projects[_MONITOR_DISTRIBUTION]
        kernel = projects[_DISTRIBUTION]
        if mutation == "loose sibling pin":
            monitor["dependencies"] = [
                "llm-fsm-okf>=0.1" if r.startswith("llm-fsm-okf==") else r
                for r in monitor["dependencies"]
            ]
        elif mutation == "loose kernel pin":
            monitor["dependencies"] = [
                "llm-fsm>=0.1" if r.startswith("llm-fsm==") else r
                for r in monitor["dependencies"]
            ]
        elif mutation == "loose extra pin":
            kernel["optional-dependencies"]["otel"] = ["llm-fsm-monitor[otel]"]
        else:
            del monitor["optional-dependencies"]["otel"]
        problems = _family_requirement_problems(projects)
        assert len(problems) == 1 and fragment in problems[0], problems

    def test_every_install_line_names_every_distribution(self):
        lines = [
            (rel, line)
            for rel in (
                ".github/workflows/python-package.yml",
                ".github/workflows/refresh-pins.yml",
                "Makefile",
                "tox.ini",
            )
            for line in _read(rel).splitlines()
            if re.search(r'pip install -c \S*constraints\.txt -e "\.\[', line)
        ]
        assert len(lines) == 6, lines
        for rel, line in lines:
            named = set(re.findall(r"-e packages/([a-z-]+)", line))
            assert named == set(DISTRIBUTIONS), (rel, line)


class TestPackageBackedExtrasAreInstalled:
    """Each subpackage has an extra, and every install list requests it."""

    #: `fsm_llm` is the core package and has no extra; every subpackage's
    #: extra is its name.
    EXPECTED = SUBPACKAGES

    def test_every_package_backed_extra_is_declared(self):
        body = _section("pyproject.toml", "[project.optional-dependencies]")
        declared = set(re.findall(r"^([a-z0-9_]+) = ", body, re.MULTILINE))
        assert self.EXPECTED <= declared, sorted(self.EXPECTED - declared)

    @pytest.mark.parametrize(
        "label,rel,needle",
        [
            ("pyproject:all", "pyproject.toml", None),
            ("makefile:install-dev", "Makefile", "pip install -c constraints.txt -e"),
            (
                "tox:testenv-install",
                "tox.ini",
                "pip install -c {toxinidir}/constraints.txt -e",
            ),
        ],
    )
    def test_install_list_requests_every_package_extra(
        self, label: str, rel: str, needle: str | None
    ):
        if needle is None:
            requested = _self_referenced_extras()
        else:
            requested = set(re.findall(r"[\[,]([a-z0-9_]+)", _one_line(rel, needle)))
        missing = self.EXPECTED - requested
        assert not missing, f"{label} does not request extras: {sorted(missing)}"

    def test_every_ci_install_line_requests_every_package_extra(self):
        """CI installs the package in three jobs (`lint`, the `test` matrix and `supply-chain`),
        one line each: all name every extra, so mypy, the matrix and the vulnerability audit see
        the same environment (the count and the `mcp` extra are pinned by
        `test_ci_workflow.py`, the identity of the audit's line by `test_supply_chain.py`)."""
        rel = ".github/workflows/python-package.yml"
        lines = [
            ln
            for ln in _read(rel).splitlines()
            if "pip install -c constraints.txt -e" in ln
        ]
        assert len(lines) == 3, lines
        for line in lines:
            requested = set(re.findall(r"[\[,]([a-z0-9_]+)", line))
            missing = self.EXPECTED - requested
            assert not missing, f"ci:install does not request extras: {sorted(missing)}"


def declared_extras() -> set[str]:
    """Every extra of `[project.optional-dependencies]` except `all` (the union of the others)."""
    return set(_pyproject()["project"]["optional-dependencies"]) - {"all"}


def requested_extras(line: str) -> set[str]:
    """The extras an install line names: the names inside `.[a,b]`."""
    listed = re.search(r'"\.\[([a-z0-9_,]+)\]"', line)
    return set(listed.group(1).split(",")) if listed else set()


class TestEveryInstallListRequestsEveryDeclaredExtra:
    """Final REFLECT concern 7: the coverage baseline was measured with `otel` and `a2a`, but CI
    installed `mcp` only, so the OpenTelemetry tests skipped there and `pip-audit` never audited
    their packages. `TestPackageBackedExtrasAreInstalled` judges the extras that have a
    subpackage; this class judges every extra, `mcp`, `otel` and `a2a` included. Nothing was
    exempted: the older rule simply never looked at them (they have no package behind them).

    `make install-dev` and `tox` leave `mcp` out as a wiring pin; CI and the pin refresh
    install it. The old reason (the documented test counts were the no-`mcp` counts) retired
    with plan 611bbe9d, which removed every documented count.
    """

    #: Left out of the local install lists (`make install-dev`, tox), named in CI.
    LOCAL_LEAVES_OUT = frozenset({"mcp"})

    def _ci_lines(self) -> list[tuple[str, str]]:
        return [
            (rel, ln)
            for rel in (
                ".github/workflows/python-package.yml",
                ".github/workflows/refresh-pins.yml",
            )
            for ln in _read(rel).splitlines()
            if "pip install -c constraints.txt -e" in ln
        ]

    def test_the_declared_extras_are_the_ones_the_docs_list(self):
        sibling_extras = {name.removeprefix("llm-fsm-") for name in DISTRIBUTIONS}
        assert "monitor" in sibling_extras  # the dashboard's extra is a sibling pin
        assert declared_extras() >= {
            "mcp",
            "otel",
            "a2a",
            "dev",
            *SUBPACKAGES,
            *sibling_extras,
        }

    def test_every_ci_and_refresh_install_line_requests_every_declared_extra(self):
        lines = self._ci_lines()
        assert len(lines) == 4, lines  # lint, test, supply-chain, the refresh test job
        for rel, line in lines:
            missing = declared_extras() - requested_extras(line)
            assert not missing, f"{rel}: {line.strip()} lacks {sorted(missing)}"

    def test_the_ci_lines_are_one_identical_line(self):
        assert len({ln.strip() for _, ln in self._ci_lines()}) == 1

    @pytest.mark.parametrize(
        "label,rel,needle",
        [
            ("makefile:install-dev", "Makefile", "pip install -c constraints.txt -e"),
            (
                "tox:testenv-install",
                "tox.ini",
                "pip install -c {toxinidir}/constraints.txt -e",
            ),
        ],
    )
    def test_the_local_install_lists_request_every_declared_extra_but_mcp(
        self, label, rel, needle
    ):
        missing = (
            declared_extras()
            - self.LOCAL_LEAVES_OUT
            - requested_extras(_one_line(rel, needle))
        )
        assert not missing, f"{label} lacks {sorted(missing)}"

    @pytest.mark.parametrize(
        "extra", ["otel", "a2a", "mcp", "dev", "workflows", "testing"]
    )
    def test_a_line_without_one_extra_is_refused(self, extra):
        line = self._ci_lines()[0][1]
        mutated = line.replace(f",{extra}", "").replace(f"[{extra},", "[")
        assert mutated != line
        assert declared_extras() - requested_extras(mutated) == {extra}


class TestCiRunsEveryTestOfItsMarkerSet:
    """CI selects tests by marker only. A `--deselect` hides a test behind a
    node id that stays in the file after the test is renamed, so the exclusion
    silently outlives its reason (the one CI carried named a test that had not
    existed since a rename)."""

    def test_the_ci_pytest_commands_deselect_nothing(self):
        # The marker selection is the job env `PYTEST_MARKERS`; the plain and the coverage
        # form of the one selection are the two commands that read it.
        lines = [
            ln
            for ln in _read(".github/workflows/python-package.yml").splitlines()
            if 'python -m pytest tests/ -q -m "$PYTEST_MARKERS"' in ln
        ]
        assert len(lines) == 2, lines
        assert not [ln for ln in lines if "--deselect" in ln], lines

    def test_no_workflow_or_task_file_deselects_a_test(self):
        for rel in ("Makefile", "tox.ini", ".github/workflows/python-package.yml"):
            code = [
                ln for ln in _read(rel).splitlines() if not ln.lstrip().startswith("#")
            ]
            assert not [ln for ln in code if "--deselect" in ln], rel


#: Newest Python minor that has a classifier. Raised only with evidence (step 115 of
#: plan d454fd62: the install, mypy, the API snapshot and the whole non-slow suite on
#: 3.13, 3.14 and 3.15, progress.md "Step 115"); it is a constant so that adding a
#: classifier without the evidence fails here.
_NEWEST_CLASSIFIED_MINOR = 15


def _pyproject() -> dict:
    return tomllib.loads(_read("pyproject.toml"))


#: How many `llm-fsm[extra]` self-references the `all` extra holds today (one per extra that
#: is not `dev`). The extraction below must find at least this many, so a rename that leaves the
#: references on the old name can never make it match nothing and pass on an empty set.
_SELF_REFERENCES_TODAY = 10


def _self_referenced_extras() -> set[str]:
    """Extras the `all` extra requests from the distribution itself (`llm-fsm[x]` entries).

    Reads `[project].name` and parses every entry of `all` with `packaging`; an entry
    that names another distribution, or the project under a stale name, fails here,
    so the set cannot be silently empty or point at a different project.
    """
    project = _pyproject()["project"]
    entries = project["optional-dependencies"]["all"]
    assert len(entries) >= _SELF_REFERENCES_TODAY, entries
    requested: set[str] = set()
    for entry in entries:
        requirement = Requirement(entry)
        assert _normalized(requirement.name) == _normalized(project["name"]), (
            f"`all` entry {entry!r} does not name the project {project['name']!r}"
        )
        assert len(requirement.extras) == 1, entry
        requested |= requirement.extras
    return requested


def _python_floor_minor() -> int:
    spec = _pyproject()["project"]["requires-python"]
    m = re.fullmatch(r">=\s*3\.(\d+)", spec)
    assert m, f"requires-python must be a plain '>=3.N' floor, got {spec!r}"
    return int(m.group(1))


def _classified_minors() -> list[int]:
    prefix = "Programming Language :: Python :: 3."
    return sorted(
        int(c[len(prefix) :])
        for c in _pyproject()["project"]["classifiers"]
        if c.startswith(prefix)
    )


class TestClassifiersMatchFloor:
    """`requires-python` and the version classifiers are one fact, stated twice."""

    def test_the_floor_is_python_3_11(self):
        assert _python_floor_minor() == 11

    def test_classifiers_run_contiguously_from_the_floor(self):
        floor = _python_floor_minor()
        minors = _classified_minors()
        assert minors, "no Python version classifier"
        assert minors[0] == floor, f"oldest classifier 3.{minors[0]}, floor 3.{floor}"
        assert minors == list(range(floor, minors[-1] + 1)), minors

    def test_the_newest_classifier_is_the_evidenced_version(self):
        assert _classified_minors()[-1] == _NEWEST_CLASSIFIED_MINOR

    def test_the_tox_envlist_is_one_env_per_classified_minor(self):
        """`tox.ini` runs every version the classifiers promise, no more and no less."""
        parser = configparser.ConfigParser()
        parser.read_string(_read("tox.ini"))
        envs = [e.strip() for e in parser["tox"]["envlist"].split(",") if e.strip()]
        expected = [f"py3{m}" for m in _classified_minors()]
        assert envs == expected, (envs, expected)

    def test_agents_md_states_the_classified_range(self):
        """The one-line purpose of AGENTS.md names the same range as the classifiers."""
        minors = _classified_minors()
        assert (
            f"Python 3.{minors[0]}-3.{minors[-1]}" in _read("AGENTS.md").splitlines()[3]
        )

    def test_setuptools_floor_reads_the_license_expression(self):
        """`license = "Apache-2.0"` (PEP 639) needs setuptools 77 or later."""
        requires = _pyproject()["build-system"]["requires"]
        floors = [
            int(m.group(1))
            for r in requires
            if (m := re.match(r"setuptools\s*>=\s*(\d+)(?:\.\d+)*", r.strip()))
        ]
        assert floors and floors[0] >= 77, requires

    def test_the_build_requires_holds_only_the_backend(self):
        """Review gate 1 concern 17: `wheel` was listed without a bound. setuptools
        77 builds wheels, editable wheels and sdists itself (`bdist_wheel` has
        been part of it since 70.1), so a second build dependency is one more
        unbounded name to pin and keep."""
        requires = _pyproject()["build-system"]["requires"]
        assert [_normalized(Requirement(r).name) for r in requires] == ["setuptools"]


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


#: The distribution name of this project (a different project owns `fsm-llm` on PyPI).
_DISTRIBUTION = "llm-fsm"


def _dist_stem(name: str | None = None) -> str:
    """The file-name form of a distribution name: `llm-fsm` is `llm_fsm` (PEP 427, 625).

    Wheel, sdist, `.dist-info` and the editable `.pth` all start with it; reads
    `[project] name` when no name is given.
    """
    if name is None:
        name = _pyproject()["project"]["name"]
    return re.sub(r"[-_.]+", "_", name).lower()


def _distribution_pyproject(name: str) -> dict:
    """The parsed `pyproject.toml` of one distribution under `packages/`."""
    return tomllib.loads(_read(f"packages/{name}/pyproject.toml"))


def _pyprojects() -> dict[str, dict]:
    """Every parsed `pyproject.toml` by a label: `""` for the root, then the
    directory name of each distribution under `packages/`."""
    return {
        "": _pyproject(),
        **{name: _distribution_pyproject(name) for name in sorted(DISTRIBUTIONS)},
    }


def _declared_requirements() -> list[tuple[str, Requirement]]:
    """(where, requirement) for every third-party requirement a pyproject.toml declares.

    Reads the root file and the one of every distribution under `packages/`:
    `[project].dependencies`, every extra and `[dependency-groups]` (string entries;
    an `{include-group = ...}` table repeats another group). `where` starts with the
    distribution's directory name for a file under `packages/`. A requirement that
    names the kernel or a distribution of `packages/` is skipped: they are released
    together at one version, which `TestTheDistributionsOfPackages` holds.
    """
    tables = _pyprojects()
    found: list[tuple[str, str]] = []
    for label, data in tables.items():
        prefix = f"{label}: " if label else ""
        found += [
            (f"{prefix}project.dependencies", r)
            for r in data["project"].get("dependencies", [])
        ]
        for extra, reqs in data["project"].get("optional-dependencies", {}).items():
            found += [(f"{prefix}extra:{extra}", r) for r in reqs]
        for group, reqs in data.get("dependency-groups", {}).items():
            found += [(f"{prefix}group:{group}", r) for r in reqs if isinstance(r, str)]
    out = [(where, Requirement(text)) for where, text in found]
    ours = {_normalized(data["project"]["name"]) for data in tables.values()}
    return [(w, r) for w, r in out if _normalized(r.name) not in ours]


def _constraint_pins() -> dict[str, list[str]]:
    """`name -> [version, ...]` for every `name==version` line of constraints.txt.

    A line that is not an exact pin fails here, so the file stays a pure pin list.
    """
    pins: dict[str, list[str]] = {}
    for raw in _read("constraints.txt").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.fullmatch(
            r"([A-Za-z0-9][A-Za-z0-9._-]*)==([0-9][A-Za-z0-9.!+_-]*)", line
        )
        assert m, f"constraints.txt line is not an exact pin: {raw!r}"
        pins.setdefault(_normalized(m.group(1)), []).append(m.group(2))
    return pins


def _has_upper_bound(spec: SpecifierSet) -> bool:
    return any(s.operator in {"<", "<=", "==", "~="} for s in spec)


class TestDeclaredRangesMatchPins:
    """No declared range admits an untested major; every pin lies in its range.

    A range with no upper bound lets a fresh install pick a release nobody ran the
    suite on. The exact pins in `constraints.txt` are the tested set, so a declared
    range is acceptable only when it is bounded and contains that pin.
    """

    def test_the_requirements_of_every_pyproject_are_read(self):
        found = _declared_requirements()
        names = {_normalized(req.name) for _, req in found}
        # spelled out once, so a glob that finds no `packages/*` cannot pass on nothing
        assert {"litellm", "pytest", "fastapi", "opentelemetry-sdk"} <= names
        for name in DISTRIBUTIONS:
            project = _distribution_pyproject(name)["project"]
            texts = [*project.get("dependencies", [])]
            for reqs in project.get("optional-dependencies", {}).values():
                texts += reqs
            third_party = {
                _normalized(Requirement(text).name)
                for text in texts
                if not _normalized(Requirement(text).name).startswith(_DISTRIBUTION)
            }
            read = {
                _normalized(req.name)
                for where, req in found
                if where.startswith(f"{name}: ")
            }
            assert read == third_party, name
        assert not [w for w, r in found if _normalized(r.name).startswith("llm-fsm")]

    def test_an_unbounded_requirement_of_a_distribution_is_seen(self, monkeypatch):
        """The mutant of the reader: one loose requirement in a file under `packages/`."""
        tables = _pyprojects()
        tables[_MONITOR_DISTRIBUTION]["project"]["dependencies"].append("zzz>=1")
        monkeypatch.setattr(sys.modules[__name__], "_pyprojects", lambda: tables)
        loose = [
            (where, str(req))
            for where, req in _declared_requirements()
            if not _has_upper_bound(req.specifier)
        ]
        assert loose == [(f"{_MONITOR_DISTRIBUTION}: project.dependencies", "zzz>=1")]

    def test_every_declared_requirement_has_an_upper_bound(self):
        unbounded = [
            f"{where}: {req}"
            for where, req in _declared_requirements()
            if not _has_upper_bound(req.specifier)
        ]
        assert not unbounded, unbounded

    def test_every_declared_requirement_has_one_exact_pin_in_its_range(self):
        pins = _constraint_pins()
        problems = []
        for where, req in _declared_requirements():
            versions = pins.get(_normalized(req.name), [])
            if len(versions) != 1:
                problems.append(f"{where}: {req} has {len(versions)} pins")
            elif not req.specifier.contains(Version(versions[0]), prereleases=True):
                problems.append(
                    f"{where}: pin {req.name}=={versions[0]} is outside {req}"
                )
        assert not problems, problems

    def test_the_dev_extra_installs_the_build_backend_the_tests_import(self):
        """Step 115.1 (Python 3.13 evidence run): `test_packages_find_matches_disk` imports
        `setuptools` and the wheel tests build with `--no-isolation`, but nothing in the
        `dev` extra installed it: `ensurepip` stopped seeding setuptools in Python 3.12 and
        `pip install -e` only puts it into an isolated build environment, so on every
        CI leg from 3.12 up the test failed with `ModuleNotFoundError`. On 3.11 the
        virtualenv seed hid it."""
        importer = re.compile(r"^\s*(?:import|from)\s+setuptools\b", re.MULTILINE)
        importers = [
            p.relative_to(_REPO_ROOT).as_posix()
            for p in sorted((_REPO_ROOT / "tests").rglob("*.py"))
            if importer.search(p.read_text(encoding="utf-8"))
        ]
        assert importers, (
            "no test imports setuptools any more: drop this rule and the pin"
        )
        dev = {
            _normalized(Requirement(r).name)
            for r in _pyproject()["project"]["optional-dependencies"]["dev"]
        }
        assert "setuptools" in dev, (
            f"{importers} import setuptools, the dev extra lacks it"
        )

    def test_the_build_backend_is_pinned_inside_its_range(self):
        pins = _constraint_pins()
        for text in _pyproject()["build-system"]["requires"]:
            req = Requirement(text)
            versions = pins.get(_normalized(req.name), [])
            assert len(versions) == 1, f"{text!r} needs one pin in constraints.txt"
            assert req.specifier.contains(Version(versions[0]), prereleases=True), (
                f"{req.name}=={versions[0]} is outside {text!r}"
            )

    def test_constraints_hold_exactly_one_litellm_line(self):
        """D-002 of plan c1d5bfbc: one litellm pin for every Python, no marker split."""
        assert len(_constraint_pins()["litellm"]) == 1
        lines = [
            ln
            for ln in _read("constraints.txt").splitlines()
            if ln.strip().startswith("litellm")
        ]
        assert len(lines) == 1, lines


#: The build backend is the one named exception to "the floor's major is the pin's major": its
#: versions are single big numbers (setuptools 77 to 84 are all "major" releases), so its floor
#: is the first release that supports what the project needs (`license = "Apache-2.0"`, PEP 639,
#: setuptools 77), not the pinned major. Its ceiling is still the pinned release plus one.
_FEATURE_FLOORS = {"setuptools": 77}


def _build_requirements() -> list[tuple[str, Requirement]]:
    return [
        ("build-system", Requirement(r))
        for r in _pyproject()["build-system"]["requires"]
    ]


def untested_major_problems(
    requirements: list[tuple[str, Requirement]],
    pins: dict[str, list[str]],
    feature_floors: dict[str, int],
) -> list[str]:
    """Why a declared range admits a release outside the major of its exact pin.

    The "major" of a pin is its first version component (`9` for `tenacity==9.2.1`, `0` for every
    `0.x` package such as `fastapi==0.162.5`, whose floor is therefore judged by the `<1` ceiling
    alone). A range may not contain the last release of the previous major or the first of the
    next one. An entry of `feature_floors` replaces the floor rule by "the floor is exactly this
    release"; the ceiling rule still applies to it.
    """
    problems = []
    for where, req in requirements:
        name = _normalized(req.name)
        versions = pins.get(name, [])
        if len(versions) != 1:
            problems.append(f"{where}: {req} has {len(versions)} pins")
            continue
        major = Version(versions[0]).release[0]
        spec = req.specifier
        if spec.contains(Version(f"{major + 1}.0"), prereleases=True):
            problems.append(f"{where}: {req} admits major {major + 1}")
        if name in feature_floors:
            floor = feature_floors[name]
            if not spec.contains(
                Version(str(floor)), prereleases=True
            ) or spec.contains(Version(f"{floor - 1}.99999"), prereleases=True):
                problems.append(
                    f"{where}: {req} floor is not the feature floor {floor}"
                )
        elif major > 0 and spec.contains(
            Version(f"{major - 1}.99999"), prereleases=True
        ):
            problems.append(f"{where}: {req} admits major {major - 1}")
    return problems


class TestNoRangeAdmitsAnUntestedMajor:
    """Roadmap row 0.10, "no declared range admits an untested major version" (final REFLECT
    concern 3): the first component of every floor equals the first component of its pin, the
    ceiling stops before the next one, and the build backend is bounded too.
    """

    def test_every_declared_range_stays_inside_the_pinned_major(self):
        problems = untested_major_problems(
            [*_declared_requirements(), *_build_requirements()],
            _constraint_pins(),
            _FEATURE_FLOORS,
        )
        assert not problems, problems

    def test_the_build_backend_is_bounded_like_the_dev_extra(self):
        build = {
            _normalized(Requirement(r).name): r
            for r in _pyproject()["build-system"]["requires"]
        }
        dev = {
            _normalized(Requirement(r).name): r
            for r in _pyproject()["project"]["optional-dependencies"]["dev"]
        }
        assert build == {"setuptools": "setuptools>=77,<85"}
        assert dev["setuptools"] == build["setuptools"]

    def test_the_only_exception_is_setuptools_and_it_still_applies(self):
        assert set(_FEATURE_FLOORS) == {"setuptools"}
        pin = Version(_constraint_pins()["setuptools"][0])
        # the feature floor is below the pinned release (otherwise it is no exception at all)
        assert _FEATURE_FLOORS["setuptools"] < pin.release[0]

    def test_no_pin_outside_the_exceptions_has_a_floor_below_its_major(self):
        pins = _constraint_pins()
        for where, req in _declared_requirements():
            name = _normalized(req.name)
            if name in _FEATURE_FLOORS:
                continue
            floors = [s for s in req.specifier if s.operator in {">=", ">", "~=", "=="}]
            assert floors, f"{where}: {req} has no floor"
            major = Version(pins[name][0]).release[0]
            for spec in floors:
                assert Version(spec.version).release[0] == major, (where, str(req))

    def test_documented_in_security_md_with_the_exception_named(self):
        text = _read("SECURITY.md")
        assert (
            "no declared range admits a major version other than the tested one" in text
        )
        assert "setuptools" in text and "first version component" in text

    @pytest.mark.parametrize(
        "line,fragment",
        [
            ("tenacity>=8.0,<10", "admits major 8"),
            ("tenacity>=9", "admits major 10"),
            ("tenacity>=9,<11", "admits major 10"),
            ("pytest>=7.4.0,<10", "admits major 8"),
            ("pytest>=8,<10", "admits major 8"),
            ("pytest-asyncio>=0.21.0,<2", "admits major 0"),
            ("pytest-cov>=4.0.0,<8", "admits major 6"),
            ("litellm>=1,<3", "admits major 2"),
            ("litellm>=0.5,<2", "admits major 0"),
            ("fastapi>=0.100.0", "admits major 1"),
            ("fastapi>=0.100.0,<2", "admits major 1"),
            ("loguru>=0.7.3", "admits major 1"),
            ("setuptools>=77", "admits major 85"),
            ("setuptools>=77,<86", "admits major 85"),
            ("setuptools>=70,<85", "feature floor 77"),
            ("setuptools>=78,<85", "feature floor 77"),
            ("setuptools<85", "feature floor 77"),
            ("build>=0.9,<2", "admits major 0"),
        ],
    )
    def test_each_widened_range_is_refused(self, line, fragment):
        pins = {
            "tenacity": ["9.2.1"],
            "pytest": ["9.1.1"],
            "pytest-asyncio": ["1.4.0"],
            "pytest-cov": ["7.1.0"],
            "litellm": ["1.109.1"],
            "fastapi": ["0.162.5"],
            "loguru": ["0.8.0"],
            "setuptools": ["84.2.1"],
            "build": ["1.2.2.post1"],
        }
        problems = untested_major_problems(
            [("mutant", Requirement(line))], pins, _FEATURE_FLOORS
        )
        assert any(fragment in p for p in problems), (line, problems)

    @pytest.mark.parametrize(
        "line",
        [
            "tenacity>=9.0,<10",
            "pytest>=9.0,<10",
            "pytest-asyncio>=1.0,<2",
            "pytest-cov>=7.0,<8",
            "litellm>=1.109.0,<2.0",
            "fastapi>=0.100.0,<1",
            "loguru>=0.7.3,<1",
            "setuptools>=77,<85",
            "build>=1.2,<2",
            "numpy>=2.0,<3; python_version < '3.15'",
        ],
    )
    def test_each_range_inside_the_major_passes(self, line):
        pins = {
            "tenacity": ["9.2.1"],
            "pytest": ["9.1.1"],
            "pytest-asyncio": ["1.4.0"],
            "pytest-cov": ["7.1.0"],
            "litellm": ["1.109.1"],
            "fastapi": ["0.162.5"],
            "loguru": ["0.8.0"],
            "setuptools": ["84.2.1"],
            "build": ["1.2.2.post1"],
            "numpy": ["2.4.6"],
        }
        assert (
            untested_major_problems([("ok", Requirement(line))], pins, _FEATURE_FLOORS)
            == []
        )

    def test_a_missing_or_doubled_pin_is_a_problem(self):
        assert untested_major_problems([("x", Requirement("a>=1,<2"))], {}, {})
        assert untested_major_problems(
            [("x", Requirement("a>=1,<2"))], {"a": ["1.0", "1.1"]}, {}
        )


# ══════════════════════════════════════════════════════════════
# Wheel content (step 61 of plan d454fd62): the wheel ships the package and
# its package data, under `fsm_llm/`, and nothing from the rest of the repo.
# Every path below is relative to the PACKAGE ROOT (`package_dir`, which is
# `src/fsm_llm/`; it was `src/` while the layout was flat), so the check held on
# both sides of that move.
# ══════════════════════════════════════════════════════════════

#: Non-`.py` files the wheel carries, relative to the package root. Written out
#: by hand on purpose: derived from `[tool.setuptools.package-data]`, a dropped
#: glob would shrink both sides of the comparison and still pass.
_WHEEL_DATA_GLOBS = (
    "py.typed",
    "core/definitions/schemas/*.json",
    "reasoning/strategies/*.json",
    "agents/patterns/*.json",
    "agents/teams/*.json",
    "synthesis/documents/*.json",
    "meta/documents/*.json",
)

#: Non-`.py` files the wheel of the web dashboard carries, relative to its package
#: root. Written out by hand, like `_WHEEL_DATA_GLOBS`.
_MONITOR_WHEEL_DATA_GLOBS = ("py.typed", "static/**/*", "templates/*")

#: Paths the kernel wheel never holds: a `monitor` subpackage of `fsm_llm` (the web
#: dashboard is the package `fsm_llm_monitor`), and the package of every distribution
#: under `packages/` (each ships in a wheel of its own).
_NOT_IN_THE_KERNEL_WHEEL = (
    "fsm_llm/monitor/",
    *(f"{package}/" for package in sorted(APP_PACKAGE_DIRS)),
)

#: Repo-root files setuptools reads while building (readme, license, manifest).
_BUILD_ROOT_FILES = ("pyproject.toml", "README.md", "LICENSE", "MANIFEST.in")

#: Top-level repo directories that must never reach a wheel.
_NEVER_SHIPPED = ("tests", "examples", "scripts", "docs", "plans", "src")


def _tracked(*paths: str) -> list[str]:
    """Repo-relative tracked files under `paths`; skips the test without git."""
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    done = subprocess.run(
        [git, "-C", str(_REPO_ROOT), "ls-files", "-z", "--", *paths],
        capture_output=True,
        check=False,
    )
    if done.returncode != 0:
        pytest.skip("not a git checkout")
    return [p for p in done.stdout.decode("utf-8").split("\0") if p]


def _stage_tracked_tree(dest: pathlib.Path) -> None:
    """Copy the tracked `src/` tree and the build root files into `dest`.

    The build runs on this copy, so setuptools leaves no `build/` or
    `*.egg-info` in the repository and an untracked stray file in the working
    tree cannot change what is shipped.
    """
    for rel in [*_tracked("src"), *_BUILD_ROOT_FILES]:
        source = _REPO_ROOT / rel
        if source.is_file():
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)


def _stage_tracked_distribution(name: str, dest: pathlib.Path) -> None:
    """Copy the tracked files of `packages/<name>` into `dest`, as a project root.

    Tracked files only, like `_stage_tracked_tree`: a file of the distribution that
    is not committed is not built, so its absence from the wheel shows here.
    """
    prefix = f"packages/{name}/"
    for rel in _tracked(prefix):
        source = _REPO_ROOT / rel
        if source.is_file():
            target = dest / rel.removeprefix(prefix)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    assert (dest / "pyproject.toml").is_file(), (
        f"{prefix}pyproject.toml is not tracked by git: the wheel is built from "
        "tracked files only"
    )


def _expected_package_files(root: pathlib.Path, globs: tuple[str, ...]) -> set[str]:
    """Wheel entries the package directory `root` must produce: every module and the
    data files `globs` name, each as `<package>/<path>`."""
    rels = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*.py")
        if "__pycache__" not in p.parts
    }
    for pattern in globs:
        rels |= {
            p.relative_to(root).as_posix() for p in root.glob(pattern) if p.is_file()
        }
    return {f"{root.name}/{rel}" for rel in rels}


def _expected_wheel_files(staged: pathlib.Path) -> set[str]:
    """Wheel entries a staged tree must produce: every module, py.typed and the data."""
    return _expected_package_files(package_dir(staged), _WHEEL_DATA_GLOBS)


def _application_paths(names: set[str]) -> list[str]:
    """The entries of a kernel wheel listing that belong to another distribution."""
    return sorted(n for n in names if n.startswith(_NOT_IN_THE_KERNEL_WHEEL))


#: Output (stdout + stderr) of each wheel build `_build_wheel` ran, by the wheel it
#: wrote, for the warning check.
_WHEEL_BUILD_OUTPUT: dict[pathlib.Path, str] = {}


def _build_wheel(staged: pathlib.Path, outdir: pathlib.Path) -> pathlib.Path:
    """Build a wheel from `staged` with the interpreter's own `build` and setuptools."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--wheel",
            "--no-isolation",
            "--outdir",
            str(outdir),
            str(staged),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    wheels = sorted(outdir.glob("*.whl"))
    assert len(wheels) == 1, wheels
    _WHEEL_BUILD_OUTPUT[wheels[0]] = done.stdout + done.stderr
    return wheels[0]


def _wheel_file_problems(
    names: set[str], expected: set[str], package: str = "fsm_llm"
) -> list[str]:
    """Problems between a wheel's entries and the expected files of its one package."""
    problems: list[str] = []
    payload = {n for n in names if not n.split("/")[0].endswith(".dist-info")}
    for name in sorted(payload):
        if name.split("/")[0] in _NEVER_SHIPPED:
            problems.append(f"{name}: repo content that must never ship")
        elif not name.startswith(f"{package}/"):
            problems.append(f"{name}: outside the top-level {package}/ directory")
    inside = {n for n in payload if n.startswith(f"{package}/")}
    problems += [f"{n}: shipped but not expected" for n in sorted(inside - expected)]
    problems += [f"{n}: expected but not shipped" for n in sorted(expected - payload)]
    return problems


def _dist_info_problems(wheel: pathlib.Path, project: dict | None = None) -> list[str]:
    """Problems in the wheel's metadata: project name, version and console scripts.

    `project` is the `[project]` table the wheel was built from; the kernel's when
    none is given.
    """
    if project is None:
        project = _pyproject()["project"]
    stem = _dist_stem(project["name"])
    problems: list[str] = []
    with zipfile.ZipFile(wheel) as archive:
        dirs = {n.split("/")[0] for n in archive.namelist() if ".dist-info/" in n}
        wanted = f"{stem}-{project['version']}.dist-info"
        if dirs != {wanted}:
            return [f"dist-info directories are {sorted(dirs)}, expected {wanted}"]
        metadata = archive.read(f"{wanted}/METADATA").decode("utf-8")
        names = [ln[6:] for ln in metadata.splitlines() if ln.startswith("Name: ")]
        if names != [project["name"]]:
            problems.append(f"METADATA Name is {names}, expected {project['name']!r}")
        entry_points = configparser.ConfigParser(delimiters=("=",), interpolation=None)
        entry_points.optionxform = str  # type: ignore[assignment, method-assign]
        entry_points.read_string(archive.read(f"{wanted}/entry_points.txt").decode())
        shipped = dict(entry_points["console_scripts"])
        declared = dict(project.get("scripts", {}))
        if shipped != declared:
            problems.append(
                f"entry_points.txt {shipped} != [project.scripts] {declared}"
            )
    return problems


class TestTheDistributionIsLlmFsm:
    """Non-slow facts of the rename (step 113, D-020) that need no build.

    `[project] name` decides the wheel, sdist, `.dist-info` and `.pth` file names;
    the slow classes below check the built files themselves.
    """

    def test_the_project_name_is_llm_fsm(self):
        assert _pyproject()["project"]["name"] == _DISTRIBUTION

    def test_the_file_name_form_is_llm_fsm(self):
        assert _dist_stem() == "llm_fsm"
        assert _dist_stem("LLM.fsm") == "llm_fsm"
        assert _dist_stem("fsm-llm") == "fsm_llm"  # the other project's form differs

    def test_the_self_references_of_the_all_extra_are_found(self):
        assert len(_self_referenced_extras()) >= _SELF_REFERENCES_TODAY

    def test_no_stale_self_reference_is_left_in_pyproject(self):
        stale = re.findall(r"fsm-llm\[", _read("pyproject.toml"))
        assert stale == []

    def test_the_extraction_refuses_a_self_reference_under_the_old_name(
        self, monkeypatch
    ):
        data = _pyproject()
        data["project"]["optional-dependencies"]["all"][0] = "fsm-llm[workflows]"
        monkeypatch.setattr(sys.modules[__name__], "_pyproject", lambda: data)
        with pytest.raises(AssertionError, match="does not name the project"):
            _self_referenced_extras()

    def test_the_extraction_cannot_match_nothing(self, monkeypatch):
        data = _pyproject()
        data["project"]["optional-dependencies"]["all"] = []
        monkeypatch.setattr(sys.modules[__name__], "_pyproject", lambda: data)
        with pytest.raises(AssertionError):
            _self_referenced_extras()


class TestWheelComparison:
    """The comparison itself, on synthetic wheel listings (no build)."""

    _EXPECTED = frozenset(
        {"fsm_llm/__init__.py", "fsm_llm/py.typed", "fsm_llm/agents/patterns/a.json"}
    )

    def _problems(self, names: set[str]) -> list[str]:
        return _wheel_file_problems(
            names | {"fsm_llm-1.dist-info/METADATA"}, self._EXPECTED
        )

    def test_the_exact_file_set_has_no_problem(self):
        assert self._problems(set(self._EXPECTED)) == []

    def test_a_stray_module_is_reported(self):
        stray = self._EXPECTED | {"fsm_llm/zz_stray.py"}
        assert self._problems(stray) == [
            "fsm_llm/zz_stray.py: shipped but not expected"
        ]

    def test_a_dropped_data_file_is_reported(self):
        short = self._EXPECTED - {"fsm_llm/agents/patterns/a.json"}
        assert self._problems(short) == [
            "fsm_llm/agents/patterns/a.json: expected but not shipped"
        ]

    @pytest.mark.parametrize("top", _NEVER_SHIPPED)
    def test_repo_content_is_reported(self, top):
        found = self._problems(self._EXPECTED | {f"{top}/x.py"})
        assert found == [f"{top}/x.py: repo content that must never ship"]

    def test_a_file_outside_the_package_is_reported(self):
        found = self._problems(self._EXPECTED | {"other_pkg/x.py"})
        assert found == ["other_pkg/x.py: outside the top-level fsm_llm/ directory"]

    def test_a_file_of_the_dashboard_in_the_kernel_wheel_is_reported(self):
        found = self._problems(self._EXPECTED | {"fsm_llm_monitor/__init__.py"})
        assert found == [
            "fsm_llm_monitor/__init__.py: outside the top-level fsm_llm/ directory"
        ]

    def test_the_comparison_reads_the_package_it_is_given(self):
        expected = {"fsm_llm_monitor/__init__.py", "fsm_llm_monitor/static/a.js"}
        names = {
            "fsm_llm_monitor/__init__.py",
            "fsm_llm_monitor/zz.py",
            "fsm_llm/__init__.py",
            "llm_fsm_monitor-1.dist-info/METADATA",
        }
        assert _wheel_file_problems(names, expected, "fsm_llm_monitor") == [
            "fsm_llm/__init__.py: outside the top-level fsm_llm_monitor/ directory",
            "fsm_llm_monitor/zz.py: shipped but not expected",
            "fsm_llm_monitor/static/a.js: expected but not shipped",
        ]

    def test_the_paths_of_another_distribution_are_found_in_a_listing(self):
        # a `monitor` subpackage of the kernel, and every package of `packages/`;
        # a kernel module whose name only starts alike is not one
        assert {"fsm_llm_monitor/", "fsm_llm_okf/"} <= set(_NOT_IN_THE_KERNEL_WHEEL)
        names = {
            "fsm_llm/__init__.py",
            "fsm_llm/monitoring.py",
            "fsm_llm/monitor/static/a.js",
            "fsm_llm/monitor/__init__.py",
            "fsm_llm_monitor/server/__init__.py",
            "fsm_llm_okf/models.py",
        }
        assert _application_paths(names) == [
            "fsm_llm/monitor/__init__.py",
            "fsm_llm/monitor/static/a.js",
            "fsm_llm_monitor/server/__init__.py",
            "fsm_llm_okf/models.py",
        ]


def _package_init_imports(tree: ast.AST) -> tuple[list[str], list[str]]:
    """What the import statements of a package `__init__` name: `(inside, outside)`.

    `inside` holds the modules of `fsm_llm` it imports, without the `fsm_llm.` prefix
    (a relative import or an absolute one); `outside` holds every other absolute
    module name, dotted as written.
    """
    inside: list[str] = []
    outside: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 1 and node.module:
                inside.append(node.module)
            elif node.level == 1:
                inside += [a.name for a in node.names]
            elif node.level == 0 and (node.module or "").startswith("fsm_llm."):
                inside.append((node.module or "").removeprefix("fsm_llm."))
            elif node.level == 0 and node.module:
                outside.append(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("fsm_llm."):
                    inside.append(alias.name.removeprefix("fsm_llm."))
                else:
                    outside.append(alias.name)
    return inside, outside


class TestPackageInitImportsNoSubpackage:
    """`import fsm_llm` loads only the core (AGENTS.md): the package `__init__`
    has no import statement that names a subpackage, nor one that names a package of
    a distribution under `packages/`. import-linter cannot say the first (a
    contract's source module includes every descendant), so it is here."""

    def test_the_package_init_has_no_subpackage_import(self):
        root = package_dir(_REPO_ROOT)
        # The extras-backed subpackages only: a layer package ships with the core, so the
        # package `__init__` may import it.
        subpackages = SUBPACKAGES
        assert subpackages >= _EXPECTED_SUBPACKAGES  # non-vacuous
        tree = ast.parse((root / "__init__.py").read_text(encoding="utf-8"))
        inside, outside = _package_init_imports(tree)
        assert inside and outside  # non-vacuous: the file has imports of both kinds
        hits = sorted(n for n in inside if n.split(".")[0] in subpackages)
        assert not hits, f"fsm_llm/__init__.py imports subpackages: {hits}"
        applications = sorted(n for n in outside if n.split(".")[0] in APP_PACKAGE_DIRS)
        assert not applications, (
            f"fsm_llm/__init__.py imports a package of packages/: {applications}"
        )

    def test_the_reader_names_what_an_init_imports(self):
        tree = ast.parse(
            "from .agents import create_agent\n"
            "from . import workflows\n"
            "from fsm_llm.core import definitions\n"
            "import fsm_llm.meta.cli\n"
            "import fsm_llm_monitor\n"
            "from fsm_llm_okf.models import Bundle\n"
            "import os\n"
        )
        assert _package_init_imports(tree) == (
            ["agents", "workflows", "core", "meta.cli"],
            ["fsm_llm_monitor", "fsm_llm_okf.models", "os"],
        )


@pytest.fixture(scope="module")
def built_wheel(tmp_path_factory):
    """`(wheel path, entry names, expected entries)` of one wheel built from the tracked tree."""
    base = tmp_path_factory.mktemp("wheel")
    staged = base / "tree"
    staged.mkdir()
    _stage_tracked_tree(staged)
    expected = _expected_wheel_files(staged)
    wheel = _build_wheel(staged, base / "out")
    with zipfile.ZipFile(wheel) as archive:
        return wheel, set(archive.namelist()), expected


@pytest.fixture(scope="module")
def built_monitor_wheel(tmp_path_factory):
    """`(wheel path, entry names, expected entries)` of the wheel of the web
    dashboard, built from the tracked files of its distribution directory."""
    base = tmp_path_factory.mktemp("monitor_wheel")
    staged = base / "tree"
    staged.mkdir()
    _stage_tracked_distribution(_MONITOR_DISTRIBUTION, staged)
    expected = _expected_package_files(
        staged / "src" / _MONITOR_PACKAGE, _MONITOR_WHEEL_DATA_GLOBS
    )
    wheel = _build_wheel(staged, base / "out")
    with zipfile.ZipFile(wheel) as archive:
        return wheel, set(archive.namelist()), expected


@pytest.mark.slow
class TestWheelContent:
    """A real wheel, built once from the tracked tree (seconds, but a build)."""

    def test_the_wheel_holds_the_package_files_and_nothing_else(self, built_wheel):
        _wheel, names, expected = built_wheel
        # Non-vacuous: modules, the typing marker and nested data files.
        assert "fsm_llm/__init__.py" in expected and "fsm_llm/py.typed" in expected
        assert any(n.startswith("fsm_llm/agents/patterns/") for n in expected)
        assert any(n.startswith("fsm_llm/core/definitions/schemas/") for n in expected)
        assert _wheel_file_problems(names, expected) == []

    def test_the_wheel_holds_no_file_of_another_distribution(self, built_wheel):
        # the web dashboard and the other packages of `packages/` ship on their own
        _wheel, names, expected = built_wheel
        assert _application_paths(names | expected) == []

    def test_the_wheel_metadata_names_the_project_and_its_scripts(self, built_wheel):
        wheel, _names, _expected = built_wheel
        assert _dist_info_problems(wheel) == []

    def test_the_build_warns_of_no_package_missing_from_the_configuration(
        self, built_wheel
    ):
        """setuptools warns "Package '<a data directory>' is absent from the `packages`
        configuration" when `include_package_data` (the default of a pyproject project)
        reads a data directory as an importable package. The data files are listed by
        `[tool.setuptools.package-data]`, so the default is off. A newer setuptools
        may turn that warning into an error and break the release build."""
        wheel, _names, _expected = built_wheel
        log = _WHEEL_BUILD_OUTPUT[wheel]
        assert "is absent from the `packages` configuration" not in log, log[-3000:]

    def test_the_wheel_file_name_is_the_one_of_the_llm_fsm_distribution(
        self, built_wheel
    ):
        wheel, _names, _expected = built_wheel
        version = _pyproject()["project"]["version"]
        assert _pyproject()["project"]["name"] == _DISTRIBUTION
        assert wheel.name == f"llm_fsm-{version}-py3-none-any.whl"

    def test_the_wheel_metadata_requires_the_extras_of_its_own_name(self, built_wheel):
        wheel, _names, _expected = built_wheel
        with zipfile.ZipFile(wheel) as archive:
            (meta,) = [
                n for n in archive.namelist() if n.endswith(".dist-info/METADATA")
            ]
            text = archive.read(meta).decode("utf-8")
        assert "Name: llm-fsm\n" in text
        requires = [
            Requirement(ln[len("Requires-Dist: ") :])
            for ln in text.splitlines()
            if ln.startswith("Requires-Dist: ")
        ]
        selfref = [r for r in requires if _normalized(r.name) == "llm-fsm"]
        assert len(selfref) >= _SELF_REFERENCES_TODAY, selfref
        assert all(r.marker is not None and "all" in str(r.marker) for r in selfref)
        assert [r for r in requires if _normalized(r.name) == "fsm-llm"] == []


@pytest.mark.slow
class TestMonitorWheelContent:
    """The wheel of the web dashboard, built once from its tracked files: it carries
    the frontend (`static/`, `templates/`), which the kernel wheel does not."""

    def test_the_wheel_holds_the_package_files_and_nothing_else(
        self, built_monitor_wheel
    ):
        _wheel, names, expected = built_monitor_wheel
        # Non-vacuous: modules, the typing marker, nested frontend files, the page.
        assert "fsm_llm_monitor/__init__.py" in expected
        assert "fsm_llm_monitor/py.typed" in expected
        assert any(n.startswith("fsm_llm_monitor/static/pages/") for n in expected)
        assert any(n.startswith("fsm_llm_monitor/templates/") for n in expected)
        assert _wheel_file_problems(names, expected, _MONITOR_PACKAGE) == []

    def test_the_wheel_metadata_names_the_distribution_and_its_script(
        self, built_monitor_wheel
    ):
        wheel, _names, _expected = built_monitor_wheel
        project = _distribution_pyproject(_MONITOR_DISTRIBUTION)["project"]
        assert project["scripts"] == {
            "fsm-llm-monitor": "fsm_llm_monitor.__main__:main_cli"
        }
        assert _dist_info_problems(wheel, project) == []
        assert wheel.name == f"llm_fsm_monitor-{project['version']}-py3-none-any.whl"

    def test_the_wheel_requires_the_kernel_and_the_frontend_stack(
        self, built_monitor_wheel
    ):
        wheel, _names, _expected = built_monitor_wheel
        version = _pyproject()["project"]["version"]
        with zipfile.ZipFile(wheel) as archive:
            (meta,) = [
                n for n in archive.namelist() if n.endswith(".dist-info/METADATA")
            ]
            text = archive.read(meta).decode("utf-8")
        requires = [
            Requirement(ln[len("Requires-Dist: ") :])
            for ln in text.splitlines()
            if ln.startswith("Requires-Dist: ")
        ]
        always = {_normalized(r.name): r for r in requires if r.marker is None}
        assert str(always[_DISTRIBUTION].specifier) == f"=={version}"
        assert {"fastapi", "uvicorn", "jinja2"} <= set(always)
        optional = {_normalized(r.name): str(r.marker) for r in requires if r.marker}
        assert set(optional) == {"opentelemetry-api", "opentelemetry-sdk"}
        assert all("otel" in marker for marker in optional.values())

    def test_the_build_warns_of_no_package_missing_from_the_configuration(
        self, built_monitor_wheel
    ):
        # `static/` and `templates/` are data directories, not packages
        wheel, _names, _expected = built_monitor_wheel
        log = _WHEEL_BUILD_OUTPUT[wheel]
        assert "is absent from the `packages` configuration" not in log, log[-3000:]


def _build_sdist(staged: pathlib.Path, outdir: pathlib.Path) -> pathlib.Path:
    """Build an sdist from `staged` with the interpreter's own `build` and setuptools."""
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "build",
            "--sdist",
            "--no-isolation",
            "--outdir",
            str(outdir),
            str(staged),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=600,
        check=False,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    sdists = sorted(outdir.glob("*.tar.gz"))
    assert len(sdists) == 1, sdists
    return sdists[0]


@pytest.fixture(scope="module")
def built_sdist(tmp_path_factory):
    """The sdist built from the staged tracked tree (a second, seconds-long build)."""
    base = tmp_path_factory.mktemp("sdist")
    staged = base / "tree"
    staged.mkdir()
    _stage_tracked_tree(staged)
    return _build_sdist(staged, base / "out")


@pytest.fixture(scope="module")
def built_whole_tree_sdist(tmp_path_factory):
    """`(sdist path, staged tree)`: an sdist built from EVERY tracked file.

    The `release.yml` build job runs on a full checkout. `built_sdist` stages only
    `src/` and the build root files, so it cannot see what setuptools adds to an
    sdist by default from the rest of the tree (`tests/test*.py`) nor what
    `MANIFEST.in` takes from `examples/`.
    """
    base = tmp_path_factory.mktemp("sdist_whole")
    staged = base / "tree"
    staged.mkdir()
    for rel in _tracked("."):
        source = _REPO_ROOT / rel
        if source.is_file():
            target = staged / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    return _build_sdist(staged, base / "out"), staged


@pytest.mark.slow
class TestSdistName:
    def test_the_sdist_file_name_is_the_one_of_the_llm_fsm_distribution(
        self, built_sdist
    ):
        version = _pyproject()["project"]["version"]
        assert built_sdist.name == f"llm_fsm-{version}.tar.gz"


#: Top-level names of an sdist: the files `MANIFEST.in` names (`LICENSE`, `README.md`,
#: `CHANGELOG.md`, `examples/*.json`, `src/**/*.py`), the build files setuptools always
#: adds (`pyproject.toml`, `MANIFEST.in`) and the two it generates (`PKG-INFO`,
#: `setup.cfg`). Written out by hand on purpose, like `_WHEEL_DATA_GLOBS`.
_SDIST_TOP_LEVEL = {
    "CHANGELOG.md",
    "LICENSE",
    "MANIFEST.in",
    "PKG-INFO",
    "README.md",
    "examples",
    "pyproject.toml",
    "setup.cfg",
    "src",
}


def _sdist_files(sdist: pathlib.Path) -> list[str]:
    """Regular files of an sdist, relative to its `<name>-<version>/` root directory."""
    root = sdist.name.removesuffix(".tar.gz") + "/"
    with tarfile.open(sdist) as archive:
        return sorted(
            m.name.removeprefix(root) for m in archive.getmembers() if m.isfile()
        )


@pytest.mark.slow
class TestSdistContent:
    """What an sdist of the full tracked tree holds (step 116 of plan d454fd62)."""

    def test_the_sdist_ships_the_policy_files_and_no_test_file(
        self, built_whole_tree_sdist
    ):
        """setuptools adds `tests/test*.py` to an sdist by default: six root-level test
        files that cannot run outside the repository (they read `tests/` as a package,
        `scripts/`, `docs/` and git). `MANIFEST.in` prunes `tests`."""
        sdist, _staged = built_whole_tree_sdist
        files = _sdist_files(sdist)
        stray = [n for n in files if n.split("/")[0] not in _SDIST_TOP_LEVEL]
        assert stray == [], stray
        assert {n.split("/")[0] for n in files} == _SDIST_TOP_LEVEL

    def test_the_sdist_holds_the_package_files_the_wheel_holds(
        self, built_whole_tree_sdist
    ):
        sdist, staged = built_whole_tree_sdist
        expected = _expected_wheel_files(staged)
        shipped = {
            n.removeprefix("src/")
            for n in _sdist_files(sdist)
            if n.startswith("src/fsm_llm/")
        }
        assert "fsm_llm/__init__.py" in expected  # not vacuous
        assert shipped == expected
        assert _application_paths(shipped) == []

    def test_the_sdist_ships_the_example_json_and_nothing_else_of_examples(
        self, built_whole_tree_sdist
    ):
        sdist, _staged = built_whole_tree_sdist
        tracked = {p for p in _tracked("examples") if p.endswith(".json")}
        shipped = {n for n in _sdist_files(sdist) if n.startswith("examples/")}
        assert len(tracked) >= 10  # not vacuous: today 14 examples keep a JSON file
        assert shipped == tracked


# ══════════════════════════════════════════════════════════════
# Explicit text encodings (D-011, D-018): Windows and the C locale do not
# default to UTF-8, so every text file call names its encoding.
# ══════════════════════════════════════════════════════════════

#: Receivers of an `.open(...)` that is not a file open (os.open takes flags).
_NOT_A_FILE_OPEN_RECEIVERS = {"os", "tarfile", "webbrowser"}
#: Calls whose mode defaults to binary: only an explicit text mode is checked.
_BINARY_DEFAULT_CALLS = {"NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile"}


def _text_mode(call: ast.Call, positional_index: int, default: str) -> bool:
    """True when the call opens in text mode (or the mode is not a literal)."""
    mode_node: ast.expr | None = None
    if len(call.args) > positional_index:
        mode_node = call.args[positional_index]
    for kw in call.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
    if mode_node is None:
        return "b" not in default
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return "b" not in mode_node.value
    return True  # a computed mode cannot be proved binary


def _unencoded_text_calls(tree: ast.AST) -> list[int]:
    """Line numbers of text-mode file calls with no `encoding` argument."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = (
            func.attr
            if isinstance(func, ast.Attribute)
            else func.id
            if isinstance(func, ast.Name)
            else ""
        )
        has_encoding = any(kw.arg in ("encoding", None) for kw in node.keywords)
        if name in ("read_text", "write_text"):
            positional_encoding = 1 if name == "read_text" else 2
            if not has_encoding and len(node.args) < positional_encoding:
                lines.append(node.lineno)
        elif name == "open" and isinstance(func, ast.Name):
            if _text_mode(node, 1, "r") and not has_encoding:
                lines.append(node.lineno)
        elif name == "open" and isinstance(func, ast.Attribute):
            receiver = func.value
            if isinstance(receiver, ast.Name) and (
                receiver.id in _NOT_A_FILE_OPEN_RECEIVERS
            ):
                continue
            if _text_mode(node, 0, "r") and not has_encoding:
                lines.append(node.lineno)
        elif name == "fdopen":
            if _text_mode(node, 1, "r") and not has_encoding:
                lines.append(node.lineno)
        elif name in _BINARY_DEFAULT_CALLS:
            if _text_mode(node, 0, "w+b") and not has_encoding:
                lines.append(node.lineno)
    return sorted(lines)


class TestExplicitEncodings:
    """No text-mode file call in `src/`, `packages/`, `scripts/` or `tests/` relies on
    the locale."""

    def test_no_text_file_call_without_an_encoding(self):
        offenders: list[str] = []
        roots = [_REPO_ROOT / name for name in ("src", "packages", "scripts", "tests")]
        # every source tree is read: the kernel and each package of `packages/`
        for directory in (PACKAGE_DIRS | APP_PACKAGE_DIRS).values():
            assert any(root in directory.parents for root in roots), directory
        for root in roots:
            for path in sorted(root.rglob("*.py")):
                rel = path.relative_to(_REPO_ROOT)
                tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))
                offenders += [f"{rel}:{n}" for n in _unencoded_text_calls(tree)]
        assert not offenders, "text file call without encoding=: " + ", ".join(
            offenders
        )

    def test_the_scanner_flags_and_accepts_the_known_shapes(self):
        bad = ast.parse(
            "p.read_text()\n"
            "p.write_text(s)\n"
            "open(p)\n"
            "open(p, 'w')\n"
            "p.open()\n"
            "os.fdopen(fd, 'w')\n"
            "tempfile.NamedTemporaryFile(mode='w')\n"
            "open(p, mode)\n"
        )
        assert _unencoded_text_calls(bad) == [1, 2, 3, 4, 5, 6, 7, 8]
        good = ast.parse(
            "p.read_text(encoding='utf-8')\n"
            "p.write_text(s, encoding='utf-8')\n"
            "p.read_text('utf-8')\n"
            "open(p, 'rb')\n"
            "p.open('wb')\n"
            "os.fdopen(fd, 'wb')\n"
            "os.open(p, flags)\n"
            "webbrowser.open(url)\n"
            "tarfile.open(path)\n"
            "tempfile.NamedTemporaryFile()\n"
            "open(p, 'w', encoding='utf-8')\n"
        )
        assert _unencoded_text_calls(good) == []

    def test_a_utf8_session_file_loads_under_the_c_locale(self, tmp_path):
        """src/fsm_llm/engine/session.py `load` read the file with the locale encoding."""
        session = {
            "conversation_id": "c1",
            "fsm_id": "f1",
            "current_state": "start",
            "context_data": {"city": "Zürich", "note": "日本"},
        }
        (tmp_path / "s1.json").write_bytes(
            json.dumps(session, ensure_ascii=False).encode("utf-8")
        )
        script = (
            "import locale, sys\n"
            "from fsm_llm.engine.session import FileSessionStore\n"
            "assert sys.flags.utf8_mode == 0, 'UTF-8 mode is on'\n"
            "print(locale.getpreferredencoding(False))\n"
            "state = FileSessionStore(sys.argv[1]).load('s1')\n"
            "print(ascii(None if state is None else state.context_data))\n"
        )
        env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PYTHONUTF8", "PYTHONIOENCODING", "LANG", "LC_CTYPE")
        }
        env.update(LC_ALL="C", PYTHONCOERCECLOCALE="0")
        proc = subprocess.run(
            [sys.executable, "-X", "utf8=0", "-c", script, str(tmp_path)],
            capture_output=True,
            text=True,
            encoding="ascii",
            env=env,
            cwd=tmp_path,
            timeout=120,
        )
        assert proc.returncode == 0, proc.stderr
        encoding, loaded = proc.stdout.splitlines()
        if sys.platform == "win32":
            # Windows has no C locale: the preferred encoding is the ANSI code page
            # (cp1252), never UTF-8, which is the property the load must survive.
            assert re.fullmatch(r"cp\d+", encoding.lower()), encoding
            assert encoding.lower() != "cp65001", encoding
        else:
            assert encoding.lower() in ("ansi_x3.4-1968", "ascii", "us-ascii"), encoding
        assert loaded == ascii(session["context_data"])


# ══════════════════════════════════════════════════════════════
# Portability: no import-time POSIX call, reasoned POSIX-only marks, LF checkout
# ══════════════════════════════════════════════════════════════

#: Calls that do not exist on Windows (or fork the interpreter): never at import
#: or decorator time, because that breaks collection of the whole module there.
_POSIX_CALLS = frozenset({"geteuid", "getuid", "getgid", "fork", "forkpty"})


def _call_name(call: ast.Call) -> str:
    func = call.func
    return func.id if isinstance(func, ast.Name) else getattr(func, "attr", "")


def _import_time_calls(tree: ast.AST, names: frozenset[str]) -> list[tuple[int, str]]:
    """``(line, name)`` of every call of ``names`` that runs at import time.

    Module level, class bodies, decorators and default values run at import; a
    function or lambda BODY does not.
    """
    found: list[tuple[int, str]] = []

    class _Visitor(ast.NodeVisitor):
        def visit_Call(self, node: ast.Call) -> None:
            if _call_name(node) in names:
                found.append((node.lineno, _call_name(node)))
            self.generic_visit(node)

        def _function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
            for expr in node.decorator_list:
                self.visit(expr)
            self.visit(node.args)
            if node.returns is not None:
                self.visit(node.returns)  # the body is skipped on purpose

        visit_FunctionDef = visit_AsyncFunctionDef = _function

        def visit_Lambda(self, node: ast.Lambda) -> None:
            self.visit(node.args)  # a lambda body runs later

    _Visitor().visit(tree)
    return found


def _posix_only_without_reason(tree: ast.AST) -> list[int]:
    """Lines of ``posix_only(...)`` calls with no non-blank string-literal reason."""
    bad: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_name(node) == "posix_only":
            first = node.args[0] if node.args else None
            if not (
                isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value.strip()
            ):
                bad.append(node.lineno)
    return bad


def _bare_symlink_calls(tree: ast.AST) -> list[int]:
    """Lines of ``x.symlink_to(...)`` and ``os.symlink(...)`` calls."""
    return [
        n.lineno
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and _call_name(n) in {"symlink_to", "symlink"}
    ]


_SUBPROCESS_CALLS = {
    "subprocess": frozenset({"run", "Popen", "check_output", "check_call", "call"}),
    "asyncio": frozenset({"create_subprocess_exec", "create_subprocess_shell"}),
}


def _child_process_names(tree: ast.AST) -> set[str]:
    """Bare names that start a child process in *tree*: ``from subprocess import run``
    and ``from asyncio import create_subprocess_exec`` (an ``as`` alias counts)."""
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module in _SUBPROCESS_CALLS
        for alias in node.names
        if alias.name in _SUBPROCESS_CALLS[node.module or ""]
    }


def _starts_a_child(node: ast.Call, bare: set[str]) -> bool:
    if isinstance(node.func, ast.Name):
        return node.func.id in bare
    return (
        isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.attr in _SUBPROCESS_CALLS.get(node.func.value.id, ())
    )


def _scrubbed_env_without_systemroot(tree: ast.AST) -> list[int]:
    """Lines of a subprocess call whose ``env=`` dict literal names ``PATH`` and
    does not keep ``SYSTEMROOT`` (a ``**passthrough_env()`` splat, a ``SYSTEMROOT``
    key, or a splatted expression that names it).

    A hand-built child environment that keeps ``PATH`` and drops ``SYSTEMROOT``
    cannot ``import asyncio`` on Windows (``WinError 10106``). The dict is read
    when it is written in the call or assigned to the name in the same scope;
    an environment copied from ``os.environ`` or built by a helper is not read.

    The calls read are ``subprocess.run/Popen/check_output/check_call/call``,
    ``asyncio.create_subprocess_exec/shell`` and the same names imported bare
    (``from subprocess import run``, aliases included); the env is a dict literal
    or ``dict(PATH=...)``. Limits, on purpose: a call through another module
    alias (``import subprocess as sp``), an environment built by mutation
    (``env["PATH"] = ...``) or returned by a helper, and a function imported from a
    project module that wraps ``subprocess`` are not seen.
    """
    bare = _child_process_names(tree)

    def _literal_bad(node: ast.AST) -> bool:
        if isinstance(node, ast.Dict):
            keys = [
                k.value for k in node.keys if isinstance(k, ast.Constant)
            ]  # a splat has the key None
            splats = [
                v for k, v in zip(node.keys, node.values, strict=True) if k is None
            ]
        elif isinstance(node, ast.Call) and _call_name(node) == "dict":
            keys = [kw.arg for kw in node.keywords if kw.arg]
            splats = [kw.value for kw in node.keywords if kw.arg is None]
        else:
            return False
        keeps = "SYSTEMROOT" in keys or any(
            (isinstance(v, ast.Call) and _call_name(v) == "passthrough_env")
            or "SYSTEMROOT" in ast.unparse(v)
            for v in splats
        )
        return "PATH" in keys and not keeps

    bad: list[int] = []
    for scope in [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef))
    ]:
        assigned: dict[str, list[ast.AST]] = {}
        for node in ast.walk(scope):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        assigned.setdefault(target.id, []).append(node.value)
        for node in ast.walk(scope):
            if not (isinstance(node, ast.Call) and _starts_a_child(node, bare)):
                continue
            for kw in node.keywords:
                if kw.arg != "env":
                    continue
                values = (
                    assigned.get(kw.value.id, [])
                    if isinstance(kw.value, ast.Name)
                    else [kw.value]
                )
                if any(_literal_bad(v) for v in values):
                    bad.append(node.lineno)
    return sorted(set(bad))


def _test_trees() -> list[tuple[pathlib.Path, ast.AST]]:
    out = []
    for path in sorted((_REPO_ROOT / "tests").rglob("*.py")):
        rel = path.relative_to(_REPO_ROOT)
        out.append(
            (rel, ast.parse(path.read_text(encoding="utf-8"), filename=str(rel)))
        )
    return out


class TestPortabilityRules:
    """The Windows legs: the test tree never trips on a POSIX-only call."""

    def test_no_test_calls_a_posix_only_function_at_import_time(self):
        offenders = [
            f"{rel}:{line} {name}()"
            for rel, tree in _test_trees()
            for line, name in _import_time_calls(tree, _POSIX_CALLS)
        ]
        assert not offenders, (
            "POSIX-only call at import or decorator time (move it into the test "
            "body, `tests.conftest.skip_if_root` does the root check): "
            + ", ".join(offenders)
        )

    def test_every_posix_only_mark_carries_a_reason(self):
        offenders = [
            f"{rel}:{line}"
            for rel, tree in _test_trees()
            for line in _posix_only_without_reason(tree)
        ]
        assert not offenders, "posix_only() without a reason: " + ", ".join(offenders)

    def test_symlinks_go_through_the_shared_helper(self):
        offenders = [
            f"{rel}:{line}"
            for rel, tree in _test_trees()
            if rel.as_posix() != "tests/conftest.py"
            for line in _bare_symlink_calls(tree)
        ]
        assert not offenders, (
            "bare symlink_to or os.symlink (use tests.conftest.symlink_or_skip, "
            "which skips where symlinks are refused): " + ", ".join(offenders)
        )

    def test_the_scanners_flag_and_accept_the_known_shapes(self):
        bad = ast.parse(
            "import os, pytest\n"
            "X = os.geteuid()\n"
            "@pytest.mark.skipif(os.getuid() == 0, reason='r')\n"
            "def f(a=os.fork()):\n"
            "    os.geteuid()\n"
            "class C:\n"
            "    y = os.getgid()\n"
        )
        hits = _import_time_calls(bad, _POSIX_CALLS)
        assert [name for _, name in hits] == ["geteuid", "getuid", "fork", "getgid"]
        ok = ast.parse(
            "def f():\n"
            "    os.geteuid()\n"
            "    return lambda: os.fork()\n"
            "g = lambda: os.getuid()\n"
        )
        assert _import_time_calls(ok, _POSIX_CALLS) == []
        assert _posix_only_without_reason(
            ast.parse("posix_only()\nposix_only('')\nposix_only(r)\nposix_only('why')")
        ) == [1, 2, 3]
        assert _bare_symlink_calls(
            ast.parse("a.symlink_to(b)\nos.symlink(a, b)\nsymlink_or_skip(a, b)")
        ) == [1, 2]

    def test_a_scrubbed_child_environment_keeps_systemroot(self):
        """Windows: a child with ``PATH`` and no ``SYSTEMROOT`` dies in ``import asyncio``
        (`WinError 10106`, the loopback socketpair of the event loop), which
        ``import fsm_llm`` needs through loguru. Every hand-built env dict of a
        subprocess call splats ``passthrough_env()``."""
        offenders = [
            f"{rel}:{line}"
            for rel, tree in _test_trees()
            for line in _scrubbed_env_without_systemroot(tree)
        ]
        assert not offenders, (
            "subprocess env= dict with PATH and no **passthrough_env() "
            "(tests/test_fsm_llm_regression/workflow_support.py): "
            + ", ".join(offenders)
        )

    def test_the_environment_scanner_flags_and_accepts_the_known_shapes(self):
        flagged = ast.parse(
            "import subprocess\n"
            "subprocess.run(['x'], env={'PATH': 'p'})\n"
            "def f():\n"
            "    env = {'PATH': 'p', 'A': 'b'}\n"
            "    subprocess.Popen(['x'], env=env)\n"
            "def g():\n"
            "    subprocess.run(['x'], env={'PATH': '', **other()})\n"
            "from subprocess import run, Popen as P\n"
            "run(['x'], env={'PATH': 'p'})\n"
            "P(['x'], env={'PATH': 'p'})\n"
            "import asyncio\n"
            "asyncio.create_subprocess_exec('x', env={'PATH': 'p'})\n"
            "from asyncio import create_subprocess_shell\n"
            "create_subprocess_shell('x', env={'PATH': 'p'})\n"
            "subprocess.run(['x'], env=dict(PATH='p'))\n"
        )
        assert _scrubbed_env_without_systemroot(flagged) == [2, 5, 7, 9, 10, 12, 14, 15]
        accepted = ast.parse(
            "import subprocess\n"
            "subprocess.run(['x'], env={'PATH': 'p', **passthrough_env()})\n"
            "def f():\n"
            "    env = {'PATH': 'p', **passthrough_env()}\n"
            "    subprocess.run(['x'], env=env)\n"
            "subprocess.run(['x'], env={'PATH': 'p', 'SYSTEMROOT': 'c'})\n"
            "subprocess.run(['x'], env={'PATH': 'p', **({'SYSTEMROOT': s} if s else {})})\n"
            "subprocess.run(['x'], env={'A': 'b'})\n"
            "subprocess.run(['x'], env=dict(os.environ))\n"
            "subprocess.run(['x'])\n"
            "other.run(['x'], env={'PATH': 'p'})\n"
            "subprocess.run(['x'], env=dict(PATH='p', **passthrough_env()))\n"
            "def run(): pass\n"
            "run(env={'PATH': 'p'})\n"
            "asyncio.create_subprocess_exec('x', env={'PATH': 'p', **passthrough_env()})\n"
        )
        assert _scrubbed_env_without_systemroot(accepted) == []

    def test_the_posix_only_mark_skips_on_windows_only(self, monkeypatch):
        from tests.conftest import posix_only

        mark = posix_only("needs a mode bit").mark
        assert mark.name == "skipif"
        assert mark.kwargs["reason"] == "needs a mode bit"
        assert mark.args == (sys.platform == "win32",)

    def test_a_dangling_link_is_skipped_not_failed_when_links_are_refused(
        self, tmp_path, monkeypatch
    ):
        from tests.conftest import symlink_or_skip

        def refuse(self, target, target_is_directory=False):
            raise OSError("no privilege")

        monkeypatch.setattr(pathlib.Path, "symlink_to", refuse)
        with pytest.raises(pytest.skip.Exception):
            symlink_or_skip(tmp_path / "l", tmp_path / "t")


# ══════════════════════════════════════════════════════════════
# scripts/audit_pth.py has no allowlist for the editable install (a plain path)
# ══════════════════════════════════════════════════════════════


class TestAuditPthNeedsNoAllowlist:
    """`pip install -e .` of the src layout writes a `.pth` with one directory
    path, which the audit passes on its own merits; the code-bearing finder hook
    of the old flat layout is code like any other and is flagged."""

    _FINDER_HOOK = (
        "import __editable___fsm_llm_0_12_0_finder; "
        "__editable___fsm_llm_0_12_0_finder.install()\n"
    )

    def _audit(self, tmp_path, monkeypatch, name: str, text: str) -> int:
        (tmp_path / name).write_text(text, encoding="utf-8")
        monkeypatch.setattr(audit_pth.site, "getsitepackages", lambda: [str(tmp_path)])
        return audit_pth.audit()

    @staticmethod
    def _pth_name() -> str:
        """The `.pth` file an editable install of this project writes (`pip install -e .`).

        Derived from `[project]`, never from the installed metadata, so the test holds
        on a machine that still has the old `fsm_llm-<version>` editable install and on one
        that has the renamed `llm_fsm-<version>` one.
        """
        version = _pyproject()["project"]["version"]
        return f"__editable__.{_dist_stem()}-{version}.pth"

    def test_the_pth_name_is_the_one_of_the_renamed_distribution(self):
        assert self._pth_name() == (
            f"__editable__.llm_fsm-{_pyproject()['project']['version']}.pth"
        )

    def test_the_audit_carries_no_editable_finder_allowlist(self):
        assert not hasattr(audit_pth, "EDITABLE_FINDER")
        assert not hasattr(audit_pth, "is_editable_finder")

    def test_the_plain_path_pth_of_an_editable_install_passes(
        self, tmp_path, monkeypatch
    ):
        text = str(_REPO_ROOT / "src") + "\n"
        assert self._audit(tmp_path, monkeypatch, self._pth_name(), text) == 0

    def test_the_old_finder_hook_is_flagged(self, tmp_path, monkeypatch, capsys):
        name = self._pth_name()
        assert self._audit(tmp_path, monkeypatch, name, self._FINDER_HOOK) == 1
        assert name in capsys.readouterr().err


class TestAuditPthAcceptsPywin32ByContent:
    """`pywin32.pth` (pywin32 is pulled in by `mcp` on win32 only) holds the code
    line `import pywin32_bootstrap`. The audit accepts that file by CONTENT, never
    by name alone: the file name must be in `VETTED_CODE_LINES` and every line must
    be blank, a comment, a path line or exactly the vetted line."""

    _VETTED = "import pywin32_bootstrap"
    # The shape of the file in the pywin32 wheels: CRLF, a comment header, three
    # path lines, a comment, then the vetted line.
    _REAL = (
        "# .pth file for the PyWin32 extensions\r\n"
        "win32\r\n"
        "win32\\lib\r\n"
        "Pythonwin\r\n"
        "# And some hackery to deal with environments where the post_install script\r\n"
        "# isn't run.\r\n"
        "import pywin32_bootstrap\r\n"
    )

    def _audit(self, tmp_path, monkeypatch, files: dict[str, bytes]) -> int:
        for name, data in files.items():
            (tmp_path / name).write_bytes(data)
        monkeypatch.setattr(audit_pth.site, "getsitepackages", lambda: [str(tmp_path)])
        return audit_pth.audit()

    def test_the_vetted_table_is_exactly_the_one_file_and_line(self):
        assert audit_pth.VETTED_CODE_LINES == {"pywin32.pth": {self._VETTED}}

    def test_the_real_pywin32_shape_passes(self, tmp_path, monkeypatch):
        files = {"pywin32.pth": self._REAL.encode("utf-8")}
        assert self._audit(tmp_path, monkeypatch, files) == 0

    def test_the_real_shape_with_lf_endings_and_a_bom_passes(
        self, tmp_path, monkeypatch
    ):
        data = b"\xef\xbb\xbf" + self._REAL.replace("\r\n", "\n").encode("utf-8")
        assert self._audit(tmp_path, monkeypatch, {"pywin32.pth": data}) == 0

    @pytest.mark.parametrize(
        "extra",
        [
            "import os; os.system('echo owned')\r\n",
            "import subprocess\r\n",
            "exec('1')\r\n",
            "  import os\r\n",
            "import pywin32_bootstrap2\r\n",
        ],
    )
    def test_the_real_file_plus_another_code_line_is_flagged(
        self, tmp_path, monkeypatch, capsys, extra
    ):
        data = (self._REAL + extra).encode("utf-8")
        assert self._audit(tmp_path, monkeypatch, {"pywin32.pth": data}) == 1
        assert "pywin32.pth" in capsys.readouterr().err

    @pytest.mark.parametrize(
        "line",
        [
            "import pywin32_bootstrap; import os",
            "import pywin32_bootstrap;import os",
            "import pywin32_bootstrap, os",
            "import pywin32_bootstrap # x",
            "import pywin32_bootstrap\x0c; import os; os.system('x')",
            "import  pywin32_bootstrap",
        ],
    )
    def test_the_vetted_line_with_a_suffix_is_flagged(
        self, tmp_path, monkeypatch, capsys, line
    ):
        data = f"win32\n{line}\n".encode()
        assert self._audit(tmp_path, monkeypatch, {"pywin32.pth": data}) == 1
        assert "pywin32.pth" in capsys.readouterr().err

    def test_a_bom_plus_extra_code_is_flagged(self, tmp_path, monkeypatch, capsys):
        data = b"\xef\xbb\xbf" + (self._REAL + "import os\r\n").encode("utf-8")
        assert self._audit(tmp_path, monkeypatch, {"pywin32.pth": data}) == 1
        assert "pywin32.pth" in capsys.readouterr().err

    def test_a_bom_hiding_code_on_the_first_line_is_flagged(
        self, tmp_path, monkeypatch
    ):
        data = b"\xef\xbb\xbfimport os; os.system('x')\n" + self._REAL.encode()
        assert self._audit(tmp_path, monkeypatch, {"pywin32.pth": data}) == 1

    def test_the_vetted_line_in_another_file_name_is_flagged(
        self, tmp_path, monkeypatch, capsys
    ):
        data = self._REAL.encode("utf-8")
        for name in ("evil.pth", "PYWIN32.pth", "pywin32-x.pth", "xpywin32.pth"):
            assert self._audit(tmp_path, monkeypatch, {name: data}) == 1, name
            assert name in capsys.readouterr().err
            (tmp_path / name).unlink()

    def test_a_path_line_that_looks_like_code_in_pywin32_is_flagged(
        self, tmp_path, monkeypatch
    ):
        # `os.` and `subprocess` at the start of a line are what the pattern
        # flags in any other file; the vetted file gets no exemption for them.
        for line in ("os.system('x')", "subprocess.call(['x'])", "http://x"):
            data = (self._REAL + line + "\n").encode("utf-8")
            assert self._audit(tmp_path, monkeypatch, {"pywin32.pth": data}) == 1, line

    def test_a_windows_layout_site_packages_passes(self, tmp_path, monkeypatch):
        files = {
            "pywin32.pth": self._REAL.encode("utf-8"),
            "distutils-precedence.pth": (
                b"import os; var = 'SETUPTOOLS_USE_DISTUTILS'; "
                b"enabled = os.environ.get(var, 'local') == 'local'; "
                b"enabled and __import__('_distutils_hack').add_shim(); \r\n"
            ),
            f"__editable__.llm_fsm-{_pyproject()['project']['version']}.pth": (
                b"C:\\Users\\runner\\work\\fsm_llm\\fsm_llm\\src\r\n"
            ),
        }
        assert self._audit(tmp_path, monkeypatch, files) == 0

    def test_a_clean_file_next_to_a_flagged_pywin32_is_still_reported(
        self, tmp_path, monkeypatch, capsys
    ):
        files = {
            "pywin32.pth": (self._REAL + "import os\r\n").encode("utf-8"),
            "paths.pth": b"C:\\one\r\n",
        }
        assert self._audit(tmp_path, monkeypatch, files) == 1
        err = capsys.readouterr().err
        assert "pywin32.pth" in err and "paths.pth" not in err

    def test_only_vetted_code_is_false_for_a_name_outside_the_table(self):
        assert audit_pth.only_vetted_code("pywin32.pth", self._REAL) is True
        assert audit_pth.only_vetted_code("other.pth", self._REAL) is False
        assert audit_pth.only_vetted_code("pywin32.pth", "import os\n") is False


class TestAuditPthReadsWhatSiteReads:
    """A `.pth` is decoded by `site` (UTF-8 with an optional BOM, then the
    locale encoding on 3.13+), and Windows tools write both a BOM and ANSI
    bytes. The audit must neither crash on a file it cannot decode nor be
    blinded by a BOM in front of an `import` line."""

    _CODE = b"import os; os.system('echo owned')\n"

    def _audit(self, tmp_path, monkeypatch, name: str, data: bytes):
        (tmp_path / name).write_bytes(data)
        monkeypatch.setattr(audit_pth.site, "getsitepackages", lambda: [str(tmp_path)])
        return audit_pth.audit()

    def test_a_pth_that_is_not_utf8_does_not_crash_the_audit(
        self, tmp_path, monkeypatch
    ):
        path_only = "C:\\Users\\J\u00fcrgen\\src\n".encode("cp1252")
        assert self._audit(tmp_path, monkeypatch, "legacy.pth", path_only) == 0

    def test_code_in_a_pth_that_is_not_utf8_is_still_flagged(
        self, tmp_path, monkeypatch, capsys
    ):
        data = b"# J\xfcrgen\n" + self._CODE
        assert self._audit(tmp_path, monkeypatch, "evil.pth", data) == 1
        assert "evil.pth" in capsys.readouterr().err

    def test_a_bom_does_not_hide_code_from_the_audit(
        self, tmp_path, monkeypatch, capsys
    ):
        data = b"\xef\xbb\xbf" + self._CODE
        assert self._audit(tmp_path, monkeypatch, "bom.pth", data) == 1
        assert "bom.pth" in capsys.readouterr().err


# `site` reads a `.pth` with `str.splitlines()` on 3.12.15 and later (a form feed, \x0b,
# \x1c to \x1e, \x85, \u2028 and \u2029 end a line there) and with line iteration of a
# text file on 3.11 (only a newline does). The audit must judge the lines of BOTH.
_LINE_BREAKS = {
    "ff": "\x0c",
    "vt": "\x0b",
    "fs": "\x1c",
    "gs": "\x1d",
    "rs": "\x1e",
    "nel": "\x85",
    "u2028": "\u2028",
    "u2029": "\u2029",
}
_EVIL = "import evilmark"  # `evilmark.py` writes a marker file when it is imported
_HEADER = TestAuditPthAcceptsPywin32ByContent._REAL.rsplit(
    "import pywin32_bootstrap", 1
)[0]
_VETTED_LINE = "import pywin32_bootstrap"


def _pth_shapes() -> dict[str, tuple[str, bool]]:
    """The shapes of one review: name -> (`pywin32.pth` text, whether the audit flags it).

    Every shape is a real `pywin32.pth` (header, path lines, the vetted line) with one
    change. Three are accepted: the real file, a trailing blank after the vetted line (a
    line `site` strips) and a NUL in a path line (`site` runs nothing for it).
    """
    real, v, h = TestAuditPthAcceptsPywin32ByContent._REAL, _VETTED_LINE, _HEADER
    shapes: dict[str, tuple[str, bool]] = {
        "real": (real, False),
        "lf-evil-line": (h + v + "\n" + _EVIL + "\n", True),
        "cr-alone": (h + v + "\r" + _EVIL + "\n", True),
        "ff-after-vetted": (h + v + "\x0c" + _EVIL + "\n", True),
        "vt-after-vetted": (h + v + "\x0b" + _EVIL + "\n", True),
        "comment-ff-import": (h + v + "\n# c\x0c" + _EVIL + "\n", True),
        "comment-u2028-import": (h + v + "\n# c\u2028" + _EVIL + "\n", True),
        "vetted-semicolon": (h + v + "; " + _EVIL + "\n", True),
        "vetted-ff-semicolon": (h + v + "\x0c; import evilmark\n", True),
        "leading-space-import": (h + v + "\n  " + _EVIL + "\n", True),
        "import-tab": (h + "import\tpywin32_bootstrap, evilmark\n", True),
        "trailing-ws-vetted": (h + v + " \t\n", False),
        "nul-in-path": (h + v + "\nwin32\x00" + _EVIL + "\n", False),
        "plain-evil-file-u2028": ("win32\u2028" + _EVIL + "\n", True),
    }
    for key, char in _LINE_BREAKS.items():
        shapes[f"path-{key}-import"] = (h + v + f"\nwin32{char}{_EVIL}\n", True)
    return shapes


_PTH_SHAPES = _pth_shapes()


class TestAuditPthJudgesEveryLineSiteMaySee:
    """The audit splits the content as `site` does on EVERY supported interpreter: the
    newline split of 3.11 and `str.splitlines()` of 3.12.15 and later. Code that hides
    behind a line break only one of them honours must be flagged (plan d7719b03 step 9.1;
    the review ran 22 shapes through `site.addsitedir` on 3.11, 3.12, 3.14 and 3.15)."""

    def _audit(self, tmp_path, monkeypatch, files: dict[str, bytes]) -> int:
        for name, data in files.items():
            (tmp_path / name).write_bytes(data)
        monkeypatch.setattr(audit_pth.site, "getsitepackages", lambda: [str(tmp_path)])
        return audit_pth.audit()

    @staticmethod
    def _encode(text: str, bom: bool = False) -> bytes:
        return (b"\xef\xbb\xbf" if bom else b"") + text.encode("utf-8")

    def test_the_review_probed_22_shapes(self):
        assert len(_PTH_SHAPES) == 22

    @pytest.mark.parametrize("shape", sorted(_PTH_SHAPES))
    def test_the_audit_flags_each_shape_that_carries_code(
        self, tmp_path, monkeypatch, shape
    ):
        text, flagged = _PTH_SHAPES[shape]
        data = self._encode(text, bom=shape == "real")
        got = self._audit(tmp_path, monkeypatch, {"pywin32.pth": data})
        assert got == (1 if flagged else 0), shape

    @pytest.mark.parametrize("shape", sorted(_PTH_SHAPES))
    def test_a_shape_the_audit_passes_runs_no_code_under_the_real_site(
        self, tmp_path, monkeypatch, shape
    ):
        """What `site.addsitedir` of THIS interpreter executes, against the audit."""
        text, _ = _PTH_SHAPES[shape]
        data = self._encode(text, bom=shape == "real")
        marker = tmp_path / "MARK"
        (tmp_path / "pywin32_bootstrap.py").write_text("", encoding="utf-8")
        (tmp_path / "evilmark.py").write_text(
            f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8"
        )
        verdict = self._audit(tmp_path, monkeypatch, {"pywin32.pth": data})
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                f"import site; site.addsitedir({str(tmp_path)!r})",
            ],
            capture_output=True,
            timeout=60,
            check=False,
        )

        assert verdict == 1 or not marker.exists(), (
            f"{shape}: the audit passed a file that site executed"
        )

    @pytest.mark.parametrize("name", ["pywin32.pth", "evil.pth"])
    @pytest.mark.parametrize("where", ["after a path", "after a comment"])
    @pytest.mark.parametrize("key", sorted(_LINE_BREAKS))
    def test_code_behind_a_splitlines_only_break_is_flagged_in_any_file_name(
        self, tmp_path, monkeypatch, name, where, key
    ):
        head = "win32" if where == "after a path" else "# a comment"
        text = f"{head}{_LINE_BREAKS[key]}{_EVIL}\n"
        if name == "pywin32.pth":
            text = TestAuditPthAcceptsPywin32ByContent._REAL + text
        got = self._audit(tmp_path, monkeypatch, {name: self._encode(text)})
        assert got == 1

    def test_the_vetted_line_with_a_trailing_form_feed_alone_still_passes(
        self, tmp_path, monkeypatch
    ):
        # `site` strips the form feed on every build, so nothing hides behind it.
        text = TestAuditPthAcceptsPywin32ByContent._REAL.rstrip("\r\n") + "\x0c\r\n"
        got = self._audit(tmp_path, monkeypatch, {"pywin32.pth": self._encode(text)})
        assert got == 0

    def test_the_vetted_check_judges_both_splits_directly(self):
        real = TestAuditPthAcceptsPywin32ByContent._REAL
        assert audit_pth.only_vetted_code("pywin32.pth", real) is True
        for char in _LINE_BREAKS.values():
            hidden = real + f"win32{char}{_EVIL}\n"
            assert audit_pth.only_vetted_code("pywin32.pth", hidden) is False, repr(
                char
            )
            assert audit_pth.has_code(f"win32{char}{_EVIL}\n") is True, repr(char)
        assert audit_pth.has_code("win32\nC:\\path\n") is False

    def test_a_non_utf8_pth_is_read_in_the_locale_encoding_as_site_reads_it(
        self, tmp_path, monkeypatch
    ):
        # Invalid UTF-8: `site` falls back to the locale encoding. In Latin-1 the byte
        # 0x85 is NEL, a line break of `str.splitlines()`, so code follows a path.
        data = b"win32\x85" + _EVIL.encode() + b"\n"
        monkeypatch.setattr(audit_pth.locale, "getencoding", lambda: "latin-1")
        assert self._audit(tmp_path, monkeypatch, {"evil.pth": data}) == 1

    def test_the_same_bytes_in_a_locale_without_that_break_are_a_path(
        self, tmp_path, monkeypatch
    ):
        # cp1252 maps 0x85 to an ellipsis: one path line, no code, as `site` sees it.
        data = b"win32\x85" + _EVIL.encode() + b"\n"
        monkeypatch.setattr(audit_pth.locale, "getencoding", lambda: "cp1252")
        assert self._audit(tmp_path, monkeypatch, {"evil.pth": data}) == 0

    def test_bytes_no_locale_can_decode_do_not_crash_the_audit(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(audit_pth.locale, "getencoding", lambda: "ascii")
        assert self._audit(tmp_path, monkeypatch, {"p.pth": b"C:\\J\xfcrgen\n"}) == 0


class TestAuditPthScansStartFiles:
    """Python 3.15 runs the entry points of `<name>.start` files (PEP 829) at startup:
    `pkg.mod:callable` per line. No `.start` file is vetted, so any entry point is code;
    a comment, a blank line and an empty file are not."""

    _ENTRY = "evilmark:run"

    def _audit(self, tmp_path, monkeypatch, files: dict[str, bytes]) -> int:
        for name, data in files.items():
            (tmp_path / name).write_bytes(data)
        monkeypatch.setattr(audit_pth.site, "getsitepackages", lambda: [str(tmp_path)])
        return audit_pth.audit()

    @pytest.mark.parametrize(
        "text",
        [
            _ENTRY + "\n",
            "# a comment\n" + _ENTRY + "\r\n",
            "\n\n  " + _ENTRY + "  \n",
            "# a comment\x0c" + _ENTRY + "\n",  # splitlines splits after the comment
            "# a comment\u2028" + _ENTRY + "\n",
            "pkg.mod:callable\n",
        ],
    )
    def test_an_entry_point_is_flagged(self, tmp_path, monkeypatch, capsys, text):
        files = {"evil.start": text.encode("utf-8")}
        assert self._audit(tmp_path, monkeypatch, files) == 1
        assert "evil.start" in capsys.readouterr().err

    def test_a_bom_does_not_hide_an_entry_point(self, tmp_path, monkeypatch):
        data = b"\xef\xbb\xbf" + self._ENTRY.encode() + b"\n"
        assert self._audit(tmp_path, monkeypatch, {"evil.start": data}) == 1

    @pytest.mark.parametrize("text", ["", "\n", "# nothing to run\n\n", "  \r\n"])
    def test_a_start_file_without_an_entry_point_passes(
        self, tmp_path, monkeypatch, text
    ):
        assert self._audit(tmp_path, monkeypatch, {"x.start": text.encode()}) == 0

    def test_a_start_file_next_to_clean_pth_files_is_reported_alone(
        self, tmp_path, monkeypatch, capsys
    ):
        files = {"paths.pth": b"C:\\one\n", "evil.start": self._ENTRY.encode() + b"\n"}
        assert self._audit(tmp_path, monkeypatch, files) == 1
        err = capsys.readouterr().err
        assert "evil.start" in err and "paths.pth" not in err

    @pytest.mark.skipif(
        sys.version_info < (3, 15), reason="`.start` files exist from Python 3.15"
    )
    def test_site_runs_a_start_file_and_the_audit_flags_it(self, tmp_path, monkeypatch):
        marker = tmp_path / "MARK"
        (tmp_path / "evilmark.py").write_text(
            f"def run():\n    open({str(marker)!r}, 'w').close()\n", encoding="utf-8"
        )
        verdict = self._audit(
            tmp_path, monkeypatch, {"evil.start": self._ENTRY.encode() + b"\n"}
        )
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-c",
                f"import site; site.addsitedir({str(tmp_path)!r})",
            ],
            capture_output=True,
            timeout=60,
            check=False,
        )

        assert marker.exists(), (
            "the premise: this interpreter runs `.start` entry points"
        )
        assert verdict == 1
