"""Propose newer pins for litellm and mcp: the newest release that has aged and fits.

The script behind ``.github/workflows/refresh-pins.yml``, which tests the new pins before it
opens a pull request. It rewrites the ``<package>==<version>`` lines of ``constraints.txt``
and prints a markdown report whose last line is ``changed=true`` or ``changed=false``.

A release is taken only when ALL of these hold: stable, no file yanked, its first upload at
least ``COOLDOWN`` old, its ``Requires-Python`` declared and true for every Python the
classifiers name, inside the range ``pyproject.toml`` declares, newer than the pin. The
cooldown exists because litellm 1.82.7 and 1.82.8 were malware for hours before they were
yanked: never shorten it to get a fix sooner, raise that pin by hand.

Any failure raises before a file is written. ``--dry-run`` writes nothing.
"""

from __future__ import annotations

import argparse
import json
import re
import tomllib
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = ("litellm", "mcp")
COOLDOWN = timedelta(days=7)


def fetch(package: str) -> dict[str, Any]:
    url = f"https://pypi.org/pypi/{package}/json"
    with urllib.request.urlopen(url, timeout=30) as reply:
        return dict(json.load(reply))


def declared_range(project: dict[str, Any], package: str) -> SpecifierSet:
    """Every range of *package* in the dependencies and extras, as one."""
    lines = [*project["dependencies"]]
    for extra in project["optional-dependencies"].values():
        lines += extra
    ranges = [r.specifier for r in map(Requirement, lines) if r.name == package]
    if not ranges:
        raise SystemExit(f"refresh_pins: {package} has no declared range")
    return SpecifierSet(",".join(str(r) for r in ranges))


def pythons(project: dict[str, Any]) -> list[str]:
    found = re.findall(r"Python :: (3\.\d+)", "\n".join(project["classifiers"]))
    # both ends of a minor, so a bound that cuts through it refuses the release
    return [f"{minor}.{patch}" for minor in found for patch in (0, 9999)]


def eligible(version: str, files: list[dict[str, Any]], runs: list[str], now: datetime):
    """The ``Version`` of a release that may be pinned, else ``None``."""
    try:
        parsed = Version(version)
        requires = [SpecifierSet(f["requires_python"] or "<0") for f in files]
        uploaded = [datetime.fromisoformat(f["upload_time_iso_8601"]) for f in files]
    except (InvalidVersion, InvalidSpecifier, ValueError):
        return None
    if not files or any(f["yanked"] for f in files):
        return None
    if parsed.is_prerelease or parsed.is_postrelease or parsed.epoch or parsed.local:
        return None
    if now - min(uploaded) < COOLDOWN:
        return None
    return parsed if all(python in r for r in requires for python in runs) else None


def newest(data: dict[str, Any], pin: str, allowed: SpecifierSet, runs: list[str], now):
    """The version to pin: the newest eligible release, or *pin* when none is newer."""
    found = (eligible(v, files, runs, now) for v, files in data["releases"].items())
    return max([Version(pin), *(v for v in found if v is not None and v in allowed)])


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="write nothing")
    dry_run = parser.parse_args().dry_run
    path = ROOT / "constraints.txt"
    before = text = path.read_text(encoding="utf-8")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    project = tomllib.loads(pyproject)["project"]
    now = datetime.now(UTC)
    print("| package | old pin | new pin |\n| --- | --- | --- |")
    for package in PACKAGES:
        (pin,) = re.findall(rf"^{package}==(\S+)$", text, re.M)
        allowed = declared_range(project, package)
        new = newest(fetch(package), pin, allowed, pythons(project), now)
        text = re.sub(rf"^{package}==\S+$", f"{package}=={new}", text, flags=re.M)
        print(f"| {package} | {pin} | {new} |")
    if text != before and not dry_run:
        path.write_text(text, encoding="utf-8", newline="\n")
    print(f"changed={'true' if text != before else 'false'}")


if __name__ == "__main__":
    main()
