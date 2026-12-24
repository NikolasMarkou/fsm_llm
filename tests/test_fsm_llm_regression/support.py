"""Shared by the layout safety nets: where the package lives and its modules."""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PACKAGE = "fsm_llm"


def package_dir(repo: Path = REPO) -> Path:
    return repo / "src" / PACKAGE


def package_dirs(repo: Path = REPO) -> dict[str, Path]:
    """Import name -> directory of the kernel package and of every package under packages/."""
    found = {PACKAGE: package_dir(repo)}
    for init in sorted((repo / "packages").glob("*/src/*/__init__.py")):
        found[init.parent.name] = init.parent
    return found


def source_modules(repo: Path = REPO) -> dict[str, Path]:
    found: dict[str, Path] = {}
    for package, root in package_dirs(repo).items():
        for path in sorted(root.rglob("*.py")):
            rel = path.relative_to(root)
            if any(p == "__pycache__" or p.startswith(".") for p in rel.parts):
                continue
            parts = list(rel.with_suffix("").parts)
            if parts[-1] == "__init__":
                parts.pop()
            found[".".join([package, *parts])] = path
    return found
