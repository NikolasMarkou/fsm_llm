"""A distribution under ``packages/`` reads the kernel through public names only.

It is released apart from ``llm-fsm`` (same version, own wheel), so a private name of
``fsm_llm`` it imported would be a contract nobody declared. Checked over the source, no import.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.test_fsm_llm_regression.support import REPO, package_dirs, source_modules


def _private(part: str) -> bool:
    """A leading underscore marks a private name; a dunder such as ``__version__`` is public."""
    return part.startswith("_") and not (part.startswith("__") and part.endswith("__"))


def private_kernel_imports(source: str) -> list[str]:
    """Every import, or read through an imported name, of a private name of ``fsm_llm``."""
    found: list[str] = []
    tree = ast.parse(source)
    kernel = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.level == 0
        and (node.module or "").split(".")[0] == "fsm_llm"
        for alias in node.names
    }
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in kernel
            and _private(node.attr)
        ):
            found.append(f"{node.value.id}.{node.attr}")
        if isinstance(node, ast.Import):
            targets = [(alias.name, None) for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            targets = [(node.module, alias.name) for alias in node.names]
        else:
            continue
        for module, name in targets:
            if module != "fsm_llm" and not module.startswith("fsm_llm."):
                continue
            parts = [*module.split(".")[1:], *([name] if name else [])]
            if any(_private(part) for part in parts):
                found.append(f"{module}:{name}" if name else module)
    return found


def _distribution_modules() -> dict[str, Path]:
    roots = [d for name, d in package_dirs().items() if name != "fsm_llm"]
    return {
        module: path
        for module, path in source_modules().items()
        if any(path.is_relative_to(root) for root in roots)
    }


def test_the_walk_sees_the_distributions() -> None:
    assert (REPO / "packages").is_dir()
    assert len(_distribution_modules()) > 10


def test_no_distribution_imports_a_private_name_of_the_kernel() -> None:
    bad = {
        module: hits
        for module, path in _distribution_modules().items()
        if (hits := private_kernel_imports(path.read_text(encoding="utf-8")))
    }
    assert not bad, bad


def test_the_reader_reports_each_private_form() -> None:
    source = (
        "import fsm_llm._hidden\n"
        "from fsm_llm.text import _id_key, safe_text\n"
        "from fsm_llm.eval._pool import run_tracked\n"
        "from fsm_llm.__version__ import __version__\n"
        "from fsm_llm import __version__ as core_version\n"
        "from fsm_llm_okf._x import y\n"
        "from fsm_llm import fileio\n"
        "fileio._save(fileio.save)\n"
    )
    assert private_kernel_imports(source) == [
        "fsm_llm._hidden",
        "fsm_llm.text:_id_key",
        "fsm_llm.eval._pool:run_tracked",
        "fileio._save",
    ]
