"""Coverage of the two `fsm_llm.meta` import contracts that list modules explicitly.

`.importlinter` lists the modules of `fsm_llm.meta.builder` and `fsm_llm.meta.builders` by hand.
Two modules of `meta/builder` (`conditions.py`, `roles.py`) were missing from the mixins contract,
so they could have imported the shell (`agent.py`) unseen. These rows hold the coverage, exactly
as `tests/test_fsm_llm_monitor/test_instance_manager_contracts.py` does for the monitor package.
"""

from __future__ import annotations

from pathlib import Path

from tests.test_fsm_llm_regression.test_import_contract import _contracts

ROOT = Path(__file__).resolve().parents[2]
META = ROOT / "src" / "fsm_llm" / "meta"

#: `(contract name, package dir, dotted prefix, files that are not sources)`.
_CASES = (
    (
        "meta-builder-mixins-do-not-import-the-shell",
        META / "builder",
        "fsm_llm.meta.builder",
        {"__init__.py", "agent.py"},  # agent.py is the forbidden shell
    ),
    (
        "meta-builders-modules-are-independent",
        META / "builders",
        "fsm_llm.meta.builders",
        {"__init__.py"},
    ),
)


def _modules(package_dir: Path, prefix: str, skip: set[str]) -> set[str]:
    return {
        f"{prefix}.{path.stem}"
        for path in package_dir.glob("*.py")
        if path.name not in skip
    }


def test_every_module_of_each_meta_builder_package_is_in_its_contract_source_list():
    contracts = _contracts()
    for name, package_dir, prefix, skip in _CASES:
        assert name in contracts, f".importlinter has no contract {name!r}"
        sources = set(contracts[name]["fields"]["source_modules"])
        on_disk = _modules(package_dir, prefix, skip)
        assert on_disk, f"no modules under {package_dir}"
        missing = on_disk - sources
        assert not missing, f"{name} source_modules is missing {sorted(missing)}"
        unexpected = sources - on_disk
        assert not unexpected, (
            f"{name} source_modules names modules not on disk {sorted(unexpected)}"
        )
