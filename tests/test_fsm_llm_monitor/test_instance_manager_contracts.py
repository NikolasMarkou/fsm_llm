"""Coverage of the two `fsm_llm.monitor.instance_manager` import contracts.

`.importlinter` holds two contracts over the modules of `fsm_llm.monitor.instance_manager`: the
mixins do not import the shell (`manager.py`), and no module of the package imports the dashboard
server. Every module of the package except the shell must be in both source lists. `pipeline.py`
and `registry.py` were missing from both until plan 2026-12-18; this test holds the coverage so a
new module cannot slip out again.
"""

from __future__ import annotations

from pathlib import Path

from tests.test_fsm_llm_regression.test_import_contract import _contracts

ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = ROOT / "src" / "fsm_llm" / "monitor" / "instance_manager"
#: The shell, forbidden in the first contract and a source of the second (it must not import the
#: server either).
SHELL = "fsm_llm.monitor.instance_manager.manager"
CONTRACTS = (
    "monitor-instance-manager-mixins-do-not-import-the-shell",
    "monitor-instance-manager-imports-no-server",
)


def _modules_on_disk() -> set[str]:
    """Every module of the package except the shell and `__init__`."""
    return {
        f"fsm_llm.monitor.instance_manager.{path.stem}"
        for path in PACKAGE_DIR.glob("*.py")
        if path.name not in {"__init__.py", "manager.py"}
    }


def test_every_module_of_the_package_is_in_both_contract_source_lists():
    contracts = _contracts()
    on_disk = _modules_on_disk()
    assert on_disk, "no modules found on disk"
    for name in CONTRACTS:
        assert name in contracts, f".importlinter has no contract {name!r}"
        sources = set(contracts[name]["fields"]["source_modules"])
        missing = on_disk - sources
        assert not missing, f"{name} source_modules is missing {sorted(missing)}"
        # `manager.py` is a source of the server contract only; nothing else may be named.
        unexpected = sources - on_disk - {SHELL}
        assert not unexpected, (
            f"{name} source_modules names modules not on disk {sorted(unexpected)}"
        )
