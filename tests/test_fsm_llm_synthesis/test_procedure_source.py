"""
The registry source of the procedure library (plan b437dce8 step 25): stored procedures that may
run are executables of an ``ExecutableRegistry``, and nothing else in the library is.
"""

import copy
from typing import Any

import pytest

from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.names import NameRegistry
from fsm_llm.engine.executables.registry import ExecutableRegistry
from fsm_llm.synthesis import (
    FSMLibrary,
    SynthesisPolicy,
    digest_of,
    procedure_source,
    run_gates,
)
from tests.test_fsm_llm_synthesis.conftest import good_fsm


def _definition(name: str) -> FSMDefinition:
    data = good_fsm()
    data["name"] = name
    report = run_gates(data, SynthesisPolicy(), return_keys=("answer",))
    assert report.definition is not None, report.findings
    return report.definition


def _put(library: FSMLibrary, name: str, lifecycle: str = "verified", **kw: Any) -> str:
    kw.setdefault("gates_passed", ("G1", "G2", "G3", "G4", "G5", "G6a"))
    record = library.put(
        _definition(name),
        goal="HOSTILE goal text",
        inputs_required=[],
        return_keys=["answer"],
        lifecycle=lifecycle,
        **kw,
    )
    return record.digest


def _offered(library: FSMLibrary, policy: SynthesisPolicy | None = None) -> set[str]:
    sources: NameRegistry[Any] = NameRegistry("executable_sources")
    sources.register("procedures", procedure_source(library, policy=policy))
    registry = ExecutableRegistry(sources=sources)
    report = registry.load_sources()
    assert not report.failed, report.failed
    return {e.id for e in registry.list() if e.id.startswith("procedure.")}


@pytest.fixture
def library(tmp_path) -> FSMLibrary:
    return FSMLibrary(tmp_path / "lib")


class TestWhatIsOffered:
    def test_a_verified_and_a_trusted_procedure_are_executables(self, library):
        verified = _put(library, "One")
        trusted = _put(library, "Two")
        library.approve(trusted, "operator")
        assert _offered(library) == {
            f"procedure.{verified[:12]}",
            f"procedure.{trusted[:12]}",
        }

    def test_a_draft_is_never_offered(self, library):
        _put(library, "Draft", lifecycle="draft")
        assert _offered(library) == set()

    def test_a_deprecated_procedure_is_not_offered(self, library):
        library.deprecate(_put(library, "Old"))
        assert _offered(library) == set()

    def test_a_record_that_needs_an_approval_it_lacks_is_not_offered(self, library):
        _put(library, "Unapproved")
        approved = _put(library, "Approved", approved_by="operator")
        strict = SynthesisPolicy(require_approval=True)
        assert _offered(library, strict) == {f"procedure.{approved[:12]}"}

    def test_an_unsimulated_record_is_not_offered_where_simulation_is_required(
        self, library
    ):
        _put(library, "Plain")
        ran = _put(library, "Ran", gates_passed=("G1", "G6b"))
        policy = SynthesisPolicy(require_simulation=True)
        assert _offered(library, policy) == {f"procedure.{ran[:12]}"}

    def test_a_stored_form_that_fails_the_gates_is_not_offered(self, library):
        data = good_fsm()
        data["persona"] = "a pirate"
        library.put(
            FSMDefinition(**data),
            goal="g",
            inputs_required=[],
            return_keys=["answer"],
            lifecycle="verified",
        )
        assert _offered(library) == set()

    def test_an_empty_library_offers_nothing(self, library):
        assert _offered(library) == set()


class TestTheDocument:
    def test_it_carries_the_signature_and_no_stored_text(self, library):
        digest = _put(library, "One")
        (document,) = list(procedure_source(library)())
        assert document["contract"] == {"inputs": [], "outputs": ["answer"]}
        assert document["lifecycle"] == "verified"
        head = copy.deepcopy(document)
        head.pop("body")
        assert "HOSTILE" not in repr(head)
        assert digest_of(FSMDefinition(**document["body"]["fsm"])) == digest


@pytest.mark.parametrize("folder", ["definitions", "records"])
def test_one_corrupt_file_leaves_the_other_procedures_offered(
    library, folder, monkeypatch
):
    from fsm_llm.synthesis import procedures

    kept = _put(library, "Kept")
    broken = _put(library, "Broken")
    files = [p for p in library.root.rglob(f"*{broken}*.json") if folder in p.parts[-2]]
    assert files, sorted(str(p) for p in library.root.rglob("*.json"))
    files[0].write_text("{not json", encoding="utf-8")
    warned: list[str] = []
    monkeypatch.setattr(procedures.logger, "warning", warned.append)
    assert _offered(library) == {f"procedure.{kept[:12]}"}
    said = [line for line in warned if "library procedure" in line]
    assert said == [
        f"library procedure {broken[:12]!r} cannot be read and is not offered"
    ]
