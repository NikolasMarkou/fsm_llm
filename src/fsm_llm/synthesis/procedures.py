"""Which procedures may run: the refusal one meets before it runs, and the registry source that
offers the stored ones that may.

Interface contract:

- ``runnable_reason(...)`` returns the value of a ``core.codes.Reason``, or ``None`` when the procedure
  may run (shared by the reuse and the store of a compile). It never raises.
- ``procedure_source(library, *, policy=None)`` returns a source factory for an
  ``ExecutableRegistry`` (register it in its ``sources`` namespace): each call reads *library* and
  yields one envelope document per record that may run, id ``procedure.<first 12 of the digest>``.
  A ``draft`` or ``deprecated`` record, one that needs an approval it does not have and one that
  fails ``runnable_reason`` are not offered. The name, description and contract are built from the
  digest and the signature, never from the stored goal or name. A record or a definition file
  that cannot be read is left out with one WARNING and the others are offered; ``LibraryError``
  only for a library whose records cannot be listed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from fsm_llm.core.codes import Reason
from fsm_llm.core.definitions import FSMDefinition
from fsm_llm.core.state_kinds import kind_of
from fsm_llm.logging import logger

from .constants import LIFECYCLE_TRUSTED, LIFECYCLE_VERIFIED
from .exceptions import LibraryError
from .gates import simulated, verify_stored
from .library import FSMLibrary, LibraryRecord
from .policy import SynthesisPolicy, needs_approval

_ALLOWED_LIFECYCLES = {
    LIFECYCLE_VERIFIED: (LIFECYCLE_VERIFIED, LIFECYCLE_TRUSTED),
    LIFECYCLE_TRUSTED: (LIFECYCLE_TRUSTED,),
}


def runnable_reason(
    definition: FSMDefinition,
    lifecycle: str,
    *,
    min_lifecycle: str,
    policy: SynthesisPolicy,
    inputs: Iterable[str],
    return_keys: Iterable[str],
    gates_passed: object = None,
) -> str | None:
    """The reason code a stored procedure may not run, else ``None``: a state of a
    kind a procedure may not hold (``llm``, ``call``), a lifecycle below
    ``min_lifecycle`` (``verified`` or ``trusted``), a record that never passed
    G6b when ``policy.require_simulation`` (``gates_passed`` is the record's
    list; ``None`` means no record, which a compile with that policy already
    simulated) or a failed ``verify_stored``, checked in that order. Never raises.
    """
    if any(not kind_of(s).supported_in_procedure for s in definition.states.values()):
        return Reason.COMPLETION_UNSUPPORTED.value
    if lifecycle not in _ALLOWED_LIFECYCLES[min_lifecycle]:
        return Reason.LIFECYCLE_TOO_LOW.value
    # DECISION plan-2026-11-10T194139-2cefeb61/D-062
    # `require_simulation` binds every path that runs a stored procedure, not
    # only `obtain`. Do NOT copy the G6b test inline; use `gates.simulated`.
    if policy.require_simulation and gates_passed is not None:
        if not simulated(gates_passed):
            return Reason.NOT_SIMULATED.value
    report = verify_stored(definition, policy, inputs=inputs, return_keys=return_keys)
    return None if report.passed else Reason.LIBRARY_ERROR.value


def _skipped(digest: str) -> None:
    logger.warning(
        f"library procedure {digest[:12]!r} cannot be read and is not offered"
    )


def _document(definition: FSMDefinition, record: LibraryRecord) -> dict[str, Any]:
    short = record.digest[:12]
    return {
        "schema": "fsm-llm/executable",
        "id": f"procedure.{short}",
        "version": record.version,
        "description": f"A {record.lifecycle} synthesized procedure ({short}).",
        "lifecycle": record.lifecycle,
        "contract": {
            "inputs": record.signature["inputs_required"],
            "outputs": record.signature["return_keys"],
        },
        "body": {"fsm": definition.model_dump(mode="json", exclude_defaults=True)},
    }


# DECISION plan-2026-12-16T004830-b437dce8/D-035
# A stored procedure becomes a callable id only through the checks a compile's reuse applies: at
# least `verified`, an approver on the record where the policy needs one, and `runnable_reason`.
# Do NOT offer a `draft` (a graph can store one under a goal it chose) and do NOT put the stored
# goal or name, which are model or caller text, into the document. See decisions.md D-035.
def procedure_source(
    library: FSMLibrary, *, policy: SynthesisPolicy | None = None
) -> Callable[[], Iterator[dict[str, Any]]]:
    """The source factory that offers the runnable procedures of *library* (see the module text)."""
    chosen = policy or SynthesisPolicy()

    def documents() -> Iterator[dict[str, Any]]:
        for record in library._records(skip=_skipped):
            if record.lifecycle not in _ALLOWED_LIFECYCLES[LIFECYCLE_VERIFIED]:
                continue
            try:
                definition = library.get_definition(record.digest)
            except LibraryError:
                _skipped(record.digest)
                continue
            refused = runnable_reason(
                definition,
                record.lifecycle,
                min_lifecycle=LIFECYCLE_VERIFIED,
                policy=chosen,
                inputs=record.signature["inputs_required"],
                return_keys=record.signature["return_keys"],
                gates_passed=record.provenance["gates_passed"],
            )
            unapproved = not record.provenance["approved_by"] and needs_approval(
                definition.model_dump(exclude_defaults=True), chosen
            )
            if refused is None and not unapproved:
                yield _document(definition, record)

    return documents
