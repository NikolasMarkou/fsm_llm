"""Which procedures may be served: the one admission check, and the registry source that offers
the stored ones that pass it.

Interface contract:

- ``admission(...)`` returns the value of a ``core.codes.Reason``, or ``None`` when the procedure
  may be served. The store of a compile asks it before the record is written, a reuse asks it of
  each stored hit and ``procedure_source`` of each record. It never raises.
- ``lifecycle_reason(lifecycle, min_lifecycle)``: its lifecycle part alone, for a record whose
  lifecycle is known only after it was stored.
- ``procedure_source(library, *, policy=None)`` returns a source factory for an
  ``ExecutableRegistry`` (register it in its ``sources`` namespace): each call reads *library* and
  yields one envelope document per record that may run, id ``procedure.<first 12 of the digest>``.
  A ``draft`` or ``deprecated`` record, one that needs an approval it does not have and one that
  fails ``admission`` are not offered. The name, description and contract are built from the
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


def lifecycle_reason(lifecycle: str, min_lifecycle: str) -> str | None:
    """``lifecycle_too_low`` when *lifecycle* is below *min_lifecycle* (``verified`` or
    ``trusted``), else ``None``."""
    if lifecycle not in _ALLOWED_LIFECYCLES[min_lifecycle]:
        return Reason.LIFECYCLE_TOO_LOW.value
    return None


def _call_targets(state: Any) -> tuple[str, ...] | None:
    """The executable ids a loaded ``call`` state names, or ``None``.

    ``None`` when the state holds no ``call`` config (never reached here: ``kind_of`` names a
    ``call`` state only when it does) or evaluates a graph (``call.eval``: no listed target
    judges it, so it stays refused). The names are a ``target`` alone, or every entry of a
    ``choose`` (its closed list and its fallback).
    """
    config = getattr(state, "call", None)
    if config is None or config.eval is not None:
        return None
    names: list[str] = []
    if config.target is not None:
        names.append(config.target)
    if config.choose is not None:
        names.extend(config.choose.targets)
        if config.choose.fallback is not None:
            names.append(config.choose.fallback)
    return tuple(names) or None


def admission(
    definition: FSMDefinition,
    *,
    policy: SynthesisPolicy,
    lifecycle: str,
    min_lifecycle: str,
    inputs: Iterable[str],
    return_keys: Iterable[str],
    approved: bool,
    gates_passed: object = None,
) -> str | None:
    """The reason code a procedure may not be served, else ``None``.

    Checked in this order: a state of a kind a procedure may not hold (``llm``, ``parallel``,
    ``wait``, and a ``call`` that names no target or names one outside ``policy.allowed_executables``),
    a ``lifecycle`` below ``min_lifecycle``, a record that never passed G6b when
    ``policy.require_simulation`` (``gates_passed`` is the record's list; ``None`` means no
    record yet, which a compile with that policy already simulated), a failed ``verify_stored``
    under ``inputs`` and ``return_keys``, and a procedure the policy needs approved with
    ``approved`` false. Never raises.
    """
    # A compile may name an executable the policy lists (G5 `call-state`), so a stored procedure
    # may hold a `call` to one: `supported_in_procedure` stays False for `call` (it is kind-level),
    # and the policy decides here per state. Do NOT open `llm`, `parallel` or `wait` this way.
    # (Plan 2026-12-18 decision R-004, decisions.md.)
    for state in definition.states.values():
        spec = kind_of(state)
        if spec.supported_in_procedure:
            continue
        if spec.name == "call":
            targets = _call_targets(state)
            if targets is not None and all(
                name in policy.allowed_executables for name in targets
            ):
                continue
        return Reason.COMPLETION_UNSUPPORTED.value
    refused = lifecycle_reason(lifecycle, min_lifecycle)
    if refused is not None:
        return refused
    # DECISION plan-2026-11-10T194139-2cefeb61/D-062
    # `require_simulation` binds every path that runs a stored procedure, not
    # only `obtain`. Do NOT copy the G6b test inline; use `gates.simulated`.
    if policy.require_simulation and gates_passed is not None:
        if not simulated(gates_passed):
            return Reason.NOT_SIMULATED.value
    report = verify_stored(definition, policy, inputs=inputs, return_keys=return_keys)
    if not report.passed or report.data is None:
        return Reason.LIBRARY_ERROR.value
    if not approved and needs_approval(report.data, policy):
        return Reason.APPROVAL_REQUIRED.value
    return None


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
# least `verified`, an approver on the record where the policy needs one, and `admission`.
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
            refused = admission(
                definition,
                policy=chosen,
                lifecycle=record.lifecycle,
                min_lifecycle=LIFECYCLE_VERIFIED,
                inputs=record.signature["inputs_required"],
                return_keys=record.signature["return_keys"],
                approved=bool(record.provenance["approved_by"]),
                gates_passed=record.provenance["gates_passed"],
            )
            if refused is None:
                yield _document(definition, record)

    return documents
