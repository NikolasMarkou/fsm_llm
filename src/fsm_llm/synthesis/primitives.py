"""
The graph and library primitives: six tools a ``call`` state applies in place.

A graph that builds or repairs another graph needs the gates, the patch applier, the simulator and
the library as steps it can name: ``graph_check``, ``graph_patch``, ``graph_simulate``,
``library_search``, ``library_get`` and ``library_put`` (underscore names, a tool name allows no dot,
plan b437dce8 D-011). Each is a thin shell over code that exists (``run_gates``, ``check_fsm``,
``apply_json_patch``, ``run_g6b``, ``FSMLibrary``); no logic is copied here.

Interface contract:

- ``create_graph_tools(*, library, policy=None, simulator=None, embed=None, approve_put=False,
  verified_put=False) -> list[ToolDefinition]``: register each on the ``ToolRegistry`` of
  ``API(tools=)``. The HOST owns the library, policy, simulator and embedder, a call input never
  names one. ``TypeError`` for a ``library`` that is no ``FSMLibrary``, ``ValueError`` for a
  non-bool switch. One factory call keeps one simulation counter
  (``policy.max_simulation_rounds``): build one per run.
- A definition passed in is untrusted data. ``graph_check``, ``graph_simulate`` and ``library_put``
  judge it with ``run_gates`` (G1 to G6a, G5 at the model origin); over ``GRAPH_MAX_CHARS`` of JSON
  it is refused. Results are plain JSON: a definition in a result must survive ``filter_context``
  unchanged (no internal-prefixed or secret-looking entry) or the call is refused, never edited.
- A failure is a VALUE, ``{"status": "failed", "reason": <Reason value>, ...}``, with no provider
  text (a ``returns`` of a field it lacks ends the call ``failed/return_keys_missing``); a malformed
  ARGUMENT raises ``ToolArgumentError``. ``graph_check`` returns ``{"ok", "findings", "more"}`` (a
  finding: ``source``, ``code``, ``state``, ``message``, ``repair_text``, defanged and capped).
- ``library_put`` stores a ``draft`` after the gates: the gates do not judge that a definition
  fits the goal its caller names, so no search and no ``obtain`` serves it. It stores ``verified``
  only when the host said so: ``approve_put=True`` (the tool is then flagged, a human grants each
  put) or ``verified_put=True`` (unflagged, for a host whose only caller is its own gated compile
  document). It never sets ``trusted``.
- Stored procedure text leaves under ``PROCEDURE_UNTRUSTED_LABEL``: ``library_get`` returns the
  definition as the value of one key that is the label (``graph_check``, ``graph_patch``,
  ``graph_simulate`` and ``library_put`` take that form back), and a stored goal or name starts
  with the label. The result shapes are in ``docs/synthesis.md``.
"""

from __future__ import annotations

import threading
from typing import Any

from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import JsonPatchError, apply_json_patch
from fsm_llm.core.definitions.executable_pattern import (
    MAX_VARIANT_CHARS,
    MAX_VARIANT_OPS,
)
from fsm_llm.core.verify.check import CheckReport, check_fsm
from fsm_llm.llm import EmbedTextsFn
from fsm_llm.simulation import SimulationError, Simulator
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolAnnotations, ToolDefinition

from .constants import (
    GRAPH_FINDING_CHARS,
    GRAPH_MAX_MATCHES,
    GRAPH_MAX_NAMES,
    LIFECYCLE_DEPRECATED,
    LIFECYCLE_DRAFT,
    LIFECYCLE_TRUSTED,
    LIFECYCLE_VERIFIED,
)
from .exceptions import LibraryError, SynthesisError, SynthesisRefusedError
from .gates import GATES, run_gates
from .library import FSMLibrary
from .policy import SynthesisPolicy
from .primitive_support import (
    Stop,
    arg,
    capped,
    entry,
    failed,
    goal_text,
    labelled,
    labelled_text,
    name_list,
    row,
    shipped,
    size_problem,
    stops,
    unlabelled,
)
from .simulation import run_g6b

__all__ = ["create_graph_tools"]

# a search is never offered a draft: `library_put` stores one under a goal its caller chose
_FLOORS = (LIFECYCLE_VERIFIED, LIFECYCLE_TRUSTED)
_OBJECT = {"type": "object"}
_NAMES = {"type": "array", "items": {"type": "string"}, "maxItems": GRAPH_MAX_NAMES}
_GOAL = {"type": "string", "description": "What the graph is for"}
_WRITES = ToolAnnotations(
    read_only=False, destructive=False, idempotent=True, open_world=False
)


class _Kit:
    """The host's objects and the counter the six tool bodies share."""

    def __init__(
        self,
        library: FSMLibrary,
        policy: SynthesisPolicy,
        simulator: Simulator | None,
        embed: EmbedTextsFn | None,
        verified_put: bool,
    ) -> None:
        self.library, self.policy = library, policy
        self.simulator, self.embed = simulator, embed
        self.verified_put = verified_put
        self._rounds = 0
        self._lock = threading.Lock()

    def _judged(self, definition: Any, ins: tuple[str, ...], keys: tuple[str, ...]):
        """The definition loaded by the gates; a failure stops the call as ``compile_failed``."""
        definition = unlabelled(definition)
        if problem := size_problem(definition):
            raise Stop(failed(Reason.MALFORMED_OUTPUT, code=problem))
        report = run_gates(definition, self.policy, inputs=ins, return_keys=keys)
        if report.definition is None:
            raise Stop(failed(Reason.COMPILE_FAILED, **capped(report.findings)))
        return report.definition

    @stops
    def graph_check(
        self, definition: Any = None, inputs: Any = None, return_keys: Any = None
    ) -> dict[str, Any]:
        ins = name_list("graph_check", "inputs", inputs)
        keys = name_list("graph_check", "return_keys", return_keys)
        definition = unlabelled(definition)
        if problem := size_problem(definition):
            refusal = row("primitive", problem, "", f"the definition is {problem}", "")
            return {"ok": False, **capped((), refusal)}
        report = run_gates(definition, self.policy, inputs=ins, return_keys=keys)
        rows: list[dict[str, str]] = []
        ok = report.passed
        if (
            report.verdicts["G1"] != "fail"
        ):  # else the load failure is the gate's finding
            seen = {(f.code, f.state) for f in report.findings}
            checked = check_fsm(definition, inputs=ins)
            ok = ok and checked.is_valid
            cut = GRAPH_FINDING_CHARS
            rows = [
                row(
                    "check",
                    f.code,
                    f.state,
                    f.message,
                    CheckReport(checked.fsm_name, (f,)).repair_text(cut),
                    severity=f.severity,
                )
                for f in checked.findings
                if (f.code, f.state) not in seen
            ]
        return {"ok": ok, **capped(report.findings, *rows)}

    @stops
    def graph_patch(self, definition: Any = None, patch: Any = None) -> dict[str, Any]:
        stored, definition = definition, unlabelled(definition)
        if problem := size_problem(definition):
            return failed(Reason.MALFORMED_OUTPUT, code=problem)
        try:
            patched = apply_json_patch(
                definition, patch, max_ops=MAX_VARIANT_OPS, max_chars=MAX_VARIANT_CHARS
            )
        except JsonPatchError as error:
            return failed(Reason.MALFORMED_OUTPUT, code=error.code, op=error.op)
        out = shipped(patched)
        if stored is not definition:  # a patched stored procedure is still stored text
            out = labelled(out)
        return {"status": Status.OK.value, "definition": out}

    @stops
    def graph_simulate(
        self,
        definition: Any = None,
        goal: Any = None,
        inputs: Any = None,
        return_keys: Any = None,
    ) -> dict[str, Any]:
        text = goal_text("graph_simulate", goal)
        ins = name_list("graph_simulate", "inputs", inputs)
        keys = name_list("graph_simulate", "return_keys", return_keys)
        if self.simulator is None:
            return failed(Reason.NOT_SIMULATED, code="no-simulator")
        loaded = self._judged(definition, ins, keys)
        with self._lock:  # the budget is spent when a run starts, not when it ends
            if self._rounds >= self.policy.max_simulation_rounds:
                return failed(Reason.BUDGET_SPENT, code="simulation-rounds")
            self._rounds += 1
        try:
            result = run_g6b(
                self.simulator,
                loaded,
                goal=text,
                inputs=ins,
                return_keys=keys,
                policy=self.policy,
            )
        except (SimulationError, SynthesisRefusedError) as error:  # a set-up refusal
            return failed(Reason.NOT_SIMULATED, code=error.code)
        except SynthesisError:  # an outage: its text may be the provider's
            return failed(Reason.PROVIDER_ERROR, code="simulation-outage")
        passed = result.passed
        return {
            "status": (Status.OK if passed else Status.FAILED).value,
            "reason": None if passed else Reason.COMPILE_FAILED.value,
            **capped(result.findings),
            "happy": result.happy,
            "overall": result.overall,
            "generated": result.generated,
            "calls": result.calls,
        }

    @stops
    def library_search(
        self,
        goal: Any = None,
        inputs_available: Any = None,
        return_keys: Any = None,
        min_lifecycle: Any = LIFECYCLE_VERIFIED,
        top_k: Any = 3,
    ) -> dict[str, Any]:
        tool = "library_search"
        text = goal_text(tool, goal)
        have = name_list(tool, "inputs_available", inputs_available)
        want = name_list(tool, "return_keys", return_keys)
        arg(tool, min_lifecycle in _FLOORS, "'min_lifecycle' verified or trusted")
        arg(
            tool,
            type(top_k) is int and 1 <= top_k <= GRAPH_MAX_MATCHES,
            f"'top_k' from 1 to {GRAPH_MAX_MATCHES}",
        )
        try:
            hits = self.library.search(
                text,
                inputs_available=have,
                return_keys=want,
                tools_allowed=self.policy.allowed_tools,
                min_lifecycle=min_lifecycle,
                embed=self.embed,
                top_k=top_k,
            )
        except (LibraryError, SynthesisError):
            return failed(Reason.LIBRARY_ERROR)
        matches = [
            {
                **entry(hit.record),
                "score": hit.score,
                "embedded": hit.embedded,
                "goal": labelled_text(
                    str(hit.record.provenance.get("goal") or ""), 200
                ),
                "signature": {k: list(v) for k, v in hit.record.signature.items()},
            }
            for hit in hits
        ]
        return {"status": Status.OK.value, "matches": matches}

    @stops
    def library_get(self, digest: Any = None) -> dict[str, Any]:
        arg("library_get", isinstance(digest, str), "a text 'digest'")
        try:
            record = self.library.get_record(digest)
            stored = self.library.get_definition(digest)
        except LibraryError:
            return failed(Reason.LIBRARY_ERROR)
        shown = shipped(stored.model_dump(mode="json", exclude_defaults=True))
        return {
            "status": Status.OK.value,
            "definition": labelled(shown),
            **entry(record),
        }

    @stops
    def library_put(
        self,
        definition: Any = None,
        goal: Any = None,
        inputs_required: Any = None,
        return_keys: Any = None,
    ) -> dict[str, Any]:
        text = goal_text("library_put", goal)
        ins = name_list("library_put", "inputs_required", inputs_required)
        keys = name_list("library_put", "return_keys", return_keys)
        loaded = self._judged(definition, ins, keys)
        try:
            saved = self.library.put(
                loaded,
                goal=text,
                inputs_required=ins,
                return_keys=keys,
                gates_passed=GATES,
                lifecycle=LIFECYCLE_VERIFIED if self.verified_put else LIFECYCLE_DRAFT,
            )
            # `put` is idempotent: an entry already stored keeps its lifecycle. A verifying put
            # promotes an older draft (the gates just passed); nothing here makes one trusted
            if self.verified_put:
                saved = self.library.ensure_verified(saved.digest)
        except (LibraryError, SynthesisError):
            return failed(Reason.LIBRARY_ERROR)
        if saved.lifecycle == LIFECYCLE_DEPRECATED:
            return failed(Reason.LIFECYCLE_TOO_LOW, digest=saved.digest)
        return {"status": Status.OK.value, **entry(saved)}


def create_graph_tools(
    *,
    library: FSMLibrary,
    policy: SynthesisPolicy | None = None,
    simulator: Simulator | None = None,
    embed: EmbedTextsFn | None = None,
    approve_put: bool = False,
    verified_put: bool = False,
) -> list[ToolDefinition]:
    """The six graph and library primitives over the host's objects (see the module text)."""
    if not isinstance(library, FSMLibrary):
        raise TypeError("create_graph_tools needs library= an FSMLibrary")
    if not isinstance(approve_put, bool) or not isinstance(verified_put, bool):
        raise ValueError("approve_put and verified_put must be bools")
    kit = _Kit(
        library,
        policy or SynthesisPolicy(),
        simulator,
        embed,
        approve_put or verified_put,
    )
    definition = {"definition": _OBJECT}
    # (name, description, properties, required, body, annotations)
    table: list[tuple[str, str, dict[str, Any], list[str], Any, ToolAnnotations]] = [
        (
            "graph_check",
            "Check an FSM definition with the synthesis gates and the FSM checker.",
            {**definition, "inputs": _NAMES, "return_keys": _NAMES},
            ["definition"],
            kit.graph_check,
            READ_ONLY_ANNOTATIONS,
        ),
        (
            "graph_patch",
            "Apply a JSON patch (add, remove, replace, test) to an FSM definition.",
            {**definition, "patch": {"type": "array", "items": _OBJECT}},
            ["definition", "patch"],
            kit.graph_patch,
            READ_ONLY_ANNOTATIONS,
        ),
        (
            "graph_simulate",
            "Play scripted users against an FSM definition and report the pass rate.",
            {**definition, "goal": _GOAL, "inputs": _NAMES, "return_keys": _NAMES},
            ["definition", "goal"],
            kit.graph_simulate,
            ToolAnnotations(),
        ),
        (
            "library_search",
            "Find stored procedures for a goal, signature first.",
            {
                "goal": _GOAL,
                "inputs_available": _NAMES,
                "return_keys": _NAMES,
                "min_lifecycle": {"type": "string", "enum": list(_FLOORS)},
                "top_k": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": GRAPH_MAX_MATCHES,
                },
            },
            ["goal"],
            kit.library_search,
            READ_ONLY_ANNOTATIONS,
        ),
        (
            "library_get",
            "Read one stored procedure by its digest.",
            {"digest": {"type": "string"}},
            ["digest"],
            kit.library_get,
            READ_ONLY_ANNOTATIONS,
        ),
        (
            "library_put",
            "Store an FSM definition that passes the gates in the procedure library.",
            {
                **definition,
                "goal": _GOAL,
                "inputs_required": _NAMES,
                "return_keys": _NAMES,
            },
            ["definition", "goal"],
            kit.library_put,
            _WRITES,
        ),
    ]
    return [
        ToolDefinition(
            name=name,
            description=description,
            parameter_schema={
                "type": "object",
                "properties": properties,
                "required": required,
            },
            execute_fn=body,
            annotations=annotations,
            # DECISION plan-2026-12-16T004830-b437dce8/D-029
            # `library_put` is NOT flagged by default (a flagged tool needs an approver on every
            # `API`), and what an unflagged default put stores is a `draft`: the gates do not judge
            # that a definition fits the goal its caller chose, and `obtain` serves a `verified`
            # entry for that goal with no model call. `verified` needs a host switch: `approve_put`
            # (flagged) or `verified_put` (the compile document's). Do NOT verify a default put, do
            # NOT add a lifecycle input (a call never chooses `verified` or `trusted`) and do NOT
            # skip the gates on a put. See decisions.md D-029 and D-032.
            requires_approval=approve_put and name == "library_put",
        )
        for name, description, properties, required, body, annotations in table
    ]
