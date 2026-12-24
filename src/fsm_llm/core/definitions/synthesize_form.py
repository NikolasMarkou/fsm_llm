"""The ``synthesize`` derived form: a state that holds a ``synthesize`` field is expanded,
before the definition is validated, into four ``call`` states of the language.

- ``S`` applies the executable ``synthesis.compile`` with the author's goal and key names; the
  graph, its digest and its version go to ``<result_key>_graph``, ``_id`` and ``_version``.
- ``S__run`` evaluates that graph (``call.eval``, an empty allow-list) with the declared inputs
  and merges the declared return keys.
- ``S__count`` is reached from both: it writes ``{status, procedure_id, version, reason}`` to
  the author's ``result_key`` on arrival and applies the tool ``synthesis_record_run``.
- ``S__done`` clears every key the form wrote for itself and carries the author's
  transitions unchanged.

Core names the executable and the tool and imports nothing of ``fsm_llm.synthesis``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.constants import DEFAULT_COMPLETION_RESULT_KEY
from fsm_llm.core.kind_call import EdgeRule, check_result_edges
from fsm_llm.core.state_kinds import KINDS

from .call_chain import edge, silent_state, status_in
from .derived_forms import form_config, require_failure_edge
from .kinds import SynthesizeConfig
from .limits import DEFAULT_SYNTHESIS_RESULT_KEY, DEFAULT_SYNTHESIZE_MAX_STEPS
from .limits import SYNTHESIZE_ORIGIN as ORIGIN

#: The executable a synthesize state calls and the tool that counts its run. Wire strings.
COMPILE_TARGET = "synthesis.compile"
RECORD_RUN_TOOL = "synthesis_record_run"

#: The results the author's edges are run on at load (``None``: no result yet).
_SAMPLES: tuple[tuple[str, dict[str, Any] | None], ...] = (
    ("absent", None),
    ("running", {"status": "running"}),
    ("failed", {"status": "failed", "reason": "compile_failed"}),
    ("aborted", {"status": "aborted", "reason": "budget_spent"}),
)
_ENDED = ["ok", "failed", "aborted"]
#: The form fields of a raw state that own a result key, with the key each defaults to (a
#: conversation has none).
_RESULT_DEFAULTS = {
    **{spec.config_field: spec.default_result_key for spec in KINDS},
    "synthesize": DEFAULT_SYNTHESIS_RESULT_KEY,
    "llm": DEFAULT_COMPLETION_RESULT_KEY,
}


def procedure_id_key(run_result_key: str) -> str:
    """The key of the procedure digest beside the run record key *run_result_key*."""
    return run_result_key.removesuffix("_run") + "_id"


def _status_edge(
    target: str, text: str, priority: int, key: str, statuses: list[str]
) -> dict[str, Any]:
    return edge(target, priority, status_in(key, *statuses), requires=[key], text=text)


def _text(path: str) -> dict[str, Any]:
    """The value at *path*, or ``""``: a null would read as a missing call input."""
    return {"if": [{"var": path}, {"var": path}, ""]}


def _result_value(key: str) -> dict[str, Any]:
    """The ``set`` expression of the author's result: the compile's outcome when it failed,
    else the run's."""
    compiled = {"==": [{"var": f"{key}_compile.status"}, "ok"]}
    return {
        "obj": [
            "status",
            {"if": [compiled, {"var": f"{key}_run.status"}, {"var": f"{key}_compile.status"}]},
            "procedure_id",
            {"if": [compiled, {"var": f"{key}_id"}, None]},
            "version",
            {"if": [{"and": [compiled, {"var": f"{key}_version"}]}, {"var": f"{key}_version"}, None]},
            "reason",
            {"if": [compiled, {"var": [f"{key}_run.reason", None]}, {"var": [f"{key}_compile.reason", None]}]},
        ]
    }  # fmt: skip


def _owned_keys(data: Mapping[str, Any]) -> dict[str, str]:
    """The result keys the states of the raw definition own, each with what owns it."""
    owned: dict[str, str] = {}
    for state in data["states"].values():
        for field, default in _RESULT_DEFAULTS.items():
            config = state.get(field) if isinstance(state, Mapping) else None
            if isinstance(config, Mapping):
                key = config.get("result_key") or default
                if isinstance(key, str):
                    owned[key] = f"result_key of a {field} state"
    return owned


def _edge_problem(
    data: Mapping[str, Any], state: Mapping[str, Any], config: SynthesizeConfig
) -> str | None:
    """The result-edge rule of the form, run by the real evaluator on the author's edges."""
    from fsm_llm.core.transition_evaluator import (
        TransitionEvaluator,  # circular at import
    )

    from .transition import Transition, logic_referenced_keys

    edges = [Transition.model_validate(edge) for edge in state["transitions"]]
    rule = EdgeRule(
        kind="synthesize",
        producer="the run",
        outcome="the procedure",
        result_key=config.result_key,
        on_failure=config.on_failure,
        samples=_SAMPLES,
        inputs=config.inputs,
        return_names=config.return_keys,
        return_entry="return_keys",
    )
    return check_result_edges(
        rule,
        edges,
        data.get("handler_only_keys") or (),
        TransitionEvaluator(),
        logic_referenced_keys,
        lambda: _owned_keys(data),
    )


def expand(
    state_id: str, state: Mapping[str, Any], data: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The four states of one synthesize state, by id, the author's id first.

    Raises ``ValueError`` naming the state for a field that is not a ``SynthesizeConfig``,
    a role, a terminal state or edges that do not route the sample results
    (``kind_call.check_result_edges``).
    """
    kinds = [spec.config_field for spec in KINDS]
    config = form_config(state_id, state, "synthesize", SynthesizeConfig, kinds)
    require_failure_edge(state_id, state, "synthesize", config.on_failure)
    problem = _edge_problem(data, state, config)
    if problem is not None:
        raise ValueError(f"State '{state_id}': {problem}")
    key = config.result_key
    run, count, done = (f"{state_id}__{part}" for part in ("run", "count", "done"))
    failed = ["failed", "aborted"]
    base = {
        name: value
        for name, value in state.items()
        if name not in ("synthesize", "transitions")
    }

    compile_key = f"{key}_compile"
    return {
        state_id: {
            **base,
            "origin": ORIGIN,
            "call": {
                "target": COMPILE_TARGET,
                "inputs": {
                    "goal": config.goal,
                    "inputs": list(config.inputs),
                    "return_keys": list(config.return_keys),
                    "min_lifecycle": config.min_lifecycle,
                    # read only so that a missing input ends the call before any model call
                    **{f"input_{name}": {"var": name} for name in config.inputs},
                },
                "returns": {
                    f"{key}_graph": "procedure",
                    f"{key}_id": "procedure_id",
                    f"{key}_version": "version",
                },
                "on_failure": count,
                "result_key": compile_key,
            },
            "transitions": [
                _status_edge(
                    count, "No procedure could be obtained", 1, compile_key, failed
                ),
                _status_edge(run, "A procedure was obtained", 10, compile_key, ["ok"]),
            ],
        },
        run: {
            **silent_state(
                run, description="Run the obtained procedure", origin=ORIGIN
            ),
            "call": {
                "eval": {"graph": {"var": f"{key}_graph"}},
                "inputs": list(config.inputs),
                "returns": {name: name for name in config.return_keys},
                "max_steps": DEFAULT_SYNTHESIZE_MAX_STEPS,
                "on_failure": count,
                "result_key": f"{key}_run",
            },
            "transitions": [
                _status_edge(count, "The run is over", 1, f"{key}_run", _ENDED)
            ],
        },
        count: {
            **silent_state(
                count,
                description="Report and count the run of the procedure",
                origin=ORIGIN,
            ),
            "set": {key: _result_value(key)},
            "call": {
                "target": RECORD_RUN_TOOL,
                "inputs": {
                    "procedure_id": _text(f"{key}_id"),
                    "status": _text(f"{key}_run.status"),
                    "reason": _text(f"{key}_run.reason"),
                    "graph_digest": _text(f"{key}_run.graph_digest"),
                },
                "on_failure": done,
                "result_key": f"{key}_count",
            },
            "transitions": [
                _status_edge(done, "The run was counted", 1, f"{key}_count", _ENDED)
            ],
        },
        done: {
            **silent_state(
                done, description="Report the outcome of the procedure", origin=ORIGIN
            ),
            "clear": [
                f"{key}_{part}"
                for part in ("graph", "id", "version", "compile", "run", "count")
            ],
            "transitions": list(state["transitions"]),
        },
    }
