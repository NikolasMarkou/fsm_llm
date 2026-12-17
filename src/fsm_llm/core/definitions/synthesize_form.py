"""
The ``synthesize`` derived form: a state that holds a ``synthesize`` field is expanded, before
the definition is validated, into ``call`` states of the language.

A state ``S`` with ``{"synthesize": {...}, "transitions": T}`` becomes four states:

- ``S`` applies the executable ``synthesis.compile`` (``fsm_llm.synthesis`` serves it) with the
  author's goal and key names; the graph it returns, its digest and its version go to the
  keys ``<result_key>_graph``, ``_id`` and ``_version``; no state between this one and the
  evaluation extracts anything.
- ``S__run`` evaluates that graph (``call.eval``, an empty allow-list) with the declared inputs
  and merges the declared return keys. The resolver that serves ``synthesis.compile`` is asked
  whether the value may run (``engine/api/eval_run.py``).
- ``S__count`` is reached from both: it writes ``{status, procedure_id, version, reason}`` to the
  author's ``result_key`` on arrival (``set``) and applies the tool ``synthesis_record_run`` (the
  run count of the library).
- ``S__done`` drops every key the form wrote for itself (``clear``), so only the author's
  ``result_key`` and the return keys stay in the host's context and prompts, and carries the
  author's transitions ``T`` unchanged.

Core names the executable and the tool and imports nothing of ``fsm_llm.synthesis``. An ``API``
runs such a definition with a resolver and a tool source that serve both names.

Interface contract (callers: ``FSMDefinition`` and ``core.loaders.expand_if_template``):

- ``holds_synthesize(data) -> bool``: whether *data* is a definition dict with such a state.
- ``procedure_id_key(run_result_key) -> str``: the context key that holds the digest of the
  procedure a run state evaluates, from that state's ``result_key``.
- ``expand_synthesize_states(data) -> dict``: *data* itself when it holds none (same object),
  else a new dict with the expanded states; *data* is
  never mutated. Raises ``ValueError`` naming the state for a field that is not a
  ``SynthesizeConfig``, a role, a terminal state, edges that do not route the four sample
  results (``kind_call.check_result_edges``), or an emitted id the definition already uses.
  Idempotent: an expanded dict holds no ``synthesize`` field.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fsm_llm.constants import DEFAULT_COMPLETION_RESULT_KEY
from fsm_llm.core.kind_call import EdgeRule, check_result_edges
from fsm_llm.core.state_kinds import KINDS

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
#: The form fields of a raw state that own a result key, with the key each defaults to.
_RESULT_DEFAULTS = {
    "synthesize": DEFAULT_SYNTHESIS_RESULT_KEY,
    "llm": DEFAULT_COMPLETION_RESULT_KEY,
    **{
        spec.config_field: spec.default_result_key
        for spec in KINDS
        if spec.config_field and spec.default_result_key
    },
}


def procedure_id_key(run_result_key: str) -> str:
    """The key of the procedure digest beside the run record key *run_result_key*."""
    return run_result_key.removesuffix("_run") + "_id"


def holds_synthesize(data: object) -> bool:
    """Whether *data* is a definition dict with at least one ``synthesize`` state."""
    states = data.get("states") if isinstance(data, Mapping) else None
    return isinstance(states, Mapping) and any(
        isinstance(state, Mapping) and state.get("synthesize") is not None
        for state in states.values()
    )


def _edge(target: str, text: str, priority: int, key: str, statuses: list[str]) -> dict[str, Any]:  # fmt: skip
    return {
        "target_state": target,
        "description": text,
        "priority": priority,
        "conditions": [
            {
                "description": text,
                "requires_context_keys": [key],
                "logic": {"in": [{"var": f"{key}.status"}, statuses]},
            }
        ],
    }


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


def _config_of(state_id: str, state: Mapping[str, Any]) -> SynthesizeConfig:
    """The checked config of the raw *state*, or the refusal of the form."""
    try:
        config = SynthesizeConfig.model_validate(state["synthesize"])
    except ValueError as error:
        raise ValueError(f"State '{state_id}': {error}") from error
    if state.get("role") is not None:
        raise ValueError(f"State '{state_id}': a synthesize state cannot wear a role")
    for field in (spec.config_field for spec in KINDS if spec.config_field):
        if state.get(field) is not None:
            raise ValueError(
                f"State '{state_id}': a synthesize state cannot also declare {field}"
            )
    for field in (
        "extraction_instructions",
        "required_context_keys",
        "field_extractions",
        "classification_extractions",
    ):
        if state.get(field):
            raise ValueError(
                f"State '{state_id}': a synthesize state cannot also declare {field}"
            )
    edges = state.get("transitions")
    if not edges:
        raise ValueError(f"State '{state_id}': a synthesize state cannot be terminal")
    targets = {e.get("target_state") for e in edges if isinstance(e, Mapping)}
    if config.on_failure not in targets:
        raise ValueError(
            f"State '{state_id}': synthesize on_failure {config.on_failure!r} is not the "
            "target of any of its transitions"
        )
    return config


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


def _emitted(
    state_id: str, state: Mapping[str, Any], config: SynthesizeConfig
) -> dict[str, dict[str, Any]]:
    """The four states of one synthesize state, by id, the author's id first."""
    key = config.result_key
    run, count, done = (f"{state_id}__{part}" for part in ("run", "count", "done"))
    failed = ["failed", "aborted"]
    base = {
        name: value
        for name, value in state.items()
        if name not in ("synthesize", "transitions")
    }

    def silent(sid: str, text: str) -> dict[str, Any]:
        return {
            "id": sid,
            "description": text,
            "purpose": text,
            "origin": ORIGIN,
            "response_instructions": "",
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
                _edge(count, "No procedure could be obtained", 1, compile_key, failed),
                _edge(run, "A procedure was obtained", 10, compile_key, ["ok"]),
            ],
        },
        run: {
            **silent(run, "Run the obtained procedure"),
            "call": {
                "eval": {"graph": {"var": f"{key}_graph"}},
                "inputs": list(config.inputs),
                "returns": {name: name for name in config.return_keys},
                "max_steps": DEFAULT_SYNTHESIZE_MAX_STEPS,
                "on_failure": count,
                "result_key": f"{key}_run",
            },
            "transitions": [_edge(count, "The run is over", 1, f"{key}_run", _ENDED)],
        },
        count: {
            **silent(count, "Report and count the run of the procedure"),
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
                _edge(done, "The run was counted", 1, f"{key}_count", _ENDED)
            ],
        },
        done: {
            **silent(done, "Report the outcome of the procedure"),
            "clear": [
                f"{key}_{part}"
                for part in ("graph", "id", "version", "compile", "run", "count")
            ],
            "transitions": list(state["transitions"]),
        },
    }


def expand_synthesize_states(data: dict[str, Any]) -> dict[str, Any]:
    """*data* with every ``synthesize`` state expanded (see the module docstring)."""
    if not holds_synthesize(data):
        return data
    states: dict[str, Any] = {}
    for state_id, state in data["states"].items():
        if not isinstance(state, Mapping) or state.get("synthesize") is None:
            emitted = {state_id: state}
        else:
            config = _config_of(state_id, state)
            problem = _edge_problem(data, state, config)
            if problem is not None:
                raise ValueError(f"State '{state_id}': {problem}")
            emitted = _emitted(state_id, state, config)
        for new_id in emitted:
            if new_id in states or (new_id != state_id and new_id in data["states"]):
                raise ValueError(
                    f"State '{state_id}': the synthesize form needs the state id "
                    f"{new_id!r}, which the definition already uses"
                )
        states.update(emitted)
    return {**data, "states": states}
