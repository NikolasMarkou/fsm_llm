"""What ``Agent`` knows of a pattern beyond its file: one ``PatternSpec`` per pattern.

Read a fact of a pattern through ``spec_of(envelope)``, never by ``envelope.id``: a
preset has an id of its own.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from fsm_llm.agents.constants import NATIVE_FC_HANDLER_ONLY_KEYS, ContextKeys
from fsm_llm.agents.fsm_definitions import debate
from fsm_llm.core.definitions.executable import ExecutableEnvelope

__all__ = ["REFLEXION_VARIANT", "SPECS", "PatternSpec", "is_reflexion_file", "spec_of"]

#: The variant of ``react`` that is the reflexion graph, and the option a file turns on to take it.
REFLEXION_VARIANT = "reflexion"


@dataclass(frozen=True)
class PatternSpec:
    """The facts of one pattern; the defaults are those of a pattern with none."""

    #: the keys a run writes for itself, which a caller's ``initial_context`` may not seed
    run_outputs: frozenset[str] = frozenset()
    #: keys a run starts with beyond the file's ``context_seed`` (a file's seed holds no dict)
    seed: Mapping[str, Any] = field(default_factory=dict)
    #: takes ``tools`` beside a file that claims none: its private step runs them, or the host's workers read them
    takes_tools: bool = False
    #: the host objects a run of the shipped file reads when present
    served: tuple[str, ...] = ()
    #: the keywords of ``Agent`` that are no setting and no option of the file
    keywords: tuple[str, ...] = ()
    #: those of them that reach the run as host callables
    callables: tuple[str, ...] = ()
    #: those of them a run cannot start without
    required: tuple[str, ...] = ()
    #: required by the shipped file alone: its defaults are placeholders and a preset may pin its own
    placeholders: tuple[str, ...] = ()
    #: the text variables the keywords build, from ``(extras, options)``
    texts: Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, str]] = (
        lambda extras, options: {}
    )
    #: a removed keyword (a plain ``**`` could swallow it) or an option of its base it does not take -> the refusal
    refused: Mapping[str, str] = field(default_factory=dict)
    #: the option the step ceiling is figured on, when the turns are not config iterations
    iterations: str | None = None
    #: options selected when neither a keyword nor ``options=`` gave them
    defaults: Mapping[str, Any] = field(default_factory=dict)
    #: provider-native function calling: system message, transcript seed, exempt states, and an
    #: answer that no context key stands in for
    native: bool = False
    #: an option that, when set, keeps the answer out of the output schema (a subtask's is its parent's)
    unparsed: str | None = None
    #: the key of its answer and success rules in ``pattern_judges.RULES``, ``""`` for the standard ones
    judge: str = ""


def _debate_texts(
    extras: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, str]:
    return debate.debate_texts(
        str(extras.get("proposer_persona") or debate.DEFAULT_PROPOSER_PERSONA),
        str(extras.get("critic_persona") or debate.DEFAULT_CRITIC_PERSONA),
        str(extras.get("judge_persona") or debate.DEFAULT_JUDGE_PERSONA),
        options["max_rounds"],
    )


_K = ContextKeys


def _keys(*names: str) -> frozenset[str]:
    return frozenset(names)


# Each pattern lists the context keys its run writes for itself and caller context never seeds them: never fold them into the global RUN_OUTPUT_KEYS or list a key a caller legitimately supplies.
# fmt: off
SPECS: Mapping[str, PatternSpec] = {
    "reflexion": PatternSpec(
        run_outputs=_keys(
            _K.EVALUATION_PASSED, _K.EVALUATION_SCORE, _K.EVALUATION_FEEDBACK, _K.REFLECTION,
            _K.LESSONS, _K.EPISODIC_MEMORY, _K.REFLECTION_COUNT,
        ),
        refused={
            "evaluation_fn": "reflexion takes no evaluation_fn: the evaluation is the model's own evaluate "
            "state of the graph (a graph holds no callable). Put the judgement into the task text or a "
            "tool the agent can call",
            "classification": "reflexion takes no classification option: its think state selects the "
            "tool through a typed field",
        },
    ),
    "rewoo": PatternSpec(
        run_outputs=_keys(
            _K.PLAN_BLUEPRINT, _K.EVIDENCE, _K.EVIDENCE_STATUS, _K.PLAN_CUT_OFF, _K.REWOO_TRACE,
        ),
        seed={_K.EVIDENCE: {}},
    ),
    "debate": PatternSpec(
        run_outputs=_keys(
            _K.PROPOSITION, _K.CRITIQUE, _K.COUNTER_ARGUMENT, _K.JUDGE_VERDICT,
            _K.CONSENSUS_REACHED, _K.DEBATE_ROUNDS, _K.CURRENT_ROUND,
        ),
        keywords=("proposer_persona", "critic_persona", "judge_persona"),
        texts=_debate_texts,
        iterations="max_rounds",
    ),
    "maker_checker": PatternSpec(
        run_outputs=_keys(
            _K.DRAFT_OUTPUT, _K.CHECKER_FEEDBACK, _K.CHECKER_PASSED, _K.QUALITY_SCORE,
            _K.REVISION_COUNT, _K.PREVIOUS_DRAFT,
        ),
        keywords=("maker_instructions", "checker_instructions"),
        required=("maker_instructions", "checker_instructions"),
        texts=lambda extras, options: {
            name: str(extras[name]) for name in ("maker_instructions", "checker_instructions")
        },
        # the revision-cap variant is how `maker_checker` always ran
        defaults={"cap": True},
    ),
    "evaluator_optimizer": PatternSpec(
        run_outputs=_keys(
            _K.GENERATED_OUTPUT, _K.EVALUATION_PASSED, _K.EVALUATION_RESULT, _K.EVALUATION_SCORE,
            _K.EVALUATION_FEEDBACK, _K.REFINEMENT_FEEDBACK, _K.REFINEMENT_COUNT,
            _K.PREVIOUS_OUTPUT,
        ),
        refused={
            "evaluation_fn": "evaluator_optimizer takes no evaluation_fn: register the function as a tool "
            "and name it, Agent('evaluator_optimizer', tools=registry, evaluator='NAME') (agents.host_tools)"
        },
    ),
    "plan_execute": PatternSpec(
        run_outputs=_keys(
            _K.PLAN_STEPS, _K.CURRENT_STEP_INDEX, _K.STEP_RESULTS, _K.STEP_RESULT,
            _K.ALL_STEPS_COMPLETE, _K.STEP_FAILED, _K.CURRENT_STEP_DESCRIPTION,
            _K.PREVIOUS_PLAN_STEPS,
        ),
        takes_tools=True,
    ),
    "prompt_chain": PatternSpec(
        run_outputs=_keys(
            _K.CHAIN_STEP_INDEX, _K.CHAIN_STEP_RESULT, _K.CHAIN_RESULTS, _K.GATE_PASSED,
        ),
        keywords=("chain",),
        placeholders=("chain",),
        # the three iterations per step that `derived_options` sets
        iterations="max_iterations",
        judge="prompt_chain",
    ),
    "orchestrator": PatternSpec(
        run_outputs=_keys(
            _K.SUBTASKS, _K.WORKER_RESULTS, _K.SKIPPED_SUBTASKS, _K.ALL_COLLECTED,
        ),
        takes_tools=True,
        served=("worker_factory",),
        keywords=("worker_factory",),
        callables=("worker_factory",),
    ),
    "adapt": PatternSpec(
        run_outputs=_keys(
            # decides how subtasks run and whether the run succeeds (AND/OR)
            _K.ATTEMPT_RESULT, _K.ATTEMPT_SUCCEEDED, _K.SUBTASKS, _K.SUBTASK_RESULTS,
            _K.CURRENT_DEPTH, _K.OPERATOR,
        ),
        takes_tools=True,
        unparsed="depth",
        judge="adapt",
    ),
    "self_consistency": PatternSpec(
        run_outputs=_keys(_K.SAMPLES, _K.AGGREGATED_ANSWER),
        keywords=("aggregation_fn", "num_samples"),
        callables=("aggregation_fn",),
    ),
    "swarm": PatternSpec(
        run_outputs=_keys(
            "handoff", "swarm_agent", "swarm_answer", "swarm_call", "swarm_context",
            "swarm_done_hops", "swarm_hops", "swarm_message", "swarm_next", "swarm_previous",
        )
    ),
    # `tool_calls` is the list `select` reads: a seeded value is a set key (skip-if-set), so the
    # think extraction would be skipped and the caller's calls would run with no model choice
    "parallel_react": PatternSpec(run_outputs=_keys(_K.TOOL_CALLS)),
    # the result keys of the three llm states and the keys the native primitives write
    "native_fc": PatternSpec(
        run_outputs=frozenset(NATIVE_FC_HANDLER_ONLY_KEYS),
        # the standing instructions of the system message, read at run time
        keywords=("system_policy",),
        native=True,
        judge="native_fc",
    ),
}
# fmt: on

_PLAIN = PatternSpec()


def is_reflexion_file(envelope: ExecutableEnvelope) -> bool:
    """True when *envelope* runs the reflexion graph: ``reflexion`` or a preset over it.

    Its ``reflexion`` option is on by default and its template has the variant.
    """
    body = envelope.body
    return (
        REFLEXION_VARIANT in body.variants
        and body.options.get(REFLEXION_VARIANT) is True
    )


def spec_of(envelope: ExecutableEnvelope) -> PatternSpec:
    """The ``PatternSpec`` of the pattern *envelope* runs. Pure, never raises.

    Found by the name of the file's template (``<name>_graph``, which a preset has from
    its base), by the variant for a file that runs reflexion, and by the document's id
    for a file with no such template; any other file gets the empty spec.
    """
    if is_reflexion_file(envelope):
        return SPECS[REFLEXION_VARIANT]
    fsm = envelope.body.fsm
    header = fsm.get("template") if isinstance(fsm, Mapping) else None
    name = header.get("id") if isinstance(header, Mapping) else None
    if isinstance(name, str) and name.endswith("_graph"):
        return SPECS.get(name.removesuffix("_graph"), _PLAIN)
    return SPECS.get(envelope.id, _PLAIN)


# The rules of `patterns/maker_checker.json` (a JSON file holds no comment, so they live here):
# No early budget: the flag the `check` edge reads counts the turns before this check, so forcing one turn early skips a real check round.
# Checks are counted on state entry (`visits.check`), never by an extraction: a checker that returns null still counts and the cap edge reads that count.
# Re-judge every round; never clear the draft without the `previous_draft` stash (the revise prompt reads it) or anything the forced pass wrote on entry to `check`.
# The judged draft ships: a forced `revise` arrival keeps `draft_output`, so nothing unjudged replaces the reviewed draft.
# The budget's forced pass lands only after a check turn, on the arrival of the following `revise`; no budget edge that skips it and no forcing on entry to `check`.
# `iteration_count` is the length of the mark list `check_turns` taken twice, never `2 * visits.check`: JsonLogic arithmetic gives a float and the prompt shows it.
