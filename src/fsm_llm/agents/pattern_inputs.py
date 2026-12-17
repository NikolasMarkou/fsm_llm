"""Turn a pattern envelope and an agent's state into one instantiated FSM.

``Agent`` and the builder wrappers share ``pattern_fsm``, so the FSM a run uses and the FSM a
builder returns cannot drift. The envelope is a template: the agent supplies the VARIANTS
(``approval`` from its HITL predicate, never from an option), the caller's OPTIONS (a boolean option
with the name of a variant selects it) and the DERIVED inputs, which are the agent's own and which
a caller may not give.

Interface contract: ``pattern_fsm(envelope, *, tools, task_description="", approval=False,
options=None, output_schema=None, context_keys=(), variables=None, reflect_every_n=None) -> dict``: the instantiated FSM
as a fresh dict (key order is the template's).

- ``tools`` is the run's ``ToolRegistry`` (``None`` for a pattern with no tools),
  ``task_description`` only the retrieval query of a semantic registry, ``approval`` selects the
  ``approval`` variant, ``options`` are the caller's, ``output_schema`` the config's output model,
  ``context_keys`` the caller's prompt keys (names only, ``caller_prompt_keys``) and ``variables``
  the agent's own extra text variables, merged after the derived ones.
- Five variants are derived, when the file declares them: ``without_tools`` for a run whose registry
  is ``None`` or empty (a graph template that declares it is built so, with ``tools`` ``[]``; one
  that does not raises ``AgentError``), ``structured`` for a run with an ``output_schema``,
  ``reflect`` for a run with ``reflect_every_n`` (the setting, also the derived option of that name) and
  ``memory`` for a file that takes a memory store (``auto_memory_steps.is_memory_file``) and ``verify`` for a file that
  takes a verifier (``verify_steps.is_verify_file``).
- Derived, filled for the names the envelope declares: the options ``context_keys`` (the file's lead
  keys, then the caller's), ``schema_field_names``, ``tool_intents`` (with the ``classification``
  variant), ``tool_targets`` (the tool names) and ``tools`` (a graph: ``pattern_tools.tool_options``); the text variables
  ``think_instructions``, ``batch_instructions``, ``plan_instructions``, ``step_instructions``,
  ``step_result_instructions``, ``plan_steps_instructions`` and ``replan_steps_instructions`` (the
  tool sections of the ReAct, REWOO and Plan-and-Execute prompts) and ``context_names`` (the key
  names, quoted, as the field prompts print them). A chain template (it declares ``chain_states``)
  also gets ``chain_states``, ``chain_gates`` and ``chain_output`` from ``steps``, with the step
  texts put in after the expansion (``pattern_chain``).
- Raises ``AgentError`` for an option named ``approval`` or like a derived input, ``ValueError`` for
  a context key that is ``agent_trace`` or internal-prefixed and ``InstantiationError`` for what the
  envelope refuses.

The per-pattern tables of ``agents.agent.Agent`` (plan f2de25c6 steps 3 and 4) live here too:

- ``pattern_of(envelope) -> str``: the pattern id every table below is read by. A preset runs under
  the rules of the pattern it extends: never read a table by ``envelope.id``.
- ``PATTERN_RUN_OUTPUTS``: pattern id -> the context keys the run writes for itself, which a caller's
  ``initial_context`` may not seed (the ``_run_output_keys`` of the class the file replaced).
- ``PATTERN_SEED_EXTRAS``: pattern id -> the keys a run starts with beyond the file's ``context_seed``
  (a value the file cannot hold, such as an empty dict).
- ``pattern_keywords(envelope, keywords, given) -> (options, extras)``: the keywords an ``Agent``
  was given besides its settings. A name the file declares as an option is an option (an integer
  option with a ``minimum`` is checked with ``require_int_limit``, so a bool, a float and a huge int are
  ``AgentError``); the others are the pattern's own (``extra_texts``, ``extra_callables``); an unknown
  name is a ``TypeError``, a required one that is missing a ``TypeError``, a name given both as a
  keyword and in ``options=`` an ``AgentError``.
- ``memory_keywords(envelope)``: the keywords a file that takes a memory store asks of an ``Agent`` (``memory`` and
  ``enable_respond``); ``extra_callables`` carries the store.
- ``pattern_iterations(envelope, options, default) -> int``: the iterations the step ceiling of a run is
  figured on: *default* (the config's ``max_iterations``) except for ``debate``, whose turns are rounds
  (its ``max_rounds``).
- ``extra_texts(envelope, extras, options) -> dict[str, str]`` and ``extra_callables(envelope,
  extras) -> dict[str, Any]``: the text variables the file declares beyond the derived ones (``debate``:
  the three personas; ``maker_checker``: the two instruction texts) and the host callables it names
  (``orchestrator``: ``worker_factory``).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from typing import Any, cast

from fsm_llm.agents.auto_memory_steps import (
    MEMORY_CALLABLE,
    MEMORY_VARIANT,
    is_memory_file,
)
from fsm_llm.agents.constants import (
    NATIVE_FC_HANDLER_ONLY_KEYS,
    ContextKeys,
    ErrorMessages,
)
from fsm_llm.agents.fsm_definitions._loop import (
    _schema_field_names,
    loop_field_context_keys,
)
from fsm_llm.agents.fsm_definitions.debate import (
    DEFAULT_CRITIC_PERSONA,
    DEFAULT_JUDGE_PERSONA,
    DEFAULT_PROPOSER_PERSONA,
    debate_texts,
)
from fsm_llm.agents.fsm_definitions.maker_checker import maker_checker_texts
from fsm_llm.agents.host_tools import applies_host_tools
from fsm_llm.agents.pattern_chain import (
    CHAIN_DERIVED_OPTIONS,
    chain_instance,
    chain_options,
)
from fsm_llm.agents.pattern_tools import tool_options, tool_targets
from fsm_llm.agents.prompts import (
    build_execute_step_instructions,
    build_parallel_think_instructions,
    build_plan_steps_instructions,
    build_rewoo_plan_field_instructions,
    build_think_extraction_instructions,
)
from fsm_llm.agents.self_consistency_steps import sample_temperatures
from fsm_llm.agents.tools import has_tools
from fsm_llm.agents.verify_steps import (
    MEMORY_VERIFY_VARIANT,
    VERIFY_VARIANT,
    is_verify_file,
)
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import ExecutableEnvelope
from fsm_llm.core.definitions.executable_instance import instantiate_body
from fsm_llm.core.definitions.executable_pattern import (
    MAX_OPTION_ITEMS,
    PatternBodyError,
    check_option,
)
from fsm_llm.tools import ToolRegistry, require_int_limit

__all__ = [
    "APPROVAL_VARIANT",
    "DERIVED_OPTIONS",
    "OPTIONAL_TOOLS",
    "PATTERN_RUN_OUTPUTS",
    "PATTERN_SEED_EXTRAS",
    "REFLECT_VARIANT",
    "STRUCTURED_VARIANT",
    "TOOLLESS_VARIANT",
    "RESPOND_KEYWORD",
    "derived_options",
    "extra_callables",
    "memory_keywords",
    "extra_texts",
    "pattern_fsm",
    "pattern_iterations",
    "pattern_keywords",
    "pattern_of",
    "refuse_reserved_options",
    "resolved_options",
    "takes_tools",
]

#: The one variant the agent selects from its HITL predicate; no option may carry its name.
APPROVAL_VARIANT = "approval"

#: The options the agent fills itself (a caller cannot give them).
DERIVED_OPTIONS = frozenset(
    {
        "context_keys",
        "schema_field_names",
        "tool_intents",
        "tool_targets",
        "tools",
        "reflect_every_n",
        *CHAIN_DERIVED_OPTIONS,
    }
)

#: The variant a run with an ``output_schema`` selects when the file declares it (a graph pattern: the
#: engine enforces the structured response format only on a TERMINAL state, so the variant makes
#: ``conclude`` terminal; plan b6b24aef step 4, D-013). Never a caller's option.
STRUCTURED_VARIANT = "structured"

#: The variant a run with the ``reflect_every_n`` setting selects when the file declares it (the option of that
#: name is the setting, filled by ``graph_options``): the ``set`` of ``think`` writes the reflection note to
#: ``agent_feedback`` every that many think turns. Never a caller's option.
# DECISION plan-2026-09-29T103145-06a5ec0a/D-046: the note goes to `agent_feedback`. Do NOT append it to
# `observations`: the executor sets `observation_count` from that list, and the conclude edge's evidence
# guard (c1d5bfbc D-008) must count real tool results only. Pending feedback is kept ahead of the note, and
# a note that is still pending is NOT written again (the `reflect` patch of `react.json` holds both rules).
REFLECT_VARIANT = "reflect"

#: The variant a run with no tools (``None`` or an empty registry) selects when the file declares it.
TOOLLESS_VARIANT = "without_tools"

#: The text variables built from the run's tools (the tool section of a prompt), by variable name,
#: in the order the builders called them.
_TOOL_TEXTS: dict[str, Callable[..., str]] = {
    "think_instructions": build_think_extraction_instructions,
    "batch_instructions": build_parallel_think_instructions,
    "plan_instructions": build_rewoo_plan_field_instructions,
    "step_instructions": build_execute_step_instructions,
    "step_result_instructions": partial(
        build_execute_step_instructions, step_result=True
    ),
    "plan_steps_instructions": build_plan_steps_instructions,
    "replan_steps_instructions": partial(build_plan_steps_instructions, replan=True),
}
_KEYS_TEXT = "context_names"
#: The variables of a pattern file that a standalone ``Agent`` fills itself. A pattern whose
#: file declares any other variable (``debate``, ``maker_checker``, ``native_fc``, ``orchestrator``)
#: has keywords of its own that build those texts: a PRESET over it raises
#: ``InstantiationError`` at run time (read by ``meta.builders.executables.agent_bases``).
DERIVED_VARIABLES = frozenset({*_TOOL_TEXTS, _KEYS_TEXT})


_K = ContextKeys

# DECISION plan-2026-09-29T103145-06a5ec0a/D-052 (moved here from the deleted base class, plan f2de25c6 step
# 7.2): each pattern lists the context keys its run writes for itself (answer, draft, verdict, success and progress keys). Caller context and hand-offs
# never seed them: core skips an extraction while the key is set, so a forged `draft_output` or
# `generated_output` shipped as a successful answer with no work done. Do NOT fold these into the global
# RUN_OUTPUT_KEYS (a pattern's run output can be a legitimate input of another pattern) and do NOT list a
# key a caller legitimately supplies (task, domain hints). This table replaces the `_run_output_keys`
# class attributes of the pattern classes (they read it).
PATTERN_RUN_OUTPUTS: Mapping[str, frozenset[str]] = {
    "reflexion": frozenset(
        {
            _K.EVALUATION_PASSED,
            _K.EVALUATION_SCORE,
            _K.EVALUATION_FEEDBACK,
            _K.REFLECTION,
            _K.LESSONS,
            _K.EPISODIC_MEMORY,
            _K.REFLECTION_COUNT,
        }
    ),
    "rewoo": frozenset(
        {
            _K.PLAN_BLUEPRINT,
            _K.EVIDENCE,
            _K.EVIDENCE_STATUS,
            _K.PLAN_CUT_OFF,
            _K.REWOO_TRACE,
        }
    ),
    "debate": frozenset(
        {
            _K.PROPOSITION,
            _K.CRITIQUE,
            _K.COUNTER_ARGUMENT,
            _K.JUDGE_VERDICT,
            _K.CONSENSUS_REACHED,
            _K.DEBATE_ROUNDS,
            _K.CURRENT_ROUND,
        }
    ),
    "maker_checker": frozenset(
        {
            _K.DRAFT_OUTPUT,
            _K.CHECKER_FEEDBACK,
            _K.CHECKER_PASSED,
            _K.QUALITY_SCORE,
            _K.REVISION_COUNT,
            _K.PREVIOUS_DRAFT,
        }
    ),
    "evaluator_optimizer": frozenset(
        {
            _K.GENERATED_OUTPUT,
            _K.EVALUATION_PASSED,
            _K.EVALUATION_RESULT,
            _K.EVALUATION_SCORE,
            _K.EVALUATION_FEEDBACK,
            _K.REFINEMENT_FEEDBACK,
            _K.REFINEMENT_COUNT,
            _K.PREVIOUS_OUTPUT,
        }
    ),
    "plan_execute": frozenset(
        {
            _K.PLAN_STEPS,
            _K.CURRENT_STEP_INDEX,
            _K.STEP_RESULTS,
            _K.STEP_RESULT,
            _K.ALL_STEPS_COMPLETE,
            _K.STEP_FAILED,
            _K.CURRENT_STEP_DESCRIPTION,
            _K.PREVIOUS_PLAN_STEPS,
        }
    ),
    "prompt_chain": frozenset(
        {
            _K.CHAIN_STEP_INDEX,
            _K.CHAIN_STEP_RESULT,
            _K.CHAIN_RESULTS,
            _K.GATE_PASSED,
        }
    ),
    "orchestrator": frozenset(
        {
            _K.SUBTASKS,
            _K.WORKER_RESULTS,
            _K.SKIPPED_SUBTASKS,
            _K.ALL_COLLECTED,
        }
    ),
    "adapt": frozenset(
        {
            _K.ATTEMPT_RESULT,
            _K.ATTEMPT_SUCCEEDED,
            _K.SUBTASKS,
            _K.SUBTASK_RESULTS,
            _K.CURRENT_DEPTH,
            # decides how subtasks run and whether the run succeeds (AND/OR)
            _K.OPERATOR,
        }
    ),
    "self_consistency": frozenset({_K.SAMPLES, _K.AGGREGATED_ANSWER}),
    "swarm": frozenset(
        {
            "handoff",
            "swarm_agent",
            "swarm_answer",
            "swarm_call",
            "swarm_context",
            "swarm_done_hops",
            "swarm_hops",
            "swarm_message",
            "swarm_next",
            "swarm_previous",
        }
    ),
    # `tool_calls` is the list `select` reads: a seeded value is a set key (skip-if-set), so the
    # think extraction would be skipped and the caller's calls would run with no model choice
    "parallel_react": frozenset({_K.TOOL_CALLS}),
    # the result keys of the three llm states and the keys the native primitives write (a caller seeds none)
    "native_fc": frozenset(NATIVE_FC_HANDLER_ONLY_KEYS),
}

#: The patterns that take a tool registry beside a file that claims none (``requires.tools`` ``none``):
#: ``plan_execute`` runs the step's tool and has a toolless variant; ``orchestrator`` and ``adapt`` store it
#: for the host's workers and never advertise or run it. A file that applies host tools by name
#: (``host_tools.applies_host_tools``) takes one too (``takes_tools``).
OPTIONAL_TOOLS = frozenset({"plan_execute", "orchestrator", "adapt"})


def pattern_of(envelope: ExecutableEnvelope) -> str:
    """The pattern whose rules *envelope* runs under: the name of its template (``<name>_graph``,
    which a preset has from its base), and the document's own id for a file with no such template."""
    fsm = envelope.body.fsm
    header = fsm.get("template") if isinstance(fsm, Mapping) else None
    template = header.get("id") if isinstance(header, Mapping) else None
    if isinstance(template, str) and template.endswith("_graph"):
        return template.removesuffix("_graph")
    return envelope.id


def takes_tools(envelope: ExecutableEnvelope) -> bool:
    """Whether a file takes a ``tools`` registry: it claims tools, reads them in a private step
    (``OPTIONAL_TOOLS``) or applies host tools by name."""
    return (
        envelope.requires.tools != "none"
        or pattern_of(envelope) in OPTIONAL_TOOLS
        or applies_host_tools(envelope)
    )


#: Keys a run starts with beyond the file's ``context_seed`` (a seed value of a file is a scalar or a
#: list: ``rewoo``'s evidence store is a dict).
PATTERN_SEED_EXTRAS: Mapping[str, Mapping[str, Any]] = {"rewoo": {_K.EVIDENCE: {}}}

#: The keywords of ``Agent`` that are no setting and no option of the file, by pattern id: the text
#: variables, the host callables, and which of them a run cannot start without.
_TEXT_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    "debate": ("proposer_persona", "critic_persona", "judge_persona"),
    "maker_checker": ("maker_instructions", "checker_instructions"),
    # the standing instructions of the system message: read at run time, so no text variable is built from it here
    "native_fc": ("system_policy",),
}
_CALLABLE_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    "orchestrator": ("worker_factory",),
    "self_consistency": ("aggregation_fn",),
}
#: The other keywords a pattern takes: the chain of ``prompt_chain`` (its options are derived from it) and
#: the sample count of ``self_consistency`` (its ``temperatures`` are derived from it).
_DERIVING_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    "prompt_chain": ("chain",),
    "self_consistency": ("num_samples",),
}
_REQUIRED_KEYWORDS: Mapping[str, tuple[str, ...]] = {
    "maker_checker": ("maker_instructions", "checker_instructions"),
}
#: The keywords the SHIPPED file alone cannot start without, by its id: its defaults are placeholders,
#: and a preset or a copy may pin its own (the ``steps`` of a chain).
_PLACEHOLDER_KEYWORDS: Mapping[str, tuple[str, ...]] = {"prompt_chain": ("chain",)}
#: A pattern whose turns are not config iterations: its step ceiling is figured on this option (``debate``:
#: its rounds; ``prompt_chain``: the three iterations per step ``derived_options`` sets).
_ITERATION_OPTION: Mapping[str, str] = {
    "debate": "max_rounds",
    "prompt_chain": "max_iterations",
}
#: An option an ``Agent`` of the pattern selects when neither keyword nor ``options=`` gave it: the
#: revision-cap variant is how ``maker_checker`` always ran.
_OPTION_DEFAULTS: Mapping[str, Mapping[str, Any]] = {"maker_checker": {"cap": True}}


#: The keyword of ``Agent`` that registers the ``respond`` tool for a file that takes the memory steps (the
#: preset ``auto_memory``): on by default, as the class it replaced did.
RESPOND_KEYWORD = "enable_respond"


def memory_keywords(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The keywords of ``Agent`` a file that takes a memory store asks for: the store (``memory``) and
    ``enable_respond`` (``()`` for any other file)."""
    return (MEMORY_CALLABLE, RESPOND_KEYWORD) if is_memory_file(envelope) else ()


def refuse_reserved_options(
    envelope: ExecutableEnvelope, given: Mapping[str, Any]
) -> None:
    """Raise ``AgentError`` for an option named ``approval`` (declared or given) or like a derived input."""
    declared = envelope.body.options_schema.properties
    if APPROVAL_VARIANT in declared or APPROVAL_VARIANT in given:
        raise AgentError(
            f"an option named {APPROVAL_VARIANT!r} is refused: the approval variant is "
            "selected by the agent's HITL predicate, never by an option"
        )
    if owned := sorted(DERIVED_OPTIONS & set(given)):
        raise AgentError(f"options {owned} are filled by the agent, not given")


def resolved_options(
    envelope: ExecutableEnvelope,
    given: Mapping[str, Any],
    *,
    config_named: Collection[str] = (),
) -> dict[str, Any]:
    """The options of ONE agent: *given* checked against the schema, then the file's default of every
    other declared option that has one.

    This is the one mapping the primitives and ``pattern_fsm`` read, so a default written in a file or a
    preset is the value everywhere, not only in the FSM expressions. Left out: the derived options
    (``DERIVED_OPTIONS``, filled per run by ``pattern_fsm``) and the defaults of the *config_named*
    options, whose value lives in the agent's config, where the host's explicit field beats the file's
    default. A given option is always kept; one with neither value nor default is absent (the
    instantiation names it at run start). Raises ``AgentError`` naming the option, never its value, for
    a name the file does not declare or a value its schema refuses.
    """
    properties = envelope.body.options_schema.properties
    if unknown := sorted(n for n in given if n not in properties):
        raise AgentError(
            f"pattern {envelope.id!r} declares no option(s) {[str(n)[:60] for n in unknown[:5]]}"
        )
    out: dict[str, Any] = {}
    try:
        for name, value in given.items():
            out[name] = check_option(name, properties[name], value)
        for name, default in envelope.body.options.items():
            if (
                name in properties
                and name not in out
                and name not in DERIVED_OPTIONS
                and name not in config_named
            ):
                out[name] = check_option(name, properties[name], default)
    except PatternBodyError as error:
        raise AgentError(f"pattern {envelope.id!r}: {error}") from None
    return out


def file_callables(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The host callables a file names in its own ``requires.callables`` beyond ``tools`` and the keywords the
    tables above already carry: a user file that needs a host object takes it by that name,
    the way ``PatternExecutable`` hands the objects of a run (``()`` for a shipped file)."""
    handled = {
        *_TEXT_KEYWORDS.get(pattern_of(envelope), ()),
        *_CALLABLE_KEYWORDS.get(pattern_of(envelope), ()),
        *_DERIVING_KEYWORDS.get(pattern_of(envelope), ()),
    }
    return tuple(
        n for n in envelope.requires.callables if n != "tools" and n not in handled
    )


def pattern_keywords(
    envelope: ExecutableEnvelope, keywords: Mapping[str, Any], given: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``(options, extras)`` of an ``Agent`` from its keywords and its ``options=`` (see the module text)."""
    properties = envelope.body.options_schema.properties
    extras = {k: v for k, v in keywords.items() if k not in properties}
    allowed = (
        *_TEXT_KEYWORDS.get(pattern_of(envelope), ()),
        *_CALLABLE_KEYWORDS.get(pattern_of(envelope), ()),
        *_DERIVING_KEYWORDS.get(pattern_of(envelope), ()),
        *file_callables(envelope),
        *memory_keywords(envelope),
    )
    # a removed keyword that a plain `**` could swallow is refused by name, never dropped
    if pattern_of(envelope) == "reflexion" and "evaluation_fn" in extras:
        raise AgentError(
            "reflexion takes no evaluation_fn: the evaluation is the model's own evaluate state of the "
            "graph (a graph holds no callable). Put the judgement into the task text or a tool the "
            "agent can call"
        )
    if pattern_of(envelope) == "evaluator_optimizer" and "evaluation_fn" in extras:
        raise AgentError(
            "evaluator_optimizer takes no evaluation_fn: register the function as a tool and name it, "
            "Agent('evaluator_optimizer', tools=registry, evaluator='NAME') (agents.host_tools)"
        )
    if unknown := sorted(set(extras) - set(allowed)):
        raise TypeError(
            f"Agent({envelope.id!r}) got unexpected keyword arguments {unknown}: the pattern's options "
            f"are {sorted(properties)} and its own keywords are {sorted(allowed)}"
        )
    required = (
        *_REQUIRED_KEYWORDS.get(pattern_of(envelope), ()),
        *_PLACEHOLDER_KEYWORDS.get(envelope.id, ()),
    )
    if missing := [n for n in required if n not in extras]:
        raise TypeError(f"Agent({envelope.id!r}) needs the keyword arguments {missing}")
    options = {k: v for k, v in keywords.items() if k in properties}
    for name, value in options.items():
        spec = properties[name]
        if spec.type == "integer" and spec.minimum is not None:
            options[name] = require_int_limit(name, value, minimum=int(spec.minimum))
    if both := sorted(set(options) & set(given)):
        raise AgentError(
            f"the options {both} are given both as keywords and in options="
        )
    return {
        **_OPTION_DEFAULTS.get(pattern_of(envelope), {}),
        **given,
        **options,
    }, extras


def extra_texts(
    envelope: ExecutableEnvelope, extras: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, str]:
    """The text variables the pattern's own keywords build (``{}`` for a pattern with none)."""
    if pattern_of(envelope) == "debate":
        return debate_texts(
            str(extras.get("proposer_persona") or DEFAULT_PROPOSER_PERSONA),
            str(extras.get("critic_persona") or DEFAULT_CRITIC_PERSONA),
            str(extras.get("judge_persona") or DEFAULT_JUDGE_PERSONA),
            options["max_rounds"],
        )
    if pattern_of(envelope) == "maker_checker":
        return maker_checker_texts(
            extras["maker_instructions"], extras["checker_instructions"]
        )
    return {}


def extra_callables(
    envelope: ExecutableEnvelope, extras: Mapping[str, Any]
) -> dict[str, Any]:
    """The host callables the pattern's own keywords carry (``{}`` for a pattern with none): the ones the file
    wraps as a tool and the store a memory file reads (``memory``)."""
    names = (
        *_CALLABLE_KEYWORDS.get(pattern_of(envelope), ()),
        *file_callables(envelope),
        *((MEMORY_CALLABLE,) if is_memory_file(envelope) else ()),
    )
    return {k: extras[k] for k in names if k in extras}


def derived_options(
    envelope: ExecutableEnvelope, extras: Mapping[str, Any], given: Mapping[str, Any]
) -> dict[str, Any]:
    """The options a keyword of the pattern fixes: ``chain`` gives ``steps`` and ``max_iterations`` of
    ``prompt_chain``, ``num_samples`` the ``temperatures`` of ``self_consistency`` (``{}`` for another
    pattern). ``AgentError`` for an empty chain, a sample count outside its bounds, or an option the
    keyword also fixes given by name."""
    out: dict[str, Any] = {}
    if "chain" in extras:
        if not extras["chain"]:
            raise AgentError(ErrorMessages.EMPTY_CHAIN)
        out.update(chain_options(list(extras["chain"])))
    if (count := extras.get("num_samples")) is not None:
        spec = envelope.body.options_schema.properties["temperatures"]
        count = require_int_limit("num_samples", count, minimum=1)
        if spec.maxItems is not None and count > spec.maxItems:
            raise AgentError(
                f"num_samples must be an int from 1 to {int(spec.maxItems)}, got {count}"
            )
        out["temperatures"] = sample_temperatures(count)
    if clash := sorted(set(out) & set(given)):
        raise AgentError(
            f"the options {clash} are fixed by the keyword that derives them and cannot be given too"
        )
    return out


def pattern_iterations(
    envelope: ExecutableEnvelope, options: Mapping[str, Any], default: int
) -> int:
    """The iterations a run's step ceiling is figured on (see the module text)."""
    name = _ITERATION_OPTION.get(pattern_of(envelope))
    return int(options[name]) if name is not None and name in options else default


def step_variants(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The variants a file takes for the steps of its run, whatever the caller gave: a memory store's and a verifier's."""
    memory, verify = is_memory_file(envelope), is_verify_file(envelope)
    # each of the two ends `conclude` its own way: the third one chains conclude, verify, remember
    both = memory and verify and MEMORY_VERIFY_VARIANT in envelope.body.variants
    return (
        *((MEMORY_VARIANT,) if memory else ()),
        *((VERIFY_VARIANT,) if verify else ()),
        *((MEMORY_VERIFY_VARIANT,) if both else ()),
    )


def pattern_fsm(
    envelope: ExecutableEnvelope,
    *,
    tools: ToolRegistry | None,
    task_description: str = "",
    approval: bool = False,
    options: Mapping[str, Any] | None = None,
    output_schema: type | None = None,
    context_keys: Sequence[str] = (),
    variables: Mapping[str, str] | None = None,
    reflect_every_n: int | None = None,
) -> dict[str, Any]:
    """The instantiated FSM of *envelope* for one run (see the module docstring)."""
    given = dict(options or {})
    refuse_reserved_options(envelope, given)
    body = envelope.body
    declared = body.options_schema.properties
    variants = [APPROVAL_VARIANT] if approval else []
    variants += [
        name
        for name in body.variants
        if name != APPROVAL_VARIANT and name in declared and given.get(name) is True
    ]
    if TOOLLESS_VARIANT in body.variants and not has_tools(tools):
        variants.append(TOOLLESS_VARIANT)
    if STRUCTURED_VARIANT in body.variants and output_schema is not None:
        variants.append(STRUCTURED_VARIANT)
    if REFLECT_VARIANT in body.variants and reflect_every_n:
        variants.append(REFLECT_VARIANT)
    variants += step_variants(envelope)
    texts: dict[str, str] = {}
    for name, build in _TOOL_TEXTS.items():
        if name in envelope.variables:
            # first, as the builders did: an unusable registry fails before a bad key does
            texts[name] = build(tools, task_description=task_description)
    values = dict(given)
    if "context_keys" in declared:
        # the file's default of this option holds its lead keys (react: agent_feedback;
        # reflexion adds episodic_memory), the caller's keys follow
        lead = cast(
            "Sequence[str]",
            body.options.get("context_keys", (ContextKeys.AGENT_FEEDBACK,)),
        )
        keys = loop_field_context_keys((*lead, *context_keys))
        # the one cap a caller reaches through `initial_context`: name it, not the derived option
        cap = declared["context_keys"].maxItems or MAX_OPTION_ITEMS
        if len(keys) > cap:
            own = len(loop_field_context_keys(lead))
            raise AgentError(
                f"initial_context has too many keys for pattern {envelope.id!r}: its prompts "
                f"can list at most {cap - own} caller keys, got {len(keys) - own}"
            )
        values["context_keys"] = keys
        if (
            _KEYS_TEXT in envelope.variables
        ):  # the field prompts name the keys they read
            texts[_KEYS_TEXT] = ", ".join(repr(key) for key in keys)
    if "schema_field_names" in declared:
        values["schema_field_names"] = _schema_field_names(output_schema)
    if reflect_every_n and REFLECT_VARIANT in body.variants:
        values["reflect_every_n"] = reflect_every_n
    if "tools" in declared:
        # a graph pattern reads its tool calls from this option (plan b6b24aef): the option is the
        # run's registry read by `pattern_tools.tool_options`, never a caller's value
        # ... except for a template that declares `without_tools`: it is built with none (its variant is selected above)
        values["tools"] = tool_options(
            tools, allow_empty=TOOLLESS_VARIANT in body.variants
        )
    if "tool_targets" in declared:
        # the closed list a `parallel` state chooses its calls from (parallel_react)
        values["tool_targets"] = tool_targets(tools)
    if "tool_intents" in declared and "classification" in variants:
        if tools is None:
            raise AgentError("the classification variant needs the run's tools")
        values["tool_intents"] = tools.to_classification_schema()["intents"]
    restore: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    if CHAIN_DERIVED_OPTIONS[0] in declared:
        # the records of the chain, with placeholders for the operator text: it never meets the
        # expander (`pattern_chain`), so the option that holds it is emptied here
        records, restore = chain_instance(
            values.get("steps", body.options.get("steps"))
        )
        values.update(records)
        values["steps"] = []
    fsm = instantiate_body(
        envelope,
        values,
        variants=variants,
        variables={**texts, **(variables or {})},
    )
    return fsm if restore is None else restore(fsm)
