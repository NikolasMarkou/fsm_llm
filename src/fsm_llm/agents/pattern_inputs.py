"""Turn a pattern envelope and an agent's state into one instantiated FSM.

The envelope is a template: the agent supplies the VARIANTS (``approval`` from its
HITL predicate, never from an option), the caller's OPTIONS and the DERIVED inputs,
which are the agent's own and which a caller may not give.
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
from fsm_llm.agents.constants import ContextKeys, ErrorMessages
from fsm_llm.agents.fsm_definitions._loop import (
    _schema_field_names,
    loop_field_context_keys,
)
from fsm_llm.agents.host_tools import applies_host_tools
from fsm_llm.agents.pattern_chain import (
    CHAIN_DERIVED_OPTIONS,
    chain_instance,
    chain_options,
)
from fsm_llm.agents.pattern_specs import (
    REFLEXION_VARIANT,
    SPECS,
    PatternSpec,
    is_reflexion_file,
    spec_of,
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
        # the mark of a file that runs the reflexion variant: its own default, never a caller's value
        REFLEXION_VARIANT,
        *CHAIN_DERIVED_OPTIONS,
    }
)

#: The variant a run with an ``output_schema`` selects when the file declares it (a graph pattern: the
#: engine enforces the structured response format only on a TERMINAL state, so the variant makes
#: ``conclude`` terminal). Never a caller's option.
STRUCTURED_VARIANT = "structured"

#: The variant a run with the ``reflect_every_n`` setting selects when the file declares it (the option of that
#: name is the setting, filled by ``graph_options``): the ``set`` of ``think`` writes the reflection note to
#: ``agent_feedback`` every that many think turns. Never a caller's option.
# The reflection note goes to `agent_feedback`, never to `observations`: the conclude edge's evidence guard must count real tool results only.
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
#: The variables of a pattern file that an ``Agent`` fills for any pattern. The others are built by
#: the keywords or the run rules of one pattern (``pattern_specs``), which a preset has from its base;
#: ``meta.builders.executables.agent_bases`` offers only a base that declares none of those.
DERIVED_VARIABLES = frozenset({*_TOOL_TEXTS, _KEYS_TEXT})


def takes_tools(envelope: ExecutableEnvelope) -> bool:
    """True when a file takes a ``tools`` registry."""
    return (
        envelope.requires.tools != "none"
        or spec_of(envelope).takes_tools
        or applies_host_tools(envelope)
    )


#: The keyword of ``Agent`` that registers the ``respond`` tool for a file that takes the memory steps (the
#: preset ``auto_memory``): on by default.
RESPOND_KEYWORD = "enable_respond"


def memory_keywords(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The ``Agent`` keywords of a file that takes a memory store, ``()`` for any other.

    They are the store (``memory``) and ``enable_respond``.
    """
    return (MEMORY_CALLABLE, RESPOND_KEYWORD) if is_memory_file(envelope) else ()


def refuse_reserved_options(
    envelope: ExecutableEnvelope, given: Mapping[str, Any]
) -> None:
    """Raise ``AgentError`` for an option named ``approval`` or like a derived input."""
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
    """The options of ONE agent: *given*, then the file's defaults of the other options.

    The one mapping the primitives and ``pattern_fsm`` read. Left out: the derived
    options and the defaults of the *config_named* options, whose value lives in the
    agent's config. Raises ``AgentError`` naming the option, never its value.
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
    """The host callables a user file names in ``requires.callables`` for itself."""
    handled = {"tools", *spec_of(envelope).keywords}
    return tuple(n for n in envelope.requires.callables if n not in handled)


def pattern_keywords(
    envelope: ExecutableEnvelope, keywords: Mapping[str, Any], given: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The ``(options, extras)`` of an ``Agent`` from its keywords and its ``options=``.

    ``TypeError`` for an unknown name and for a missing required one, ``AgentError`` for
    a name given both as a keyword and in ``options=``.
    """
    spec = spec_of(envelope)
    properties = envelope.body.options_schema.properties
    extras = {k: v for k, v in keywords.items() if k not in properties}
    allowed = (*spec.keywords, *file_callables(envelope), *memory_keywords(envelope))
    # a removed keyword that a plain `**` could swallow is refused by name, never dropped; so is an option of the base the pattern does not take, also when a preset turns it on
    for name, refusal in spec.refused.items():
        if name in keywords or name in given or envelope.body.options.get(name):
            raise AgentError(refusal)
    if unknown := sorted(set(extras) - set(allowed)):
        raise TypeError(
            f"Agent({envelope.id!r}) got unexpected keyword arguments {unknown}: the pattern's options "
            f"are {sorted(properties)} and its own keywords are {sorted(allowed)}"
        )
    required = (*spec.required, *SPECS.get(envelope.id, PatternSpec()).placeholders)
    if missing := [n for n in required if n not in extras]:
        raise TypeError(f"Agent({envelope.id!r}) needs the keyword arguments {missing}")
    options = {k: v for k, v in keywords.items() if k in properties}
    for name, value in options.items():
        schema = properties[name]
        if schema.type == "integer" and schema.minimum is not None:
            options[name] = require_int_limit(name, value, minimum=int(schema.minimum))
    if both := sorted(set(options) & set(given)):
        raise AgentError(
            f"the options {both} are given both as keywords and in options="
        )
    return {**spec.defaults, **given, **options}, extras


def extra_texts(
    envelope: ExecutableEnvelope, extras: Mapping[str, Any], options: Mapping[str, Any]
) -> dict[str, str]:
    """The text variables the pattern's own keywords build, ``{}`` when it has none."""
    return spec_of(envelope).texts(extras, options)


def extra_callables(
    envelope: ExecutableEnvelope, extras: Mapping[str, Any]
) -> dict[str, Any]:
    """The host callables the pattern's own keywords carry, ``{}`` when it has none.

    They are the ones the file wraps as a tool and the store a memory file reads.
    """
    names = (
        *spec_of(envelope).callables,
        *file_callables(envelope),
        *((MEMORY_CALLABLE,) if is_memory_file(envelope) else ()),
    )
    return {k: extras[k] for k in names if k in extras}


def derived_options(
    envelope: ExecutableEnvelope, extras: Mapping[str, Any], given: Mapping[str, Any]
) -> dict[str, Any]:
    """The options a keyword of the pattern fixes, ``{}`` for a pattern with none.

    ``AgentError`` for an empty chain, a sample count outside its bounds, or an option
    the keyword fixes given by name too.
    """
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
    """The iterations a run's step ceiling is figured on: an option, else *default*."""
    name = spec_of(envelope).iterations
    return int(options[name]) if name is not None and name in options else default


def step_variants(envelope: ExecutableEnvelope) -> tuple[str, ...]:
    """The variants a file always takes: the reflexion graph and the memory and verify steps."""
    memory, verify = is_memory_file(envelope), is_verify_file(envelope)
    # each of the two ends `conclude` its own way: the third one chains conclude, verify, remember
    both = memory and verify and MEMORY_VERIFY_VARIANT in envelope.body.variants
    return (
        *((REFLEXION_VARIANT,) if is_reflexion_file(envelope) else ()),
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
    """The instantiated FSM of *envelope* for one run, as a fresh dict.

    *task_description* is only the retrieval query of a semantic registry;
    *context_keys* are the caller's prompt keys; *variables* are merged after the
    derived ones. The variants a file declares are selected here: ``approval`` from
    *approval*, ``without_tools`` for a run with no tools, ``structured`` with an
    *output_schema*, ``reflect`` with *reflect_every_n*, and the memory and verify
    steps.

    Raises ``AgentError`` for an option named ``approval`` or like a derived input,
    ``ValueError`` for a context key that is ``agent_trace`` or internal-prefixed and
    ``InstantiationError`` for what the envelope refuses.
    """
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
    variants += step_variants(envelope)
    # the reflexion graph has a reflect state of its own: never add the note of the `reflect` variant to it
    if (
        REFLECT_VARIANT in body.variants
        and reflect_every_n
        and REFLEXION_VARIANT not in variants
    ):
        variants.append(REFLECT_VARIANT)
    texts: dict[str, str] = {}
    for name, build in _TOOL_TEXTS.items():
        if name in envelope.variables:
            # first: an unusable registry fails before a bad key does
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
    if REFLECT_VARIANT in variants:
        values["reflect_every_n"] = reflect_every_n
    if "tools" in declared:
        # a graph pattern reads its tool calls from this option: the option is the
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
