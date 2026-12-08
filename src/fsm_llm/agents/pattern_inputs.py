"""Turn a pattern envelope and an agent's state into one instantiated FSM (plan a555dcfe D-015).

``PatternAgent`` and the builder wrappers (``build_native_fc_fsm``) share this one function, so the
FSM a run uses and the FSM a builder returns cannot drift. The envelope is a template: the
agent supplies the VARIANTS (``approval`` from its HITL predicate, never from an option), the
caller's OPTIONS (a boolean option of the same name as a variant selects it) and the DERIVED
inputs, which are the agent's own and which a caller may not give.

Interface contract: ``pattern_fsm(envelope, *, tools, task_description="", approval=False,
options=None, output_schema=None, context_keys=(), variables=None) -> dict``: the instantiated FSM as a fresh
dict (key order is the template's). The variant ``without_tools`` is derived too: selected, when the file declares
it, for a run whose registry is ``None`` or empty (step 15), and so is ``structured`` (``STRUCTURED_VARIANT``):
selected, when the file declares it, for a run whose ``output_schema`` is set (a graph pattern, plan b6b24aef). A graph template that declares ``without_tools`` is built with a ``None`` or empty registry (its ``tools`` option is ``[]``); one that does not still raises ``AgentError`` for it. ``tools`` is the run's ``ToolRegistry`` (``None`` for a
pattern with no tools), ``task_description`` is only the retrieval query of a semantic registry,
``approval`` selects the ``approval`` variant, ``options`` are the caller's options,
``output_schema`` the config's output model, ``context_keys`` the caller's prompt keys (names
only, ``caller_prompt_keys``). Derived, filled for the names the envelope declares: options
``context_keys`` (the default of that option is the file's lead keys, the caller's follow), ``schema_field_names``, ``tool_intents`` (with the ``classification`` variant), ``tools`` (a graph pattern: one entry per tool of the run, ``pattern_tools.tool_options``)
and the text variables ``think_instructions``, ``plan_instructions``, ``step_instructions``,
``step_result_instructions``, ``plan_steps_instructions`` and ``replan_steps_instructions`` (the tool sections of the
ReAct, REWOO and Plan-and-Execute prompts) and ``context_names`` (the key names, quoted, as the field prompts print them); ``variables`` are the agent's own extra text variables (a pattern's system
message, D-021), merged after those. Raises ``AgentError`` for an option named
``approval`` or like a derived input; ``ValueError`` for a context key that is ``agent_trace`` or
internal-prefixed (as the builder always did); ``InstantiationError`` for what the envelope
refuses. A generator body (D-019) is written by ``GENERATORS`` from the options. A chain template (it
declares ``chain_states``) gets the options ``chain_states``, ``chain_gates`` and ``chain_output`` derived
from ``steps`` and the step texts put in after the expansion (``pattern_chain``).
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from functools import partial
from typing import Any, cast

from fsm_llm.agents.constants import ContextKeys
from fsm_llm.agents.fsm_definitions._loop import (
    _schema_field_names,
    loop_field_context_keys,
)
from fsm_llm.agents.pattern_chain import CHAIN_DERIVED_OPTIONS, chain_instance
from fsm_llm.agents.pattern_tools import tool_options
from fsm_llm.agents.prompts import (
    build_execute_step_instructions,
    build_plan_steps_instructions,
    build_rewoo_plan_field_instructions,
    build_think_extraction_instructions,
)
from fsm_llm.agents.tools import has_tools
from fsm_llm.core.definitions import AgentError
from fsm_llm.core.definitions.executable import PatternEnvelope
from fsm_llm.core.definitions.executable_instance import instantiate_body
from fsm_llm.core.definitions.executable_pattern import (
    MAX_OPTION_ITEMS,
    PatternBodyError,
    check_option,
)
from fsm_llm.engine.executables.namespaces import GENERATORS
from fsm_llm.tools import ToolRegistry

__all__ = [
    "APPROVAL_VARIANT",
    "DERIVED_OPTIONS",
    "STRUCTURED_VARIANT",
    "TOOLLESS_VARIANT",
    "pattern_fsm",
    "refuse_reserved_options",
    "resolved_options",
]

#: The one variant the agent selects from its HITL predicate; no option may carry its name.
APPROVAL_VARIANT = "approval"

#: The options the agent fills itself (a caller cannot give them).
DERIVED_OPTIONS = frozenset(
    {
        "context_keys",
        "schema_field_names",
        "tool_intents",
        "tools",
        *CHAIN_DERIVED_OPTIONS,
    }
)

#: The variant a run with an ``output_schema`` selects when the file declares it (a graph pattern: the
#: engine enforces the structured response format only on a TERMINAL state, so the variant makes
#: ``conclude`` terminal; plan b6b24aef step 4, D-013). Never a caller's option.
STRUCTURED_VARIANT = "structured"

#: The variant a run with no tools (``None`` or an empty registry) selects when the file declares it.
TOOLLESS_VARIANT = "without_tools"

#: The text variables built from the run's tools (the tool section of a prompt), by variable name,
#: in the order the builders called them.
_TOOL_TEXTS: dict[str, Callable[..., str]] = {
    "think_instructions": build_think_extraction_instructions,
    "plan_instructions": build_rewoo_plan_field_instructions,
    "step_instructions": build_execute_step_instructions,
    "step_result_instructions": partial(
        build_execute_step_instructions, step_result=True
    ),
    "plan_steps_instructions": build_plan_steps_instructions,
    "replan_steps_instructions": partial(build_plan_steps_instructions, replan=True),
}
_KEYS_TEXT = "context_names"
#: The variables of a pattern file that a standalone ``PatternAgent`` fills itself. A pattern whose
#: file declares any other variable (``debate``, ``maker_checker``, ``native_fc``, ``orchestrator``)
#: runs only through its own class, which owns those texts: a PRESET over it raises
#: ``InstantiationError`` at run time (read by ``meta_builders.executables.agent_bases``).
DERIVED_VARIABLES = frozenset({*_TOOL_TEXTS, _KEYS_TEXT})


def refuse_reserved_options(
    envelope: PatternEnvelope, given: Mapping[str, Any]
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
    envelope: PatternEnvelope,
    given: Mapping[str, Any],
    *,
    config_named: Collection[str] = (),
) -> dict[str, Any]:
    """The options of ONE agent: *given* checked against the schema, then the file's default of every
    other declared option that has one (D-035).

    This is the one mapping the handler context, the hooks and ``pattern_fsm`` read, so a default
    written in a file or a preset is the value everywhere, not only in the FSM holes. The derived
    options (``DERIVED_OPTIONS``) are left out (``pattern_fsm`` fills them per run) and so are the
    defaults of the *config_named* options: their value lives in the agent's config, where the host's
    explicit field beats the file's default (D-033), so a handler falls back to the config. A given
    option is always kept. An option with neither a value nor a default is simply absent (the
    instantiation names it at run start). Raises ``AgentError`` naming the option, never its value,
    for a name the file does not declare or a value its schema refuses.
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


def pattern_fsm(
    envelope: PatternEnvelope,
    *,
    tools: ToolRegistry | None,
    task_description: str = "",
    approval: bool = False,
    options: Mapping[str, Any] | None = None,
    output_schema: type | None = None,
    context_keys: Sequence[str] = (),
    variables: Mapping[str, str] | None = None,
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
    if "tools" in declared:
        # a graph pattern reads its tool calls from this option (plan b6b24aef): the option is the
        # run's registry read by `pattern_tools.tool_options`, never a caller's value
        # ... except for a template that declares `without_tools`: it is built with none (its variant is selected above)
        values["tools"] = tool_options(
            tools, allow_empty=TOOLLESS_VARIANT in body.variants
        )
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
        generators=GENERATORS.get,
    )
    return fsm if restore is None else restore(fsm)
