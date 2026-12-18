"""``LLMExecutor``: the llm kind. Pass 1 is one ``LLMInterface.complete`` call.

Interface contract: ``StateExecutor`` (the package docstring of ``fsm_llm.engine.kinds``) and
``LLMExecutor.aturn``.
"""

from __future__ import annotations

import copy
import re
import textwrap
from contextlib import nullcontext
from typing import Any

from pydantic import ValidationError

from fsm_llm.aio import acall, run_sync
from fsm_llm.constants import COMPLETION_TOOL_CHOICE_KEYWORDS
from fsm_llm.context import record_cut_off, was_cut_off
from fsm_llm.context.layout import sanitize_text_for_prompt
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    CompletionRequest,
    CompletionResponse,
    DataExtractionResponse,
    FSMError,
    FSMInstance,
    LLMResponseError,
    LLMStateConfig,
    Role,
    State,
)
from fsm_llm.core.definitions.results import form_record
from fsm_llm.core.expressions import evaluate_logic
from fsm_llm.llm import LLMInterface, check_tool_transcript
from fsm_llm.llm.purpose import purpose_scope, role_scope
from fsm_llm.logging import logger
from fsm_llm.runtime import allm_call

from .base import AsyncExtractExecutor
from .services import _PipelineServices


class LLMExecutor(AsyncExtractExecutor):
    """The llm kind: Pass 1 is one ``complete`` call. No field, bulk or classification extraction
    runs beside it, and arriving in an llm state makes no call until the next turn.
    """

    # Why False: an llm state's data is its one typed result and is
    # committed as is (the D-021 anchor at the call site in ``engine/turn/pass1.py``,
    # ``_aexecute_extraction_and_transition_pass``, holds the rule). Do NOT set it
    # to True and do NOT clean the data elsewhere: ``clean_context_keys`` would
    # drop ``text: None`` and a tool argument such as ``{"_id": 1}`` from the
    # calls the consumer runs.
    cleans_extracted = False
    kind = "llm"

    async def aextract(
        self,
        pipeline: _PipelineServices,
        instance: FSMInstance,
        user_message: str | None,
        conversation_id: str,
        state: State,
    ) -> DataExtractionResponse:
        # An llm state's Pass-1 work is its one completion call (D-003);
        # no field, bulk or classification extraction runs beside it.
        # An explicit error, never ``assert`` (stripped under ``python -O``): the
        # dispatch picks this executor only for a state with an ``llm``
        # config, so a state without one is a mis-registered or hand-built case.
        if state.llm is None:
            raise FSMError(
                f"LLMExecutor.extract needs a state with an llm "
                f"config; state '{state.id}' has none"
            )
        # An llm state wears a role (Tier A over the llm kind, plan 2026-12-18 D-006) or runs in a
        # frame that carries an AMBIENT role (a `call` that wears one): then `llm_for` gives the
        # role's connection, the role's persona and instructions are a `<role>` section of the one
        # call, and the label names the role. With none it is `pipeline.llm_interface` itself, no
        # section and no label, so a definition with no role sends the same bytes.
        role = pipeline.role_for(instance, state)
        functions_tools: list[dict[str, Any]] | None = None
        functions_map: dict[str, str] | None = None
        functions = state.llm.functions
        if isinstance(functions, dict):
            # A run-time selection (gospel 2.3): the expression reads the state's scoped context
            # (its `context_scope` intersected with the role's). It must yield a list of ids.
            scoped = pipeline._apply_context_scope(
                instance.context.data, state, conversation_id, role=role
            )
            selected = evaluate_logic(functions, scoped)
            if not isinstance(selected, list) or not all(
                isinstance(name, str) for name in selected
            ):
                raise LLMResponseError(
                    f"state '{state.id}' functions expression must yield a list of names"
                )
            functions = selected
        if functions is not None:
            # A role's `tools` bound what the model is offered: `functions` intersected with the
            # role (gospel 2.10, plan 2026-12-18 D-012). A role that offers none of the declared
            # functions is a refusal, never a silent empty tool turn.
            if role is not None and role.tools is not None:
                offered = [name for name in functions if name in role.tools]
                if not offered:
                    raise LLMResponseError(
                        f"state '{state.id}' names functions, but the role it wears offers "
                        "none of them"
                    )
                functions = offered
            functions_tools, functions_map = _function_schemas(
                functions, *pipeline.scope_for(conversation_id)
            )
        with role_scope(pipeline.role_label(instance, state)):
            response: DataExtractionResponse = await acall(
                self,
                "turn",
                pipeline.llm_for(instance, state),
                instance,
                state.llm,
                conversation_id,
                role=role,
                functions_tools=functions_tools,
                functions_map=functions_map,
            )
        instance.last_extraction_response = response
        return response

    @staticmethod
    def turn(
        llm_interface: LLMInterface,
        instance: FSMInstance,
        config: LLMStateConfig,
        conversation_id: str,
        role: Role | None = None,
        functions_tools: list[dict[str, Any]] | None = None,
        functions_map: dict[str, str] | None = None,
    ) -> DataExtractionResponse:
        """``run_sync`` over ``aturn``, the one body."""
        return run_sync(
            LLMExecutor.aturn(
                llm_interface,
                instance,
                config,
                conversation_id,
                role,
                functions_tools,
                functions_map,
            )
        )

    @staticmethod
    async def aturn(
        llm_interface: LLMInterface,
        instance: FSMInstance,
        config: LLMStateConfig,
        conversation_id: str,
        role: Role | None = None,
        functions_tools: list[dict[str, Any]] | None = None,
        functions_map: dict[str, str] | None = None,
    ) -> DataExtractionResponse:
        """Pass-1 work of an llm state: one ``complete`` call.

        Contract: sends exactly ``[system(config.instructions)]`` (when set) plus a copy of
        ``context[config.messages_key]`` (absent or ``None``: empty), with ``config.tools`` or the
        response format read from ``context[config.response_format_key]``. Returns the record of
        ``_result_record`` under ``config.result_key``, or no data when that key is already set
        (skip-if-set: no call). A cut reply is recorded on the instance. Never touches
        ``Conversation.exchanges`` or the transcript.

        Raises:
            LLMResponseError: the transcript is not a paired list of chat messages (or holds no
                user message on a tool turn), the response format is missing or not a dict, the
                request is invalid, the interface does not implement ``complete``, or the provider
                call failed. Nothing is committed, so the turn fails with the context as it was.
        """
        log = logger.bind(conversation_id=conversation_id)
        data = instance.context.data
        if data.get(config.result_key) is not None:
            log.debug(f"Completion result '{config.result_key}' already set; no call")
            return DataExtractionResponse(extracted_data={}, confidence=1.0)

        # DECISION plan-2026-10-01T093600-944e2692/D-021: the request is the
        # state's instructions plus the consumer's transcript and nothing
        # else, apart from the one `<role>` section a state that wears a role
        # adds below (plan 2026-12-18 D-006). Do NOT add prompt-builder text,
        # history, rendered context or a neutral user turn here (native_fc's
        # request bytes are pinned by a golden test), and do NOT drop or repair
        # an unpaired transcript: an assistant tool-call message without its
        # results is refused, never sent and never silently trimmed. See D-021.
        transcript = data.get(config.messages_key)
        if transcript is None:
            transcript = []
        if not isinstance(transcript, list):
            raise LLMResponseError(
                f"Completion transcript '{config.messages_key}' is "
                f"{type(transcript).__name__}, not a list of chat messages"
            )
        check_tool_transcript(transcript)
        # DECISION plan-2026-10-01T093600-944e2692/D-029 (narrowed by D-039):
        # a tool turn whose transcript holds no user message has no task:
        # refuse it. The transcript is an internal key that session files do
        # not carry, so a session restored in the middle of a tool loop
        # arrives here empty, or holding only the tool exchange a runner
        # rebuilt after the restore; sending it made the model's answer to
        # nothing the result. Do NOT reduce this to "non-empty" (an assistant
        # tool call plus its result passed that), do NOT send it, and do NOT
        # persist the transcript to "fix" this (the session format is
        # unchanged). See D-029, D-039.
        if (config.tools is not None or config.functions is not None) and not any(
            message.get("role") == "user" for message in transcript
        ):
            raise LLMResponseError(
                f"Completion transcript '{config.messages_key}' has no user "
                "message: a tool turn needs the task in its transcript (a "
                "session restored in the middle of a tool loop does not carry "
                "its transcript)"
            )
        messages: list[dict[str, Any]] = (
            [{"role": "system", "content": config.instructions}]
            if config.instructions is not None
            else []
        )
        # A role the state wears (or the ambient role of its frame) adds ONE system section, the
        # same `<role>` section Pass 2 renders. No role: no section, and the bytes are the ones
        # D-021 pins. Only a role-wearing state moves, and none of the shipped ones wears a role.
        if (section := _role_section(role)) is not None:
            messages.append({"role": "system", "content": section})
        # An `extract` turn adds ONE system section asking for a JSON object of the declared
        # keys (no provider response_format: a shape every provider accepts). No `extract`:
        # no section, and the bytes are the ones D-021 pins.
        if config.extract is not None:
            messages.append(
                {"role": "system", "content": _extract_instruction(config.extract)}
            )
        messages.extend(copy.deepcopy(transcript))

        response_format: dict[str, Any] | None = None
        if config.response_format_key is not None:
            response_format = data.get(config.response_format_key)
            if not isinstance(response_format, dict) or not response_format:
                raise LLMResponseError(
                    f"Completion response format '{config.response_format_key}' "
                    "is missing or not a dict"
                )
        tool_choice: str | dict[str, Any] | None = config.tool_choice
        raw_choice = config.tool_choice
        if raw_choice is not None and raw_choice not in (
            COMPLETION_TOOL_CHOICE_KEYWORDS
        ):
            # a `functions` id is offered under its wire name, so a named choice follows the map
            chosen = (
                raw_choice
                if functions_map is None
                else functions_map.get(raw_choice, raw_choice)
            )
            tool_choice = {"type": "function", "function": {"name": chosen}}
        try:
            request = CompletionRequest(
                messages=messages,
                tools=functions_tools if config.functions is not None else config.tools,
                tool_choice=tool_choice,
                response_format=response_format,
                max_tokens=config.max_tokens,
            )
        except ValidationError as e:
            raise LLMResponseError(
                f"Completion state request is invalid: {e.error_count()} error(s), "
                f"first: {e.errors()[0]['msg']}"
            ) from e
        try:
            # the label is a ContextVar the log reads, never a request field (D-011 of 3f4530d3)
            with (
                nullcontext()
                if config.purpose is None
                else purpose_scope(config.purpose)
            ):
                async with allm_call(llm_interface, "completion", request) as call:
                    reply = await acall(llm_interface, "complete", request)
                    await call.aresponse(reply)
        except NotImplementedError as e:
            raise LLMResponseError(
                f"{type(llm_interface).__name__} does not implement "
                "complete, which an llm state needs"
            ) from e
        # A `functions` call comes back under its wire name (the log keeps what the provider
        # really said). Rewrite it to the executable id the record and the consumer read.
        reply = _rename_calls(reply, functions_map)
        log.debug(
            f"Completion turn: kind={reply.kind}, calls={[c.name for c in reply.calls]}"
        )
        if was_cut_off(reply):
            record_cut_off(instance, field=config.result_key)
        # `finish_reason` stays out of the committed result: its shape is
        # the documented {kind, text, calls} (the provider's reason is on
        # the CompletionResponse and in the WARNING for a cut reply).
        extracted: dict[str, Any] = {
            config.result_key: _result_record(instance.current_state, reply)
        }
        if config.extract is not None:
            # The declared keys the reply filled become public context values beside the record.
            extracted.update(_extract_fields(config.extract, reply))
        return DataExtractionResponse(extracted_data=extracted, confidence=1.0)


def _tool_definition(name: str, tools: Any, resolver: Any) -> Any:
    """The ``ToolDefinition`` of *name* on the tool source or the resolver's mount, or ``None``.

    A source that cannot answer (``in`` or ``get`` raises, a lazy source) is read as holding no
    definition: ``_function_schemas`` then builds the schema from the resolved primitive's
    contract, never raises a raw error out of the executor.
    """
    mounted = getattr(resolver, "mounted_tools", None) if resolver is not None else None
    for source in (tools, mounted):
        if source is None:
            continue
        try:
            if name in source:
                return source.get(name)
        except Exception:  # unreadable: no definition, the primitive's contract is used
            return None
    return None


def _contract_schema(
    name: str, inputs: Any, optional_inputs: Any = ()
) -> dict[str, Any]:
    """A provider tool schema whose parameters are the string inputs of an executable contract.

    A graph, an agent or a pattern declares names, not types, so every parameter is a string; the
    required ones are the declared inputs, the optional ones are ``optional_inputs`` when the
    caller has them (a ``ResolvedPrimitive``). Never raises.
    """
    required = list(inputs)
    properties: dict[str, Any] = {
        parameter: {"type": "string"} for parameter in (*required, *optional_inputs)
    }
    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": f"Call the executable {name}.",
            "parameters": parameters,
        },
    }


def _tool_schema(name: str, definition: Any) -> dict[str, Any]:
    """The provider tool schema of a ``ToolDefinition`` (its parameter schema, verbatim)."""
    from fsm_llm.tools.schema import (
        tool_parameters_schema,
    )  # lazy: loads the tool layer

    schema = tool_parameters_schema(definition)
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": schema.get("properties", {}),
    }
    if schema.get("required"):
        parameters["required"] = schema["required"]
    if "$defs" in schema:
        parameters["$defs"] = schema["$defs"]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": getattr(definition, "description", ""),
            "parameters": parameters,
        },
    }


def _rename_calls(
    reply: CompletionResponse, functions_map: dict[str, str] | None
) -> CompletionResponse:
    """Rewrite a reply's tool-call names from provider wire names back to executable ids.

    ``functions_map`` is id -> wire name (``_function_schemas``). A call whose name is a wire
    name becomes the id; any other call is left as it is. No map, or no matching call, returns
    *reply* unchanged.
    """
    if not functions_map:
        return reply
    back = {wire: id_ for id_, wire in functions_map.items()}
    calls = tuple(
        call.model_copy(update={"name": back[call.name]}) if call.name in back else call
        for call in reply.calls
    )
    if all(new is old for new, old in zip(calls, reply.calls, strict=True)):
        return reply
    return reply.model_copy(update={"calls": calls})


def _wire_name(executable_id: str) -> str:
    """The provider function name for *executable_id*.

    A provider function name is letters, digits, ``_`` and ``-`` only, at most 64 characters, so
    a dot, ``:`` or ``/`` in an executable id becomes ``_``. Two ids that map to one wire name
    are refused by ``_function_schemas`` (the mapping must be reversible).
    """
    return re.sub(r"[^A-Za-z0-9_-]", "_", executable_id)[:64]


def _function_schemas(
    names: list[str], resolver: Any, tools: Any
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """The provider tool schemas of the executable ids *names* and the id-to-wire-name map.

    Each name resolves to a primitive (a tool: its parameter schema is used) or a frame (a graph,
    an agent, a pattern: its declared inputs become string parameters). The provider function
    name is ``_wire_name(id)`` so a dotted or slashed id is offerable; the map lets ``aturn``
    name a ``tool_choice`` and rewrite a returned call name back to the id. Fail closed: a name
    that resolves to neither, or to both a tool and an executable, raises ``LLMResponseError``,
    and so does a pair of ids that share a wire name. The resolver and tool source are the
    pipeline's for the conversation (``MessagePipeline.scope_for``).
    """
    from fsm_llm.core.names import NameCollisionError
    from fsm_llm.engine.kinds.primitives import resolve_primitive

    schemas: list[dict[str, Any]] = []
    taken: dict[str, str] = {}
    for name in names:
        wire = _wire_name(name)
        first = taken.get(wire)
        if first is not None and first != name:
            raise LLMResponseError(
                f"llm functions names {name!r} and {first!r}, which share the provider "
                f"function name {wire!r}: rename one"
            )
        taken[wire] = name
        try:
            primitive = resolve_primitive(resolver, tools, name)
        except NameCollisionError as error:
            raise LLMResponseError(
                f"llm functions names {name!r}, which is both a tool and an executable"
            ) from error
        if primitive is not None:
            definition = _tool_definition(name, tools, resolver)
            schemas.append(
                _tool_schema(wire, definition)
                if definition is not None
                else _contract_schema(wire, primitive.inputs, primitive.optional_inputs)
            )
            continue
        target = resolver.resolve_target(name) if resolver is not None else None
        if target is not None:
            schemas.append(_contract_schema(wire, target.inputs))
            continue
        raise LLMResponseError(
            f"llm functions names {name!r}, which resolves to no tool and no executable"
        )
    return schemas, {name: _wire_name(name) for name in names}


def _extract_instruction(fields: list[str]) -> str:
    """The one system section an ``extract`` turn adds: ask for a JSON object of *fields*.

    Fixed ASCII wording, no caller or model text; the keys are the declared public names, so a
    prompt cannot be steered through them.
    """
    return (
        "Reply with ONE JSON object and nothing else (no prose around it and no code fences). "
        "It must hold exactly these keys: " + ", ".join(fields) + "."
    )


def _extract_fields(fields: list[str], reply: CompletionResponse) -> dict[str, Any]:
    """The declared ``extract`` keys the reply filled, as public context values.

    ``kind == "final"`` and ``text`` a JSON object holding a key: that key's decoded value. Any
    other kind, a reply with no text, a reply that is not a JSON object or a key the reply
    lacks: nothing. Values are JSON-native (``extract_json_from_text`` decodes with ``json``),
    so no coercion runs here. Never raises.
    """
    if (
        reply.kind != "final"
        or not isinstance(reply.text, str)
        or not reply.text.strip()
    ):
        return {}
    from fsm_llm.llm.json_extraction import (
        extract_json_from_text,  # lazy: loads no layer
    )

    parsed = extract_json_from_text(reply.text)
    if not isinstance(parsed, dict):
        return {}
    return {field: parsed[field] for field in fields if field in parsed}


def _role_section(role: Role | None) -> str | None:
    """The ``<role>`` system section of an ``llm`` state, or ``None`` (no role, or no text).

    The tags and the sanitizer are the ones ``ResponseGenerationPromptBuilder._build_role_section``
    uses for Pass 2, so a role reads the same to a model on either kind. ``None`` for a role with
    neither persona nor instructions (a role that only routes a model says nothing). Never raises.
    """
    if role is None or not (role.persona or role.instructions):
        return None
    lines = ["<role>"]
    if role.persona:
        lines += [
            "<role_persona>",
            sanitize_text_for_prompt(role.persona),
            "</role_persona>",
        ]
    if role.instructions:
        lines += [
            "<role_instructions>",
            textwrap.dedent(sanitize_text_for_prompt(role.instructions)).strip(),
            "</role_instructions>",
        ]
    lines.append("</role>")
    return "\n".join(lines)


def _result_record(state_id: str, reply: CompletionResponse) -> dict[str, Any]:
    """The record an llm state writes to its ``result_key``: ``{kind, text, calls}`` first, then
    the uniform form record of ``form_record``. ``finish_reason`` stays out.

    Contract: ``state_id`` is the state that ran the call. ``calls`` and ``final`` are status
    ``ok`` with ``value`` the text (``final``, omitted when the text is ``None``) or a deep copy
    of the calls (``calls``); ``malformed`` is status ``failed`` with reason
    ``malformed_output`` and no value. Key order: ``kind``, ``text``, ``calls``, ``status``,
    ``state``, then ``reason`` and ``value`` only when set. Returns a new dict; never raises.
    """
    record: dict[str, Any] = reply.model_dump(mode="json", exclude={"finish_reason"})
    if reply.kind == "malformed":
        form = form_record(state_id, Status.FAILED, Reason.MALFORMED_OUTPUT)
    else:
        value = copy.deepcopy(record["calls"]) if reply.kind == "calls" else reply.text
        form = form_record(state_id, Status.OK, value=value)
    record.update(form)
    return record
