"""``MetaBuilderAgent``: the engine runs the meta document, this class starts it and reads it.

``run`` builds in one go; ``start`` and ``send`` are a session, whose state is the conversation
of its ``API``. A finished build is changed by the op lane of ``fsm_llm_design`` (``EditLane``),
never by this agent.
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Iterable
from itertools import count
from typing import Any

from fsm_llm import API
from fsm_llm.agents.definitions import config_for_interface
from fsm_llm.agents.outcome import reject_misplaced_kwargs
from fsm_llm.aio import aoffload
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import LLMResponseError, RunBudgetExceededError
from fsm_llm.core.definitions.results import (
    form_record,
    last_failure_reason,
    llm_reply,
)
from fsm_llm.core.verify.roles import RoleFacts, read_facts
from fsm_llm.engine.api.helpers import llm_settings_for
from fsm_llm.engine.executables import (
    ExecutableRegistry,
    bases_lookup,
    default_registry,
)
from fsm_llm.llm.json_extraction import extract_json_from_text
from fsm_llm.logging import logger
from fsm_llm.meta.builders.executables import Target, agent_bases, workflow_targets
from fsm_llm.meta.constants import (
    META_BUILD_PROMPT,
    MetaBuilderStates,
    MetaBuildOutcome,
    MetaContextKeys,
    MetaErrorMessages,
    MetaLogMessages,
)
from fsm_llm.meta.definition import build_meta_builder_fsm
from fsm_llm.meta.definitions import (
    ArtifactType,
    MetaBuilderConfig,
    MetaBuilderResult,
    MetaDraft,
)
from fsm_llm.meta.exceptions import (
    BuilderError,
    MetaBuilderError,
    MetaValidationError,
)
from fsm_llm.meta.output import format_artifact_json
from fsm_llm.meta.prompts import (
    build_artifact_prompt,
    build_response_format,
    build_review_presentation,
    build_welcome_message,
    repair_turn,
)
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolDefinition, ToolRegistry

from .hints import _normalize_message, is_build_trigger
from .judge import judge_reply, repair_text

_S = MetaBuilderStates
_K = MetaContextKeys
_TYPE_VALUES = frozenset(t.value for t in ArtifactType)
# A REPAIR build has no error: it ended valid with warnings (no round was left to repair them).
_ACCEPTED = (MetaBuildOutcome.VALID, MetaBuildOutcome.REPAIR)


# Never time a state but `build`: the seconds budget may stop a run only before a build call, so a reply already made is always judged.
_UNTIMED = (_S.START, _S.COLLECT, _S.REQUEST, _S.JUDGE, _S.BUILD_FAILED, _S.DONE)


# The clock of a build's seconds (a module name so a test can replace it).
_clock = time.monotonic
_WORSE = (MetaBuildOutcome.INVALID, MetaBuildOutcome.MALFORMED)
_TEXT, _LIST, _OBJECT = ({"type": t} for t in ("string", "array", "object"))


def _spec_text(text: str) -> str:
    """The JSON object of a build reply as indented text (the model's own spec), ``""`` for none."""
    spec = extract_json_from_text(text)
    return json.dumps(spec, indent=2, ensure_ascii=False) if spec else ""


# Variance a model's own copy of the sentence may carry and still count as
# it: any quote style, markdown emphasis, "you are", case and whitespace.
_QUOTES = str.maketrans(
    {"‘": "'", "’": "'", '"': "'", "“": "'", "”": "'", "*": None, "_": None}
)


def _prompt_text(text: str) -> str:
    """``text`` normalized for finding the build prompt in it."""
    return _normalize_message(text, _QUOTES).replace("you are", "you're")


_BUILD_PROMPT_CORE = _prompt_text(META_BUILD_PROMPT).rstrip(".!")


def _with_build_prompt(reply: str) -> str:
    """A collect reply that carries ``META_BUILD_PROMPT`` exactly once.

    A reply already containing the sentence anywhere (up to the variance above)
    is returned unchanged; otherwise it is appended as a new final line.
    """
    if _BUILD_PROMPT_CORE in _prompt_text(reply):
        return reply
    body = reply.rstrip()
    return f"{body}\n{META_BUILD_PROMPT}" if body else META_BUILD_PROMPT


def _presentation(data: dict[str, Any]) -> str:
    """The review text of a finished build; a build kept with warnings has none, so its warnings."""
    text = data.get(_K.REVIEW_PRESENTATION)
    if text:
        return str(text)
    warnings = (data.get(_K.BUILD_PROGRESS) or {}).get("warnings") or []
    lines = "\n".join(f"  - {w}" for w in warnings)
    return f"The build stands, with these warnings:\n{lines}" if warnings else ""


# An ``Agent`` keyword the meta-builder does not read is refused by name at the constructor, never passed to ``api_kwargs``; the lists are no whitelist (``seed``, ``caching``, ``llm_interface`` pass).
_CONFIG_OWNED = ("model", "temperature", "max_tokens", "timeout_seconds")
_UNREAD = (
    "max_iterations",
    "instructions",
    "enable_prompt_cache",
    "max_history_size",
    "output_schema",
    "reflect_every_n",
    "auto_summarize_after",
    "verification_fn",
    "force_final_tool",
)


def _refuse_keywords(name: str, api_kwargs: dict[str, Any]) -> None:
    """Raise ``TypeError`` naming a keyword the meta-builder cannot take (see the comment above).

    The misplaced HITL and tool keywords are refused by the shared ``reject_misplaced_kwargs``
    after this check.
    """
    owned = [k for k in _CONFIG_OWNED if k in api_kwargs]
    if owned:
        raise TypeError(
            f"{name} does not accept {owned} as keyword arguments; set them on "
            f"MetaBuilderConfig instead, e.g. {name}(config=MetaBuilderConfig({owned[0]}=...))"
        )
    unread = [k for k in _UNREAD if k in api_kwargs]
    if unread:
        raise TypeError(
            f"{name} does not accept {unread}: the meta-builder does not read "
            f"{'it' if len(unread) == 1 else 'them'} and it would reach the provider unchecked"
        )


class MetaBuilderAgent:
    """Meta-builder: collect the requirements of the caller's artifact type, then build.

    A build is one structured completion whose JSON spec is assembled on a fresh builder
    and validated in Python. ``run(task)`` builds in one go. Turn by turn, ``start()``
    never builds and ``send()`` collects requirements until a build trigger ("build it");
    a build with validation errors keeps the session open for another try::

        agent = MetaBuilderAgent()
        response = agent.start()
        while not agent.is_complete():
            response = agent.send(input("> "))
        result = agent.get_result()

    ``api_kwargs`` go to the core ``API`` (``llm_interface=`` injects the interface every
    model call goes through). ``model``, ``temperature``, ``max_tokens`` and
    ``timeout_seconds`` belong on ``MetaBuilderConfig``, and the settings of an ``Agent``
    it never reads are not accepted: each raises ``TypeError`` naming it.
    """

    def __init__(
        self,
        config: MetaBuilderConfig | None = None,
        *,
        registry: ExecutableRegistry | None = None,
        allow_executables: Iterable[str] = (),
        roles: RoleFacts | None = None,
        **api_kwargs: Any,
    ) -> None:
        _refuse_keywords(type(self).__name__, api_kwargs)
        reject_misplaced_kwargs(type(self).__name__, api_kwargs)
        if api_kwargs.get("context") is not None:  # no step seam to honour it
            raise TypeError(
                "MetaBuilderAgent does not accept context= (not a RunContext run)"
            )
        if config is not None and not isinstance(config, MetaBuilderConfig):
            raise TypeError(
                f"MetaBuilderAgent(config=) takes a MetaBuilderConfig, got "
                f"{type(config).__name__}: the settings of an Agent are not its settings"
            )
        self.meta_config = (
            config_for_interface(MetaBuilderConfig, api_kwargs.get("llm_interface"))
            if config is None
            else config
        )
        self._api_kwargs = api_kwargs
        self.stage_hook: Callable[[int, int], None] | None = None
        # The executables a workflow step may run and the patterns an agent may extend come from
        # this registry (the built-ins when none is given, loaded on the first workflow or agent
        # build); ``allow_executables`` keeps only the named ids as workflow step targets.
        self._registry = registry
        self._only = tuple(dict.fromkeys(allow_executables))
        # Roles: ``None`` (the default) keeps every prompt, schema and output without roles and
        # ignores a reply's ``roles``; names-only ``RoleFacts`` from the OPERATOR turns the role
        # authoring of an FSM build on. Never a reply or request field. Read once here, so
        # malformed facts fail now and the agent holds plain data.
        self._roles = None if roles is None else read_facts(roles)
        # a name that is no target fails now, not in the middle of a build
        if self._only:
            try:
                self._targets_for(ArtifactType.WORKFLOW)
            except ValueError as e:
                raise MetaBuilderError(str(e)) from e

        # The turn-by-turn session (``start``) and the result of ``run``.
        self._api: API | None = None
        self._conversation_id: str | None = None
        self._result: MetaBuilderResult | None = None
        # Sends so far, the ``max_turns`` budget (driver bookkeeping).
        self._turn_count = 0

    # -- one build -------------------------------------------------------------

    async def arun(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
        *,
        artifact_type: ArtifactType | str | None = None,
    ) -> MetaBuilderResult:
        """``run`` on a worker thread (inline under ``run_sync``), so the executable awaits it
        like an ``Agent``: a cancelled await returns at once and the build keeps running to its
        end."""
        return await aoffload(
            self.run, task, initial_context, artifact_type=artifact_type
        )

    def run(
        self,
        task: str,
        initial_context: dict[str, Any] | None = None,
        *,
        artifact_type: ArtifactType | str | None = None,
    ) -> MetaBuilderResult:
        """Build an artifact from ``task`` in one go; the run is complete afterwards, valid or
        not.

        One build call (``artifact_type`` is the caller's profile, default ``fsm``), then up
        to ``max_repair_rounds`` more while the checks fault the build. ``initial_context``
        is accepted for the agent call shape and not used. Raises ``ValueError`` for an
        unknown ``artifact_type``, ``BuilderError`` when the build call failed (chained from
        ``LLMResponseError``) or its reply could not be assembled, and
        ``MetaValidationError`` when the model returned no artifact of the schema.
        """
        kind = ArtifactType(
            ArtifactType.FSM if artifact_type is None else artifact_type
        )
        logger.info(MetaLogMessages.META_STARTED.format(model=self.meta_config.model))
        api = self._create_api()
        try:
            hints = self._turn_hints(task, [task], kind, build_requested=True)
            conversation_id, _ = api.start_conversation(initial_context=hints)
            self._build(api, conversation_id)
            data = api.get_data(conversation_id)
        finally:
            api.close()
        if data.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.MALFORMED:
            errors = list(data.get(_K.VALIDATION_ERRORS) or [])
            raise MetaValidationError("; ".join(errors), errors=errors)
        self._result = self._result_from(data)
        return self._result

    def _build(self, api: API, conversation_id: str) -> None:
        """Let the engine run one build, to ``done`` or to rest in ``build_failed``.

        Raises ``BuilderError`` when nothing was judged: the first build call failed (chained
        from ``LLMResponseError``) or a primitive failed. After a judged build the failure is
        recorded and that build stands.
        """
        failure = self._drive(api, conversation_id, observed=True)
        if failure is None:
            return
        if api.get_data(conversation_id).get(_K.BUILD_OUTCOME) is None:
            raise failure
        logger.warning(f"A repair round ended the build: {failure}")
        self._record_failed_build(api, conversation_id, failure, judged=True)

    def _drive(
        self, api: API, conversation_id: str, *, observed: bool = False
    ) -> BuilderError | None:
        """One bounded engine run from the conversation's state; what stopped it short of a
        verdict, else ``None``. ``observed`` tells ``stage_hook`` of each build call."""
        config = self.meta_config
        hook = self.stage_hook if observed else None
        rounds = count()

        def before_step(_: int) -> None:
            if hook and api.get_current_state(conversation_id) == _S.BUILD:
                hook(next(rounds), config.max_repair_rounds)

        try:
            api.run_until_terminal(
                conversation_id,
                max_steps=8 + 2 * config.max_repair_rounds,
                # With no repair round the seconds could refuse only the first call, so they are off: never let them stop a build that made no call.
                max_seconds=config.max_repair_seconds
                if config.max_repair_rounds
                else None,
                seconds_exempt_states=_UNTIMED,
                before_step=before_step,
                dwell_steps=2,
            )
        except LLMResponseError as e:
            # A provider outage is an error, never `""` or an empty spec: `""` means only that the model answered with nothing.
            failure = BuilderError(f"The build call failed: {e!s}")
            failure.__cause__ = e
            return failure
        except RunBudgetExceededError as e:
            return BuilderError(f"The build ran out of its budget: {e!s}")
        # Only a failed primitive counts here: a reply the provider marked malformed is a failed `build` record too, and the judge has judged it.
        data = api.get_data(conversation_id)
        reason = last_failure_reason(
            {key: data[key] for key in data if key != _K.BUILD_REPLY}
        )
        if reason is None:
            return None
        return BuilderError(f"The build reply could not be assembled ({reason.value})")

    def _record_failed_build(
        self, api: API, conversation_id: str, error: BuilderError, *, judged: bool
    ) -> None:
        """Route a build that ``error`` stopped to ``build_failed``.

        The failure becomes the ``build`` state's record (reason ``provider_error``), so a
        conversation still in ``build`` makes no call and takes that edge. With no ``judged``
        build to stand, the failure is also the verdict.
        """
        # The failure is recorded as the build state's own record so the document's edge goes to `build_failed` and the next build blanks it; never jump with `set_conversation_state`.
        message = str(error)
        delta: dict[str, Any] = {
            _K.BUILD_REPLY: form_record(
                _S.BUILD,
                Status.FAILED,
                Reason.PROVIDER_ERROR,
                {"text": message, "calls": []},
            )
        }
        if not judged:
            delta[_K.BUILD_OUTCOME] = MetaBuildOutcome.INVALID
            delta[_K.VALIDATION_ERRORS] = [message]
        api.update_context(conversation_id, delta)
        self._drive(api, conversation_id)

    # -- a session -------------------------------------------------------------

    def start(
        self,
        initial_message: str = "",
        *,
        artifact_type: ArtifactType | str | None = None,
    ) -> str:
        """Initialize a builder session; never builds.

        ``artifact_type`` is the caller's profile of the whole session (default ``fsm``);
        ``MetaBuilderError`` for an unknown value (nothing is started). With a message the
        reply is the collect reply, whatever it says ("build it" included); without one, the
        welcome text.
        """
        if self._api is not None:
            raise MetaBuilderError(MetaErrorMessages.CONVERSATION_ALREADY_STARTED)
        try:
            kind = ArtifactType(
                ArtifactType.FSM if artifact_type is None else artifact_type
            )
        except ValueError as e:
            raise MetaBuilderError(f"Unknown artifact type: {artifact_type!r}") from e
        hints = self._turn_hints("", [], kind, build_requested=False)
        api = self._create_api()
        # The session is set only once the conversation exists: a failed
        # start leaves the object unstarted, so ``start`` can be retried.
        self._conversation_id, _ = api.start_conversation(initial_context=hints)
        self._api = api
        if not initial_message:
            return build_welcome_message()
        return self._turn(initial_message, build_requested=False)

    def send(self, message: str) -> str:
        """Send a message in a turn-by-turn session; the reply text.

        ``MetaBuilderError`` before ``start``, after completion or past ``max_turns``. An
        outage raises nothing: a failed build call is a failed-build reply with the session
        open, and an outage on a collect reply is a canned reply.
        """
        self._session()
        if self.is_complete():
            raise MetaBuilderError("Session has already completed")

        self._turn_count += 1
        if self._turn_count > self.meta_config.max_turns:
            raise MetaBuilderError(
                f"Maximum turns ({self.meta_config.max_turns}) exceeded"
            )
        return self._turn(message, build_requested=None)

    def _session(self) -> tuple[API, str]:
        """The started session's API and conversation id."""
        if self._api is None or self._conversation_id is None:
            raise MetaBuilderError(MetaErrorMessages.CONVERSATION_NOT_STARTED)
        return self._api, self._conversation_id

    def _session_data(self) -> dict[str, Any]:
        """The session's public context, ``{}`` without a session."""
        if self._api is None or self._conversation_id is None:
            return {}
        data: dict[str, Any] = self._api.get_data(self._conversation_id)
        return data

    def _turn(self, message: str, *, build_requested: bool | None) -> str:
        """One user turn: ``converse``; a turn that ends in ``request`` runs the build."""
        api, conversation_id = self._session()
        data = self._session_data()
        hints = self._turn_hints(
            message,
            [*(data.get(_K.REQUIREMENTS) or []), message],
            ArtifactType(data[_K.ARTIFACT_TYPE]),
            build_requested=build_requested,
        )
        api.update_context(conversation_id, hints)
        try:
            reply = api.converse(message, conversation_id)
            state = api.get_current_state(conversation_id)
        except LLMResponseError as e:
            # The turn was rolled back; the requirement is kept in context.
            logger.warning(f"Collect reply failed, using the canned reply: {e}")
            return self._collect_fallback()
        if state == _S.COLLECT:
            # The build prompt is appended to the reply the user gets, not to core's stored reply; never rewrite `Conversation.exchanges` or add prompt wording instead.
            return _with_build_prompt(reply)
        if state != _S.REQUEST:
            return reply
        return self._build_turn(api, conversation_id)

    def _build_turn(self, api: API, conversation_id: str) -> str:
        """The build of a ``send``; the reply reports its outcome."""
        try:
            self._build(api, conversation_id)
        except BuilderError as e:
            logger.error(f"Build execution failed: {e}")
            self._record_failed_build(api, conversation_id, e, judged=False)
        data = api.get_data(conversation_id)
        # A build accepted with warnings rests in `build_failed` and still completes the session; never judge completion by the FSM state alone or re-run the build.
        if not self.is_complete() and data.get(_K.BUILD_OUTCOME) in _ACCEPTED:
            self._result = self._result_from(data)
        if self.is_complete():
            presentation = _presentation(data)
            return (
                f"Build complete!\n\n{presentation}\n\n"
                f"The artifact JSON has been generated."
            )

        # Build produced validation errors: keep session open.
        errors = data.get(_K.VALIDATION_ERRORS) or ["Build failed"]
        error_list = "\n".join(f"  - {e}" for e in errors)
        return (
            f"I couldn't complete the build yet:\n{error_list}\n\n"
            f"Please provide the missing information, then say 'build it' again."
        )

    def _collect_fallback(self) -> str:
        """The canned collect reply used when the reply call failed."""
        artifact_type = self._session_data().get(_K.ARTIFACT_TYPE, ArtifactType.FSM)
        return (
            f"Got it: added to your {ArtifactType(artifact_type).value.upper()} spec. "
            f"You can keep adding details. {META_BUILD_PROMPT}"
        )

    # -- results ---------------------------------------------------------------

    def is_complete(self) -> bool:
        """True once ``run`` finished or the session's build reached ``done``."""
        if self._result is not None:
            return True
        if self._api is None or self._conversation_id is None:
            return False
        state: str = self._api.get_current_state(self._conversation_id)
        return state == _S.DONE

    def get_result(self) -> MetaBuilderResult:
        """The build result; raises ``MetaBuilderError`` before completion."""
        if not self.is_complete():
            raise MetaBuilderError(
                "Build is not complete. Say 'build it' to trigger the build."
            )
        if self._result is not None:
            return self._result
        return self._result_from(self._session_data())

    def get_draft(self) -> MetaDraft | None:
        """The finished build as a read-only draft, ``None`` when no build is complete.

        The artifact, the model's spec text it came from (``""`` when none is stored, as after a
        ``run`` whose session is closed), the stored requirements, the check warnings and the
        validity. Every value is a copy: changing it never changes the session. No model call.
        """
        if not self.is_complete():
            return None
        result = self.get_result()
        if not result.artifact:
            return None
        data = self._session_data()
        spec = data.get(_K.BUILD_SPEC)
        return MetaDraft(
            artifact_type=result.artifact_type,
            artifact=copy.deepcopy(result.artifact),
            spec=spec if isinstance(spec, str) else "",
            requirements=tuple(map(str, data.get(_K.REQUIREMENTS) or [])),
            warnings=tuple(result.validation_warnings),
            is_valid=result.is_valid,
            repair_rounds_used=result.repair_rounds_used,
        )

    def get_internal_state(self) -> dict[str, Any]:
        """Session state for the monitor: phase, turns, type, build progress.

        Read from the session's context (after ``run``, only the phase and
        completion are reported).
        """
        data = self._session_data()
        complete = self.is_complete()
        result: dict[str, Any] = {
            "phase": "complete" if complete else "collecting",
            "turn_count": self._turn_count,
            "is_complete": complete,
            "started": self._api is not None,
            "message_count": len(data.get(_K.REQUIREMENTS) or []),
        }
        if data.get(_K.ARTIFACT_TYPE) in _TYPE_VALUES:
            result["artifact_type"] = data[_K.ARTIFACT_TYPE]
        artifact = data.get(_K.ARTIFACT)
        built = isinstance(artifact, dict)
        result["builder_progress"] = data.get(_K.BUILD_PROGRESS) if built else None
        result["builder_summary"] = data.get(_K.BUILD_SUMMARY) if built else None
        result["artifact_preview"] = artifact if built else None
        result["validation_errors"] = (
            list(data.get(_K.VALIDATION_ERRORS) or []) if built else []
        )
        result["is_valid"] = data.get(_K.BUILD_OUTCOME) in _ACCEPTED
        return result

    def run_interactive(
        self, *, artifact_type: ArtifactType | str | None = None
    ) -> MetaBuilderResult:
        """Run a session on stdin/stdout until the build completes or EOF.

        ``artifact_type`` is the one of ``start`` (default ``fsm``).

        Ctrl-C (``KeyboardInterrupt``) propagates to the caller, at the
        prompt as during a model call; EOF ends the session normally.
        """
        response = self.start(artifact_type=artifact_type)
        print(f"\n{response}\n")

        while not self.is_complete():
            try:
                user_input = input("> ")
            except EOFError:
                print("\nSession ended by user.")
                break
            if not user_input.strip():
                continue
            response = self.send(user_input)
            print(f"\n{response}\n")

        if self.is_complete():
            return self.get_result()
        return self._result_from(self._session_data())

    def _result_from(self, data: dict[str, Any]) -> MetaBuilderResult:
        """The result of the last build recorded in context ``data``."""
        value = data.get(_K.ARTIFACT_TYPE)
        artifact_type = (
            ArtifactType(value) if value in _TYPE_VALUES else ArtifactType.FSM
        )
        artifact = data.get(_K.ARTIFACT)
        if not isinstance(artifact, dict):
            return MetaBuilderResult(
                answer="Build was not completed",
                status=Status.FAILED,
                artifact_type=artifact_type,
                artifact={},
                artifact_json="{}",
                is_valid=False,
                validation_errors=["Builder was not initialized"],
                conversation_turns=self._turn_count,
                final_context={},
            )
        errors = list(data.get(_K.VALIDATION_ERRORS) or [])
        # The judge writes the warnings of the check into ``build_progress`` (a public
        # handler-only key): an internal-prefixed key never reaches ``get_data``.
        progress = data.get(_K.BUILD_PROGRESS)
        progress = progress if isinstance(progress, dict) else {}
        warnings = list(progress.get("warnings") or [])
        valid = data.get(_K.BUILD_OUTCOME) in _ACCEPTED
        artifact_json = format_artifact_json(artifact)
        return MetaBuilderResult(
            answer=artifact_json,
            status=Status.OK if valid else Status.FAILED,
            artifact_type=artifact_type,
            artifact=artifact,
            artifact_json=artifact_json,
            is_valid=valid,
            validation_errors=errors,
            validation_warnings=warnings,
            repair_rounds_used=int(progress.get("repair_rounds_used", 0)),
            repair_seconds=float(progress.get("repair_seconds", 0.0)),
            conversation_turns=self._turn_count,
            final_context={
                "artifact_json": artifact,
                "artifact_type": artifact_type.value,
                "is_valid": valid,
                "validation_errors": errors,
                "validation_warnings": warnings,
            },
        )

    # -- the document and its primitives ---------------------------------------

    def _turn_hints(
        self,
        message: str,
        requirements: list[str],
        artifact_type: ArtifactType,
        *,
        build_requested: bool | None,
    ) -> dict[str, Any]:
        """Driver-written context for the next turn on ``message``.

        ``build_requested`` overrides the keyword trigger (``run`` always
        builds, ``start`` never does); ``None`` reads it from the message.
        """
        if build_requested is None:
            build_requested = is_build_trigger(message)
        # The collect prompt renders the context in insertion order: keep the requirements before the type, or its bytes move.
        hints: dict[str, Any] = {
            _K.REQUIREMENTS: requirements,
            _K.LATEST_REQUEST: message,
            _K.BUILD_REQUESTED: build_requested,
            _K.ARTIFACT_TYPE: artifact_type.value,
            _K.MAX_REPAIR_ROUNDS: self.meta_config.max_repair_rounds,
        }
        if build_requested:
            # A `call` return may write no internal key but a transcript, so the response format of the build comes with the flag that starts it; `roles=None` adds no byte to it.
            hints[_K.BUILD_RESPONSE_FORMAT] = build_response_format(
                artifact_type, self._targets_for(artifact_type), self._roles
            )
        return hints

    def _create_api(self) -> API:
        """The core ``API`` over the meta document, with the two build tools."""
        # An injected interface owns its timeout: core refuses connection
        # settings beside it, so the config timeout applies only to the
        # interface core builds.
        api_kwargs: dict[str, Any] = (
            dict(self._api_kwargs)
            if self._api_kwargs.get("llm_interface") is not None
            else {"timeout": self.meta_config.timeout_seconds, **self._api_kwargs}
        )
        tools = ToolRegistry()
        for name, body, description, properties in (
            (
                "meta_build_request",
                self._build_request,
                "Write the transcript of a build request.",
                {"artifact_type": _TEXT, "requirements": _LIST},
            ),
            (
                "meta_build_judge",
                self._judge_build,
                "Assemble and check a build reply; on a fault, add the repair turn.",
                {
                    "artifact_type": _TEXT,
                    "reply": _OBJECT,
                    "messages": _LIST,
                    "started": {"type": "number"},
                    "repair_open": {"type": "boolean"},
                    "standing": _OBJECT,
                },
            ),
        ):
            tools.register(
                ToolDefinition(
                    name=name,
                    description=description,
                    parameter_schema={
                        "type": "object",
                        "properties": properties,
                        "required": list(properties),
                    },
                    execute_fn=body,
                    annotations=READ_ONLY_ANNOTATIONS,
                )
            )
        return API.from_definition(
            build_meta_builder_fsm(),
            tools=tools,
            **llm_settings_for(
                api_kwargs,
                model=self.meta_config.model,
                temperature=self.meta_config.temperature,
                max_tokens=self.meta_config.max_tokens,
            ),
            **api_kwargs,
        )

    def _targets_for(self, artifact_type: ArtifactType) -> tuple[Target, ...]:
        """The executables a build of ``artifact_type`` may name: the workflow step targets or the
        agent base patterns of the registry (the built-ins when the agent was given none), none for
        an FSM. Loads the built-in sources on the first call that needs them."""
        if artifact_type == ArtifactType.FSM:
            return ()
        if self._registry is None:
            self._registry = default_registry()
        if artifact_type == ArtifactType.WORKFLOW:
            return workflow_targets(self._registry, self._only)
        return agent_bases(self._registry)

    def _lookup(self) -> Callable[[str], Any]:
        """``bases=`` of the check of an agent preset: the pattern envelopes of the registry."""
        if self._registry is None:
            self._registry = default_registry()
        return bases_lookup(self._registry)

    def _build_request(
        self, artifact_type: str, requirements: list[str]
    ) -> dict[str, Any]:
        """The tool ``meta_build_request`` of the ``request`` state: the build prompt as a
        one-message transcript, and the clock reading the build's seconds are counted from.

        ``roles=None`` adds no byte to the prompt; facts add the role rules of an FSM build.
        """
        kind = ArtifactType(artifact_type)
        logger.info(MetaLogMessages.BUILD_STARTED.format(artifact_type=kind.value))
        prompt = build_artifact_prompt(
            kind, "\n".join(requirements), self._targets_for(kind), self._roles
        )
        return {
            "messages": [{"role": "user", "content": prompt}],
            "started": _clock(),
        }

    def _judge_build(
        self,
        artifact_type: str,
        reply: dict[str, Any],
        messages: list[Any],
        started: float,
        repair_open: bool,
        standing: dict[str, Any],
    ) -> dict[str, Any]:
        """The tool ``meta_build_judge`` of the ``judge`` state: judge the reply
        (``judge.judge_reply``) and give the outputs of the build that stands, by context key.

        ``verdict`` is the outcome of this reply and routes the document. The outputs are this
        reply's, or ``standing`` (the outputs in context) when this reply is invalid and a
        build accepted with warnings stands. While ``repair_open``, a reply that is not valid
        adds its repair turn to ``messages``. A return is never ``None``: a build that is not
        valid has the review text ``""``.
        """
        # The reply is untrusted data: every output is assembled on a fresh builder, nothing of it is an instruction, and no builder, type or flag is kept on the agent.
        kind = ArtifactType(artifact_type)
        text = llm_reply(reply).get("text")
        text = text if isinstance(text, str) else ""
        verdict = judge_reply(
            kind,
            text,
            targets=self._targets_for(kind),
            lookup=self._lookup,
            roles=self._roles,
            repair_open=repair_open,
        )
        draft = verdict.draft
        assert draft is not None  # judge_reply always assembles
        valid = verdict.outcome == MetaBuildOutcome.VALID
        outputs: dict[str, Any] = {
            _K.BUILD_OUTCOME: verdict.outcome,
            _K.ARTIFACT: draft.document,
            _K.BUILD_SPEC: _spec_text(text),
            _K.VALIDATION_ERRORS: verdict.errors,
            _K.REVIEW_PRESENTATION: (
                build_review_presentation(draft, kind) if valid else ""
            ),
            _K.BUILD_PROGRESS: {
                "percentage": draft.progress.percentage,
                "completed": draft.progress.completed,
                "total_required": draft.progress.total_required,
                "missing": draft.progress.missing,
                "warnings": verdict.warnings,
            },
            _K.BUILD_SUMMARY: draft.summary,
        }
        kept = standing.get(_K.BUILD_OUTCOME) == MetaBuildOutcome.REPAIR
        if verdict.outcome in _WORSE and kept:
            logger.warning("A repair round broke the build: the earlier one stands")
            outputs = {key: standing[key] for key in outputs}
        outputs[_K.BUILD_PROGRESS] = {
            **outputs[_K.BUILD_PROGRESS],
            "repair_rounds_used": len(messages) // 2,
            "repair_seconds": round(_clock() - started, 1),
        }
        if repair_open and not valid:
            findings = repair_text(
                verdict.outcome, kind.value, verdict.errors, draft.document, self._roles
            )
            messages = [*messages, *repair_turn(text, findings)]
        return {"verdict": verdict.outcome, "messages": messages, **outputs}
