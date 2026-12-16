"""
``SynthesisRegistry``: what a host needs to run synthesis, in one object.

A ``synthesize`` state is loaded as ``call`` states that name the executable ``synthesis.compile``
and the tool ``synthesis_record_run``. The registry serves both: it is the ``targets=`` resolver of
that executable (the compile document, run as a frame with its own private tools) and it puts the
tool into the ``tools=`` registry. ``obtain`` runs the same document with no host conversation.

Interface contract:

- ``SynthesisRegistry(llm=None, *, model=None, library=None, policy=None, reviewer=None,
  embed=None, simulator=None, targets=None, tools=None)``. At most one of ``llm`` (the strong
  ``LLMInterface``) and ``model`` (a name, a ``LiteLLMInterface`` is built); with neither a compile
  frame speaks on the host ``API``'s interface. ``reviewer`` is the approval callback
  (``reviewer(request) -> bool``, only ``True`` approves; ``None``: a procedure that needs approval
  is refused). ``targets`` is the host's own resolver for every other target and ``tools`` the
  host's ``ToolRegistry``, which gets the run-count tool registered. ``ValueError`` for both
  ``llm`` and ``model``.
- ``admits_graph_value(result_key, data, digest) -> bool``: what the engine asks before it runs
  the value of a synthesize state: ``True`` for a graph this registry handed out as the
  procedure the context names and, only under a policy without ``require_approval``, for any
  other value (the eval gate still judges it). A value that is not admitted ends
  ``failed/run_lost`` and is never counted; after a restart the registry has handed out nothing.
- ``API.from_definition(host, **registry.api_options(), ...)`` runs a host definition. The compile
  and the steps around the run are turns of the conversation: ``run_until_terminal`` needs nothing
  more, and a host that answers one user message per turn calls ``drive(api, conversation_id)``
  after each, which advances while a synthesize state is at work and returns the replies.
- ``obtain(goal, *, inputs=(), return_keys, min_lifecycle="verified") -> Obtained`` (``aobtain``
  its async body): a stored procedure that may be reused, else a compile. Raises ``ValueError``
  for bad arguments before any call, ``SynthesisRefusedError`` (``code``: a reason) for a refusal
  and ``SynthesisError`` for a compile that never passed (``details["rounds"]``: the failure codes
  of each round) or a provider outage (chained from ``LLMResponseError``).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from importlib import resources
from typing import Any

from fsm_llm.aio import run_sync
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    FSMDefinition,
    LLMResponseError,
    RunBudgetExceededError,
    definition_digest,
)
from fsm_llm.core.definitions.expand import expand_document
from fsm_llm.core.definitions.synthesize_form import (
    COMPILE_TARGET,
    ORIGIN,
    RECORD_RUN_TOOL,
    procedure_id_key,
)
from fsm_llm.core.verify.eval_gate import read_graph_value
from fsm_llm.engine.api import API
from fsm_llm.engine.kinds.frames import FrameEnd, FrameRefusedError, FrameResult
from fsm_llm.engine.kinds.targets import ResolvedTarget, TargetResolver
from fsm_llm.llm import EmbedTextsFn, LiteLLMInterface, LLMInterface, interface_model
from fsm_llm.logging import logger
from fsm_llm.policy import HumanInTheLoop
from fsm_llm.runtime import to_jsonable
from fsm_llm.simulation import Simulator
from fsm_llm.tools import ToolDefinition, ToolRegistry

from .compile_primitives import checked_request, create_compile_tools
from .exceptions import SynthesisError, SynthesisRefusedError
from .library import FSMLibrary
from .policy import SynthesisPolicy
from .simulation import checked_roles


@dataclass(frozen=True)
class Obtained:
    """A procedure that may run: its library digest, its definition as the compile wrote it
    (``data``), its version (``None`` without a library) and the failure codes of each compile
    round that did not pass before it (``()`` for a reuse)."""

    digest: str
    data: dict[str, Any]
    version: str | None
    rounds: tuple[tuple[str, ...], ...] = ()

    @property
    def definition(self) -> FSMDefinition:
        return FSMDefinition(**self.data)


def _document(policy: SynthesisPolicy, simulate: bool) -> FSMDefinition:
    text = (
        resources.files(__package__)
        .joinpath("documents/compile.json")
        .read_text(encoding="utf-8")
    )
    options = {
        "max_tokens": policy.max_compile_tokens,
        "attempts": 1 + policy.max_repair_rounds,
        "simulate": simulate,
        "sim_rounds": policy.max_simulation_rounds,
    }
    return FSMDefinition(**expand_document(json.loads(text), options))


def _outcome(
    state_id: str, data: Mapping[str, Any], definition: FSMDefinition
) -> FrameResult:
    """What an ended compile gives its call: the procedure, or a failure with its reason."""
    result = definition.states[state_id].result
    if result is None:  # a state that is no end of the document
        return FrameResult(Status.FAILED, Reason.UNEXPECTED_ERROR)
    if result.status is Status.OK:
        outputs = {
            "procedure": data["found"],
            "procedure_id": data["procedure_id"],
            "version": data["version"],
        }
        return FrameResult(Status.OK, outputs=outputs)
    named: Any = None
    if state_id == "refused":
        named = data.get("refused")
    elif state_id == "unapproved":
        record = data.get("approve_result")
        named = record.get("reason") if isinstance(record, Mapping) else None
    try:
        reason = Reason.from_string(named) if named else result.reason
    except ValueError:
        reason = result.reason
    return FrameResult(Status.FAILED, reason)


@dataclass
class _CompileFrame:
    """One run of the compile document: an ``OpenFrame``."""

    definition: FSMDefinition
    tools: Any
    approver: Any
    seed: Mapping[str, Any]
    max_steps: int | None
    max_seconds: float | None
    llm_interface: LLMInterface | None
    issued: Callable[[str, Any], None]
    failed: FrameResult | None = None
    seconds_exempt: frozenset[str] = frozenset({"approve", "store"})
    transient_keys: tuple[str, ...] = ()
    instance_identity: str | None = field(init=False)
    #: every tool of a compile is its own step and runs no tool of the host
    private_steps: Mapping[str, frozenset[str]] = field(init=False)

    def __post_init__(self) -> None:
        self.instance_identity = definition_digest(self.definition)
        self.private_steps = {t.name: frozenset() for t in self.tools.list_tools()}

    def before_step(self, view: Any, step: int) -> None:
        return None

    def failure(self, error: Exception) -> FrameResult:
        return FrameResult(Status.FAILED, Reason.UNEXPECTED_ERROR)

    def outcome(self, state_id: str, data: Mapping[str, Any]) -> FrameResult:
        result = _outcome(state_id, data, self.definition)
        if result.status is Status.OK:
            self.issued(result.outputs["procedure_id"], result.outputs["procedure"])
        return result

    def finish(self, view: Any, end: FrameEnd) -> FrameResult:
        if not end.ended:
            return FrameResult(Status.ABORTED, Reason.BUDGET_SPENT)
        return self.outcome(end.state_id, view.get_data(""))


class SynthesisRegistry:
    """The host side of synthesis (see the module docstring for the contract)."""

    def __init__(
        self,
        llm: LLMInterface | None = None,
        *,
        model: str | None = None,
        library: FSMLibrary | None = None,
        policy: SynthesisPolicy | None = None,
        reviewer: Callable[[Any], Any] | None = None,
        embed: EmbedTextsFn | None = None,
        simulator: Simulator | None = None,
        targets: TargetResolver | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        if llm is not None and model is not None:
            raise ValueError("pass at most one of llm or model")
        self.llm: LLMInterface | None = (
            LiteLLMInterface(model=model) if model is not None else llm
        )
        if simulator is not None and self.llm is not None:
            checked_roles(
                simulator, self.llm
            )  # a judge that is not distinct is refused
        self.library = library
        self.policy = policy or SynthesisPolicy()
        self.reviewer = reviewer
        self.simulator = simulator
        self._embed = embed
        self._targets = targets
        self._document = _document(self.policy, simulator is not None)
        self._lock = threading.Lock()
        # procedure digest -> digest of the value handed out -> runs not counted yet
        self._issued: dict[str, dict[str, int]] = {}
        self.tools = ToolRegistry() if tools is None else tools
        self.tools.register(
            ToolDefinition(
                name=RECORD_RUN_TOOL,
                description="Count one finished run of a procedure this host obtained.",
                parameter_schema={
                    "type": "object",
                    "properties": {
                        "procedure_id": {"type": "string"},
                        "status": {"type": "string"},
                        "reason": {"type": "string"},
                        "graph_digest": {"type": "string"},
                    },
                    "required": ["procedure_id", "status"],
                },
                execute_fn=self._record_run,
            )
        )

    def api_options(self) -> dict[str, Any]:
        """The ``targets=`` and ``tools=`` of an ``API`` that runs synthesize states."""
        return {"targets": self, "tools": self.tools}

    def drive(self, api: API, conversation_id: str) -> list[str]:
        """Advance *conversation_id* while a synthesize state is at work and no procedure waits
        for the user; the replies of those steps, empty ones left out."""
        replies: list[str] = []
        for _ in range(4 * (20 + 6 * (1 + self.policy.max_repair_rounds))):
            if api.has_conversation_ended(conversation_id):
                break
            frame = api.conversation_stacks[conversation_id][-1]
            state = frame.fsm_definition.states[api.get_current_state(conversation_id)]
            if state.origin != ORIGIN and frame.fsm_definition != self._document:
                break
            replies.append(api.advance(conversation_id).response or "")
        return [reply for reply in replies if reply]

    def resolve_target(
        self, target_id: str, *, conversation_id: str | None = None
    ) -> ResolvedTarget | None:
        if target_id == COMPILE_TARGET:
            return ResolvedTarget(
                definition=self._document,
                template_identity=definition_digest(self._document),
                instance_identity=definition_digest(self._document),
                outputs=("procedure", "procedure_id", "version"),
                program=self,
            )
        if self._targets is None:
            return None
        return self._targets.resolve_target(target_id, conversation_id=conversation_id)

    def build(
        self, inputs: Mapping[str, Any], *, llm_interface: Any, approver: Any
    ) -> _CompileFrame:
        """One compile run (``FrameProgram``). The host ``API``'s approver is not used: only
        this registry's ``reviewer`` may approve a procedure."""
        try:
            seed = checked_request(
                inputs.get("goal"),
                inputs.get("inputs", ()),
                inputs.get("return_keys"),
                inputs.get("min_lifecycle", "verified"),
            )
        except ValueError as error:
            raise FrameRefusedError(str(error)) from error
        return self._open(seed, self.llm or llm_interface)

    def _open(self, seed: Mapping[str, Any], strong: LLMInterface) -> _CompileFrame:
        policy = self.policy
        # DECISION plan-2026-12-16T004830-b437dce8/D-034
        # A judge that is not distinct from the strong model is refused here, before the frame
        # exists, and a required simulation with no simulator by `compile_reuse` when nothing
        # stored fits: both before the first model request. Do NOT move either behind the first
        # request: the rounds would be spent first. See decisions.md D-034.
        if self.simulator is not None:
            try:
                checked_roles(self.simulator, strong)
            except SynthesisRefusedError as error:
                raise FrameRefusedError(str(error)) from error
        registry = ToolRegistry()
        for tool in create_compile_tools(
            policy=policy,
            library=self.library,
            simulator=self.simulator,
            embed=self._embed,
            synthesizing_model=interface_model(strong) or "",
        ):
            registry.register(tool)
        reviewer = self.reviewer
        return _CompileFrame(
            definition=self._document,
            tools=registry,
            approver=None
            if reviewer is None
            else HumanInTheLoop(approval_callback=reviewer),
            seed=seed,
            max_steps=20 + 6 * (1 + policy.max_repair_rounds),
            max_seconds=float(policy.max_synthesis_seconds),
            llm_interface=self.llm,
            issued=self._note_issued,
        )

    def _note_issued(self, digest: str, procedure: Any) -> None:
        value = read_graph_value(to_jsonable(procedure))
        if isinstance(value, str):  # not a value a run state could evaluate
            return
        with self._lock:
            values = self._issued.setdefault(digest, {})
            values[value.digest] = values.get(value.digest, 0) + 1

    def admits_graph_value(
        self, result_key: str, data: Mapping[str, Any], digest: str
    ) -> bool:
        """Whether the run state under *result_key* may evaluate the value with *digest* (see the
        module docstring)."""
        procedure_id = data.get(procedure_id_key(result_key))
        with self._lock:
            issued = isinstance(procedure_id, str) and digest in self._issued.get(
                procedure_id, {}
            )
        return issued or not self.policy.require_approval

    def _record_run(
        self,
        procedure_id: Any = None,
        status: Any = None,
        reason: Any = None,
        graph_digest: Any = None,
    ) -> dict[str, Any]:
        """The body of ``synthesis_record_run``: counts an ``ok`` or ``failed`` run, once per
        procedure this registry handed out. Not counted: a run of another value than the one
        handed out (*graph_digest*, when given), a run that was lost, and an ``aborted`` run (a
        spent frame budget says nothing about the procedure)."""
        key = procedure_id if isinstance(procedure_id, str) else ""
        with self._lock:
            values = self._issued.get(key, {})
            given = next(iter(values), "") if graph_digest is None else graph_digest
            ran = given if isinstance(given, str) else ""
            left = values.get(ran, 0)
            if left:
                values[ran] = left - 1
                if left == 1:
                    del values[ran]
                if not values:
                    del self._issued[key]
        counted = (
            bool(left)
            and self.library is not None
            and reason != Reason.RUN_LOST.value
            and status in (Status.OK.value, Status.FAILED.value)
        )
        if counted:
            assert self.library is not None
            try:
                self.library.record_run(
                    procedure_id,
                    status == Status.OK.value,
                    trust_after_successes=self.policy.trust_after_successes,
                )
            except SynthesisError:  # the run happened; a library fault must not undo it
                logger.warning(f"could not count the run of {procedure_id[:12]}")
                counted = False
        return {"status": Status.OK.value, "counted": counted}

    def obtain(
        self,
        goal: str,
        *,
        inputs: Sequence[str] = (),
        return_keys: Sequence[str],
        min_lifecycle: str = "verified",
    ) -> Obtained:
        """A procedure for *goal* that may run: a reuse, else a compile (see the module text)."""
        return run_sync(
            self.aobtain(
                goal,
                inputs=inputs,
                return_keys=return_keys,
                min_lifecycle=min_lifecycle,
            )
        )

    async def aobtain(
        self,
        goal: str,
        *,
        inputs: Sequence[str] = (),
        return_keys: Sequence[str],
        min_lifecycle: str = "verified",
    ) -> Obtained:
        """The async body of ``obtain`` (same contract)."""
        seed = checked_request(goal, inputs, return_keys, min_lifecycle)
        if self.llm is None:
            raise ValueError("obtain needs a registry built with llm= or model=")
        try:
            frame = self._open(seed, self.llm)
        except FrameRefusedError as error:
            if isinstance(error.__cause__, SynthesisRefusedError):
                raise error.__cause__ from None
            raise SynthesisRefusedError(str(error), error.reason.value) from error
        api = API.from_definition(
            frame.definition,
            llm_interface=self.llm,
            tools=frame.tools,
            approver=frame.approver,
        )
        rounds: list[Any] = []
        try:
            conversation_id, _ = await api.astart_conversation(dict(frame.seed))
            try:
                await api.arun_until_terminal(
                    conversation_id,
                    max_steps=frame.max_steps or 1,
                    max_seconds=frame.max_seconds,
                    seconds_exempt_states=tuple(frame.seconds_exempt),
                    dwell_steps=None,
                )
            finally:
                data = api.get_data(conversation_id)
                state_id = api.get_current_state(conversation_id)
                rounds = [
                    tuple(row["codes"]) for row in data.get("failed_rounds") or ()
                ]
        except LLMResponseError as error:
            raise SynthesisError(
                "the strong model call failed", {"rounds": rounds}
            ) from error
        except RunBudgetExceededError as error:
            raise SynthesisError(
                "the compile budget was spent", {"rounds": rounds}
            ) from error
        finally:
            api.close()
        result = frame.outcome(state_id, data)
        if result.status is Status.OK:
            return Obtained(
                result.outputs["procedure_id"],
                result.outputs["procedure"],
                result.outputs["version"] or None,
                tuple(rounds),
            )
        reason = result.reason or Reason.UNEXPECTED_ERROR
        if reason is Reason.COMPILE_FAILED:
            last = ", ".join(rounds[-1]) if rounds else "none"
            raise SynthesisError(
                f"no procedure was obtained after {len(rounds)} failed round(s); "
                f"last codes: {last}",
                {"rounds": rounds},
            )
        raise SynthesisRefusedError(
            f"no procedure was obtained: {reason.value}",
            reason.value,
            {"rounds": rounds},
        )
