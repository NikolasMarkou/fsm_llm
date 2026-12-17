"""
The private tools of the ``synthesis.compile`` document (``documents/compile.json``): everything a
compile needs that a graph cannot write itself. Each is a thin shell over code that exists (the
prompts, ``reply._judge``, the gates, ``run_g6b``, ``FSMLibrary``, the policy).

Interface contract (caller: ``host``):

- ``create_compile_tools(*, policy=None, library=None, simulator=None, embed=None,
  synthesizing_model="") -> list[ToolDefinition]``: the tools of ONE compile run. The HOST owns
  every argument (a call input never names one) and the tools share the run's own facts: which
  digests passed the simulation and which were approved. Build one list per run.
- ``checked_request(goal, inputs, return_keys, min_lifecycle) -> dict``: the four inputs of a
  compile as the document reads them, or ``ValueError`` for a blank goal or a key name that is not
  a public identifier. Called before any model call.
- The tools and their results (``status`` is always ``ok``; a refusal is ``refused``, a value of
  ``core.codes.Reason``, else ``""``):
  ``compile_reuse`` -> ``{hit, found, procedure_id, version, reference, refused}`` (a stored
  procedure that may run for this request, else the near miss to show the model);
  ``compile_prompt`` -> ``{messages}``; ``compile_judge`` -> ``{ok, definition, codes, messages}``
  and ``compile_repair`` -> ``{codes, messages}`` (the transcript plus the two messages of a failed
  round); ``compile_simulate`` -> ``{outcome, reason, findings}`` (``passed``, ``failed`` or
  ``unable``); ``compile_review`` -> ``{needs, review, digest, refused}``; ``approve_procedure``
  (flagged: it runs only when the frame's approver grants it) -> ``{}``; ``compile_store`` ->
  ``{found, procedure_id, version, refused}``.
- A malformed argument raises ``ToolArgumentError``; a library that cannot be read or written
  raises ``LibraryError``, so the call state takes its failure edge.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Sequence
from typing import Any

from fsm_llm.constants import SKILL_DEFANG
from fsm_llm.core.codes import Reason, Status
from fsm_llm.core.definitions import (
    ASCII_IDENTIFIER_PATTERN,
    CompletionResponse,
    FSMDefinition,
    SynthesizeConfig,
)
from fsm_llm.core.state_kinds import declared_tool_names
from fsm_llm.core.visualize import build_fsm_graph, to_mermaid
from fsm_llm.llm import EmbedTextsFn
from fsm_llm.logging import logger
from fsm_llm.okf import capped_line, strip_unsafe_text
from fsm_llm.simulation import SimulationError, Simulator
from fsm_llm.text import safe_text
from fsm_llm.tools import READ_ONLY_ANNOTATIONS, ToolAnnotations, ToolDefinition

from .constants import (
    APPROVAL_UNTRUSTED_LABEL,
    CODE_SIMULATION_INCOMPLETE,
    GATE_SIMULATION,
    LIFECYCLE_DEPRECATED,
    LIFECYCLE_VERIFIED,
)
from .exceptions import LibraryError, SynthesisError
from .gates import GATES, GateFinding, GateReport, run_gates
from .library import FSMLibrary, LibraryRecord, digest_of
from .policy import SynthesisPolicy, check_policy, needs_approval
from .primitive_support import arg, goal_text, name_list
from .procedures import admission, lifecycle_reason
from .prompts import compile_messages, repair_message
from .reply import _judge
from .simulation import run_g6b

__all__ = ["checked_request", "create_compile_tools"]

_NO_REPLY = "(no reply)"  # the assistant turn echoed for a reply with no text
_MERMAID_CHARS = 4000  # the diagram shown to a reviewer
_GOAL_CHARS = 500  # the goal shown to a reviewer
_APPROVER = (
    "reviewer"  # what a record says of a granted approval: a callable has no identity
)
_OBJECT = {"type": "object"}
_NAMES = {"type": "array", "items": {"type": "string"}}
_WRITES = ToolAnnotations(
    read_only=False, destructive=False, idempotent=True, open_world=False
)


def checked_request(
    goal: object, inputs: Any, return_keys: Any, min_lifecycle: object
) -> dict[str, Any]:
    """The request of a compile, checked by the synthesize field's own rules; a key name must
    also be an identifier, so it can never spell a marker. ``ValueError`` otherwise."""
    if not isinstance(goal, str) or not capped_line(goal, 1):
        raise ValueError("goal must be a non-blank string")
    config = SynthesizeConfig(
        goal="x",
        inputs=inputs,
        return_keys=return_keys,
        on_failure="x",
        min_lifecycle=min_lifecycle,  # type: ignore[arg-type]
    )
    names = config.inputs + config.return_keys
    if not all(re.fullmatch(ASCII_IDENTIFIER_PATTERN, n) for n in names):
        raise ValueError("key names must be identifiers (letters, digits, _)")
    return {
        "goal": goal,
        "inputs": list(config.inputs),
        "return_keys": list(config.return_keys),
        "min_lifecycle": config.min_lifecycle,
    }


def _review_text(
    goal: str, keys: Sequence[str], report: GateReport, digest: str, simulated_: bool
) -> str:
    """What the approver reads. Every line after the label is model-authored or caller text,
    control-stripped, defanged and capped, so no field can spell the label."""
    definition = report.definition
    assert definition is not None
    states = definition.states.values()
    tools = sorted(declared_tool_names(states))
    diagram = strip_unsafe_text(to_mermaid(build_fsm_graph(definition)), multiline=True)
    summary = (
        f"{len(definition.states)} states, "
        f"{sum(len(s.transitions) for s in states)} transitions, "
        f"returns: {', '.join(keys)}, tools: {', '.join(tools) or 'none'}"
    )
    verdicts = dict(report.verdicts)
    if simulated_:
        verdicts[GATE_SIMULATION] = "pass"
    return "\n".join(
        (
            APPROVAL_UNTRUSTED_LABEL,
            f"digest: {digest}",
            f"goal: {safe_text(goal, _GOAL_CHARS)}",
            f"summary: {safe_text(summary, 400)}",
            f"gates: {', '.join(f'{g} {v}' for g, v in verdicts.items())}",
            diagram.translate(SKILL_DEFANG)[:_MERMAID_CHARS],
        )
    )


class _Run:
    """The host's objects and the facts of one compile run, shared by its tool bodies."""

    def __init__(
        self,
        policy: SynthesisPolicy,
        library: FSMLibrary | None,
        simulator: Simulator | None,
        embed: EmbedTextsFn | None,
        synthesizing_model: str,
    ) -> None:
        self.policy, self.library = policy, library
        self.simulator, self.embed = simulator, embed
        self.model = synthesizing_model
        self._lock = threading.Lock()
        self._simulated: set[str] = set()  # digests that passed G6b in this run
        self._approved: set[str] = set()  # digests the frame's approver granted

    # --- the library side -------------------------------------------------------------

    def _query(self, tool: str, inputs: Any, return_keys: Any) -> dict[str, Any]:
        assert self.library is not None
        return {
            "inputs_available": name_list(tool, "inputs", inputs),
            "return_keys": name_list(tool, "return_keys", return_keys),
            "tools_allowed": self.policy.allowed_tools,
            "embed": self.embed,
        }

    def _close_enough(self, match: Any) -> bool:
        # DECISION plan-2026-11-10T194139-2cefeb61/D-033: the threshold judges embedder cosines
        # only; a word-overlap score reuses on an exact goal (1.0) alone. Do NOT compare one
        # threshold to both scales: set overlap ignores negation and word order.
        threshold = self.policy.reuse_min_score if match.embedded else 1.0
        return bool(match.score >= threshold)

    def _hit(
        self, goal: str, query: dict[str, Any], min_lifecycle: str
    ) -> tuple[LibraryRecord, FSMDefinition] | None:
        """The best stored record that may be served for this request, with its definition,
        else ``None``. A record that is refused is skipped, so it never holds the goal."""
        library = self.library
        assert library is not None
        asked = (query["inputs_available"], query["return_keys"])
        for match in library.search(
            goal, min_lifecycle=min_lifecycle, top_k=3, **query
        ):
            record = match.record
            if not self._close_enough(match):
                return None
            definition = library.get_definition(record.digest)
            signed = (
                record.signature["inputs_required"],
                record.signature["return_keys"],
            )
            refused = None
            # it must pass as it was stored and, when the request differs, as it will run
            keys = [signed] if signed == asked else [signed, asked]
            for inputs, return_keys in keys:
                refused = refused or admission(
                    definition,
                    policy=self.policy,
                    lifecycle=record.lifecycle,
                    min_lifecycle=min_lifecycle,
                    inputs=inputs,
                    return_keys=return_keys,
                    approved=bool(record.provenance["approved_by"]),
                    gates_passed=record.provenance["gates_passed"],
                )
            # DECISION plan-2026-11-10T194139-2cefeb61/D-028
            # A stored hit that the CURRENT policy needs approved but whose record has no approver
            # is skipped, never reused and never run. Do NOT re-ask the reviewer for a hit, and do
            # NOT serve a hit on the gates alone.
            if refused is None:
                return record, definition
            logger.warning(
                f"library procedure {record.digest[:12]} is not reused ({refused}) "
                "and is skipped"
            )
        return None

    def _reference(
        self, goal: str, query: dict[str, Any], min_lifecycle: str
    ) -> dict[str, Any]:
        """The stored near miss for the compile prompt (``{}``: none). A hint only: a library
        that cannot give one is no failure of the compile."""
        library = self.library
        assert library is not None
        try:
            for match in library.near_misses(
                goal, min_lifecycle=min_lifecycle, **query
            ):
                if not self._close_enough(match):
                    continue
                stored = library.get_definition(match.record.digest)
                data = stored.model_dump(exclude_defaults=True)
                if not check_policy(data, self.policy):
                    return data
        except LibraryError:
            logger.warning("the library could not give a near miss; compiling without")
        return {}

    def compile_reuse(
        self,
        goal: Any = None,
        inputs: Any = None,
        return_keys: Any = None,
        min_lifecycle: Any = LIFECYCLE_VERIFIED,
    ) -> dict[str, Any]:
        text = goal_text("compile_reuse", goal)
        out: dict[str, Any] = {
            "status": Status.OK.value,
            "hit": False,
            "found": {},
            "procedure_id": "",
            "version": "",
            "reference": {},
            "refused": "",
        }
        query, hit = {}, None
        if self.library is not None:
            query = self._query("compile_reuse", inputs, return_keys)
            hit = self._hit(text, query, min_lifecycle)
        if hit is None:
            # a compile follows: one that could never be stored is refused before it starts
            if self.policy.require_simulation and self.simulator is None:
                return {**out, "refused": Reason.NOT_SIMULATED.value}
            if self.library is None:
                return out
            return {**out, "reference": self._reference(text, query, min_lifecycle)}
        record, definition = hit
        return {
            **out,
            "hit": True,
            "found": definition.model_dump(mode="json", exclude_defaults=True),
            "procedure_id": record.digest,
            "version": record.version,
        }

    def _stored(self, digest: str) -> LibraryRecord | None:
        if self.library is None:
            return None
        try:
            return self.library.get_record(digest)
        except LibraryError:
            return None  # absent, or corrupt: `put` raises it

    def compile_review(
        self,
        definition: Any = None,
        goal: Any = None,
        inputs: Any = None,
        return_keys: Any = None,
    ) -> dict[str, Any]:
        text = goal_text("compile_review", goal)
        ins = name_list("compile_review", "inputs", inputs)
        keys = name_list("compile_review", "return_keys", return_keys)
        report = run_gates(definition, self.policy, inputs=ins, return_keys=keys)
        out = {"status": Status.OK.value, "needs": False, "review": "", "digest": ""}
        if report.definition is None or report.data is None:
            return {**out, "refused": Reason.COMPILE_FAILED.value}
        digest = digest_of(report.definition)
        stored = self._stored(digest)
        # a deprecated digest is refused BEFORE the approver is asked: nothing leaves deprecated
        if stored is not None and stored.lifecycle == LIFECYCLE_DEPRECATED:
            return {**out, "refused": Reason.LIFECYCLE_TOO_LOW.value}
        # and so is a procedure no approval could make runnable (``approved`` is what is asked next)
        refused = admission(
            report.definition,
            policy=self.policy,
            lifecycle=LIFECYCLE_VERIFIED,
            min_lifecycle=LIFECYCLE_VERIFIED,
            inputs=ins,
            return_keys=keys,
            approved=True,
        )
        if refused is not None:
            return {**out, "refused": refused}
        needs = needs_approval(report.data, self.policy)
        with self._lock:
            ran = digest in self._simulated
        return {
            **out,
            "needs": needs,
            "review": _review_text(text, keys, report, digest, ran) if needs else "",
            "digest": digest,
            "refused": "",
        }

    # DECISION plan-2026-12-16T004830-b437dce8/D-034
    # An approval is the fact that THIS body ran, kept in the run's own memory: the body runs only
    # after the frame's approver answered `True` for this call (the tool is flagged), and
    # `compile_store` reads the set. Do NOT unflag the tool, do NOT carry the approval in a context
    # key, a record or a call input (each is data someone else can write), and do NOT let
    # `compile_store` skip the check because the graph routed here. See decisions.md D-034.
    def approve_procedure(
        self, digest: Any = None, review: Any = None
    ) -> dict[str, Any]:
        arg("approve_procedure", isinstance(digest, str) and bool(digest), "a 'digest'")
        with self._lock:
            self._approved.add(digest)
        return {"status": Status.OK.value}

    def compile_store(
        self,
        definition: Any = None,
        goal: Any = None,
        inputs: Any = None,
        return_keys: Any = None,
        min_lifecycle: Any = LIFECYCLE_VERIFIED,
    ) -> dict[str, Any]:
        text = goal_text("compile_store", goal)
        ins = name_list("compile_store", "inputs", inputs)
        keys = name_list("compile_store", "return_keys", return_keys)
        policy = self.policy
        report = run_gates(definition, policy, inputs=ins, return_keys=keys)
        out = {
            "status": Status.OK.value,
            "found": {},
            "procedure_id": "",
            "version": "",
        }
        if report.definition is None or report.data is None:
            return {**out, "refused": Reason.COMPILE_FAILED.value}
        digest = digest_of(report.definition)
        with self._lock:
            ran, approved = digest in self._simulated, digest in self._approved
        if (self.simulator is not None or policy.require_simulation) and not ran:
            return {**out, "refused": Reason.NOT_SIMULATED.value}
        if needs_approval(report.data, policy) and not approved:
            return {**out, "refused": Reason.APPROVAL_REQUIRED.value}
        # asked BEFORE `put`: a record that may not be served is never stored as verified. The
        # lifecycle the request wants is judged after, on the lifecycle the record then has.
        refused = admission(
            report.definition,
            policy=policy,
            lifecycle=LIFECYCLE_VERIFIED,
            min_lifecycle=LIFECYCLE_VERIFIED,
            inputs=ins,
            return_keys=keys,
            approved=approved,
        )
        if refused is not None:
            return {**out, "refused": refused}
        lifecycle, version = LIFECYCLE_VERIFIED, ""
        if self.library is not None:
            self.library.put(
                report.definition,
                goal=text,
                inputs_required=ins,
                return_keys=keys,
                synthesizing_model=self.model,
                gates_passed=(*GATES, GATE_SIMULATION) if ran else GATES,
                approved_by=_APPROVER if approved else None,
                lifecycle=LIFECYCLE_VERIFIED,
            )
            # `put` is idempotent: a digest stored earlier keeps its lifecycle. A draft is
            # verified in one lock hold (the compile just passed every gate); a deprecated one
            # stays deprecated and is refused, never returned as a ready procedure.
            saved = self.library.ensure_verified(digest)
            if saved.lifecycle == LIFECYCLE_DEPRECATED:
                return {**out, "refused": Reason.LIFECYCLE_TOO_LOW.value}
            lifecycle, version = saved.lifecycle, saved.version
        refused = lifecycle_reason(lifecycle, min_lifecycle)
        if refused is not None:
            return {**out, "refused": refused}
        return {
            **out,
            "found": report.data,
            "procedure_id": digest,
            "version": version,
            "refused": "",
        }

    # --- the model side ---------------------------------------------------------------

    def compile_prompt(
        self,
        goal: Any = None,
        inputs: Any = None,
        return_keys: Any = None,
        reference: Any = None,
    ) -> dict[str, Any]:
        text = goal_text("compile_prompt", goal)
        ins = name_list("compile_prompt", "inputs", inputs)
        keys = name_list("compile_prompt", "return_keys", return_keys)
        arg("compile_prompt", bool(keys), "at least one return key")
        arg(
            "compile_prompt",
            reference is None or isinstance(reference, dict),
            "'reference' an object or null",
        )
        return {
            "status": Status.OK.value,
            "messages": compile_messages(
                text, ins, keys, self.policy, reference or None
            ),
        }

    def compile_judge(
        self,
        messages: Any = None,
        reply: Any = None,
        cut_off: Any = None,
        inputs: Any = None,
        return_keys: Any = None,
    ) -> dict[str, Any]:
        ins = name_list("compile_judge", "inputs", inputs)
        keys = name_list("compile_judge", "return_keys", return_keys)
        arg(
            "compile_judge",
            isinstance(messages, list) and isinstance(reply, dict),
            "a 'messages' list and a 'reply' object",
        )
        text = reply.get("text")
        # the call input wraps the record (`{"v": record}`): a bare null is a missing input
        cut = cut_off.get("v") if isinstance(cut_off, dict) else cut_off
        # DECISION plan-2026-11-10T194139-2cefeb61/D-005
        # A reply cut off at `max_tokens` is a failed round and is NEVER parsed (a cut object can
        # still be valid JSON and mean less than the model wrote). A provider outage is no round at
        # all: the llm state raises it to the host, with no retry. Do NOT repair a reply the gates
        # did not see, and do NOT put model text in an error message.
        response = CompletionResponse(
            kind="final" if reply.get("kind") == "final" else "malformed",
            text=text if isinstance(text, str) else None,
            finish_reason="length" if cut else "stop",
        )
        report = _judge(response, self.policy, ins, keys)
        if report.definition is not None and report.data is not None:
            return {
                "status": Status.OK.value,
                "ok": True,
                "definition": report.data,
                "codes": [],
                "messages": messages,
            }
        return {
            "status": Status.OK.value,
            "ok": False,
            "definition": {},  # a `returns` field is never null
            "codes": list(dict.fromkeys(f.code for f in report.findings)),
            "messages": _round(messages, response.text, report),
        }

    def compile_repair(
        self, messages: Any = None, reply: Any = None, findings: Any = None
    ) -> dict[str, Any]:
        arg(
            "compile_repair",
            isinstance(messages, list)
            and isinstance(reply, dict)
            and isinstance(findings, list)
            and all(isinstance(f, dict) for f in findings),
            "'messages', a 'reply' object and 'findings' rows",
        )
        report = GateReport(
            tuple(
                GateFinding(
                    str(f.get("source", "")),
                    str(f.get("code", "")),
                    str(f.get("state", "")),
                    str(f.get("message", "")),
                )
                for f in findings
            )
        )
        return {
            "status": Status.OK.value,
            "codes": list(dict.fromkeys(f.code for f in report.findings)),
            "messages": _round(messages, reply.get("text"), report),
        }

    # DECISION plan-2026-11-10T194139-2cefeb61/D-048
    # A spent simulation bound is not repairable: its code reaches the document, whose `sim_repair`
    # state ends the compile on it and on either round bound. Do NOT re-ask the strong model about
    # it, and do NOT apply only one of the two round bounds (`attempts`, `sim_rounds`).
    def compile_simulate(
        self,
        definition: Any = None,
        goal: Any = None,
        inputs: Any = None,
        return_keys: Any = None,
    ) -> dict[str, Any]:
        text = goal_text("compile_simulate", goal)
        ins = name_list("compile_simulate", "inputs", inputs)
        keys = name_list("compile_simulate", "return_keys", return_keys)
        out = {"status": Status.OK.value, "outcome": "unable", "findings": []}
        if self.simulator is None:
            return {**out, "reason": Reason.NOT_SIMULATED.value}
        loaded = FSMDefinition(**definition)
        try:
            result = run_g6b(
                self.simulator,
                loaded,
                goal=text,
                inputs=ins,
                return_keys=keys,
                policy=self.policy,
            )
        except (SimulationError, SynthesisError):  # a refusal or an outage
            return {**out, "reason": Reason.NOT_SIMULATED.value}
        if result.passed:
            with self._lock:
                self._simulated.add(digest_of(loaded))
            return {**out, "outcome": "passed", "reason": ""}
        rows = [
            {"source": f.gate, "code": f.code, "state": f.state, "message": f.message}
            for f in result.findings
        ]
        incomplete = any(row["code"] == CODE_SIMULATION_INCOMPLETE for row in rows)
        return {
            **out,
            "outcome": "failed",
            "reason": CODE_SIMULATION_INCOMPLETE if incomplete else "simulation_failed",
            "findings": rows,
        }


def _round(messages: list[Any], text: object, report: GateReport) -> list[Any]:
    """The transcript plus the two messages of a failed round."""
    return [
        *messages,
        {"role": "assistant", "content": text if text else _NO_REPLY},
        {"role": "user", "content": repair_message(report)},
    ]


def create_compile_tools(
    *,
    policy: SynthesisPolicy | None = None,
    library: FSMLibrary | None = None,
    simulator: Simulator | None = None,
    embed: EmbedTextsFn | None = None,
    synthesizing_model: str = "",
) -> list[ToolDefinition]:
    """The tools of one compile run over the host's objects (see the module docstring)."""
    run = _Run(
        policy or SynthesisPolicy(), library, simulator, embed, synthesizing_model
    )
    request = {"goal": {"type": "string"}, "inputs": _NAMES, "return_keys": _NAMES}
    judged = {"definition": _OBJECT, **request}
    rows = {"type": "array", "items": _OBJECT}
    life = {"min_lifecycle": {"type": "string"}}
    ask = ["goal", "return_keys"]
    read = READ_ONLY_ANNOTATIONS
    # (body, description, properties, required, annotations)
    table: list[tuple[Any, str, dict[str, Any], list[str], ToolAnnotations]] = [
        (run.compile_reuse, "A stored procedure for the goal, or a near miss.", {**request, **life}, ask, read),
        (run.compile_prompt, "The first compile request: the system prompt and the fenced goal.", {**request, "reference": _OBJECT}, ask, read),
        (run.compile_judge, "Read one compile reply with the gates; on a failure, the repair turn.", {"messages": rows, "reply": _OBJECT, "cut_off": {}, "inputs": _NAMES, "return_keys": _NAMES}, ["messages", "reply"], read),
        (run.compile_repair, "The repair turn after a failed simulation: the findings, then the ask.", {"messages": rows, "reply": _OBJECT, "findings": rows}, ["messages", "reply", "findings"], read),
        (run.compile_simulate, "Play scripted users against a compiled procedure.", judged, ["definition", "goal"], ToolAnnotations()),
        (run.compile_review, "Whether a compiled procedure needs approval, and what to show.", judged, ["definition", "goal"], read),
        (run.approve_procedure, "Approve a compiled procedure for storing and running.", {"digest": {"type": "string"}, "review": {"type": "string"}}, ["digest", "review"], _WRITES),
        (run.compile_store, "Store a compiled procedure that passed its gates and its approval.", {**judged, **life}, ["definition", "goal"], _WRITES),
    ]  # fmt: skip
    return [
        ToolDefinition(
            name=body.__name__,
            description=description,
            parameter_schema={
                "type": "object",
                "properties": properties,
                "required": required,
            },
            execute_fn=body,
            annotations=annotations,
            requires_approval=body.__name__ == "approve_procedure",
        )
        for body, description, properties, required, annotations in table
    ]
