"""What the handler path of the wave-two patterns and presets did, recorded before they are converted (plan 791517ca, step 0).

Plan 791517ca (One Graph v3, plan 4) turns the presets ``code-review``, ``data-extraction``, ``summarize``,
``verified_react`` and ``auto_memory`` and the patterns ``maker_checker``, ``debate``,
``evaluator_optimizer`` and ``prompt_chain`` from handler-library patterns into graph documents, and deletes
the handler code only they used. A graph twin is pinned against what the handler path DID, so the outcomes of
the handler path are frozen here, before any of them is converted, as data:
``tests/fixtures/executables/handler_expected_wave2.json``.

The fixture is written ONCE from the handler path at commit bdeb87da (the parent of this plan) by
``python -m tests.wave2_frozen --write``. That command refuses to run once any scenario of the table builds
a graph-mode agent (``_refuse_after_conversion``): after a conversion the live agent is the graph twin, and a
rewrite would record the twin as if it were the handler path. A difference between a graph twin and a cell is
a graph that now behaves otherwise; nothing may edit the file by hand to make a graph run pass.

Interface contract:

- ``SCENARIOS``: ``{"<family>/<scenario>": Scenario}``. ``family`` is a pattern (``maker_checker``,
  ``debate``, ``evaluator_optimizer``, ``prompt_chain``) or a preset (``code-review``, ``data-extraction``,
  ``summarize``, ``verified_react``, ``auto_memory``). ``Scenario.step`` is the step of plan 791517ca that
  converts the family and must make the graph twin match the cell (presets: 3, maker_checker: 4, debate: 5,
  evaluator_optimizer: 6, prompt_chain: 7). ``Scenario.build(model, rec)`` returns a fresh agent wired to a
  fresh ``WaveModel`` through the PUBLIC class (``MakerCheckerAgent``, ``PatternAgent`` over the shipped
  preset file, ``VerifiedReactAgent``, ...); ``rec`` is a dict a builder may fill with what its host
  callables saw (the evaluator and gate calls).
- ``run_scenario(name) -> dict``: the record of one run: ``step``, ``note``, ``outcome`` (answer, status,
  success, stop reason, structured output, tools used, iterations, the tool names of the trace and the
  reasoning of each call), ``marks`` (``{marker: bool}``: a marker text of the scenario occurs in at least
  one request the scripted model received: the feedback of a retry, a recalled memory, a reflection note,
  a persona), ``extra`` (what the host's own objects hold after the run: the memory store, the outputs the evaluator
  was given) and
  ``informational`` (what a host callable saw that a conversion may change on purpose: the context
  keys of the evaluator and of a gate; the BREAKING bullet of D2 of plan 791517ca). Failure mode: a run that
  raises is recorded as ``{"raised": <type name>}`` in ``outcome``, never propagated.
- ``data() -> dict`` and ``cell(name) -> dict``: the parsed fixture (cached) and one scenario of it; a name
  the freeze never ran is a ``KeyError`` that says how to extend the freeze.
- ``freeze() -> dict``: every scenario run once (the content of the fixture); ``python -m tests.wave2_frozen
  --write`` writes it.

Scenarios a later step must match (``outcome`` and ``marks`` equal, ``extra`` equal; ``informational`` only
where the step names the break):

- step 3 (presets on the graph ``react``): every ``code-review/*``, ``data-extraction/*``, ``summarize/*``,
  ``verified_react/*`` and ``auto_memory/*`` cell. ``verified_react/retry_then_accepted`` and
  ``rejected_exhausted`` must show the retry feedback in a later request; ``auto_memory/recall_all`` and
  ``recall_floor`` must show the recalled memory in a request; the store contents after a run
  (``extra``) decide ``auto_remember`` and ``remember_only_on_success``.
- step 4 (``maker_checker``): the four cells; ``cap_forced`` is the cap and ``iteration_ceiling`` the step
  ceiling of the handler path (``forced_pass``, ``success`` False).
- step 5 (``debate``): the five cells; ``no_proposition`` is ``no_result`` (a reply argued from nothing is no
  result); the two cap cells end ``forced_pass``.
- step 6 (``evaluator_optimizer``): the six cells. ``evaluator_raises`` and ``evaluator_bad_value`` end
  ``forced_pass`` after the refinement cap, never a crash. ``informational.evaluator_context_keys`` records
  the whole context (internal keys included) the handler path hands the callable: the conversion narrows it
  on purpose (D2, BREAKING).
- step 7 (``prompt_chain``): the seven cells. ``gate_raises`` is a QUIRK of the handler path (a raising gate
  ends the chain after the gated step and ships ``ok``); the graph twin may refuse it instead, and the step
  records the decision. ``informational.gate_context_keys`` is the context a gate saw.
"""

from __future__ import annotations

import functools
import json
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from fsm_llm import agents as A
from fsm_llm.agents import AgentConfig
from fsm_llm.agents import pattern_files as pf
from fsm_llm.agents.pattern_agent import PatternAgent
from fsm_llm.agents.pattern_graph import is_graph_pattern
from tests import handler_frozen as hf
from tests import pattern_runs as R
from tests.test_fsm_llm.kind_corpus import _frozen_today

PATH = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "executables"
    / "handler_expected_wave2.json"
)
#: The commit whose handler path the fixture records (the parent of plan 791517ca).
FROZEN_AT = "bdeb87da"
REGENERATE = (
    f"the fixture is frozen from the handler path at commit {FROZEN_AT} and cannot be rewritten once a "
    "family is converted; a cell the freeze never ran is a test asking for something new: extend the "
    "freeze from a git archive of that commit, do not edit the file (plan 791517ca, step 0)"
)


class Structured(BaseModel):
    """The ``output_schema`` of the structured scenarios."""

    answer: str
    score: int


class WaveModel(R.ScriptedModel):
    """A ``ScriptedModel`` whose fields and reply a scenario can move by call number.

    ``answers`` maps a field name to ``fn(n) -> value`` where ``n`` is how many times that field was asked
    (1 on the first ask); ``reply`` is ``fn(n) -> text`` for the n-th reply request. Every other field
    answers as ``ScriptedModel`` does, so a scenario states only what it changes.
    """

    def __init__(
        self,
        tool: str = "search",
        *,
        answers: Mapping[str, Callable[[int], Any]] | None = None,
        reply: Callable[[int], str] | None = None,
        **script: Any,
    ) -> None:
        super().__init__(tool, **script)
        self.answers = dict(answers or {})
        self.reply = reply
        self.replies = 0

    def extract_field(self, request: Any) -> Any:
        response = super().extract_field(request)
        fn = self.answers.get(request.field_name)
        if fn is None:
            return response
        return response.model_copy(
            update={"value": fn(self.counts[request.field_name])}
        )

    def generate_response(self, request: Any) -> Any:
        response = super().generate_response(request)
        self.replies += 1
        if self.reply is None:
            return response
        return response.model_copy(update={"message": self.reply(self.replies)})


@dataclass(frozen=True)
class Scenario:
    """One scripted run of the handler path (see the module text)."""

    step: int
    build: Callable[[WaveModel, dict[str, Any]], Any]
    note: str
    task: str = R._TASK
    tool: str = "search"
    script: Mapping[str, Any] = field(default_factory=dict)
    answers: Mapping[str, Callable[[int], Any]] = field(default_factory=dict)
    reply: Callable[[int], str] | None = None
    marks: tuple[str, ...] = ()


_NEVER = R._NEVER_ENDS
_LOW = {
    "quality_score": lambda n: 0.1,
    "checker_passed": lambda n: False,
    "checker_feedback": lambda n: f"fix-{n}",
}
_DRAFTS = {"draft_output": lambda n: f"draft-{n}"}


def _kw(model: WaveModel, **config: Any) -> dict[str, Any]:
    return {
        "config": AgentConfig(model="mock-model", **{"max_iterations": 5, **config}),
        "llm_interface": model,
    }


# ---------------------------------------------------------------- maker_checker (step 4)


def _maker(max_revisions: int = 3, **config: Any) -> Callable[..., Any]:
    return lambda m, rec: A.MakerCheckerAgent(
        "make it",
        "check it",
        max_revisions=max_revisions,
        **_kw(m, **config),
    )


def _maker_checker() -> dict[str, Scenario]:
    return {
        "maker_checker/answered_first": Scenario(
            4,
            _maker(),
            "the checker passes the first draft",
            answers=_DRAFTS,
        ),
        "maker_checker/revise_then_pass": Scenario(
            4,
            _maker(5),
            "one failed check, a revision, then a pass; the checker feedback reaches the revision",
            answers={
                **_DRAFTS,
                "quality_score": lambda n: 0.1 if n < 2 else 0.9,
                "checker_passed": lambda n: n >= 2,
                "checker_feedback": lambda n: f"fix-{n}",
            },
            marks=("fix-1",),
        ),
        "maker_checker/cap_forced": Scenario(
            4,
            _maker(3),
            "the checker never passes: the cap on checks forces the pass (forced_pass, success False)",
            answers={**_DRAFTS, **_LOW},
            marks=("fix-1", "fix-2"),
        ),
        "maker_checker/iteration_ceiling": Scenario(
            4,
            _maker(9, max_iterations=4),
            "the cap is far away: the iteration limiter of the config forces the pass",
            answers={**_DRAFTS, **_LOW},
        ),
    }


# ---------------------------------------------------------------- debate (step 5)


def _debate(num_rounds: int, **kw: Any) -> Callable[..., Any]:
    return lambda m, rec: A.DebateAgent(num_rounds=num_rounds, **kw, **_kw(m))


def _debates() -> dict[str, Scenario]:
    never = {"consensus_reached": lambda n: False}
    return {
        "debate/consensus_round_one": Scenario(
            5,
            _debate(3),
            "the judge reaches consensus at once: one round, then conclude",
            answers={"consensus_reached": lambda n: True},
            reply=lambda n: f"conclusion-{n}",
        ),
        "debate/two_rounds_cap": Scenario(
            5,
            _debate(2),
            "no consensus in 2 rounds: the round cap forces it (forced_pass, success False)",
            answers=never,
        ),
        "debate/five_rounds_consensus_at_three": Scenario(
            5,
            _debate(5),
            "consensus at the third judgement of a 5 round debate",
            answers={"consensus_reached": lambda n: n >= 3},
        ),
        "debate/five_rounds_cap": Scenario(
            5,
            _debate(5),
            "no consensus in 5 rounds: the round cap forces it",
            answers=never,
        ),
        "debate/no_proposition": Scenario(
            5,
            _debate(2),
            "consensus with an empty proposition: no_result (a reply argued from nothing is no result)",
            answers={
                "proposition": lambda n: "",
                "consensus_reached": lambda n: True,
            },
        ),
        "debate/custom_personas": Scenario(
            5,
            _debate(
                2,
                proposer_persona="A cautious systems engineer",
                critic_persona="A bold product designer",
                judge_persona="A neutral technical editor",
            ),
            "the three personas reach the requests",
            answers={"consensus_reached": lambda n: True},
            marks=(
                "A cautious systems engineer",
                "A bold product designer",
                "A neutral technical editor",
            ),
        ),
    }


# ---------------------------------------------------------------- evaluator_optimizer (step 6)


def _evaluator(
    passes_from: int | None,
    rec: dict[str, Any],
    *,
    raises: bool = False,
    bad: bool = False,
) -> Callable[[str, dict[str, Any]], Any]:
    """An evaluation function that fails the first ``passes_from - 1`` outputs; ``rec`` keeps its calls."""
    calls: list[str] = rec.setdefault("evaluator_outputs", [])
    keys: list[list[str]] = rec.setdefault("evaluator_context_keys", [])

    def evaluate(output: str, context: dict[str, Any]) -> Any:
        calls.append(output)
        keys.append(sorted(context))
        if raises:
            raise RuntimeError("the evaluator broke")
        if bad:
            return "not an EvaluationResult"
        passed = passes_from is not None and len(calls) >= passes_from
        return A.EvaluationResult(
            passed=passed, score=0.5, feedback=f"feedback-{len(calls)}"
        )

    return evaluate


def _evalopt(
    passes_from: int | None,
    max_refinements: int = 3,
    **flags: bool,
) -> Callable[..., Any]:
    return lambda m, rec: A.EvaluatorOptimizerAgent(
        _evaluator(passes_from, rec, **flags),
        max_refinements=max_refinements,
        **_kw(m),
    )


def _evaluator_optimizer() -> dict[str, Scenario]:
    gen = {"generated_output": lambda n: f"gen-{n}"}
    return {
        "evaluator_optimizer/pass_first": Scenario(
            6, _evalopt(1), "the first output passes", answers=gen
        ),
        "evaluator_optimizer/refine_then_pass": Scenario(
            6,
            _evalopt(3),
            "two failed evaluations, two refinements, then a pass; the feedback reaches the refinement",
            answers=gen,
            marks=("feedback-1", "feedback-2"),
        ),
        "evaluator_optimizer/cap_forced": Scenario(
            6,
            _evalopt(None, max_refinements=2),
            "the evaluator never passes: the refinement cap forces the pass (forced_pass, success False)",
            answers=gen,
        ),
        "evaluator_optimizer/cap_zero": Scenario(
            6,
            _evalopt(None, max_refinements=0),
            "no refinement allowed: the first failing verdict is forced",
            answers=gen,
        ),
        "evaluator_optimizer/evaluator_raises": Scenario(
            6,
            _evalopt(None, raises=True),
            "the evaluation function raises: treated as a failing verdict, the cap forces the pass",
            answers=gen,
        ),
        "evaluator_optimizer/evaluator_bad_value": Scenario(
            6,
            _evalopt(None, bad=True),
            "the evaluation function returns a value that is no EvaluationResult",
            answers=gen,
        ),
    }


# ---------------------------------------------------------------- prompt_chain (step 7)


def _gate(rec: dict[str, Any], answer: bool | None) -> Callable[[dict[str, Any]], bool]:
    """A validation function: ``answer`` is its verdict, ``None`` makes it raise; ``rec`` keeps what it saw."""
    keys: list[list[str]] = rec.setdefault("gate_context_keys", [])

    def validate(context: dict[str, Any]) -> bool:
        keys.append(sorted(context))
        if answer is None:
            raise RuntimeError("the gate broke")
        return answer

    return validate


def _steps(
    count: int, gates: Mapping[int, bool | None], rec: dict[str, Any]
) -> list[Any]:
    return [
        A.ChainStep(
            step_id=f"s{i}",
            name=f"step {i}",
            extraction_instructions=f"extract {i}",
            response_instructions=f"respond {i}",
            validation_fn=_gate(rec, gates[i]) if i in gates else None,
        )
        for i in range(count)
    ]


def _chain(count: int, **gates: bool | None) -> Callable[..., Any]:
    """A chain of *count* steps; ``gates`` maps ``i<n>`` to the verdict of the gate of step n."""
    by_index = {int(name[1:]): verdict for name, verdict in gates.items()}
    return lambda m, rec: A.PromptChainAgent(_steps(count, by_index, rec), **_kw(m))


def _prompt_chain() -> dict[str, Scenario]:
    results = {"chain_step_result": lambda n: f"result-{n}"}
    return {
        "prompt_chain/ungated_1": Scenario(
            7, _chain(1), "one step, no gate", answers=results
        ),
        "prompt_chain/ungated_3": Scenario(
            7, _chain(3), "three steps, no gate", answers=results
        ),
        "prompt_chain/ungated_10": Scenario(
            7, _chain(10), "ten steps, no gate", answers=results
        ),
        "prompt_chain/gated_pass": Scenario(
            7,
            _chain(3, i1=True, i2=True),
            "two gated steps that pass",
            answers=results,
        ),
        "prompt_chain/gate_fails_middle": Scenario(
            7,
            _chain(3, i1=False, i2=True),
            "the gate of the second step fails: the chain stops there (gate_failed, success False)",
            answers=results,
        ),
        "prompt_chain/gate_fails_first": Scenario(
            7,
            _chain(2, i0=False),
            "the gate of the first step fails",
            answers=results,
        ),
        "prompt_chain/gate_raises": Scenario(
            7,
            _chain(3, i1=None, i2=True),
            "QUIRK of the handler path: a raising gate ends the chain after the gated step and ships ok",
            answers=results,
        ),
    }


# ---------------------------------------------------------------- presets (step 3)


def _preset(
    name: str,
    *,
    tools: Callable[[], Any] = R._tools,
    hitl: Callable[[], Any] | None = None,
    **config: Any,
) -> Callable[..., Any]:
    """``PatternAgent`` over the shipped preset file *name* (the route ``create_agent`` and the registry take)."""
    return lambda m, rec: PatternAgent(
        pf.load_envelope(name),
        tools(),
        config=AgentConfig(model="mock-model", **config),
        hitl=hitl() if hitl is not None else None,
        llm_interface=m,
    )


def _plain_presets() -> dict[str, Scenario]:
    out: dict[str, Scenario] = {}
    for name in ("code-review", "data-extraction", "summarize"):
        out |= {
            f"{name}/answered": Scenario(
                3, _preset(name, max_iterations=5), "one tool call, then the answer"
            ),
            f"{name}/forced_stop": Scenario(
                3,
                _preset(name, max_iterations=5),
                "the model never ends: the iteration cap stops it (max_iterations, aborted)",
                script=_NEVER,
            ),
            f"{name}/stall": Scenario(
                3,
                _preset(name, max_iterations=5),
                "the model names no tool and never ends: the stall guard stops it (stalled)",
                tool="none",
                script=_NEVER,
            ),
        }
    out |= {
        "code-review/approval_granted": Scenario(
            3,
            _preset(
                "code-review",
                tools=lambda: R._tools(flagged=True),
                hitl=R._hitl,
                max_iterations=5,
            ),
            "a flagged tool and an approver that says yes: the tool runs",
        ),
        "code-review/approval_denied": Scenario(
            3,
            _preset(
                "code-review",
                tools=lambda: R._tools(flagged=True),
                hitl=R._denying,
                max_iterations=5,
            ),
            "a flagged tool and an approver that says no: the tool never runs, the cap stops the run",
        ),
        "data-extraction/structured": Scenario(
            3,
            _preset("data-extraction", output_schema=Structured, max_iterations=5),
            "an output schema and a JSON reply: structured_output is the parsed model",
            reply=lambda n: '{"answer": "extracted", "score": 3}',
        ),
        "summarize/file_default_cap": Scenario(
            3,
            _preset("summarize"),
            "no max_iterations in the host config: the file's own default (3) is the cap",
            script=_NEVER,
        ),
    }
    return out


def _verifier(accept_from: int) -> Callable[[str, dict[str, Any]], Any]:
    seen: list[str] = []

    def verify(answer: str, context: dict[str, Any]) -> Any:
        seen.append(answer)
        return {"ok": len(seen) >= accept_from, "feedback": f"retry-note-{len(seen)}"}

    return verify


def _verified(
    accept_from: int | None = None, *, retries: int = 1, **config: Any
) -> Callable[..., Any]:
    def build(m: WaveModel, rec: dict[str, Any]) -> Any:
        extra = {"verification_fn": _verifier(accept_from)} if accept_from else {}
        return A.VerifiedReactAgent(
            R._tools(),
            max_verify_retries=retries,
            **_kw(m, **extra, **config),
        )

    return build


def _verified_react() -> dict[str, Scenario]:
    return {
        "verified_react/accepted_first": Scenario(
            3,
            _verified(1),
            "the verifier accepts the first answer: one attempt",
            marks=("retry-note-1",),
        ),
        "verified_react/retry_then_accepted": Scenario(
            3,
            _verified(2),
            "the verifier rejects once: a second attempt runs with the feedback folded into the task",
            marks=("retry-note-1",),
        ),
        "verified_react/rejected_exhausted": Scenario(
            3,
            _verified(99, retries=2),
            "the verifier rejects every attempt: three attempts, then verification_failed",
            marks=("retry-note-1", "retry-note-2"),
        ),
        "verified_react/periodic_reflection": Scenario(
            3,
            _verified(reflect_every_n=1),
            "reflect_every_n=1 on a run that never ends: the reflection note reaches the requests",
            script=_NEVER,
            marks=("[Reflection]",),
        ),
        "verified_react/no_verifier": Scenario(
            3, _verified(), "no verification_fn: behaves as the plain react"
        ),
        "verified_react/approval_denied": Scenario(
            3,
            lambda m, rec: A.VerifiedReactAgent(
                R._tools(flagged=True), hitl=R._denying(), **_kw(m)
            ),
            "a flagged tool and an approver that says no: the tool never runs, the cap stops the run",
        ),
    }


def _auto_memory(**options: Any) -> Callable[..., Any]:
    def build(m: WaveModel, rec: dict[str, Any]) -> Any:
        agent = A.AutoMemoryReactAgent(
            R._tools(),
            memory=R._memory_store(),
            **{"recall_min_score": 0.0, **options},
            **_kw(m),
        )
        rec["agent"] = agent
        return agent

    return build


def _auto_memory_scenarios() -> dict[str, Scenario]:
    recalled = ("second shelf", "Beta is unrelated")
    return {
        "auto_memory/recall_all": Scenario(
            3,
            _auto_memory(),
            "both stored memories are recalled into the task, the interaction is stored after",
            marks=recalled,
        ),
        "auto_memory/recall_floor": Scenario(
            3,
            _auto_memory(recall_min_score=0.82),
            "a floor between the two scores: one memory recalled",
            marks=recalled,
        ),
        "auto_memory/respond_tool": Scenario(
            3,
            _auto_memory(),
            "the conversational respond tool is the one tool used",
            tool="respond",
            script={"tool_input": {"answer": "Hi there"}},
            marks=recalled,
        ),
        "auto_memory/no_remember": Scenario(
            3,
            _auto_memory(auto_remember=False),
            "auto_remember False: the store is unchanged after the run",
            marks=recalled,
        ),
        "auto_memory/only_on_success_failed": Scenario(
            3,
            _auto_memory(remember_only_on_success=True),
            "remember_only_on_success on a run that fails (forced stop): nothing is stored",
            script=_NEVER,
            marks=recalled,
        ),
        "auto_memory/recall_none": Scenario(
            3,
            _auto_memory(recall_k=0),
            "recall_k 0: nothing is recalled, the interaction is still stored",
            marks=recalled,
        ),
    }


@functools.cache
def _table() -> dict[str, Scenario]:
    return {
        **_plain_presets(),
        **_verified_react(),
        **_auto_memory_scenarios(),
        **_maker_checker(),
        **_debates(),
        **_evaluator_optimizer(),
        **_prompt_chain(),
    }


#: ``"<family>/<scenario>"`` to its ``Scenario`` (see the module text).
SCENARIOS = _table()


def _outcome(result: Any) -> dict[str, Any]:
    return {
        **hf.fields(result),
        "trace_tools": [call.tool_name for call in result.trace.tool_calls],
    }


def _stored(agent: Any) -> dict[str, Any]:
    """What a memory store holds after a run (the texts, sorted)."""
    return R._stored(agent)


def _build(name: str) -> tuple[WaveModel, Any, dict[str, Any]]:
    scenario = SCENARIOS[name]
    model = WaveModel(
        scenario.tool, answers=scenario.answers, reply=scenario.reply, **scenario.script
    )
    rec: dict[str, Any] = {}
    return model, scenario.build(model, rec), rec


def run_scenario(name: str) -> dict[str, Any]:
    """Run scenario *name* once on the live agent and return its record (see the module text)."""
    scenario = SCENARIOS[name]
    with _frozen_today():
        model, agent, rec = _build(name)
        try:
            outcome: dict[str, Any] = _outcome(agent.run(scenario.task))
        except Exception as exc:  # recorded, never propagated
            outcome = {"raised": type(exc).__name__}
    texts = [R.normalise(json.dumps(req, sort_keys=True)) for _call, req in model.log]
    held = rec.get("agent")
    seen = {k: v for k, v in rec.items() if k != "agent"}
    record: dict[str, Any] = {
        "step": scenario.step,
        "note": scenario.note,
        "outcome": outcome,
        "marks": {mark: any(mark in text for text in texts) for mark in scenario.marks},
        # what the host's objects hold after the run: the memory store and what a callable was given
        "extra": {
            **(_stored(held) if held is not None else {}),
            **{k: v for k, v in seen.items() if not k.endswith("_context_keys")},
        },
        # the context a host callable saw: a conversion may narrow it on purpose (D2 of plan 791517ca)
        "informational": {k: v for k, v in seen.items() if k.endswith("_context_keys")},
    }
    return json.loads(json.dumps(record, default=str))


def _on_handler_path(name: str) -> bool:
    """True when the agent of scenario *name* runs the handler library (no graph mode)."""
    _model, agent, _rec = _build(name)
    envelope = getattr(agent, "envelope", None)
    return envelope is not None and not is_graph_pattern(envelope)


def freeze() -> dict[str, Any]:
    """Every scenario run once: the content of the fixture."""
    cells = {name: run_scenario(name) for name in SCENARIOS}
    return {
        "_meta": {
            "frozen_at": FROZEN_AT,
            "source": "the handler path of the wave-two patterns and presets, before plan 791517ca converts them",
            "scenarios": len(cells),
        },
        "scenarios": cells,
    }


@functools.cache
def data() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(PATH.read_text(encoding="utf-8"))
    return loaded


def cell(name: str) -> dict[str, Any]:
    """The recorded cell of scenario *name*; ``KeyError`` (with the way to extend the freeze) when absent."""
    try:
        found: dict[str, Any] = data()["scenarios"][name]
    except KeyError:
        raise KeyError(
            f"handler_expected_wave2.json has no cell {name!r}: {REGENERATE}"
        ) from None
    return found


def _refuse_after_conversion() -> None:
    converted = [name for name in SCENARIOS if not _on_handler_path(name)]
    if converted:
        raise SystemExit(
            f"refusing to write: {len(converted)} scenario(s) no longer build a handler-path agent "
            f"(first: {converted[0]}). {REGENERATE}"
        )


def main(argv: list[str]) -> int:
    if argv != ["--write"]:
        print("usage: python -m tests.wave2_frozen --write", file=sys.stderr)
        return 2
    _refuse_after_conversion()
    PATH.write_text(
        json.dumps(freeze(), indent=1, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
