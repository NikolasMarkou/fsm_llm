"""The data-flow rule of a ``workflow`` document (plan 276ef57a iteration 2, step 13, D-037).

A document that reads a key no step before it writes LOADS and fails at run time: a 9b wrote three
whole-envelope documents that named a key after the TARGET (``executable_classify_urgency_answer``)
where the engine writes it after the STEP (``executable_classify_answer``). The rule is an error in
the V5 slot for every origin; it judges a key only when every step that can run before the reader
writes a known key set, and it reads the engine's own key table (``executable_step_keys``), so a
row runs the real steps and compares what they wrote.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from fsm_llm.core.codes import Status
from fsm_llm.core.definitions.executable_workflow import (
    CONDITION_RESULT_KEY,
    executable_step_keys,
    executable_step_reads,
    step_targets,
    step_writes,
    switch_step_keys,
)
from fsm_llm.core.verify.executable import load_executable
from fsm_llm.workflows import condition_step, switch_step
from fsm_llm.workflows.steps import ExecutableStep
from tests import executables_corpus as corpus
from tests.test_fsm_llm_workflows import golden_corpus
from tests.test_fsm_llm_workflows.test_executable_step import _Code, _registry

_ROOT = Path(__file__).resolve().parents[2]
_FINDINGS = _ROOT / "tests" / "fixtures" / "workflow_findings"
_EXECS = ["tool.one", "tool.two"]


def _exec(step_id: str, target: str = "tool.one", nxt: str = "", **fields: Any):
    return {
        "type": "ExecutableStep",
        "step_id": step_id,
        "name": step_id,
        "target": target,
        "success_step_id": nxt,
        **fields,
    }


def _auto(step_id: str, nxt: str = "", **fields: Any) -> dict[str, Any]:
    return {
        "type": "AutoStep",
        "step_id": step_id,
        "name": step_id,
        "next_step_id": nxt,
        **fields,
    }


def _wf(
    steps: dict[str, Any],
    *,
    initial: str | None = None,
    inputs: tuple[str, ...] = ("text",),
    outputs: tuple[str, ...] = (),
    callables: tuple[str, ...] = (),
) -> dict[str, Any]:
    used = {s.get("target") for s in steps.values() if s.get("target")}
    return {
        "schema": "fsm-llm/executable",
        "schema_version": "2.0",
        "id": "wf",
        "name": "wf",
        "contract": {"inputs": list(inputs), "outputs": list(outputs)},
        "requires": {
            "tools": "none",
            "callables": list(callables),
            "executables": sorted(used),
        },
        "lifecycle": "draft",
        "body": {"initial_step_id": initial or next(iter(steps)), "steps": steps},
    }


_ALLOW = {"executables": _EXECS, "callables": ["act", "cond"]}


def _flow(doc: dict[str, Any], origin: str = "model") -> list[str]:
    """The ``[contract]`` error lines of a load."""
    _, result = load_executable(doc, origin=origin, allow=_ALLOW)
    return [e for e in result.errors if e.startswith("[contract]")]


def _chain(read: str, *, nxt_extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """first (reads text) -> second (reads ``read``) -> done."""
    steps = {
        "first": _exec("first", nxt="second", inputs={"x": "text"}),
        "second": _exec("second", "tool.two", nxt="done", inputs={"x": read}),
        "done": _auto("done"),
    }
    steps.update(nxt_extra or {})
    return _wf(steps)


# ---------------------------------------------------------------- the three findings documents


class TestTheWholeEnvelopeDocumentsOfA9b:
    @pytest.mark.parametrize("n", [0, 1, 2])
    def test_each_is_refused_with_the_dangling_key_line(self, n: int) -> None:
        doc = json.loads((_FINDINGS / f"genA_{n}.json").read_text("utf-8"))
        allow = {"executables": doc["requires"]["executables"]}

        envelope, result = load_executable(doc, origin="model", allow=allow)

        assert envelope is None
        lines = [e for e in result.errors if e.startswith("[contract]")]
        assert lines[0].startswith(
            "[contract] step 'draft' reads 'executable_classify_urgency_answer': "
            "no step before it writes it"
        )
        # the line says what to write instead
        assert "use 'executable_classify_answer'" in lines[0]
        # contract.outputs names the same dead key and the dead key of the last step
        assert any(
            "outputs names 'executable_classify_urgency_answer'" in m for m in lines
        )
        assert any(
            "outputs names 'executable_draft_reply_answer'" in m
            and "use 'executable_draft_answer'" in m
            for m in lines
        )
        assert not any(
            "executable_summarize_answer" in m and "outputs" in m for m in lines
        )

    @pytest.mark.parametrize("n", [0, 1])
    def test_the_same_document_with_the_step_named_keys_loads(self, n: int) -> None:
        text = (_FINDINGS / f"genA_{n}.json").read_text("utf-8")
        text = text.replace(
            "executable_classify_urgency_answer", "executable_classify_answer"
        )
        text = text.replace("executable_draft_reply_answer", "executable_draft_answer")
        doc = json.loads(text)
        allow = {"executables": doc["requires"]["executables"]}

        envelope, result = load_executable(doc, origin="model", allow=allow)

        assert envelope is not None and result.errors == [], result.errors


# ---------------------------------------------------------------- what the rule accepts


class TestAKeyThatIsWritten:
    def test_is_clean(self, subtests) -> None:
        for key in [
            "text",  # a contract input
            "executable_first_answer",  # the per-step form
            "executable_first_status",
            "executable_first_identity",
            "executable_answer",  # the latest-step form
            "executable_status",
            "got",  # a `returns` key
        ]:
            with subtests.test(key=key):
                doc = _chain(key)
                doc["body"]["steps"]["first"]["returns"] = {"got": "answer"}

                assert _flow(doc) == []

    def test_a_clean_chain_is_clean_for_every_origin(self) -> None:
        doc = _chain("executable_first_answer")

        assert _flow(doc, "operator") == _flow(doc, "model") == []

    def test_a_key_written_on_the_way_through_a_switch_is_known(self) -> None:
        steps = {
            "first": _exec("first", nxt="route", inputs={"x": "text"}),
            "route": {
                "type": "SwitchStep",
                "step_id": "route",
                "name": "route",
                "key": "executable_first_answer",
                "cases": {"a": "left"},
                "default_step_id": "right",
            },
            "left": _exec(
                "left", "tool.two", nxt="", inputs={"x": "switch_route_matched"}
            ),
            "right": _exec(
                "right", "tool.two", nxt="", inputs={"x": "switch_route_target"}
            ),
        }

        assert _flow(_wf(steps)) == []

    def test_a_loop_reads_what_its_own_pass_wrote(self) -> None:
        steps = {
            "again": _exec(
                "again", nxt="check", inputs={"x": "executable_again_answer"}
            ),
            "check": _auto("check", "again"),
        }

        assert _flow(_wf(steps)) == []

    def test_a_retry_around_an_executable_step_writes_the_inner_keys(self) -> None:
        steps = {
            "try": {
                "type": "RetryStep",
                "step_id": "try",
                "name": "try",
                "step": _exec("inner", nxt="after", inputs={"x": "text"}),
            },
            "after": _exec(
                "after", "tool.two", inputs={"x": "executable_inner_answer"}
            ),
        }

        assert _flow(_wf(steps)) == []

    def test_a_reader_after_a_retry_is_judged_because_the_retry_writes_known_keys(
        self,
    ) -> None:
        steps = {
            "try": {
                "type": "RetryStep",
                "step_id": "try",
                "name": "try",
                "step": _exec("inner", nxt="after", inputs={"x": "text"}),
            },
            "after": _exec("after", "tool.two", inputs={"x": "nothing"}),
        }

        (line,) = _flow(_wf(steps))

        assert "step 'after' reads 'nothing'" in line

    def test_outputs_may_name_a_key_any_reachable_step_writes(self) -> None:
        steps = {
            "first": _exec("first", nxt="a", inputs={"x": "text"}),
            "a": _exec(
                "a", "tool.two", nxt="", inputs={"x": "text"}, returns={"r": "o"}
            ),
        }
        doc = _wf(steps, outputs=("r", "text", "executable_a_answer"))

        assert _flow(doc) == []


# ---------------------------------------------------------------- what the rule refuses


class TestAKeyThatNothingWrites:
    def test_a_key_named_after_the_target_is_refused_with_the_step_key(self) -> None:
        lines = _flow(_chain("executable_tool.one_answer"))

        assert len(lines) == 1
        assert "step 'second' reads 'executable_tool.one_answer'" in lines[0]
        assert "use 'executable_first_answer'" in lines[0]

    def test_an_unknown_key_lists_the_known_ones(self) -> None:
        (line,) = _flow(_chain("nothing"))

        assert "known keys: 'executable_answer'" in line
        assert "'text'" in line

    def test_the_key_of_a_later_step_is_refused(self) -> None:
        steps = {
            "first": _exec(
                "first", nxt="second", inputs={"x": "executable_second_answer"}
            ),
            "second": _exec("second", "tool.two", inputs={"x": "text"}),
        }

        (line,) = _flow(_wf(steps))

        assert "step 'first' reads 'executable_second_answer'" in line

    def test_the_key_of_a_sibling_branch_is_refused(self) -> None:
        steps = {
            "route": {
                "type": "SwitchStep",
                "step_id": "route",
                "name": "route",
                "key": "text",
                "cases": {"a": "left"},
                "default_step_id": "right",
            },
            "left": _exec("left", inputs={"x": "text"}),
            "right": _exec("right", "tool.two", inputs={"x": "executable_left_answer"}),
        }

        (line,) = _flow(_wf(steps))

        assert "step 'right' reads 'executable_left_answer'" in line

    def test_the_key_of_a_step_no_path_reaches_is_refused(self) -> None:
        steps = {
            "first": _exec("first", nxt="second", inputs={"x": "text"}),
            "second": _exec(
                "second", "tool.two", inputs={"x": "executable_orphan_answer"}
            ),
            "orphan": _exec("orphan", nxt="second", inputs={"x": "text"}),
        }

        (line,) = _flow(_wf(steps, initial="first"))

        assert "step 'second' reads 'executable_orphan_answer'" in line

    def test_a_switch_key_nothing_writes_is_refused(self) -> None:
        steps = {
            "route": {
                "type": "SwitchStep",
                "step_id": "route",
                "name": "route",
                "key": "mood",
                "cases": {},
                "default_step_id": "",
            }
        }

        (line,) = _flow(_wf(steps))

        assert "step 'route' reads 'mood'" in line

    def test_a_dead_output_is_refused(self) -> None:
        doc = _wf({"first": _exec("first", inputs={"x": "text"})}, outputs=("result",))

        (line,) = _flow(doc)

        assert line.startswith("[contract] contract.outputs names 'result'")

    def test_a_dangling_input_inside_a_parallel_child_is_refused(self) -> None:
        steps = {
            "fan": {
                "type": "ParallelStep",
                "step_id": "fan",
                "name": "fan",
                "next_step_id": "",
                "steps": [_exec("child", inputs={"x": "nothing"})],
            }
        }

        (line,) = _flow(_wf(steps))

        assert "step 'fan' reads 'nothing'" in line

    def test_a_long_key_is_capped_in_the_line(self) -> None:
        (line,) = _flow(_chain("k" * 300))

        assert "k" * 61 not in line

    def test_every_origin_refuses_it(self) -> None:
        doc = _chain("nothing")

        assert _flow(doc, "operator") and _flow(doc, "model")

    def test_a_dangling_key_is_one_error_and_no_other_finding(self) -> None:
        _, result = load_executable(_chain("nothing"), origin="model", allow=_ALLOW)

        assert [e.split("]")[0] for e in result.errors] == ["[contract"]


class TestWhatTheRuleCannotKnowItDoesNotJudge:
    def test_a_reader_after_an_open_writer_is_not_judged(self, subtests) -> None:
        for open_step in [
            _auto("open", "second", action="act"),  # an action writes any key
            {
                "type": "ParallelStep",
                "step_id": "open",
                "name": "open",
                "next_step_id": "second",
                "steps": [],
            },
            {  # a type the table does not model
                "type": "LLMStep",
                "step_id": "open",
                "name": "open",
                "next_step_id": "second",
            },
        ]:
            with subtests.test(open_step=open_step):
                steps = {
                    "first": _exec("first", nxt="open", inputs={"x": "text"}),
                    "open": open_step,
                    "second": _exec("second", "tool.two", inputs={"x": "whatever"}),
                }
                doc = _wf(steps, callables=("act",))

                assert [m for m in _flow(doc, "operator") if "whatever" in m] == []

    def test_a_reader_before_the_open_writer_is_still_judged(self) -> None:
        steps = {
            "first": _exec("first", nxt="open", inputs={"x": "nothing"}),
            "open": _auto("open", "", action="act"),
        }

        (line,) = _flow(_wf(steps, callables=("act",)), "operator")

        assert "step 'first' reads 'nothing'" in line


# ---------------------------------------------------------------- the shipped documents


class TestShippedDocumentsAreNeverFlagged:
    def test_the_monitor_presets_and_the_corpus_documents_have_no_flow_line(
        self,
    ) -> None:
        shipped = sorted(
            (_ROOT / "src" / "fsm_llm" / "monitor" / "workflows").glob("*.json")
        )
        docs = [json.loads(p.read_text("utf-8")) for p in shipped]
        docs += list(corpus.workflow_documents().values())

        assert len(shipped) == 2 and len(docs) >= 4
        for doc in docs:
            callables = doc["requires"].get("callables", [])
            _, result = load_executable(doc, allow={"callables": callables})
            assert [e for e in result.errors if e.startswith("[contract]")] == []

    def test_the_golden_corpus_flags_only_the_step_that_reads_a_key_nothing_writes(
        self,
    ) -> None:
        # the G1 documents of serialize(callables=): `executable_step` reads the key "q" that no
        # input or step provides (a round-trip fixture, never run, and refused as host-bound)
        flagged: dict[str, list[str]] = {}
        for name, case in golden_corpus.snapshot()["cases"].items():
            body = json.loads(case["serialize_named"])
            doc = _wf(
                body["steps"],
                initial=body["initial_step_id"],
                callables=("targets", "bound"),
            )
            doc["requires"]["callables"] = []
            _, result = load_executable(doc)
            if found := [e for e in result.errors if e.startswith("[contract]")]:
                flagged[name] = found

        assert list(flagged) == ["executable_step"]
        assert "step 'run' reads 'q'" in flagged["executable_step"][0]


# ---------------------------------------------------------------- the tables equal the engine


class TestTheKeyTablesAreTheEnginesOwn:
    async def test_an_executable_step_writes_exactly_the_table(self) -> None:
        code = _Code(
            "code", outputs={"result": "value", "other": "v"}, inputs=("topic",)
        )
        step = ExecutableStep(
            step_id="x",
            name="X",
            target="code",
            registry=_registry(code),
            inputs={"topic": "subject"},
            returns={"final": "result", "second": "other"},
            success_step_id="next",
        )

        result = await step.execute({"subject": "t"})

        assert result.success
        assert set(result.data) == executable_step_keys("x", ["final", "second"])
        assert step_writes({"type": "ExecutableStep", **step.model_dump()}) == set(
            result.data
        )

    async def test_a_failed_executable_step_writes_the_non_returns_keys(self) -> None:
        code = _Code("code", status=Status.FAILED, inputs=("topic",))
        step = ExecutableStep(
            step_id="x",
            name="X",
            target="code",
            registry=_registry(code),
            inputs={"topic": "subject"},
            returns={"final": "result"},
            success_step_id="next",
            error_step_id="err",
        )

        result = await step.execute({"subject": "t"})

        assert not result.success
        assert (
            set(result.data)
            == executable_step_keys("x")
            != executable_step_keys("x", ["final"])
        )

    async def test_the_switch_and_condition_steps_write_their_tables(self) -> None:
        route = switch_step("r", "R", key="k", cases={"a": "x"}, default_step_id="y")
        cond = condition_step("c", "C", lambda ctx: True, "t", "f")

        switched = await route.execute({"k": "a"})
        conditioned = await cond.execute({})

        assert set(switched.data) == set(switch_step_keys("r"))
        assert set(conditioned.data) == {CONDITION_RESULT_KEY}
        assert step_writes({"type": "SwitchStep", "step_id": "r"}) == set(
            switch_step_keys("r")
        )
        assert step_writes({"type": "ConditionStep", "step_id": "c"}) == {
            CONDITION_RESULT_KEY
        }

    @pytest.mark.parametrize("name", sorted(golden_corpus.CORPUS))
    def test_the_routing_of_a_document_is_the_routing_of_the_step(
        self, name: str
    ) -> None:
        workflow, registry, _ = golden_corpus.CORPUS[name]()
        named = workflow.serialize(callables=registry)

        for step_id, step in workflow.steps.items():
            assert (
                step_targets(named["steps"][step_id]) == step.referenced_step_ids()
            ), (
                name,
                step_id,
            )

    def test_an_unmodelled_step_has_unknown_writes(self) -> None:
        assert step_writes({"type": "ParallelStep", "step_id": "p"}) is None
        assert step_writes({"type": "AutoStep", "step_id": "a", "action": "x"}) is None
        assert step_writes({"type": "AutoStep", "step_id": "a"}) == frozenset()
        assert step_writes({"type": "RetryStep", "step": None}) is None

    def test_a_deep_copy_of_the_document_gives_the_same_lines(self) -> None:
        doc = _chain("nothing")

        assert _flow(copy.deepcopy(doc)) == _flow(doc)


def _parts_chain(*keys: str) -> dict[str, Any]:
    """first (reads text) -> second (one input of labelled parts, one per key) -> done."""
    parts = {"x": [{"label": f"part {i}", "key": k} for i, k in enumerate(keys)]}
    steps = {
        "first": _exec("first", nxt="second", inputs={"x": "text"}),
        "second": _exec("second", "tool.two", nxt="done", input_parts=parts),
        "done": _auto("done"),
    }
    return _wf(steps)


class TestAJoinedInputIsJudgedKeyByKey:
    """D-071: ``input_parts`` keys are read by the same rule as ``inputs`` values."""

    def test_parts_that_are_written_or_given_are_clean(self) -> None:
        assert _flow(_parts_chain("text", "executable_first_answer")) == []

    def test_a_dangling_part_key_is_refused_with_the_step_key(self) -> None:
        (line,) = _flow(_parts_chain("text", "executable_tool.one_answer"))

        assert "step 'second' reads 'executable_tool.one_answer'" in line
        assert "use 'executable_first_answer'" in line

    def test_one_dangling_among_good_parts_is_the_only_line(self) -> None:
        lines = _flow(_parts_chain("text", "nothing", "executable_first_answer"))

        assert len(lines) == 1 and "reads 'nothing'" in lines[0]

    def test_the_part_key_of_a_later_step_is_refused(self) -> None:
        lines = _flow(_parts_chain("text", "executable_done_answer"))

        assert len(lines) == 1 and "'executable_done_answer'" in lines[0]

    def test_a_dangling_part_key_is_refused_for_every_origin(self) -> None:
        doc = _parts_chain("nothing")

        assert len(_flow(doc, "model")) == len(_flow(doc, "operator")) == 1

    def test_a_joined_input_loads_as_a_model_document(self) -> None:
        envelope, result = load_executable(
            _parts_chain("text", "executable_first_answer"),
            origin="model",
            allow=_ALLOW,
        )

        assert envelope is not None and result.errors == [], result.errors


class TestTheReadsTable:
    def test_inputs_values_then_part_keys(self) -> None:
        step = {
            "inputs": {"a": "k1"},
            "input_parts": {"b": [{"label": "l", "key": "k2"}], "c": [{"key": "k3"}]},
        }

        assert executable_step_reads(step) == ["k1", "k2", "k3"]

    @pytest.mark.parametrize(
        "step",
        [
            {},
            {"inputs": "x", "input_parts": "y"},
            {"input_parts": ["a"]},
            {"input_parts": {"b": "text"}},
            {"input_parts": {"b": ["text", 3, None]}},
            {"input_parts": {"b": [{"label": "l"}]}},
        ],
    )
    def test_a_malformed_shape_never_raises_and_reads_no_text_key(
        self, step: dict[str, Any]
    ) -> None:
        assert not [k for k in executable_step_reads(step) if isinstance(k, str)]

    def test_the_verifier_reads_the_table_the_step_writes_by(self) -> None:
        step = ExecutableStep(
            step_id="s",
            name="s",
            target="t",
            registry=_registry(_Code("t")),
            input_parts={"topic": [{"label": "l", "key": "k"}]},
        )

        assert executable_step_reads(step.model_dump()) == ["k"]
