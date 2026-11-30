"""``ExecutableStep.input_parts``: one input joined from labelled workflow keys (plan 276ef57a, step 25, D-071).

An allowed executable takes ONE input and a step could read only one key, so a built workflow lost the
original request after its first step. ``input_parts`` is the data-only join: ``{input: [{label, key}]}``,
the value being every part whose key has a value, as ``<label>:`` and the value, joined by a blank line.
No template, no callable. Rows run the real step against a recording executable and the real serializer.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import ValidationError

from fsm_llm.core.names import NameRegistry
from fsm_llm.workflows import (
    auto_step,
    create_workflow,
    executable_step,
    load_workflow,
)
from fsm_llm.workflows.steps import ExecutableStep
from tests.test_fsm_llm_workflows.test_executable_step import _Code, _registry

REQUEST = [
    {"label": "Original request", "key": "text"},
    {"label": "Result of step a", "key": "executable_a_answer"},
]


def _step(code: Any, **fields: Any) -> ExecutableStep:
    fields.setdefault("input_parts", {"topic": REQUEST})
    return ExecutableStep(
        step_id="b",
        name="b",
        target="code",
        registry=fields.pop("registry", None) or _registry(code),
        **{"success_step_id": "next", "error_step_id": "err", **fields},
    )


class TestTheJoinedInput:
    async def test_the_input_is_the_labelled_values_in_order_blank_line_between(
        self,
    ) -> None:
        code = _Code("code")
        result = await _step(code).execute(
            {"text": "my parcel is late", "executable_a_answer": "a refund is wanted"}
        )
        assert result.success
        assert code.runs[0]["inputs"] == {
            "topic": "Original request:\nmy parcel is late\n\n"
            "Result of step a:\na refund is wanted"
        }

    async def test_the_order_of_the_parts_is_the_order_written(self) -> None:
        code = _Code("code")
        step = _step(code, input_parts={"topic": list(reversed(REQUEST))})
        await step.execute({"text": "R", "executable_a_answer": "P"})
        assert code.runs[0]["inputs"]["topic"] == (
            "Result of step a:\nP\n\nOriginal request:\nR"
        )

    async def test_a_part_with_no_value_is_left_out(self) -> None:
        code = _Code("code")
        await _step(code).execute({"text": "R"})
        assert code.runs[0]["inputs"] == {"topic": "Original request:\nR"}

    async def test_a_none_value_is_left_out(self) -> None:
        code = _Code("code")
        await _step(code).execute({"text": "R", "executable_a_answer": None})
        assert code.runs[0]["inputs"] == {"topic": "Original request:\nR"}

    async def test_a_value_is_never_rescanned_as_a_template(self) -> None:
        code = _Code("code")
        await _step(code).execute({"text": "{{executable_a_answer}} {text}"})
        assert code.runs[0]["inputs"]["topic"] == (
            "Original request:\n{{executable_a_answer}} {text}"
        )

    async def test_no_part_with_a_value_leaves_the_input_out(self) -> None:
        code = _Code("code")
        result = await _step(code).execute({"unrelated": "x"})
        assert code.runs == []  # the executable judged its own contract: input missing
        assert not result.success

    async def test_a_plain_input_and_a_joined_one_live_side_by_side(self) -> None:
        code = _Code("code", inputs=("topic", "depth"))
        step = _step(code, inputs={"depth": "level"})
        await step.execute({"text": "R", "level": "deep"})
        assert code.runs[0]["inputs"] == {
            "depth": "deep",
            "topic": "Original request:\nR",
        }

    async def test_a_workflow_runs_it_end_to_end(self) -> None:
        from fsm_llm.workflows import WorkflowEngine

        code = _Code("code", answer="done")
        workflow = (
            create_workflow("wf", "W")
            .with_initial_step(_step(code, error_step_id=None))
            .with_step(auto_step("next", "N", next_step_id=""))
        )
        engine = WorkflowEngine()
        engine.register_workflow(workflow)
        iid = await engine.start("wf", initial_context={"text": "R"})
        assert engine.get_context(iid)["executable_b_answer"] == "done"
        assert code.runs[0]["inputs"] == {"topic": "Original request:\nR"}
        await engine.close()


class TestWhatTheFieldRefuses:
    def test_an_input_in_both_maps_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="also in inputs"):
            _step(_Code("code"), inputs={"topic": "text"})

    def test_an_input_with_no_part_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="no part"):
            _step(_Code("code"), input_parts={"topic": []})

    @pytest.mark.parametrize(
        "part",
        [
            {"label": "", "key": "text"},
            {"label": "two\nlines", "key": "text"},
            {"label": "carriage\rreturn", "key": "text"},
            {"label": "x" * 81, "key": "text"},
            {"label": "ok", "key": ""},
            {"label": "ok", "key": "text", "template": "{{x}}"},
            {"label": "ok"},
        ],
    )
    def test_a_malformed_part_is_refused(self, part: dict[str, str]) -> None:
        with pytest.raises(ValidationError):
            _step(_Code("code"), input_parts={"topic": [part]})

    def test_a_label_of_eighty_characters_is_the_longest(self) -> None:
        _step(_Code("code"), input_parts={"topic": [{"label": "x" * 80, "key": "t"}]})


class TestTheDocumentBytes:
    def _workflow(self, step: ExecutableStep) -> Any:
        return (
            create_workflow("wf", "W")
            .with_initial_step(step)
            .with_step(auto_step("next", "N", next_step_id=""))
            .with_step(auto_step("err", "E", next_step_id=""))
        )

    def test_a_step_with_no_parts_writes_no_input_parts_key(self) -> None:
        step = _step(_Code("code"), input_parts={}, inputs={"topic": "text"})
        document = self._workflow(step).serialize()
        assert "input_parts" not in document["steps"]["b"]

    def test_a_step_with_parts_writes_them_and_loads_them_back(self) -> None:
        registry = _registry(_Code("code"))
        objects: NameRegistry[Any] = NameRegistry("callables")
        objects.register("exec_registry", registry)
        step = _step(_Code("code"), registry=registry)
        workflow = self._workflow(step)
        document = workflow.serialize(callables=objects)
        assert document["steps"]["b"]["input_parts"] == {"topic": REQUEST}
        assert load_workflow(document, objects=objects) == workflow

    def test_a_document_written_before_the_field_loads_without_it(self) -> None:
        step = _step(_Code("code"), input_parts={}, inputs={"topic": "text"})
        data = step.model_dump()
        data.pop("input_parts")
        again = ExecutableStep(**{**data, "registry": step.registry})
        assert again.input_parts == {} and again.inputs == {"topic": "text"}


class TestTheFactory:
    def test_executable_step_passes_the_parts_through(self) -> None:
        step = executable_step(
            "b", "b", "code", _registry(_Code("code")), input_parts={"topic": REQUEST}
        )
        assert step.input_parts["topic"][1].key == "executable_a_answer"

    def test_the_default_is_no_parts(self) -> None:
        step = executable_step("b", "b", "code", _registry(_Code("code")))
        assert step.input_parts == {}

    def test_an_input_in_both_maps_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="also in inputs"):
            executable_step(
                "b",
                "b",
                "code",
                _registry(_Code("code")),
                inputs={"topic": "text"},
                input_parts={"topic": REQUEST},
            )
